//! Hybrid bare-metal ARM64 NEON + Nushell/POSIX command execution backbone.
//!
//! - Zero-fork in-process ARM64 NEON fast paths for `nuresh wc`, `nuresh lower`, `nuresh upper`.
//! - Automatic routing between Nushell (`nu --no-config-file -c`) and POSIX `/bin/sh -c`
//!   so Nushell pipelines work natively while existing POSIX scripts/tests stay 100% compatible.
//! - Bounded stdout/stderr capture (`output_cap_bytes`) + wall-clock timeout + zombie-free reaping.

use std::env;
use std::fs::OpenOptions;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use memmap2::{Advice, Mmap};
use nuresh_asm::{ascii_lower_in_place_neon, ascii_upper_in_place_neon, count_byte_neon};

pub const MMAP_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024;
pub const PAR_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const DEFAULT_OUTPUT_CAP_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellBackend {
    /// Detect Nushell syntax or `NURESH_SHELL=nu` override; otherwise execute POSIX `/bin/sh`.
    Auto,
    /// Force Nushell (`nu --no-config-file -c`, falling back to `/bin/sh` if `nu` missing).
    Nu,
    /// Force POSIX `/bin/sh -c`.
    Sh,
}

impl ShellBackend {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "nu" | "nushell" => Ok(Self::Nu),
            "sh" | "posix" | "bash" => Ok(Self::Sh),
            other => Err(format!(
                "unknown shell backend '{other}' (expected auto|nu|sh)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExecConfig {
    pub cwd: Option<PathBuf>,
    pub timeout_secs: u64,
    pub output_cap_bytes: usize,
    pub backend: ShellBackend,
}

impl Default for ExecConfig {
    fn default() -> Self {
        Self {
            cwd: None,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            output_cap_bytes: DEFAULT_OUTPUT_CAP_BYTES,
            backend: ShellBackend::Auto,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExecResult {
    pub ok: bool,
    pub exit_code: i32,
    pub backend: &'static str,
    pub elapsed_us: u64,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub timed_out: bool,
}

impl ExecResult {
    /// Render as compact JSON without pulling serde into `nuresh`.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"ok\":{},\"exit_code\":{},\"backend\":\"{}\",\"elapsed_us\":{},\"truncated\":{},\"timed_out\":{},\"stdout\":\"{}\",\"stderr\":\"{}\"}}",
            self.ok,
            self.exit_code,
            json_escape(self.backend),
            self.elapsed_us,
            self.truncated,
            self.timed_out,
            json_escape(&self.stdout),
            json_escape(&self.stderr),
        )
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

pub fn perf_threads() -> usize {
    env::var("NU_PERF_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(4)
        })
}

pub fn count_byte_par(buf: &[u8], needle: u8) -> usize {
    let threads = perf_threads();
    if buf.len() < PAR_THRESHOLD_BYTES || threads <= 1 {
        return count_byte_neon(buf, needle);
    }
    let chunk_size = ((buf.len() / threads) + 127) & !127;
    if chunk_size == 0 {
        return count_byte_neon(buf, needle);
    }
    thread::scope(|s| {
        let handles: Vec<_> = buf
            .chunks(chunk_size)
            .map(|chunk| s.spawn(move || count_byte_neon(chunk, needle)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or(0)).sum()
    })
}

/// Safe `O_NONBLOCK` regular-file ARM64 NEON line & byte counter.
pub fn count_file_neon(path: &Path, needle: u8) -> Result<(usize, usize, f64), String> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NONBLOCK);

    let mut file = opts
        .open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let file_len = meta.len();

    let t0 = Instant::now();
    let (count, actual_len) = if file_len == 0 {
        (0usize, 0usize)
    } else if file_len < MMAP_THRESHOLD_BYTES {
        let mut buf = Vec::with_capacity(file_len as usize);
        file.read_to_end(&mut buf)
            .map_err(|e| format!("read failed: {e}"))?;
        let c = count_byte_neon(&buf, needle);
        (c, buf.len())
    } else {
        // SAFETY: Regular read-only file; caller must not truncate concurrently.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
        let _ = mmap.advise(Advice::Sequential);
        let _ = mmap.advise(Advice::WillNeed);
        let c = count_byte_par(&mmap, needle);
        (c, mmap.len())
    };
    Ok((count, actual_len, t0.elapsed().as_secs_f64()))
}

/// Detect whether a command string uses Nushell-native pipeline syntax.
fn looks_like_nushell(cmd: &str) -> bool {
    if env::var("NURESH_SHELL")
        .map(|v| v.eq_ignore_ascii_case("nu") || v.eq_ignore_ascii_case("nushell"))
        .unwrap_or(false)
    {
        return true;
    }
    const NU_MARKERS: &[&str] = &[
        "| where ",
        "| select ",
        "| sort-by ",
        "| group-by ",
        "| get ",
        "| each {|",
        "| par-each ",
        "| from json",
        "| to json",
        "| from yaml",
        "| to yaml",
        "| polars ",
        "| into ",
        "| str ",
        "open --raw",
        "sys host",
        "plugin list",
        "gstat",
        "$env.",
    ];
    NU_MARKERS.iter().any(|m| cmd.contains(m))
}

/// Locate the Nushell (`nu`) binary if installed.
fn find_nu_binary() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("NURESH_NU_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    for candidate in ["/opt/homebrew/bin/nu", "/usr/local/bin/nu", "/usr/bin/nu"] {
        let p = Path::new(candidate);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let p = dir.join("nu");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Try zero-fork bare-metal ARM64 NEON built-in execution for simple `nuresh` commands.
fn try_builtin_fast_path(cmd: &str, cwd: Option<&Path>) -> Option<ExecResult> {
    let trimmed = cmd.trim();
    // Do not intercept compound shell expressions with pipes/redirects/chaining
    if trimmed.contains('|')
        || trimmed.contains(';')
        || trimmed.contains('&')
        || trimmed.contains('>')
        || trimmed.contains('<')
        || trimmed.contains('\n')
    {
        return None;
    }

    let t0 = Instant::now();
    if let Some(rest) = trimmed.strip_prefix("nuresh wc ") {
        let arg = rest.trim().trim_matches('"').trim_matches('\'');
        if arg.is_empty() || arg.contains(char::is_whitespace) {
            return None;
        }
        let target = if Path::new(arg).is_absolute() {
            PathBuf::from(arg)
        } else if let Some(base) = cwd {
            base.join(arg)
        } else {
            PathBuf::from(arg)
        };
        return match count_file_neon(&target, b'\n') {
            Ok((lines, bytes, secs)) => {
                let gbps = if secs > 0.0 {
                    bytes as f64 / 1e9 / secs
                } else {
                    0.0
                };
                Some(ExecResult {
                    ok: true,
                    exit_code: 0,
                    backend: "nuresh-neon-builtin",
                    elapsed_us: t0.elapsed().as_micros() as u64,
                    stdout: format!(
                        "{lines}\t{bytes} bytes\t{:.2} ms\t{:.2} GB/s\n",
                        secs * 1e3,
                        gbps
                    ),
                    stderr: String::new(),
                    truncated: false,
                    timed_out: false,
                })
            }
            Err(e) => Some(ExecResult {
                ok: false,
                exit_code: 1,
                backend: "nuresh-neon-builtin",
                elapsed_us: t0.elapsed().as_micros() as u64,
                stdout: String::new(),
                stderr: format!("nuresh wc error: {e}\n"),
                truncated: false,
                timed_out: false,
            }),
        };
    }

    if let Some(rest) = trimmed.strip_prefix("nuresh lower ") {
        let mut bytes = rest.as_bytes().to_vec();
        ascii_lower_in_place_neon(&mut bytes);
        let out = String::from_utf8_lossy(&bytes).into_owned();
        return Some(ExecResult {
            ok: true,
            exit_code: 0,
            backend: "nuresh-neon-builtin",
            elapsed_us: t0.elapsed().as_micros() as u64,
            stdout: format!("{out}\n"),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        });
    }

    if let Some(rest) = trimmed.strip_prefix("nuresh upper ") {
        let mut bytes = rest.as_bytes().to_vec();
        ascii_upper_in_place_neon(&mut bytes);
        let out = String::from_utf8_lossy(&bytes).into_owned();
        return Some(ExecResult {
            ok: true,
            exit_code: 0,
            backend: "nuresh-neon-builtin",
            elapsed_us: t0.elapsed().as_micros() as u64,
            stdout: format!("{out}\n"),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        });
    }

    None
}

fn read_capped<R: Read>(mut reader: R, cap: usize) -> (Vec<u8>, bool) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut truncated = false;
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if buf.len() + n > cap {
                    let take = cap.saturating_sub(buf.len());
                    buf.extend_from_slice(&chunk[..take]);
                    truncated = true;
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
        }
    }
    (buf, truncated)
}

/// Execute `command` through the `nuresh` backbone (NEON fast path -> Nushell / POSIX sh).
pub fn execute(command: &str, cfg: &ExecConfig) -> Result<ExecResult, String> {
    if let Some(fast) = try_builtin_fast_path(command, cfg.cwd.as_deref()) {
        return Ok(fast);
    }

    let t0 = Instant::now();
    let use_nu = match cfg.backend {
        ShellBackend::Nu => true,
        ShellBackend::Sh => false,
        ShellBackend::Auto => looks_like_nushell(command),
    };

    let (backend_label, mut cmd) = if use_nu {
        if let Some(nu_bin) = find_nu_binary() {
            let mut c = Command::new(nu_bin);
            c.arg("--no-config-file").arg("-c").arg(command);
            ("nushell", c)
        } else {
            let mut c = Command::new("/bin/sh");
            c.arg("-c").arg(command);
            ("posix-sh-fallback", c)
        }
    } else {
        let mut c = Command::new("/bin/sh");
        c.arg("-c").arg(command);
        ("posix-sh", c)
    };

    if let Some(ref dir) = cfg.cwd {
        cmd.current_dir(dir);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {backend_label}: {e}"))?;

    let cap_each = cfg.output_cap_bytes.max(1024);
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let out_handle = thread::spawn(move || {
        stdout_pipe
            .map(|r| read_capped(r, cap_each))
            .unwrap_or_else(|| (Vec::new(), false))
    });
    let err_handle = thread::spawn(move || {
        stderr_pipe
            .map(|r| read_capped(r, cap_each))
            .unwrap_or_else(|| (Vec::new(), false))
    });

    let timeout = Duration::from_secs(cfg.timeout_secs.max(1));
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if t0.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("wait failed: {e}"));
            }
        }
    };

    let (out_bytes, out_trunc) = out_handle.join().unwrap_or_default();
    let (err_bytes, err_trunc) = err_handle.join().unwrap_or_default();
    let exit_code = status
        .and_then(|s| s.code())
        .unwrap_or(if timed_out { 124 } else { -1 });

    Ok(ExecResult {
        ok: !timed_out && exit_code == 0,
        exit_code,
        backend: backend_label,
        elapsed_us: t0.elapsed().as_micros() as u64,
        stdout: String::from_utf8_lossy(&out_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&err_bytes).into_owned(),
        truncated: out_trunc || err_trunc,
        timed_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neon_builtin_fast_path_lower() {
        let res = execute("nuresh lower HELLO 8B-IS ♥全", &ExecConfig::default()).unwrap();
        assert!(res.ok);
        assert_eq!(res.backend, "nuresh-neon-builtin");
        assert_eq!(res.stdout.trim(), "hello 8b-is ♥全");
    }

    #[test]
    fn test_posix_auto_execution() {
        let res = execute("echo nuresh-ok && true", &ExecConfig::default()).unwrap();
        assert!(res.ok);
        assert_eq!(res.exit_code, 0);
        assert_eq!(res.stdout.trim(), "nuresh-ok");
    }

    #[test]
    fn test_timeout_enforcement() {
        let cfg = ExecConfig {
            timeout_secs: 1,
            ..ExecConfig::default()
        };
        let res = execute("sleep 4", &cfg).unwrap();
        assert!(res.timed_out);
        assert!(!res.ok);
        assert_eq!(res.exit_code, 124);
    }
}
