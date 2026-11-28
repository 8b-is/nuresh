//! `nu_plugin_nuresh` v0.2.0 — CaveCrew-hardened, Apple Silicon multi-core + ARM64 NEON
//! native Nushell 0.117 plugin.

use std::fs::{self, File, OpenOptions};
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::thread;
use std::time::Instant;

use memmap2::{Advice, Mmap};
use nu_plugin::{
    EngineInterface, EvaluatedCall, MsgPackSerializer, Plugin, PluginCommand, SimplePluginCommand,
    serve_plugin,
};
use nu_protocol::{Category, LabeledError, Record, Signature, Span, SyntaxShape, Type, Value};
use nuresh_asm::{
    ascii_lower_in_place_neon, ascii_upper_in_place_neon, count_byte_neon, dot_f64_neon,
    sum_f64_neon, sum_i64_neon,
};

const MMAP_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024; // <4 MiB uses direct read() to avoid Mach VM fault overhead
const PAR_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;
const MAX_PROMPT_FILE_BYTES: u64 = 4096;

static CACHED_HOME: OnceLock<String> = OnceLock::new();
static CACHED_THREADS: OnceLock<usize> = OnceLock::new();

fn home_dir() -> &'static str {
    CACHED_HOME.get_or_init(|| std::env::var("HOME").unwrap_or_default())
}

fn perf_threads() -> usize {
    *CACHED_THREADS.get_or_init(|| {
        std::env::var("NU_PERF_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                thread::available_parallelism()
                    .map(|n| n.get().min(8))
                    .unwrap_or(4)
            })
    })
}

/// Multi-core 128B-aligned parallel ARM64 NEON byte counter (saturates Apple Silicon LPDDR5).
fn count_byte_par(buf: &[u8], needle: u8) -> usize {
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

/// Multi-core 128B-aligned parallel ARM64 NEON in-place ASCII lowercase.
fn ascii_lower_par(buf: &mut [u8]) {
    let threads = perf_threads();
    if buf.len() < PAR_THRESHOLD_BYTES || threads <= 1 {
        ascii_lower_in_place_neon(buf);
        return;
    }
    let chunk_size = ((buf.len() / threads) + 127) & !127;
    if chunk_size == 0 {
        ascii_lower_in_place_neon(buf);
        return;
    }
    thread::scope(|s| {
        for chunk in buf.chunks_mut(chunk_size) {
            s.spawn(move || ascii_lower_in_place_neon(chunk));
        }
    });
}

/// Safely open a regular file without blocking on FIFOs/devices (`O_NONBLOCK` + `is_file()`).
fn open_regular_file(path: &Path, span: Span) -> Result<(File, u64), LabeledError> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NONBLOCK);

    let file = opts.open(path).map_err(|e| {
        LabeledError::new(format!("cannot open {}: {e}", path.display()))
            .with_label("open failed", span)
    })?;
    let meta = file.metadata().map_err(|e| {
        LabeledError::new(format!("metadata failed: {e}")).with_label("stat failed", span)
    })?;
    if !meta.file_type().is_file() {
        return Err(LabeledError::new(format!(
            "{} is not a regular file (refusing to mmap special file/FIFO/dir)",
            path.display()
        ))
        .with_label("not a regular file", span));
    }
    Ok((file, meta.len()))
}

struct NureshPlugin;

impl Plugin for NureshPlugin {
    fn version(&self) -> String {
        env!("CARGO_PKG_VERSION").into()
    }

    fn commands(&self) -> Vec<Box<dyn PluginCommand<Plugin = Self>>> {
        vec![
            Box::new(NureshWc),
            Box::new(NureshLower),
            Box::new(NureshUpper),
            Box::new(NureshSum),
            Box::new(NureshPrompt),
            Box::new(NureshBench),
        ]
    }
}

// ── 1. `nuresh wc <file>` — Hybrid read/mmap + Multi-Core 128B ARM64 NEON ──
struct NureshWc;

impl SimplePluginCommand for NureshWc {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh wc"
    }

    fn description(&self) -> &str {
        "Multi-core bare-metal ARM64 NEON asm line & byte counter (safe O_NONBLOCK + madvise)"
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .required("path", SyntaxShape::Filepath, "Regular file to scan")
            .named(
                "byte",
                SyntaxShape::Int,
                "Optional ASCII byte code (0..=255) to count instead of newline (10)",
                Some('b'),
            )
            .input_output_type(Type::Nothing, Type::record())
            .category(Category::Experimental)
    }

    fn run(
        &self,
        _plugin: &Self::Plugin,
        engine: &EngineInterface,
        call: &EvaluatedCall,
        _input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let raw_path: String = call.req(0)?;
        let needle: u8 = match call.get_flag::<i64>("byte")? {
            Some(b) => u8::try_from(b).map_err(|_| {
                LabeledError::new(format!(
                    "--byte value {b} is out of range (expected 0..=255)"
                ))
                .with_label("invalid byte", span)
            })?,
            None => b'\n',
        };

        let path = resolve_path(engine, &raw_path, span)?;
        let (mut file, file_len) = open_regular_file(&path, span)?;

        let t0 = Instant::now();
        let (count, actual_len) = if file_len == 0 {
            (0usize, 0usize)
        } else if file_len < MMAP_THRESHOLD_BYTES {
            // Direct read avoids Mach VM page-fault & munmap overhead on small files and eliminates SIGBUS risk
            let mut buf = Vec::with_capacity(file_len as usize);
            file.read_to_end(&mut buf).map_err(|e| {
                LabeledError::new(format!("read failed: {e}")).with_label("read error", span)
            })?;
            let c = count_byte_neon(&buf, needle);
            (c, buf.len())
        } else {
            // SAFETY: File is a verified regular file opened read-only. Caller must not truncate concurrently.
            let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
                LabeledError::new(format!("mmap failed: {e}")).with_label("mmap failed", span)
            })?;
            let _ = mmap.advise(Advice::Sequential);
            let _ = mmap.advise(Advice::WillNeed);
            let c = count_byte_par(&mmap, needle);
            (c, mmap.len())
        };
        let elapsed = t0.elapsed();
        let secs = elapsed.as_secs_f64();
        let gbps = if secs > 0.0 {
            (actual_len as f64) / 1e9 / secs
        } else {
            0.0
        };

        let lines_i64 = i64::try_from(count).map_err(|_| {
            LabeledError::new("line count exceeded i64::MAX").with_label("overflow", span)
        })?;
        let bytes_i64 = i64::try_from(actual_len).map_err(|_| {
            LabeledError::new("file size exceeded i64::MAX").with_label("overflow", span)
        })?;

        let mut rec = Record::new();
        rec.push(
            "file",
            Value::string(path.to_string_lossy().into_owned(), span),
        );
        rec.push("lines", Value::int(lines_i64, span));
        rec.push("bytes", Value::filesize(bytes_i64, span));
        rec.push(
            "elapsed_us",
            Value::float((elapsed.as_secs_f64() * 1e6 * 10.0).round() / 10.0, span),
        );
        rec.push(
            "throughput_gbps",
            Value::float((gbps * 100.0).round() / 100.0, span),
        );
        Ok(Value::record(rec, span))
    }
}

// ── 2. `nuresh lower` — 64B-unrolled Branchless ARM64 NEON UTF-8-safe ASCII lowercase ──
struct NureshLower;

impl SimplePluginCommand for NureshLower {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh lower"
    }

    fn description(&self) -> &str {
        "64B-unrolled branchless ARM64 NEON asm UTF-8-safe ASCII lowercase transform"
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(Type::String, Type::String)
            .category(Category::Strings)
    }

    fn run(
        &self,
        _plugin: &Self::Plugin,
        _engine: &EngineInterface,
        call: &EvaluatedCall,
        input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let s = input.as_str()?;
        let mut bytes = s.as_bytes().to_vec();
        ascii_lower_par(&mut bytes);
        debug_assert!(core::str::from_utf8(&bytes).is_ok());
        // SAFETY: `ascii_lower_in_place_neon` only sets bit 5 (0x20) on ASCII A..=Z (0x41..=0x5A).
        // All multibyte UTF-8 bytes (>=0x80) are untouched, so UTF-8 validity is preserved.
        let out = unsafe { String::from_utf8_unchecked(bytes) };
        Ok(Value::string(out, span))
    }
}

// ── 3. `nuresh upper` — 64B-unrolled Branchless ARM64 NEON UTF-8-safe ASCII uppercase ──
struct NureshUpper;

impl SimplePluginCommand for NureshUpper {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh upper"
    }

    fn description(&self) -> &str {
        "64B-unrolled branchless ARM64 NEON asm UTF-8-safe ASCII uppercase transform"
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(Type::String, Type::String)
            .category(Category::Strings)
    }

    fn run(
        &self,
        _plugin: &Self::Plugin,
        _engine: &EngineInterface,
        call: &EvaluatedCall,
        input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let s = input.as_str()?;
        let mut bytes = s.as_bytes().to_vec();
        ascii_upper_in_place_neon(&mut bytes);
        debug_assert!(core::str::from_utf8(&bytes).is_ok());
        // SAFETY: `ascii_upper_in_place_neon` only clears bit 5 (0x20) on ASCII a..=z (0x61..=0x7A).
        // All multibyte UTF-8 bytes (>=0x80) are untouched, so UTF-8 validity is preserved.
        let out = unsafe { String::from_utf8_unchecked(bytes) };
        Ok(Value::string(out, span))
    }
}

// ── 4. `nuresh sum` — Zero-alloc single-pass stack-chunked 8-acc ARM64 NEON vector sum ──
struct NureshSum;

impl SimplePluginCommand for NureshSum {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh sum"
    }

    fn description(&self) -> &str {
        "Zero-alloc single-pass 8-accumulator ARM64 NEON asm vector sum over list<int|float>"
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_types(vec![
                (Type::List(Box::new(Type::Int)), Type::Int),
                (Type::List(Box::new(Type::Float)), Type::Float),
                (Type::List(Box::new(Type::Number)), Type::Number),
            ])
            .category(Category::Math)
    }

    fn run(
        &self,
        _plugin: &Self::Plugin,
        _engine: &EngineInterface,
        call: &EvaluatedCall,
        input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let list = input.as_list()?;
        if list.is_empty() {
            return Ok(Value::int(0, span));
        }

        // Single-pass 4 KiB stack buffers (zero heap allocation, lazy i64 -> f64 promotion)
        let mut ibuf = [0i64; 512];
        let mut fbuf = [0.0f64; 512];
        let mut ilen = 0usize;
        let mut flen = 0usize;
        let mut is_float = false;
        let mut itotal = 0i64;
        let mut ftotal = 0.0f64;

        for v in list {
            match v {
                Value::Int { val, .. } if !is_float => {
                    ibuf[ilen] = *val;
                    ilen += 1;
                    if ilen == 512 {
                        itotal = itotal.wrapping_add(sum_i64_neon(&ibuf));
                        ilen = 0;
                    }
                }
                Value::Int { val, .. } => {
                    fbuf[flen] = *val as f64;
                    flen += 1;
                    if flen == 512 {
                        ftotal += sum_f64_neon(&fbuf);
                        flen = 0;
                    }
                }
                Value::Float { val, .. } => {
                    if !is_float {
                        is_float = true;
                        if ilen > 0 {
                            itotal = itotal.wrapping_add(sum_i64_neon(&ibuf[..ilen]));
                            ilen = 0;
                        }
                        ftotal = itotal as f64;
                    }
                    fbuf[flen] = *val;
                    flen += 1;
                    if flen == 512 {
                        ftotal += sum_f64_neon(&fbuf);
                        flen = 0;
                    }
                }
                other => {
                    return Err(LabeledError::new(format!(
                        "nuresh sum expects numbers, got {}",
                        other.get_type()
                    ))
                    .with_label("non-numeric element", span));
                }
            }
        }

        if is_float {
            if flen > 0 {
                ftotal += sum_f64_neon(&fbuf[..flen]);
            }
            Ok(Value::float(ftotal, span))
        } else {
            if ilen > 0 {
                itotal = itotal.wrapping_add(sum_i64_neon(&ibuf[..ilen]));
            }
            Ok(Value::int(itotal, span))
        }
    }
}

// ── 5. `nuresh prompt` — Zero-canonicalize, bounded-read .jj + .git + Kitty inspector ──
struct NureshPrompt;

impl SimplePluginCommand for NureshPrompt {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh prompt"
    }

    fn description(&self) -> &str {
        "Sub-30µs bare-metal native .jj / .git + Kitty palette prompt state inspector"
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(Type::Nothing, Type::record())
            .category(Category::Experimental)
    }

    fn run(
        &self,
        _plugin: &Self::Plugin,
        engine: &EngineInterface,
        call: &EvaluatedCall,
        _input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let cwd = PathBuf::from(engine.get_current_dir()?);
        let home = home_dir();

        // Component-aware HOME prefix stripping (never turns $HOME_extra into ~_extra)
        let display_dir = if !home.is_empty() {
            match cwd.strip_prefix(home) {
                Ok(rel) if rel.as_os_str().is_empty() => "~".to_string(),
                Ok(rel) => format!("~/{}", rel.display()),
                Err(_) => cwd.to_string_lossy().into_owned(),
            }
        } else {
            cwd.to_string_lossy().into_owned()
        };

        let (vcs, vcs_ref) = detect_vcs(&cwd);
        let palette = detect_kitty_palette(home);

        let mut rec = Record::new();
        rec.push("dir", Value::string(display_dir, span));
        rec.push("vcs", Value::string(vcs, span));
        rec.push("ref", Value::string(vcs_ref, span));
        rec.push("palette", Value::string(palette, span));
        Ok(Value::record(rec, span))
    }
}

// ── 6. `nuresh bench` — Single-Core & Multi-Core ARM64 NEON asm vs Scalar Rust ──
struct NureshBench;

impl SimplePluginCommand for NureshBench {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh bench"
    }

    fn description(&self) -> &str {
        "Benchmark nuresh-asm 128B ARM64 NEON asm (1-core & P-core parallel) vs scalar Rust"
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .named(
                "size-mb",
                SyntaxShape::Int,
                "Buffer size in MiB (1..=256, default: 64)",
                Some('s'),
            )
            .input_output_type(Type::Nothing, Type::table())
            .category(Category::Experimental)
    }

    fn run(
        &self,
        _plugin: &Self::Plugin,
        _engine: &EngineInterface,
        call: &EvaluatedCall,
        _input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let size_mb = call.get_flag::<i64>("size-mb")?.unwrap_or(64).clamp(1, 256) as usize;
        let bytes_len = size_mb.checked_mul(1024 * 1024).ok_or_else(|| {
            LabeledError::new("buffer size overflow").with_label("overflow", span)
        })?;
        let mut rows = Vec::new();

        // 1. Byte count: 1-core 128B NEON + nested uadalp AND multi-core P-core parallel
        let mut text = vec![b'A'; bytes_len];
        for i in (0..bytes_len).step_by(43) {
            text[i] = b'\n';
        }

        let t0 = Instant::now();
        let neon_nl = std::hint::black_box(count_byte_neon(&text, b'\n'));
        let neon_nl_s = t0.elapsed().as_secs_f64();

        let t_par = Instant::now();
        let par_nl = std::hint::black_box(count_byte_par(&text, b'\n'));
        let par_nl_s = t_par.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let scalar_nl = std::hint::black_box(text.iter().filter(|&&b| b == b'\n').count());
        let scalar_nl_s = t1.elapsed().as_secs_f64();

        if neon_nl != scalar_nl || par_nl != scalar_nl {
            return Err(LabeledError::new(format!(
                "count_byte_neon parity mismatch: neon={neon_nl} par={par_nl} scalar={scalar_nl}"
            ))
            .with_label("verification failed", span));
        }
        rows.push(bench_row(
            span,
            "count_byte_neon (1-core 128B)",
            bytes_len,
            neon_nl_s,
            scalar_nl_s,
        ));
        rows.push(bench_row(
            span,
            &format!("count_byte_par ({}x P-cores)", perf_threads()),
            bytes_len,
            par_nl_s,
            scalar_nl_s,
        ));

        // 2. Branchless 64B ASCII lowercase (in-place, reuse buffer to keep peak RSS low)
        let mut buf_scalar = text.clone();
        let t0 = Instant::now();
        ascii_lower_in_place_neon(&mut text);
        std::hint::black_box(text[0]);
        let neon_lo_s = t0.elapsed().as_secs_f64();

        // Reset to uppercase for parallel test
        text.fill(b'A');
        let t_plo = Instant::now();
        ascii_lower_par(&mut text);
        std::hint::black_box(text[0]);
        let par_lo_s = t_plo.elapsed().as_secs_f64();

        let t1 = Instant::now();
        buf_scalar.make_ascii_lowercase();
        std::hint::black_box(buf_scalar[0]);
        let scalar_lo_s = t1.elapsed().as_secs_f64();
        drop(text);
        drop(buf_scalar);

        rows.push(bench_row(
            span,
            "ascii_lower_neon (1-core 64B)",
            bytes_len,
            neon_lo_s,
            scalar_lo_s,
        ));
        rows.push(bench_row(
            span,
            &format!("ascii_lower_par ({}x P-cores)", perf_threads()),
            bytes_len,
            par_lo_s,
            scalar_lo_s,
        ));

        // 3. 8-acc 128B i64 sum
        let n_i64 = bytes_len / 8;
        let ints: Vec<i64> = (0..n_i64 as i64).map(|x| x.wrapping_mul(3)).collect();
        let t0 = Instant::now();
        let s_neon = std::hint::black_box(sum_i64_neon(&ints));
        let neon_i64_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let s_scalar = std::hint::black_box(ints.iter().copied().fold(0i64, i64::wrapping_add));
        let scalar_i64_s = t1.elapsed().as_secs_f64();
        drop(ints);
        if s_neon != s_scalar {
            return Err(LabeledError::new(format!(
                "sum_i64_neon mismatch: {s_neon} != {s_scalar}"
            ))
            .with_label("verification failed", span));
        }
        rows.push(bench_row(
            span,
            "sum_i64_neon (8x add.2d)",
            bytes_len,
            neon_i64_s,
            scalar_i64_s,
        ));

        // 4. 8-acc 128B f64 sum & FMA dot product
        let floats: Vec<f64> = (0..n_i64).map(|x| (x % 1024) as f64 * 0.125).collect();
        let t0 = Instant::now();
        let _fn_sum = std::hint::black_box(sum_f64_neon(&floats));
        let neon_f64_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let _fs_sum: f64 = std::hint::black_box(floats.iter().copied().sum());
        let scalar_f64_s = t1.elapsed().as_secs_f64();
        rows.push(bench_row(
            span,
            "sum_f64_neon (8x fadd.2d)",
            bytes_len,
            neon_f64_s,
            scalar_f64_s,
        ));

        let floats_b: Vec<f64> = (0..n_i64).map(|x| ((x % 251) as f64) + 0.5).collect();
        let t0 = Instant::now();
        let _d_neon = std::hint::black_box(dot_f64_neon(&floats, &floats_b));
        let neon_dot_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let _d_scalar: f64 =
            std::hint::black_box(floats.iter().zip(&floats_b).map(|(x, y)| x * y).sum());
        let scalar_dot_s = t1.elapsed().as_secs_f64();
        rows.push(bench_row(
            span,
            "dot_f64_neon (8x fmla.2d)",
            bytes_len * 2,
            neon_dot_s,
            scalar_dot_s,
        ));

        Ok(Value::list(rows, span))
    }
}

fn bench_row(span: Span, kernel: &str, bytes: usize, neon_s: f64, rust_s: f64) -> Value {
    let neon_ms = (neon_s * 1e3 * 100.0).round() / 100.0;
    let rust_ms = (rust_s * 1e3 * 100.0).round() / 100.0;
    let gbps = if neon_s > 0.0 {
        ((bytes as f64 / 1e9 / neon_s) * 100.0).round() / 100.0
    } else {
        0.0
    };
    let speedup = if neon_s > 0.0 {
        ((rust_s / neon_s) * 100.0).round() / 100.0
    } else {
        1.0
    };

    let mut rec = Record::new();
    rec.push("kernel", Value::string(kernel, span));
    rec.push("neon_asm_ms", Value::float(neon_ms, span));
    rec.push("rust_std_ms", Value::float(rust_ms, span));
    rec.push("throughput_gbps", Value::float(gbps, span));
    rec.push("speedup_x", Value::float(speedup, span));
    Value::record(rec, span)
}

fn resolve_path(engine: &EngineInterface, raw: &str, span: Span) -> Result<PathBuf, LabeledError> {
    let expanded = if raw == "~" {
        let home = home_dir();
        if home.is_empty() {
            return Err(LabeledError::new("HOME environment variable is not set")
                .with_label("cannot expand ~", span));
        }
        PathBuf::from(home)
    } else if let Some(rest) = raw.strip_prefix("~/") {
        let home = home_dir();
        if home.is_empty() {
            return Err(LabeledError::new("HOME environment variable is not set")
                .with_label("cannot expand ~/", span));
        }
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(raw)
    };

    if expanded.is_absolute() {
        Ok(expanded)
    } else {
        let cwd = engine
            .get_current_dir()
            .map_err(|e| LabeledError::new(e.to_string()).with_label("cwd", span))?;
        Ok(PathBuf::from(cwd).join(expanded))
    }
}

/// Bounded, stack-buffered regular-file read (max 4 KiB) to prevent FIFO hang or OOM DoS in prompt.
fn read_bounded_small_file(path: &Path) -> Option<String> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NONBLOCK);
    let file = opts.open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.file_type().is_file() || meta.len() > MAX_PROMPT_FILE_BYTES {
        return None;
    }
    let mut buf = String::with_capacity(meta.len().min(256) as usize);
    file.take(MAX_PROMPT_FILE_BYTES)
        .read_to_string(&mut buf)
        .ok()?;
    Some(buf)
}

fn detect_vcs(start: &Path) -> (String, String) {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        let has_jj = fs::symlink_metadata(dir.join(".jj")).is_ok();
        let git_branch = read_git_branch(dir);

        if has_jj {
            let r = if !git_branch.is_empty() {
                git_branch
            } else {
                "colocated".to_string()
            };
            return ("jj".to_string(), r);
        }
        if !git_branch.is_empty() {
            return ("git".to_string(), git_branch);
        }
        cur = dir.parent();
    }
    (String::new(), String::new())
}

fn read_git_branch(dir: &Path) -> String {
    // Fast path: directly open `.git/HEAD` (1 syscall instead of exists + is_dir + open)
    let raw = match read_bounded_small_file(&dir.join(".git/HEAD")) {
        Some(s) => s,
        None => {
            // Worktree / submodule fallback: `.git` is a regular file containing `gitdir: ...`
            let Some(gitfile) = read_bounded_small_file(&dir.join(".git")) else {
                return String::new();
            };
            let gdir = gitfile
                .trim()
                .strip_prefix("gitdir:")
                .map(str::trim)
                .unwrap_or("");
            if gdir.is_empty() {
                return String::new();
            }
            let head_path = {
                let p = PathBuf::from(gdir);
                if p.is_absolute() {
                    p.join("HEAD")
                } else {
                    dir.join(p).join("HEAD")
                }
            };
            match read_bounded_small_file(&head_path) {
                Some(s) => s,
                None => return String::new(),
            }
        }
    };

    let r = raw.trim();
    if let Some(branch) = r.strip_prefix("ref: refs/heads/") {
        branch.to_string()
    } else {
        // UTF-8-safe truncation (never panics on non-ASCII bytes)
        r.chars().take(7).collect()
    }
}

fn detect_kitty_palette(home: &str) -> String {
    if home.is_empty() {
        return "ultralovegod".to_string();
    }
    let link = PathBuf::from(home).join(".config/kitty/current-theme.conf");
    // Single `readlink` syscall (no `canonicalize()` path-component lstat storm)
    fs::read_link(&link)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .map(|s| {
            let s = s.strip_prefix("8b-").unwrap_or(&s);
            let s = s.strip_suffix(".conf").unwrap_or(s);
            s.to_string()
        })
        .unwrap_or_else(|| "ultralovegod".to_string())
}

fn main() {
    serve_plugin(&NureshPlugin, MsgPackSerializer);
}
