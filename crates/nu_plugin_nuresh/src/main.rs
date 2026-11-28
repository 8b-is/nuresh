//! `nu_plugin_nuresh` — Native Nushell 0.117 plugin accelerating core shell hot paths
//! with bare-metal ARM64 NEON assembly (`nuresh-asm`) and zero-copy `mmap`.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use nu_plugin::{EngineInterface, EvaluatedCall, MsgPackSerializer, Plugin, PluginCommand, SimplePluginCommand, serve_plugin};
use nu_protocol::{Category, LabeledError, Record, Signature, Span, SyntaxShape, Type, Value};
use nuresh_asm::{
    ascii_lower_in_place_neon, ascii_upper_in_place_neon, count_byte_neon, dot_f64_neon,
    sum_f64_neon, sum_i64_neon,
};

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

// ── 1. `nuresh wc <file>` — Zero-copy mmap + 64B-unrolled ARM64 NEON newline counter ──
struct NureshWc;

impl SimplePluginCommand for NureshWc {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh wc"
    }

    fn description(&self) -> &str {
        "Zero-copy mmap + bare-metal ARM64 NEON asm line & byte counter"
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .required("path", SyntaxShape::Filepath, "File to scan")
            .named(
                "byte",
                SyntaxShape::Int,
                "Optional ASCII byte code to count instead of newline (10)",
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
        let needle: u8 = call
            .get_flag::<i64>("byte")?
            .map(|b| b as u8)
            .unwrap_or(b'\n');

        let path = resolve_path(engine, &raw_path, span)?;
        let file = File::open(&path)
            .map_err(|e| LabeledError::new(format!("cannot open {}: {e}", path.display())).with_label("open failed", span))?;
        let meta = file
            .metadata()
            .map_err(|e| LabeledError::new(format!("metadata failed: {e}")).with_label("stat failed", span))?;
        let len = meta.len() as usize;

        let t0 = Instant::now();
        let count = if len == 0 {
            0usize
        } else {
            // SAFETY: File is read-only mapped for the duration of this call.
            let mmap = unsafe { Mmap::map(&file) }
                .map_err(|e| LabeledError::new(format!("mmap failed: {e}")).with_label("mmap failed", span))?;
            count_byte_neon(&mmap, needle)
        };
        let elapsed = t0.elapsed();
        let secs = elapsed.as_secs_f64();
        let gbps = if secs > 0.0 {
            (len as f64) / 1e9 / secs
        } else {
            0.0
        };

        let mut rec = Record::new();
        rec.push("file", Value::string(path.to_string_lossy().into_owned(), span));
        rec.push("lines", Value::int(count as i64, span));
        rec.push("bytes", Value::filesize(len as i64, span));
        rec.push("elapsed_us", Value::float((elapsed.as_secs_f64() * 1e6 * 10.0).round() / 10.0, span));
        rec.push("throughput_gbps", Value::float((gbps * 100.0).round() / 100.0, span));
        Ok(Value::record(rec, span))
    }
}

// ── 2. `nuresh lower` — Branchless ARM64 NEON UTF-8-safe ASCII lowercase ──
struct NureshLower;

impl SimplePluginCommand for NureshLower {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh lower"
    }

    fn description(&self) -> &str {
        "Branchless ARM64 NEON asm UTF-8-safe ASCII lowercase transform"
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
        ascii_lower_in_place_neon(&mut bytes);
        // SAFETY: `ascii_lower_in_place_neon` only alters ASCII A..Z -> a..z, preserving valid UTF-8.
        let out = unsafe { String::from_utf8_unchecked(bytes) };
        Ok(Value::string(out, span))
    }
}

// ── 3. `nuresh upper` — Branchless ARM64 NEON UTF-8-safe ASCII uppercase ──
struct NureshUpper;

impl SimplePluginCommand for NureshUpper {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh upper"
    }

    fn description(&self) -> &str {
        "Branchless ARM64 NEON asm UTF-8-safe ASCII uppercase transform"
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
        let out = unsafe { String::from_utf8_unchecked(bytes) };
        Ok(Value::string(out, span))
    }
}

// ── 4. `nuresh sum` — 4-way unrolled ARM64 NEON vector sum ──
struct NureshSum;

impl SimplePluginCommand for NureshSum {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh sum"
    }

    fn description(&self) -> &str {
        "4-way unrolled ARM64 NEON asm vector sum over list<int> or list<float>"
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

        let has_float = list.iter().any(|v| matches!(v, Value::Float { .. }));
        if has_float {
            let mut buf = Vec::with_capacity(list.len());
            for v in list {
                match v {
                    Value::Float { val, .. } => buf.push(*val),
                    Value::Int { val, .. } => buf.push(*val as f64),
                    other => {
                        return Err(LabeledError::new(format!(
                            "nuresh sum expects numbers, got {}",
                            other.get_type()
                        ))
                        .with_label("non-numeric element", span));
                    }
                }
            }
            Ok(Value::float(sum_f64_neon(&buf), span))
        } else {
            let mut buf = Vec::with_capacity(list.len());
            for v in list {
                match v {
                    Value::Int { val, .. } => buf.push(*val),
                    other => {
                        return Err(LabeledError::new(format!(
                            "nuresh sum expects ints, got {}",
                            other.get_type()
                        ))
                        .with_label("non-int element", span));
                    }
                }
            }
            Ok(Value::int(sum_i64_neon(&buf), span))
        }
    }
}

// ── 5. `nuresh prompt` — Native sub-30µs zero-fork .jj + .git + Kitty palette inspector ──
struct NureshPrompt;

impl SimplePluginCommand for NureshPrompt {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh prompt"
    }

    fn description(&self) -> &str {
        "Sub-50µs bare-metal native .jj / .git + Kitty palette prompt state inspector"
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
        let home = std::env::var("HOME").unwrap_or_default();

        let display_dir = if !home.is_empty() && cwd.to_string_lossy().starts_with(&home) {
            let rel = &cwd.to_string_lossy()[home.len()..];
            if rel.is_empty() {
                "~".to_string()
            } else {
                format!("~{rel}")
            }
        } else {
            cwd.to_string_lossy().into_owned()
        };

        let (vcs, vcs_ref) = detect_vcs(&cwd);
        let palette = detect_kitty_palette(&home);

        let mut rec = Record::new();
        rec.push("dir", Value::string(display_dir, span));
        rec.push("vcs", Value::string(vcs, span));
        rec.push("ref", Value::string(vcs_ref, span));
        rec.push("palette", Value::string(palette, span));
        Ok(Value::record(rec, span))
    }
}

// ── 6. `nuresh bench` — Bare-metal ARM64 NEON asm vs Scalar Rust microbenchmark suite ──
struct NureshBench;

impl SimplePluginCommand for NureshBench {
    type Plugin = NureshPlugin;

    fn name(&self) -> &str {
        "nuresh bench"
    }

    fn description(&self) -> &str {
        "Benchmark nuresh-asm ARM64 NEON assembly kernels vs scalar Rust"
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .named(
                "size-mb",
                SyntaxShape::Int,
                "Buffer size in MiB (default: 32)",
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
        let size_mb = call.get_flag::<i64>("size-mb")?.unwrap_or(32).clamp(1, 256) as usize;
        let bytes_len = size_mb * 1024 * 1024;
        let mut rows = Vec::new();

        // 1. Byte count (64B unrolled NEON asm vs naive scalar)
        let mut text = vec![b'A'; bytes_len];
        for i in (0..bytes_len).step_by(43) {
            text[i] = b'\n';
        }

        let t0 = Instant::now();
        let neon_nl = std::hint::black_box(count_byte_neon(&text, b'\n'));
        let neon_nl_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut scalar_nl = 0usize;
        for &b in &text {
            if std::hint::black_box(b) == b'\n' {
                scalar_nl += 1;
            }
        }
        let scalar_nl_s = t1.elapsed().as_secs_f64();
        assert_eq!(neon_nl, scalar_nl);
        rows.push(bench_row(span, "count_byte_neon (\\n)", bytes_len, neon_nl_s, scalar_nl_s));

        // 2. Branchless ASCII lowercase (16B NEON asm vs scalar)
        let mut buf_neon = text.clone();
        let mut buf_scalar = text;
        let t0 = Instant::now();
        ascii_lower_in_place_neon(&mut buf_neon);
        std::hint::black_box(buf_neon[0]);
        let neon_lo_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        for b in &mut buf_scalar {
            let v = std::hint::black_box(*b);
            if v.is_ascii_uppercase() {
                *b = v | 0x20;
            }
        }
        std::hint::black_box(buf_scalar[0]);
        let scalar_lo_s = t1.elapsed().as_secs_f64();
        rows.push(bench_row(span, "ascii_lower_neon (in-place)", bytes_len, neon_lo_s, scalar_lo_s));

        // 3. 4-way unrolled i64 sum
        let n_i64 = bytes_len / 8;
        let ints: Vec<i64> = (0..n_i64 as i64).map(|x| x.wrapping_mul(3)).collect();
        let t0 = Instant::now();
        let s_neon = std::hint::black_box(sum_i64_neon(&ints));
        let neon_i64_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut s_scalar = 0i64;
        for &v in &ints {
            s_scalar = s_scalar.wrapping_add(std::hint::black_box(v));
        }
        let scalar_i64_s = t1.elapsed().as_secs_f64();
        assert_eq!(s_neon, s_scalar);
        rows.push(bench_row(span, "sum_i64_neon (4x add.2d)", bytes_len, neon_i64_s, scalar_i64_s));

        // 4. 4-way unrolled f64 sum
        let floats: Vec<f64> = (0..n_i64).map(|x| (x % 1024) as f64 * 0.125).collect();
        let t0 = Instant::now();
        let _fn_sum = std::hint::black_box(sum_f64_neon(&floats));
        let neon_f64_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut fs_sum = 0.0f64;
        for &v in &floats {
            fs_sum += std::hint::black_box(v);
        }
        std::hint::black_box(fs_sum);
        let scalar_f64_s = t1.elapsed().as_secs_f64();
        rows.push(bench_row(span, "sum_f64_neon (4x fadd.2d)", bytes_len, neon_f64_s, scalar_f64_s));

        // 5. 4-way unrolled f64 FMA dot product
        let floats_b: Vec<f64> = (0..n_i64).map(|x| ((x % 251) as f64) + 0.5).collect();
        let t0 = Instant::now();
        let _d_neon = std::hint::black_box(dot_f64_neon(&floats, &floats_b));
        let neon_dot_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut d_scalar = 0.0f64;
        for i in 0..n_i64 {
            d_scalar += std::hint::black_box(floats[i]) * std::hint::black_box(floats_b[i]);
        }
        std::hint::black_box(d_scalar);
        let scalar_dot_s = t1.elapsed().as_secs_f64();
        rows.push(bench_row(span, "dot_f64_neon (4x fmla.2d)", bytes_len * 2, neon_dot_s, scalar_dot_s));

        Ok(Value::list(rows, span))
    }
}

fn bench_row(span: Span, kernel: &str, bytes: usize, neon_s: f64, scalar_s: f64) -> Value {
    let neon_ms = (neon_s * 1e3 * 100.0).round() / 100.0;
    let scalar_ms = (scalar_s * 1e3 * 100.0).round() / 100.0;
    let gbps = if neon_s > 0.0 { ((bytes as f64 / 1e9 / neon_s) * 100.0).round() / 100.0 } else { 0.0 };
    let speedup = if neon_s > 0.0 { ((scalar_s / neon_s) * 100.0).round() / 100.0 } else { 1.0 };

    let mut rec = Record::new();
    rec.push("kernel", Value::string(kernel, span));
    rec.push("neon_asm_ms", Value::float(neon_ms, span));
    rec.push("scalar_ms", Value::float(scalar_ms, span));
    rec.push("throughput_gbps", Value::float(gbps, span));
    rec.push("speedup_x", Value::float(speedup, span));
    Value::record(rec, span)
}

fn resolve_path(engine: &EngineInterface, raw: &str, span: Span) -> Result<PathBuf, LabeledError> {
    let expanded = if let Some(rest) = raw.strip_prefix("~/") {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(raw)
    };
    if expanded.is_absolute() {
        Ok(expanded)
    } else {
        let cwd = engine.get_current_dir().map_err(|e| LabeledError::new(e.to_string()).with_label("cwd", span))?;
        Ok(PathBuf::from(cwd).join(expanded))
    }
}

fn detect_vcs(start: &Path) -> (String, String) {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        let dot_jj = dir.join(".jj");
        let dot_git = dir.join(".git");
        let has_jj = dot_jj.exists();
        let git_branch = read_git_branch(dir, &dot_git);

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

fn read_git_branch(dir: &Path, dot_git: &Path) -> String {
    if !dot_git.exists() {
        return String::new();
    }
    let head_path = if dot_git.is_dir() {
        dot_git.join("HEAD")
    } else if let Ok(content) = fs::read_to_string(dot_git) {
        let gdir = content.trim().strip_prefix("gitdir:").map(str::trim).unwrap_or("");
        if gdir.is_empty() {
            return String::new();
        }
        let p = PathBuf::from(gdir);
        if p.is_absolute() { p.join("HEAD") } else { dir.join(p).join("HEAD") }
    } else {
        return String::new();
    };

    if let Ok(raw) = fs::read_to_string(head_path) {
        let r = raw.trim();
        if let Some(branch) = r.strip_prefix("ref: refs/heads/") {
            branch.to_string()
        } else if r.len() >= 7 {
            r[..7].to_string()
        } else {
            r.to_string()
        }
    } else {
        String::new()
    }
}

fn detect_kitty_palette(home: &str) -> String {
    if home.is_empty() {
        return "ultralovegod".to_string();
    }
    let link = PathBuf::from(home).join(".config/kitty/current-theme.conf");
    fs::canonicalize(&link)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .map(|s| {
            s.strip_prefix("8b-")
                .unwrap_or(&s)
                .strip_suffix(".conf")
                .unwrap_or(&s)
                .to_string()
        })
        .unwrap_or_else(|| "ultralovegod".to_string())
}

fn main() {
    serve_plugin(&NureshPlugin, MsgPackSerializer);
}
