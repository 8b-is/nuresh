//! `nuresh` v0.2.0 — Standalone bare-metal Apple Silicon ARM64 NEON CLI accelerator.
//! Zero-panic error handling, O_NONBLOCK regular-file guard, madvise(Sequential), and multi-core P-core sharding.

use std::env;
use std::fs::OpenOptions;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use memmap2::{Advice, Mmap};
use nuresh_asm::{
    ascii_lower_in_place_neon, count_byte_neon, dot_f64_neon, sum_f64_neon, sum_i64_neon,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const MMAP_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024;
const PAR_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

fn perf_threads() -> usize {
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

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V" | "version") => {
            println!("nuresh {VERSION}");
            ExitCode::SUCCESS
        }
        Some("--help" | "-h" | "help") | None => {
            print_help();
            ExitCode::SUCCESS
        }
        Some("wc") => {
            let Some(path) = args.get(1) else {
                eprintln!("Usage: nuresh wc <file>");
                return ExitCode::from(2);
            };
            match run_wc(Path::new(path)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("nuresh wc error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("bench") => {
            let raw_mb: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
            let mb = raw_mb.clamp(1, 256);
            match run_bench(mb) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("nuresh bench error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(other) => {
            eprintln!("nuresh: unknown subcommand '{other}'. Run `nuresh --help`.");
            ExitCode::from(2)
        }
    }
}

fn print_help() {
    println!("nuresh {VERSION} — Bare-metal Rust + ARM64 NEON assembly accelerator for Nushell");
    println!();
    println!("Usage:");
    println!("  nuresh wc <file>      Multi-core ARM64 NEON asm line & byte counter");
    println!("  nuresh bench [MiB]    Run ARM64 NEON asm (1-core + P-core parallel) benchmarks");
    println!("  nuresh --version      Print version");
    println!("  nuresh --help         Print this help message");
}

fn run_wc(path: &Path) -> Result<(), String> {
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
    let (lines, actual_len) = if file_len == 0 {
        (0usize, 0usize)
    } else if file_len < MMAP_THRESHOLD_BYTES {
        let mut buf = Vec::with_capacity(file_len as usize);
        file.read_to_end(&mut buf)
            .map_err(|e| format!("read failed: {e}"))?;
        let c = count_byte_neon(&buf, b'\n');
        (c, buf.len())
    } else {
        // SAFETY: Regular read-only file; caller must not truncate concurrently.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
        let _ = mmap.advise(Advice::Sequential);
        let _ = mmap.advise(Advice::WillNeed);
        let c = count_byte_par(&mmap, b'\n');
        (c, mmap.len())
    };
    let secs = t0.elapsed().as_secs_f64();
    let gbps = if secs > 0.0 {
        actual_len as f64 / 1e9 / secs
    } else {
        0.0
    };
    println!(
        "{lines}\t{actual_len} bytes\t{:.2} ms\t{:.2} GB/s",
        secs * 1e3,
        gbps
    );
    Ok(())
}

fn run_bench(size_mb: usize) -> Result<(), String> {
    let bytes_len = size_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| "buffer size overflow".to_string())?;
    let threads = perf_threads();
    println!("nuresh {VERSION} ARM64 NEON asm benchmark ({size_mb} MiB, {threads} threads):");

    let mut text = vec![b'A'; bytes_len];
    for i in (0..bytes_len).step_by(43) {
        text[i] = b'\n';
    }

    let t0 = Instant::now();
    let nl = std::hint::black_box(count_byte_neon(&text, b'\n'));
    let s_1c = t0.elapsed().as_secs_f64();
    let gbps_1c = if s_1c > 0.0 {
        bytes_len as f64 / 1e9 / s_1c
    } else {
        0.0
    };
    println!(
        "  count_byte_neon (1-core): {nl} lines in {:.2} ms ({:.2} GB/s)",
        s_1c * 1e3,
        gbps_1c
    );

    let t0 = Instant::now();
    let nl_par = std::hint::black_box(count_byte_par(&text, b'\n'));
    let s_par = t0.elapsed().as_secs_f64();
    let gbps_par = if s_par > 0.0 {
        bytes_len as f64 / 1e9 / s_par
    } else {
        0.0
    };
    println!(
        "  count_byte_par ({threads} cores): {nl_par} lines in {:.2} ms ({:.2} GB/s)",
        s_par * 1e3,
        gbps_par
    );

    let t0 = Instant::now();
    ascii_lower_in_place_neon(&mut text);
    let s_lo = t0.elapsed().as_secs_f64();
    let gbps_lo = if s_lo > 0.0 {
        bytes_len as f64 / 1e9 / s_lo
    } else {
        0.0
    };
    println!(
        "  ascii_lower_neon (64B)  : {:.2} ms ({:.2} GB/s)",
        s_lo * 1e3,
        gbps_lo
    );
    drop(text);

    let n = bytes_len / 8;
    let ints: Vec<i64> = (0..n as i64).collect();
    let t0 = Instant::now();
    let _si = std::hint::black_box(sum_i64_neon(&ints));
    let s_i64 = t0.elapsed().as_secs_f64();
    let gbps_i64 = if s_i64 > 0.0 {
        bytes_len as f64 / 1e9 / s_i64
    } else {
        0.0
    };
    println!(
        "  sum_i64_neon (8x 128B)  : {:.2} ms ({:.2} GB/s)",
        s_i64 * 1e3,
        gbps_i64
    );
    drop(ints);

    let floats: Vec<f64> = (0..n).map(|x| (x % 1024) as f64 * 0.25).collect();
    let t0 = Instant::now();
    let _sf = std::hint::black_box(sum_f64_neon(&floats));
    let s_f64 = t0.elapsed().as_secs_f64();
    let gbps_f64 = if s_f64 > 0.0 {
        bytes_len as f64 / 1e9 / s_f64
    } else {
        0.0
    };
    println!(
        "  sum_f64_neon (8x 128B)  : {:.2} ms ({:.2} GB/s)",
        s_f64 * 1e3,
        gbps_f64
    );

    let floats_b = floats.clone();
    let t0 = Instant::now();
    let _sd = std::hint::black_box(dot_f64_neon(&floats, &floats_b));
    let s_dot = t0.elapsed().as_secs_f64();
    let gbps_dot = if s_dot > 0.0 {
        (bytes_len * 2) as f64 / 1e9 / s_dot
    } else {
        0.0
    };
    println!(
        "  dot_f64_neon (8x fmla)  : {:.2} ms ({:.2} GB/s)",
        s_dot * 1e3,
        gbps_dot
    );

    Ok(())
}
