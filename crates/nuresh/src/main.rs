//! `nuresh` — Standalone bare-metal Apple Silicon ARM64 NEON CLI accelerator.

use std::env;
use std::fs::File;
use std::time::Instant;

use memmap2::Mmap;
use nuresh_asm::{
    ascii_lower_in_place_neon, count_byte_neon, dot_f64_neon, sum_f64_neon, sum_i64_neon,
};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("wc") => {
            let Some(path) = args.get(1) else {
                eprintln!("Usage: nuresh wc <file>");
                std::process::exit(2);
            };
            let file = File::open(path).expect("open file");
            let len = file.metadata().expect("metadata").len() as usize;
            let t0 = Instant::now();
            let lines = if len == 0 {
                0
            } else {
                let mmap = unsafe { Mmap::map(&file).expect("mmap") };
                count_byte_neon(&mmap, b'\n')
            };
            let secs = t0.elapsed().as_secs_f64();
            let gbps = if secs > 0.0 { len as f64 / 1e9 / secs } else { 0.0 };
            println!("{lines}\t{len} bytes\t{:.2} ms\t{:.2} GB/s", secs * 1e3, gbps);
        }
        Some("bench") => {
            let mb: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
            run_bench(mb);
        }
        _ => {
            println!("nuresh 0.1.0 — Bare-metal Rust + ARM64 NEON assembly core for Nushell");
            println!("Commands:");
            println!("  nuresh wc <file>      Zero-copy mmap + 64B NEON asm line counter");
            println!("  nuresh bench [MiB]    Run ARM64 NEON asm vs scalar benchmarks");
        }
    }
}

fn run_bench(size_mb: usize) {
    let bytes_len = size_mb * 1024 * 1024;
    println!("nuresh ARM64 NEON asm benchmark ({size_mb} MiB buffer):");

    let mut text = vec![b'A'; bytes_len];
    for i in (0..bytes_len).step_by(43) {
        text[i] = b'\n';
    }
    let t0 = Instant::now();
    let nl = std::hint::black_box(count_byte_neon(&text, b'\n'));
    let s_neon = t0.elapsed().as_secs_f64();
    println!("  count_byte_neon : {nl} lines in {:.2} ms ({:.2} GB/s)", s_neon * 1e3, bytes_len as f64 / 1e9 / s_neon);

    let t0 = Instant::now();
    ascii_lower_in_place_neon(&mut text);
    let s_lo = t0.elapsed().as_secs_f64();
    println!("  ascii_lower_neon: {:.2} ms ({:.2} GB/s)", s_lo * 1e3, bytes_len as f64 / 1e9 / s_lo);

    let n = bytes_len / 8;
    let ints: Vec<i64> = (0..n as i64).collect();
    let t0 = Instant::now();
    let _si = std::hint::black_box(sum_i64_neon(&ints));
    let s_i64 = t0.elapsed().as_secs_f64();
    println!("  sum_i64_neon    : {:.2} ms ({:.2} GB/s)", s_i64 * 1e3, bytes_len as f64 / 1e9 / s_i64);

    let floats: Vec<f64> = (0..n).map(|x| (x % 1024) as f64 * 0.25).collect();
    let t0 = Instant::now();
    let _sf = std::hint::black_box(sum_f64_neon(&floats));
    let s_f64 = t0.elapsed().as_secs_f64();
    println!("  sum_f64_neon    : {:.2} ms ({:.2} GB/s)", s_f64 * 1e3, bytes_len as f64 / 1e9 / s_f64);

    let floats_b = floats.clone();
    let t0 = Instant::now();
    let _sd = std::hint::black_box(dot_f64_neon(&floats, &floats_b));
    let s_dot = t0.elapsed().as_secs_f64();
    println!("  dot_f64_neon    : {:.2} ms ({:.2} GB/s)", s_dot * 1e3, (bytes_len * 2) as f64 / 1e9 / s_dot);
}
