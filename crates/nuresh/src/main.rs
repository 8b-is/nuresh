//! `nuresh` v0.3.0 — Bare-metal Apple Silicon ARM64 NEON CLI & hybrid Nushell/POSIX shell backbone.
//! Supports drop-in `nuresh -c "<cmd>"`, structured `nuresh exec`, `nuresh wc`, `nuresh lower/upper`, and `nuresh bench`.

use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use nuresh::exec::{
    ExecConfig, ShellBackend, count_byte_par, count_file_neon, execute, perf_threads,
};
use nuresh_asm::{
    ascii_lower_in_place_neon, ascii_upper_in_place_neon, count_byte_neon, dot_f64_neon,
    sum_f64_neon, sum_i64_neon,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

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
        // Drop-in POSIX / Nushell `-c "<command>"` backbone entrypoint
        Some("-c") => {
            let Some(cmd) = args.get(1) else {
                eprintln!("Usage: nuresh -c <command>");
                return ExitCode::from(2);
            };
            run_exec_simple(cmd, ExecConfig::default(), false)
        }
        Some("exec") => run_exec_cli(&args[1..]),
        Some("wc") => {
            let Some(path) = args.get(1) else {
                eprintln!("Usage: nuresh wc <file>");
                return ExitCode::from(2);
            };
            match count_file_neon(Path::new(path), b'\n') {
                Ok((lines, actual_len, secs)) => {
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
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("nuresh wc error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("lower") => {
            let mut bytes = args[1..].join(" ").into_bytes();
            ascii_lower_in_place_neon(&mut bytes);
            println!("{}", String::from_utf8_lossy(&bytes));
            ExitCode::SUCCESS
        }
        Some("upper") => {
            let mut bytes = args[1..].join(" ").into_bytes();
            ascii_upper_in_place_neon(&mut bytes);
            println!("{}", String::from_utf8_lossy(&bytes));
            ExitCode::SUCCESS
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
    println!(
        "nuresh {VERSION} — Bare-metal Rust + ARM64 NEON shell backbone & accelerator for Nushell"
    );
    println!();
    println!("Usage:");
    println!(
        "  nuresh -c <command>                      Drop-in hybrid NEON / Nushell / POSIX executor"
    );
    println!(
        "  nuresh exec [opts] [--] <command>        Structured shell execution (--cwd --shell --timeout --cap --json)"
    );
    println!(
        "  nuresh wc <file>                         Multi-core ARM64 NEON asm line & byte counter"
    );
    println!(
        "  nuresh lower|upper <text>                64B branchless UTF-8-safe NEON case transform"
    );
    println!("  nuresh bench [MiB]                       Run ARM64 NEON asm benchmarks");
    println!("  nuresh --version                         Print version");
}

fn run_exec_cli(args: &[String]) -> ExitCode {
    let mut cfg = ExecConfig::default();
    let mut json_out = false;
    let mut cmd_parts: Vec<&str> = Vec::new();
    let mut i = 0;
    let mut positional_only = false;

    while i < args.len() {
        let a = args[i].as_str();
        if !positional_only {
            match a {
                "--" => {
                    positional_only = true;
                    i += 1;
                    continue;
                }
                "--json" => {
                    json_out = true;
                    i += 1;
                    continue;
                }
                "--cwd" => {
                    let Some(v) = args.get(i + 1) else {
                        eprintln!("nuresh exec: --cwd requires a path");
                        return ExitCode::from(2);
                    };
                    cfg.cwd = Some(PathBuf::from(v));
                    i += 2;
                    continue;
                }
                "--shell" => {
                    let Some(v) = args.get(i + 1) else {
                        eprintln!("nuresh exec: --shell requires auto|nu|sh");
                        return ExitCode::from(2);
                    };
                    match ShellBackend::parse(v) {
                        Ok(b) => cfg.backend = b,
                        Err(e) => {
                            eprintln!("nuresh exec: {e}");
                            return ExitCode::from(2);
                        }
                    }
                    i += 2;
                    continue;
                }
                "--timeout" => {
                    let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                        eprintln!("nuresh exec: --timeout requires positive seconds");
                        return ExitCode::from(2);
                    };
                    cfg.timeout_secs = v.clamp(1, 3600);
                    i += 2;
                    continue;
                }
                "--cap" => {
                    let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                        eprintln!("nuresh exec: --cap requires byte count");
                        return ExitCode::from(2);
                    };
                    cfg.output_cap_bytes = v.clamp(1024, 16 * 1024 * 1024);
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        cmd_parts.push(a);
        i += 1;
    }

    if cmd_parts.is_empty() {
        eprintln!(
            "Usage: nuresh exec [--cwd DIR] [--shell auto|nu|sh] [--timeout SECS] [--cap BYTES] [--json] [--] <command>"
        );
        return ExitCode::from(2);
    }

    let command = cmd_parts.join(" ");
    run_exec_simple(&command, cfg, json_out)
}

fn run_exec_simple(command: &str, cfg: ExecConfig, json_out: bool) -> ExitCode {
    match execute(command, &cfg) {
        Ok(res) => {
            if json_out {
                println!("{}", res.to_json());
            } else {
                if !res.stdout.is_empty() {
                    let _ = io::stdout().write_all(res.stdout.as_bytes());
                }
                if !res.stderr.is_empty() {
                    let _ = io::stderr().write_all(res.stderr.as_bytes());
                }
            }
            ExitCode::from((res.exit_code & 0xFF) as u8)
        }
        Err(e) => {
            if json_out {
                println!(
                    "{{\"ok\":false,\"exit_code\":1,\"backend\":\"nuresh\",\"elapsed_us\":0,\"truncated\":false,\"timed_out\":false,\"stdout\":\"\",\"stderr\":\"{}\"}}",
                    e.replace('"', "\\\"")
                );
            } else {
                eprintln!("nuresh exec error: {e}");
            }
            ExitCode::FAILURE
        }
    }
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
