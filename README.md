<div align="center">

# ⚡ `nuresh`

**Bare-metal Rust + hand-written ARM64 NEON assembly core accelerator & native plugin for [Nushell](https://www.nushell.sh)**

*Up to **47.8 GB/s** throughput · **50× faster** than Rust `std` byte scan · **8.3× faster** than macOS `/usr/bin/wc -l` · `#![no_std]` zero-dep ASM crate*

[![CI](https://github.com/8b-is/nuresh/actions/workflows/ci.yml/badge.svg)](https://github.com/8b-is/nuresh/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/8b-is/nuresh?color=00E5C9)](https://github.com/8b-is/nuresh/releases)
[![Crates.io](https://img.shields.io/crates/v/nuresh?color=FF6AC1)](https://crates.io/crates/nuresh)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-FFD700)](#license)
[![MSRV](https://img.shields.io/badge/MSRV-1.85+-blue)](https://www.rust-lang.org)
[![Nushell](https://img.shields.io/badge/Nushell-0.117.0-00FF87)](https://www.nushell.sh)

**[🌐 Live Landing Site](https://8b-is.github.io/nuresh)** · **[📦 Releases](https://github.com/8b-is/nuresh/releases)** · **[🍺 Homebrew Tap](https://github.com/8b-is/homebrew-tap)** · **[🌀 g8t.is Mirror](https://g8t.is/git/8b-is/nuresh)** · **[🤝 Contributing](CONTRIBUTING.md)** · **[🛡️ Security](SECURITY.md)**

</div>

---

## Why `nuresh`?

Nushell's structured pipelines are unbeatable for developer ergonomics — but its hottest inner loops (byte scanning, ASCII casing, numeric reductions, and VCS prompt checks) still pay scalar Rust & enum-dispatch overhead.

**`nuresh`** gives you bare-metal **Apple Silicon ARM64 NEON inline assembly (`core::arch::asm!`)** today as:
1. **`nu_plugin_nuresh`** — Drop-in native Nushell `0.117.0` plugin (`nuresh wc`, `nuresh lower`, `nuresh upper`, `nuresh sum`, `nuresh prompt`, `nuresh bench`).
2. **`nuresh`** — Standalone bare-metal CLI binary (`nuresh wc`, `nuresh bench`).
3. **`nuresh-asm`** — Zero-dependency `#![no_std]` crate ready to drop straight into Rust apps or a full `nuresh` fork of `nushell/nushell`.

---

## Real Apple Silicon Benchmarks (`v0.2.0` on M1 Max, 64 MiB)

All kernels use **strictly caller-saved ARM64 NEON registers (`v0..v7`, `v16..v31`)** — zero callee-saved stack spills — with **128-byte Apple Silicon cache-line `ldp`/`stp` loops**, nested in-register `uadalp` widening, and 8-accumulator ALU pipelines.

| Kernel (64 MiB Buffer) | `nuresh` v0.2.0 (`asm!`) | Throughput | Baseline Comparison |
| :--- | :---: | :---: | :--- |
| **`count_byte_neon` (`\n`, 1-core 128B + `uadalp`)** | **1.52 ms** | **44.18 GB/s** | **50.0× faster** than `iter().filter().count()` (`75.93 ms`) |
| **`count_byte_par` (`\n`, 8 P-cores)** | **1.45 ms** | **46.30 GB/s** | Multi-core LPDDR5 saturation via 128B-aligned sharding |
| **`dot_f64_neon` (`8× fmla.2d`, 128B)** | **2.81 ms** | **47.80 GB/s** | **10.7× faster** than Rust `zip().map().sum()` (`30.11 ms`) |
| **`sum_i64_neon` (`8× add.2d`, 128B)** | **1.71 ms** | **39.26 GB/s** | 8 independent accumulators hiding Firestorm latency |
| **`ascii_lower_neon` (`64B ldp/stp`, UTF-8 safe)** | **1.92 ms** | **35.00 GB/s** | **9.5× faster** than v0.1.0 16B loop; branchless UTF-8 safe |
| **`sum_f64_neon` (`8× fadd.2d`, 128B)** | **2.20 ms** | **30.48 GB/s** | **5.4× faster** than Rust `iter().sum()` (`20.89 ms`) |
| **`nuresh wc` vs `/usr/bin/wc -l` (`hyperfine` 15×)** | **~18 ms wall** | **7.2+ GB/s I/O** | **8.3× faster** than macOS `/usr/bin/wc -l` (`179.6 ms`) |

> Reproduce on your own machine anytime with `nuresh bench 64` (CLI) or `nuresh bench --size-mb 64` (inside Nushell).

---

## Quick Install

### One-Liner (macOS Apple Silicon & Linux)
```sh
curl -fsSL https://raw.githubusercontent.com/8b-is/nuresh/main/install.sh | sh
```
Installs `nuresh` + `nu_plugin_nuresh` into `~/.local/bin`, verifies SHA256 checksums, and automatically registers `nu_plugin_nuresh` with Nushell.

### Homebrew (macOS / Linux)
```sh
brew install 8b-is/tap/nuresh
nu -c "plugin add (brew --prefix)/bin/nu_plugin_nuresh"
```

### Cargo / `cargo-binstall`
```sh
cargo install nuresh nu_plugin_nuresh
# or instant prebuilt binary:
cargo binstall nuresh nu_plugin_nuresh

nu -c "plugin add ~/.cargo/bin/nu_plugin_nuresh"
```

---

## Usage in Nushell

```nu
# 1. Bare-metal multi-core NEON line & byte counter (safe O_NONBLOCK + madvise)
nuresh wc huge_dataset.jsonl
# => { file: "...", lines: 1260000, bytes: 66.7 MB, elapsed_us: 9282.0, throughput_gbps: 7.19 }

# 2. Branchless UTF-8-safe 64B NEON ASCII case transforms
"HELLO NUSHELL ♥全 APPLE SILICON!" | nuresh lower
# => "hello nushell ♥全 apple silicon!"

# 3. Zero-alloc single-pass 8-accumulator NEON vector sum
[10 20 30 40 50 60 70 80 90 100] | nuresh sum
# => 550

# 4. Sub-30µs native Jujutsu (jj) + Git + Kitty palette prompt inspector
nuresh prompt
# => { dir: "~/workspace/nuresh", vcs: "jj", ref: "main", palette: "ultralovegod" }

# 5. Live hardware benchmark table right inside Nushell
nuresh bench --size-mb 64
```

## Using `nuresh-asm` in Your Own `#![no_std]` Rust Project

```toml
[dependencies]
nuresh-asm = "0.3.1"
```

Verified `g8t.is` SWAR capsule (`v0.3.1`): `nuresh_swar_newline_count_u64` (`(u64)->u32`, ID `5fca7370b6054819d44b8793a8402489`, `1/1` cycles/op, `129 B` `.text`, `26` ASM insns, `500 FKN` on [`g8t.is`](https://g8t.is/g8t/leaderboard)).

```rust
use nuresh_asm::{
    ascii_lower_in_place_neon,
    count_byte_neon,
    dot_f64_neon,
    sum_f64_neon,
    sum_i64_neon,
};

let lines = count_byte_neon(b"fast\nneon\nasm\n", b'\n');
assert_eq!(lines, 3);
```

---

## Upstream Nushell Core Fork Blueprint (`nushell` → `nuresh`)

`nuresh-asm` is designed to drop cleanly into upstream `nushell/nushell` hot paths:

| Upstream Nushell File | Current Bottleneck | `nuresh-asm` Drop-In |
| :--- | :--- | :--- |
| `crates/nu-command/src/strings/str_/case/downcase.rs` | Scalar char iterator on ASCII strings | `ascii_lower_in_place_neon` (64B `ldp`/`stp`, 35 GB/s) |
| `crates/nu-command/src/strings/str_/case/upcase.rs` | Scalar char iterator on ASCII strings | `ascii_upper_in_place_neon` (64B `ldp`/`stp`) |
| `crates/nu-command/src/math/sum.rs` | Per-element `Value` match + scalar add | Stack-chunked `sum_i64_neon` / `sum_f64_neon` (30–39 GB/s) |
| `crates/nu-command/src/strings/lines.rs` | Scalar newline scan & reallocation | `count_byte_neon` exact `Vec::with_capacity` pre-count (44 GB/s) |
| `crates/nu-parser/src/lex.rs` | Byte-by-byte delimiter scan | 128B-unrolled NEON delimiter scanner |

---

## Security & Memory Safety Highlights

Audited end-to-end across every `unsafe` block and syscall (see [SECURITY.md](SECURITY.md)):
- **No FIFO/device hangs**: Opens files with `O_NONBLOCK` and verifies `meta.file_type().is_file()` before `read` or `mmap`.
- **Small-file `read()` bypass**: Files `< 4 MiB` avoid `mmap` entirely (zero `SIGBUS` exposure + avoids Mach VM page-fault overhead).
- **Bounded prompt reads**: `nuresh prompt` caps `.git`/`.git/HEAD` reads at 4 KiB and uses UTF-8-safe `chars().take(7)` slicing.
- **Strict input validation**: `u8::try_from` on `--byte`, `checked_mul` + clamping on benchmark sizes, zero `.expect()` panics in CLI.
- **Strict provenance**: Zero `slice::from_raw_parts` on `asm!`-mutated pointers; safe Rust slice tails everywhere.

---

## License

Dual-licensed under either of:
- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
