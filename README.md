# `nuresh` — Bare-Metal Rust + ARM64 NEON Assembly Core for Nushell

`nuresh` accelerates Nushell's hottest byte-scanning, string-casing, numeric-reduction, and VCS prompt paths using **`#![no_std]` hand-written ARM64 NEON inline assembly (`core::arch::asm!`)** tuned for Apple Silicon (M1/M2/M3/M4), delivered both as:
1. **`nuresh-asm`** — zero-dependency `#![no_std]` ARM64 NEON assembly crate ready to drop directly into a `nuresh` fork of `nushell/nushell`.
2. **`nu_plugin_nuresh`** — native Nushell `0.117.0` plugin (`plugin add`) providing immediate drop-in commands today:
   - `nuresh wc <file>` — zero-copy `mmap` + 64B-unrolled NEON newline/byte counter
   - `nuresh lower` / `nuresh upper` — branchless UTF-8-safe 16B/iter NEON ASCII case transforms
   - `nuresh sum` — 4-way unrolled 64B/iter NEON `add.2d` / `fadd.2d` reductions
   - `nuresh prompt` — single-call bare-metal `.jj` / `.git` + Kitty palette inspector
   - `nuresh bench [--size-mb 32]` — live NEON `asm!` vs scalar Rust throughput benchmark
3. **`nuresh`** — standalone bare-metal CLI binary (`nuresh wc`, `nuresh bench`).

## Fork Integration Map (`nushell/nushell` → `nuresh`)

To compile a full `nuresh` fork of upstream Nushell using `nuresh-asm`:

| Upstream Nushell Crate & Hot Path | Bottleneck | `nuresh-asm` Drop-In Kernel |
| :--- | :--- | :--- |
| `crates/nu-command/src/strings/str_/case/downcase.rs` | `str::to_lowercase()` scalar char iterator on ASCII strings | `if s.is_ascii() { ascii_lower_in_place_neon(bytes) }` |
| `crates/nu-command/src/strings/str_/case/upcase.rs` | `str::to_uppercase()` scalar char iterator on ASCII strings | `if s.is_ascii() { ascii_upper_in_place_neon(bytes) }` |
| `crates/nu-command/src/math/sum.rs` | Per-element `Value` enum match + scalar accumulation | Fast-path contiguous `i64`/`f64` extraction + `sum_i64_neon` / `sum_f64_neon` |
| `crates/nu-command/src/strings/lines.rs` & `wc` | Byte-by-byte newline scanning & line pre-counting | `count_byte_neon(buf, b'\n')` for exact `Vec::with_capacity` pre-allocation |
| `crates/nu-parser/src/lex.rs` | Delimiter/newline scan across large `.nu` modules | 64B-unrolled NEON delimiter/newline scanner |

## Build & Install

```nu
RUSTFLAGS="-Ctarget-cpu=native" cargo test -p nuresh-asm
RUSTFLAGS="-Ctarget-cpu=native" cargo build --release
cp target/release/nu_plugin_nuresh ~/.local/bin/
cp target/release/nuresh ~/.local/bin/
plugin add ~/.local/bin/nu_plugin_nuresh
```
