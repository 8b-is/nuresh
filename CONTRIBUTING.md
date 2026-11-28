# Contributing to `nuresh`

Welcome! Contributions of all kinds — new ARM64 NEON / x86_64 AVX2 kernels, Nushell plugin commands, benchmarks, docs, and safety audits — are warmly encouraged.

## Quick Setup

```sh
git clone https://github.com/8b-is/nuresh.git
cd nuresh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
```

## Rules for `unsafe` & Inline Assembly (`nuresh-asm`)

1. **Caller-saved registers only on ARM64**: Only clobber `v0..v7` and `v16..v31` (never `v8..v15`) unless strictly justified and benchmarked.
2. **Every `unsafe` block MUST carry a `// SAFETY:` proof** documenting pointer bounds, alignment, UTF-8 preservation (if applicable), and register clobbers.
3. **Zero pointer-provenance `unsafe` in tails**: Slice the original safe Rust slice (`&buf[len - rem..]`) instead of calling `slice::from_raw_parts` on an `asm!`-mutated pointer.
4. **Bit-exact parity tests required**: Every SIMD kernel must include unit tests covering `0, 1, 15, 16, 63, 64, 127, 128, 129`, inner/outer chunk boundaries, and worst-case overflow patterns.
5. **Portable non-ARM64 fallback required**: All kernels must compile and pass tests on `x86_64` and `aarch64-unknown-linux-gnu`.

## Benchmarking Your Changes

```sh
cargo build --release
./target/release/nuresh bench 64
```

Include before/after throughput (`GB/s`), CPU model, and `cargo test --workspace` output in your Pull Request!
