## Summary
- What changed and why?

## Benchmarks (Before / After)
```text
# Paste `nuresh bench 64` or `hyperfine` output here
```

## Safety & Quality Checklist
- [ ] `cargo test --workspace` passes (including edge sizes & overflow tests)
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes
- [ ] `cargo fmt --check` passes
- [ ] Every `unsafe` / `asm!` block includes a `// SAFETY:` proof and only touches caller-saved ARM64 registers (`v0..v7`, `v16..v31`)
- [ ] Portable fallback compiles cleanly on non-`aarch64` targets
