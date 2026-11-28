# Security Policy

## Scope & `unsafe` Audit Commitment

Because `nuresh-asm` uses `#![no_std]` inline ARM64 NEON assembly (`core::arch::asm!`) and `nu_plugin_nuresh` / `nuresh` use `memmap2` for large regular files (≥ 4 MiB), memory safety and denial-of-service resilience are first-class priorities:

- Regular-file verification (`O_NONBLOCK` + `is_file()`) before every `read` or `mmap`.
- Bounded 4 KiB reads on untrusted repository metadata (`.git`, `.git/HEAD`) in `nuresh prompt`.
- Strict input validation (`u8::try_from`, `checked_mul`, clamped benchmark buffer sizes).
- Every `unsafe` block audited with explicit `// SAFETY:` invariants.

## Reporting a Vulnerability

Please **do not** open a public issue for security vulnerabilities (memory safety bugs, UB in `asm!`, crash/hang vectors, or path traversal).

Instead, report privately via [GitHub Security Advisories](https://github.com/8b-is/nuresh/security/advisories/new). We aim to acknowledge within 48 hours and ship a patch release promptly.
