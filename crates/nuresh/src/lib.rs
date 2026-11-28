//! `nuresh` library — Reusable bare-metal ARM64 NEON + hybrid Nushell/POSIX execution backbone
//! for `smart-tree`, `8b-is-engine`, `rustybox`, and other 8b-is tools.

pub mod exec;

pub use exec::{ExecConfig, ExecResult, ShellBackend, count_file_neon, execute, perf_threads};
pub use nuresh_asm;
