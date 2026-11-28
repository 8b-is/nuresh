//! `nuresh-asm` — `#![no_std]` bare-metal ARM64 NEON assembly kernels for Apple Silicon.
//!
//! v0.2.0 CaveCrew-audited & silicon-tuned:
//! - Strictly caller-saved NEON registers (`v0..v7`, `v16..v31`) — zero callee-saved stack spills.
//! - 128-byte Apple Silicon cache-line loops (`ldp`/`stp`) with nested `uadalp` widening.
//! - 8-accumulator `add.2d` / `fadd.2d` / `fmla.2d` pipelines hiding Firestorm ALU latency.
//! - 64-byte (4-way unrolled) branchless UTF-8-safe ASCII case transforms.
//! - Zero `from_raw_parts` pointer-provenance `unsafe` in tail handling.

#![no_std]
#![allow(unused_assignments)]

#[cfg(target_arch = "aarch64")]
use core::arch::asm;

/// Count occurrences of `needle` in `buf` using 128-byte/iteration Apple Silicon cache-line
/// ARM64 NEON `asm!` with nested in-register `uadalp` widening (zero `umov` stalls for 2 MiB chunks).
#[inline]
pub fn count_byte_neon(buf: &[u8], needle: u8) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        let mut ptr = buf.as_ptr();
        let mut rem = buf.len();
        let mut total: usize = 0;

        // Outer chunks up to 64 * (255 * 128) = 2,088,960 bytes.
        // Each inner chunk runs <=255 * 128B into 8x 8-bit accumulators (max 255/lane),
        // then `uadalp` widens pairs into 4x 16-bit accumulators (max 510/lane per inner chunk;
        // 64 inner chunks * 510 = 32,640 < 65,535 — mathematically overflow-free!).
        while rem >= 128 {
            let total_blocks = rem / 128;
            let outer_iters = (total_blocks / 255).min(64);

            if outer_iters > 0 {
                let mut outer = outer_iters;
                let mut chunk_sum: usize;
                // SAFETY: `ptr` points to at least `outer_iters * 255 * 128 <= rem` readable bytes.
                // Only caller-saved NEON registers (v0..v7, v16..v28) are touched.
                unsafe {
                    asm!(
                        "dup v0.16b, {needle:w}",
                        "movi v25.16b, #0",
                        "movi v26.16b, #0",
                        "movi v27.16b, #0",
                        "movi v28.16b, #0",
                        "3:",
                        "mov {inner}, #255",
                        "movi v1.16b, #0",
                        "movi v2.16b, #0",
                        "movi v3.16b, #0",
                        "movi v4.16b, #0",
                        "movi v5.16b, #0",
                        "movi v6.16b, #0",
                        "movi v7.16b, #0",
                        "movi v24.16b, #0",
                        "2:",
                        "ldp q16, q17, [{ptr}]",
                        "ldp q18, q19, [{ptr}, #32]",
                        "ldp q20, q21, [{ptr}, #64]",
                        "ldp q22, q23, [{ptr}, #96]",
                        "add {ptr}, {ptr}, #128",
                        "cmeq v16.16b, v16.16b, v0.16b",
                        "cmeq v17.16b, v17.16b, v0.16b",
                        "cmeq v18.16b, v18.16b, v0.16b",
                        "cmeq v19.16b, v19.16b, v0.16b",
                        "cmeq v20.16b, v20.16b, v0.16b",
                        "cmeq v21.16b, v21.16b, v0.16b",
                        "cmeq v22.16b, v22.16b, v0.16b",
                        "cmeq v23.16b, v23.16b, v0.16b",
                        "sub v1.16b, v1.16b, v16.16b",
                        "sub v2.16b, v2.16b, v17.16b",
                        "sub v3.16b, v3.16b, v18.16b",
                        "sub v4.16b, v4.16b, v19.16b",
                        "sub v5.16b, v5.16b, v20.16b",
                        "sub v6.16b, v6.16b, v21.16b",
                        "sub v7.16b, v7.16b, v22.16b",
                        "sub v24.16b, v24.16b, v23.16b",
                        "subs {inner}, {inner}, #1",
                        "b.ne 2b",
                        "uadalp v25.8h, v1.16b",
                        "uadalp v25.8h, v2.16b",
                        "uadalp v26.8h, v3.16b",
                        "uadalp v26.8h, v4.16b",
                        "uadalp v27.8h, v5.16b",
                        "uadalp v27.8h, v6.16b",
                        "uadalp v28.8h, v7.16b",
                        "uadalp v28.8h, v24.16b",
                        "subs {outer}, {outer}, #1",
                        "b.ne 3b",
                        "uaddlv s1, v25.8h",
                        "uaddlv s2, v26.8h",
                        "uaddlv s3, v27.8h",
                        "uaddlv s4, v28.8h",
                        "umov {t1:w}, v1.s[0]",
                        "umov {t2:w}, v2.s[0]",
                        "umov {t3:w}, v3.s[0]",
                        "umov {t4:w}, v4.s[0]",
                        "add {sum}, {t1}, {t2}",
                        "add {t3}, {t3}, {t4}",
                        "add {sum}, {sum}, {t3}",
                        ptr = inout(reg) ptr,
                        outer = inout(reg) outer,
                        inner = out(reg) _,
                        needle = in(reg) needle as u32,
                        t1 = out(reg) _,
                        t2 = out(reg) _,
                        t3 = out(reg) _,
                        t4 = out(reg) _,
                        sum = out(reg) chunk_sum,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                        out("v28") _,
                        options(nostack, readonly),
                    );
                }
                total += chunk_sum;
                rem -= outer_iters * 255 * 128;
            } else {
                // Remaining 1..254 blocks of 128 bytes
                let mut blocks = total_blocks;
                let mut chunk_sum: usize;
                // SAFETY: `ptr` points to at least `blocks * 128 <= rem` readable bytes.
                unsafe {
                    asm!(
                        "dup v0.16b, {needle:w}",
                        "movi v1.16b, #0",
                        "movi v2.16b, #0",
                        "movi v3.16b, #0",
                        "movi v4.16b, #0",
                        "movi v5.16b, #0",
                        "movi v6.16b, #0",
                        "movi v7.16b, #0",
                        "movi v24.16b, #0",
                        "2:",
                        "ldp q16, q17, [{ptr}]",
                        "ldp q18, q19, [{ptr}, #32]",
                        "ldp q20, q21, [{ptr}, #64]",
                        "ldp q22, q23, [{ptr}, #96]",
                        "add {ptr}, {ptr}, #128",
                        "cmeq v16.16b, v16.16b, v0.16b",
                        "cmeq v17.16b, v17.16b, v0.16b",
                        "cmeq v18.16b, v18.16b, v0.16b",
                        "cmeq v19.16b, v19.16b, v0.16b",
                        "cmeq v20.16b, v20.16b, v0.16b",
                        "cmeq v21.16b, v21.16b, v0.16b",
                        "cmeq v22.16b, v22.16b, v0.16b",
                        "cmeq v23.16b, v23.16b, v0.16b",
                        "sub v1.16b, v1.16b, v16.16b",
                        "sub v2.16b, v2.16b, v17.16b",
                        "sub v3.16b, v3.16b, v18.16b",
                        "sub v4.16b, v4.16b, v19.16b",
                        "sub v5.16b, v5.16b, v20.16b",
                        "sub v6.16b, v6.16b, v21.16b",
                        "sub v7.16b, v7.16b, v22.16b",
                        "sub v24.16b, v24.16b, v23.16b",
                        "subs {blocks}, {blocks}, #1",
                        "b.ne 2b",
                        "uaddlp v25.8h, v1.16b",
                        "uadalp v25.8h, v2.16b",
                        "uaddlp v26.8h, v3.16b",
                        "uadalp v26.8h, v4.16b",
                        "uaddlp v27.8h, v5.16b",
                        "uadalp v27.8h, v6.16b",
                        "uaddlp v28.8h, v7.16b",
                        "uadalp v28.8h, v24.16b",
                        "uaddlv s1, v25.8h",
                        "uaddlv s2, v26.8h",
                        "uaddlv s3, v27.8h",
                        "uaddlv s4, v28.8h",
                        "umov {t1:w}, v1.s[0]",
                        "umov {t2:w}, v2.s[0]",
                        "umov {t3:w}, v3.s[0]",
                        "umov {t4:w}, v4.s[0]",
                        "add {sum}, {t1}, {t2}",
                        "add {t3}, {t3}, {t4}",
                        "add {sum}, {sum}, {t3}",
                        ptr = inout(reg) ptr,
                        blocks = inout(reg) blocks,
                        needle = in(reg) needle as u32,
                        t1 = out(reg) _,
                        t2 = out(reg) _,
                        t3 = out(reg) _,
                        t4 = out(reg) _,
                        sum = out(reg) chunk_sum,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                        out("v28") _,
                        options(nostack, readonly),
                    );
                }
                total += chunk_sum;
                rem -= total_blocks * 128;
            }
        }

        // 16-byte NEON tail loop (cuts scalar tail to <16 bytes)
        let tail_vec = rem / 16;
        if tail_vec > 0 {
            let mut cnt = tail_vec;
            let mut vec_sum: usize;
            // SAFETY: `ptr` points to at least `tail_vec * 16 <= rem` readable bytes.
            unsafe {
                asm!(
                    "dup v0.16b, {needle:w}",
                    "movi v1.16b, #0",
                    "2:",
                    "ldr q16, [{ptr}], #16",
                    "cmeq v16.16b, v16.16b, v0.16b",
                    "sub v1.16b, v1.16b, v16.16b",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "uaddlv h2, v1.16b",
                    "umov {sum:w}, v2.h[0]",
                    ptr = inout(reg) ptr,
                    cnt = inout(reg) cnt,
                    needle = in(reg) needle as u32,
                    sum = out(reg) vec_sum,
                    out("v0") _, out("v1") _, out("v2") _, out("v16") _,
                    options(nostack, readonly),
                );
            }
            total += vec_sum;
            rem -= tail_vec * 16;
        }

        // Pure safe Rust slice tail (<16 bytes, zero pointer-provenance unsafe)
        for &b in &buf[buf.len() - rem..] {
            total += usize::from(b == needle);
        }
        total
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        buf.iter().filter(|&&b| b == needle).count()
    }
}

/// 64-byte (4-way unrolled `ldp`/`stp`) branchless UTF-8-safe in-place ASCII lowercase
/// using ARM64 NEON `asm!` on caller-saved registers only.
///
/// Mathematical UTF-8 safety proof:
/// Only bytes satisfying unsigned `(b.wrapping_sub(65)) < 26` (`'A'..='Z'`, `0x41..=0x5A`)
/// have bit 5 (`0x20`) set. Every UTF-8 multibyte lead/continuation byte has `b >= 0x80`,
/// so `b.wrapping_sub(65) >= 63 >= 26`, leaving all non-ASCII UTF-8 bytes bit-identical.
#[inline]
pub fn ascii_lower_in_place_neon(buf: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        let len = buf.len();
        let mut ptr = buf.as_mut_ptr();
        let mut rem = len;

        // 4-way unrolled 64-byte/iter NEON pipeline saturating all 4 Firestorm NEON pipes
        let blocks64 = rem / 64;
        if blocks64 > 0 {
            let mut cnt = blocks64;
            // SAFETY: `ptr` points to `blocks64 * 64 <= len` writable bytes in `buf`.
            unsafe {
                asm!(
                    "movi v0.16b, #65",
                    "movi v1.16b, #26",
                    "movi v2.16b, #32",
                    "2:",
                    "ldp q3, q4, [{ptr}]",
                    "ldp q5, q6, [{ptr}, #32]",
                    "sub v16.16b, v3.16b, v0.16b",
                    "sub v17.16b, v4.16b, v0.16b",
                    "sub v18.16b, v5.16b, v0.16b",
                    "sub v19.16b, v6.16b, v0.16b",
                    "cmhi v16.16b, v1.16b, v16.16b",
                    "cmhi v17.16b, v1.16b, v17.16b",
                    "cmhi v18.16b, v1.16b, v18.16b",
                    "cmhi v19.16b, v1.16b, v19.16b",
                    "and v16.16b, v16.16b, v2.16b",
                    "and v17.16b, v17.16b, v2.16b",
                    "and v18.16b, v18.16b, v2.16b",
                    "and v19.16b, v19.16b, v2.16b",
                    "orr v3.16b, v3.16b, v16.16b",
                    "orr v4.16b, v4.16b, v17.16b",
                    "orr v5.16b, v5.16b, v18.16b",
                    "orr v6.16b, v6.16b, v19.16b",
                    "stp q3, q4, [{ptr}]",
                    "stp q5, q6, [{ptr}, #32]",
                    "add {ptr}, {ptr}, #64",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    ptr = inout(reg) ptr,
                    cnt = inout(reg) cnt,
                    out("v0") _, out("v1") _, out("v2") _,
                    out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    options(nostack),
                );
            }
            rem -= blocks64 * 64;
        }

        // 16-byte NEON tail
        let blocks16 = rem / 16;
        if blocks16 > 0 {
            let mut cnt = blocks16;
            // SAFETY: `ptr` points to `blocks16 * 16 <= rem` writable bytes.
            unsafe {
                asm!(
                    "movi v0.16b, #65",
                    "movi v1.16b, #26",
                    "movi v2.16b, #32",
                    "2:",
                    "ldr q3, [{ptr}]",
                    "sub v4.16b, v3.16b, v0.16b",
                    "cmhi v4.16b, v1.16b, v4.16b",
                    "and v4.16b, v4.16b, v2.16b",
                    "orr v3.16b, v3.16b, v4.16b",
                    "str q3, [{ptr}], #16",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    ptr = inout(reg) ptr,
                    cnt = inout(reg) cnt,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
                    options(nostack),
                );
            }
            rem -= blocks16 * 16;
        }

        for b in &mut buf[len - rem..] {
            if b.is_ascii_uppercase() {
                *b |= 0x20;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        buf.make_ascii_lowercase();
    }
}

/// 64-byte (4-way unrolled `ldp`/`stp`) branchless UTF-8-safe in-place ASCII uppercase
/// using ARM64 NEON `asm!` on caller-saved registers only.
#[inline]
pub fn ascii_upper_in_place_neon(buf: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        let len = buf.len();
        let mut ptr = buf.as_mut_ptr();
        let mut rem = len;

        let blocks64 = rem / 64;
        if blocks64 > 0 {
            let mut cnt = blocks64;
            // SAFETY: `ptr` points to `blocks64 * 64 <= len` writable bytes in `buf`.
            unsafe {
                asm!(
                    "movi v0.16b, #97",
                    "movi v1.16b, #26",
                    "movi v2.16b, #32",
                    "2:",
                    "ldp q3, q4, [{ptr}]",
                    "ldp q5, q6, [{ptr}, #32]",
                    "sub v16.16b, v3.16b, v0.16b",
                    "sub v17.16b, v4.16b, v0.16b",
                    "sub v18.16b, v5.16b, v0.16b",
                    "sub v19.16b, v6.16b, v0.16b",
                    "cmhi v16.16b, v1.16b, v16.16b",
                    "cmhi v17.16b, v1.16b, v17.16b",
                    "cmhi v18.16b, v1.16b, v18.16b",
                    "cmhi v19.16b, v1.16b, v19.16b",
                    "and v16.16b, v16.16b, v2.16b",
                    "and v17.16b, v17.16b, v2.16b",
                    "and v18.16b, v18.16b, v2.16b",
                    "and v19.16b, v19.16b, v2.16b",
                    "eor v3.16b, v3.16b, v16.16b",
                    "eor v4.16b, v4.16b, v17.16b",
                    "eor v5.16b, v5.16b, v18.16b",
                    "eor v6.16b, v6.16b, v19.16b",
                    "stp q3, q4, [{ptr}]",
                    "stp q5, q6, [{ptr}, #32]",
                    "add {ptr}, {ptr}, #64",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    ptr = inout(reg) ptr,
                    cnt = inout(reg) cnt,
                    out("v0") _, out("v1") _, out("v2") _,
                    out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    options(nostack),
                );
            }
            rem -= blocks64 * 64;
        }

        let blocks16 = rem / 16;
        if blocks16 > 0 {
            let mut cnt = blocks16;
            // SAFETY: `ptr` points to `blocks16 * 16 <= rem` writable bytes.
            unsafe {
                asm!(
                    "movi v0.16b, #97",
                    "movi v1.16b, #26",
                    "movi v2.16b, #32",
                    "2:",
                    "ldr q3, [{ptr}]",
                    "sub v4.16b, v3.16b, v0.16b",
                    "cmhi v4.16b, v1.16b, v4.16b",
                    "and v4.16b, v4.16b, v2.16b",
                    "eor v3.16b, v3.16b, v4.16b",
                    "str q3, [{ptr}], #16",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    ptr = inout(reg) ptr,
                    cnt = inout(reg) cnt,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
                    options(nostack),
                );
            }
            rem -= blocks16 * 16;
        }

        for b in &mut buf[len - rem..] {
            if b.is_ascii_lowercase() {
                *b &= !0x20;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        buf.make_ascii_uppercase();
    }
}

/// 8-accumulator 128-byte/iter (`ldp` x 4) ARM64 NEON `i64` vector sum (`add.2d`).
/// Strictly caller-saved registers (`v0..v7`, `v16..v23`).
#[inline]
pub fn sum_i64_neon(data: &[i64]) -> i64 {
    #[cfg(target_arch = "aarch64")]
    {
        let len = data.len();
        let mut ptr = data.as_ptr();
        let blocks = len / 16; // 16 x i64 = 128 bytes per Apple cache line
        let rem = len % 16;
        let mut acc: i64 = 0;

        if blocks > 0 {
            let mut cnt = blocks;
            let mut vec_sum: i64;
            // SAFETY: `ptr` points to `blocks * 16 <= len` readable `i64` elements.
            unsafe {
                asm!(
                    "eor v0.16b, v0.16b, v0.16b",
                    "eor v1.16b, v1.16b, v1.16b",
                    "eor v2.16b, v2.16b, v2.16b",
                    "eor v3.16b, v3.16b, v3.16b",
                    "eor v4.16b, v4.16b, v4.16b",
                    "eor v5.16b, v5.16b, v5.16b",
                    "eor v6.16b, v6.16b, v6.16b",
                    "eor v7.16b, v7.16b, v7.16b",
                    "2:",
                    "ldp q16, q17, [{ptr}]",
                    "ldp q18, q19, [{ptr}, #32]",
                    "ldp q20, q21, [{ptr}, #64]",
                    "ldp q22, q23, [{ptr}, #96]",
                    "add {ptr}, {ptr}, #128",
                    "add v0.2d, v0.2d, v16.2d",
                    "add v1.2d, v1.2d, v17.2d",
                    "add v2.2d, v2.2d, v18.2d",
                    "add v3.2d, v3.2d, v19.2d",
                    "add v4.2d, v4.2d, v20.2d",
                    "add v5.2d, v5.2d, v21.2d",
                    "add v6.2d, v6.2d, v22.2d",
                    "add v7.2d, v7.2d, v23.2d",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "add v0.2d, v0.2d, v1.2d",
                    "add v2.2d, v2.2d, v3.2d",
                    "add v4.2d, v4.2d, v5.2d",
                    "add v6.2d, v6.2d, v7.2d",
                    "add v0.2d, v0.2d, v2.2d",
                    "add v4.2d, v4.2d, v6.2d",
                    "add v0.2d, v0.2d, v4.2d",
                    "addp d0, v0.2d",
                    "fmov {out}, d0",
                    ptr = inout(reg) ptr,
                    cnt = inout(reg) cnt,
                    out = out(reg) vec_sum,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    options(nostack, readonly),
                );
            }
            acc = acc.wrapping_add(vec_sum);
        }

        for &v in &data[len - rem..] {
            acc = acc.wrapping_add(v);
        }
        acc
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        data.iter().copied().fold(0i64, i64::wrapping_add)
    }
}

/// 8-accumulator 128-byte/iter (`ldp` x 4) ARM64 NEON `f64` vector sum (`fadd.2d`).
/// Uses `fmov` + `out("v0") _` so upper 64 bits of `v0` are cleanly declared clobbered.
#[inline]
pub fn sum_f64_neon(data: &[f64]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        let len = data.len();
        let mut ptr = data.as_ptr();
        let blocks = len / 16; // 16 x f64 = 128 bytes per Apple cache line
        let rem = len % 16;
        let mut acc: f64 = 0.0;

        if blocks > 0 {
            let mut cnt = blocks;
            let mut out_bits: u64;
            // SAFETY: `ptr` points to `blocks * 16 <= len` readable `f64` elements.
            unsafe {
                asm!(
                    "eor v0.16b, v0.16b, v0.16b",
                    "eor v1.16b, v1.16b, v1.16b",
                    "eor v2.16b, v2.16b, v2.16b",
                    "eor v3.16b, v3.16b, v3.16b",
                    "eor v4.16b, v4.16b, v4.16b",
                    "eor v5.16b, v5.16b, v5.16b",
                    "eor v6.16b, v6.16b, v6.16b",
                    "eor v7.16b, v7.16b, v7.16b",
                    "2:",
                    "ldp q16, q17, [{ptr}]",
                    "ldp q18, q19, [{ptr}, #32]",
                    "ldp q20, q21, [{ptr}, #64]",
                    "ldp q22, q23, [{ptr}, #96]",
                    "add {ptr}, {ptr}, #128",
                    "fadd v0.2d, v0.2d, v16.2d",
                    "fadd v1.2d, v1.2d, v17.2d",
                    "fadd v2.2d, v2.2d, v18.2d",
                    "fadd v3.2d, v3.2d, v19.2d",
                    "fadd v4.2d, v4.2d, v20.2d",
                    "fadd v5.2d, v5.2d, v21.2d",
                    "fadd v6.2d, v6.2d, v22.2d",
                    "fadd v7.2d, v7.2d, v23.2d",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "fadd v0.2d, v0.2d, v1.2d",
                    "fadd v2.2d, v2.2d, v3.2d",
                    "fadd v4.2d, v4.2d, v5.2d",
                    "fadd v6.2d, v6.2d, v7.2d",
                    "fadd v0.2d, v0.2d, v2.2d",
                    "fadd v4.2d, v4.2d, v6.2d",
                    "fadd v0.2d, v0.2d, v4.2d",
                    "faddp d0, v0.2d",
                    "fmov {out}, d0",
                    ptr = inout(reg) ptr,
                    cnt = inout(reg) cnt,
                    out = out(reg) out_bits,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    options(nostack, readonly),
                );
            }
            acc += f64::from_bits(out_bits);
        }

        for &v in &data[len - rem..] {
            acc += v;
        }
        acc
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        data.iter().sum()
    }
}

/// 8-accumulator 128-byte/iter (`ldp` x 8 + `fmla.2d` x 8) ARM64 NEON FMA dot product.
/// Strictly caller-saved registers (`v0..v7`, `v16..v31`) — zero stack spills.
#[inline]
pub fn dot_f64_neon(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        let mut pa = a.as_ptr();
        let mut pb = b.as_ptr();
        let blocks = n / 16; // 16 x f64 = 128 bytes per slice per iter
        let rem = n % 16;
        let mut acc: f64 = 0.0;

        if blocks > 0 {
            let mut cnt = blocks;
            let mut out_bits: u64;
            // SAFETY: `pa` and `pb` point to `blocks * 16 <= n` readable `f64` elements.
            unsafe {
                asm!(
                    "eor v0.16b, v0.16b, v0.16b",
                    "eor v1.16b, v1.16b, v1.16b",
                    "eor v2.16b, v2.16b, v2.16b",
                    "eor v3.16b, v3.16b, v3.16b",
                    "eor v4.16b, v4.16b, v4.16b",
                    "eor v5.16b, v5.16b, v5.16b",
                    "eor v6.16b, v6.16b, v6.16b",
                    "eor v7.16b, v7.16b, v7.16b",
                    "2:",
                    "ldp q16, q17, [{pa}]",
                    "ldp q18, q19, [{pa}, #32]",
                    "ldp q20, q21, [{pa}, #64]",
                    "ldp q22, q23, [{pa}, #96]",
                    "add {pa}, {pa}, #128",
                    "ldp q24, q25, [{pb}]",
                    "ldp q26, q27, [{pb}, #32]",
                    "ldp q28, q29, [{pb}, #64]",
                    "ldp q30, q31, [{pb}, #96]",
                    "add {pb}, {pb}, #128",
                    "fmla v0.2d, v16.2d, v24.2d",
                    "fmla v1.2d, v17.2d, v25.2d",
                    "fmla v2.2d, v18.2d, v26.2d",
                    "fmla v3.2d, v19.2d, v27.2d",
                    "fmla v4.2d, v20.2d, v28.2d",
                    "fmla v5.2d, v21.2d, v29.2d",
                    "fmla v6.2d, v22.2d, v30.2d",
                    "fmla v7.2d, v23.2d, v31.2d",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "fadd v0.2d, v0.2d, v1.2d",
                    "fadd v2.2d, v2.2d, v3.2d",
                    "fadd v4.2d, v4.2d, v5.2d",
                    "fadd v6.2d, v6.2d, v7.2d",
                    "fadd v0.2d, v0.2d, v2.2d",
                    "fadd v4.2d, v4.2d, v6.2d",
                    "fadd v0.2d, v0.2d, v4.2d",
                    "faddp d0, v0.2d",
                    "fmov {out}, d0",
                    pa = inout(reg) pa,
                    pb = inout(reg) pb,
                    cnt = inout(reg) cnt,
                    out = out(reg) out_bits,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                    options(nostack, readonly),
                );
            }
            acc += f64::from_bits(out_bits);
        }

        let start = n - rem;
        for i in start..n {
            acc += a[i] * b[i];
        }
        acc
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a[..n].iter().zip(&b[..n]).map(|(x, y)| x * y).sum()
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn test_count_byte_all_boundaries_and_outer_chunks() {
        for len in [
            0usize, 1, 15, 16, 17, 63, 64, 127, 128, 129, 32_639, 32_640, 32_641, 2_088_959,
            2_088_960, 2_088_961, 2_200_003,
        ] {
            let mut data = vec![b'a'; len];
            let mut expected = 0usize;
            for i in (0..len).step_by(7) {
                data[i] = b'\n';
                expected += 1;
            }
            assert_eq!(
                count_byte_neon(&data, b'\n'),
                expected,
                "mismatch at len={len}"
            );
        }
    }

    #[test]
    fn test_count_byte_all_match_no_overflow() {
        // Worst case: 100% matching bytes across >2 MiB outer chunk boundary
        let data = vec![b'\n'; 2_200_129];
        assert_eq!(count_byte_neon(&data, b'\n'), data.len());
    }

    #[test]
    fn test_ascii_lower_upper_utf8_safe_all_sizes() {
        for reps in [0usize, 1, 2, 5, 17, 64] {
            let orig = "HELLO Nushell 0.117! ♥全 APPLE SILICON M1 MAX — ZzAa09@#\n".repeat(reps);
            let mut buf = orig.as_bytes().to_vec();
            ascii_lower_in_place_neon(&mut buf);
            assert_eq!(
                core::str::from_utf8(&buf).unwrap(),
                orig.to_ascii_lowercase()
            );

            ascii_upper_in_place_neon(&mut buf);
            assert_eq!(
                core::str::from_utf8(&buf).unwrap(),
                orig.to_ascii_uppercase()
            );
        }
    }

    #[test]
    fn test_sum_i64_and_f64_and_dot() {
        for n in [0usize, 1, 7, 15, 16, 17, 1027] {
            let ints: Vec<i64> = (0..n as i64).map(|i| i * 3 - 500).collect();
            let expected_i: i64 = ints.iter().copied().fold(0i64, i64::wrapping_add);
            assert_eq!(sum_i64_neon(&ints), expected_i, "i64 mismatch at n={n}");

            let floats: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 10.0).collect();
            let expected_f: f64 = floats.iter().sum();
            assert!(
                (sum_f64_neon(&floats) - expected_f).abs() < 1e-6,
                "f64 mismatch at n={n}"
            );

            let b: Vec<f64> = (0..n).map(|i| ((i % 13) as f64) + 0.5).collect();
            let expected_dot: f64 = floats.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!(
                (dot_f64_neon(&floats, &b) - expected_dot).abs() < 1e-5,
                "dot mismatch at n={n}"
            );
        }
    }
}
