//! `nuresh-asm` — `#![no_std]` bare-metal ARM64 NEON assembly kernels for Apple Silicon.
//!
//! Designed both as a drop-in core accelerator for a `nuresh` fork of Nushell
//! (`nu-command` hot loops: `lines`, `str lowercase/uppercase`, `math sum`, byte scanning)
//! and for immediate use via `nu_plugin_nuresh`.

#![no_std]
#![allow(unused_assignments)]

#[cfg(target_arch = "aarch64")]
use core::arch::asm;

/// Count occurrences of `needle` in `buf` using 64-byte/iteration unrolled ARM64 NEON `asm!`.
///
/// Accumulates up to 255 × 64 = 16,320 bytes in 4 parallel 8-bit NEON vector accumulators
/// before widening with `uaddlv`, saturating Apple Silicon L2/L3/DRAM bandwidth.
#[inline]
pub fn count_byte_neon(buf: &[u8], needle: u8) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        let mut ptr = buf.as_ptr();
        let mut rem = buf.len();
        let mut total: usize = 0;

        // Process chunks of up to 255 * 64 = 16,320 bytes so 8-bit lane counters never overflow.
        while rem >= 64 {
            let blocks = (rem / 64).min(255);
            let mut cnt = blocks;
            let mut chunk_sum: usize;
            unsafe {
                asm!(
                    "dup v0.16b, {needle:w}",
                    "movi v5.16b, #0",
                    "movi v6.16b, #0",
                    "movi v7.16b, #0",
                    "movi v8.16b, #0",
                    "2:",
                    "ld1 {{v1.16b, v2.16b, v3.16b, v4.16b}}, [{ptr}], #64",
                    "cmeq v1.16b, v1.16b, v0.16b",
                    "cmeq v2.16b, v2.16b, v0.16b",
                    "cmeq v3.16b, v3.16b, v0.16b",
                    "cmeq v4.16b, v4.16b, v0.16b",
                    "sub v5.16b, v5.16b, v1.16b",
                    "sub v6.16b, v6.16b, v2.16b",
                    "sub v7.16b, v7.16b, v3.16b",
                    "sub v8.16b, v8.16b, v4.16b",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "uaddlv h1, v5.16b",
                    "uaddlv h2, v6.16b",
                    "uaddlv h3, v7.16b",
                    "uaddlv h4, v8.16b",
                    "umov {t1:w}, v1.h[0]",
                    "umov {t2:w}, v2.h[0]",
                    "umov {t3:w}, v3.h[0]",
                    "umov {t4:w}, v4.h[0]",
                    "add {sum}, {t1}, {t2}",
                    "add {t3}, {t3}, {t4}",
                    "add {sum}, {sum}, {t3}",
                    ptr = inout(reg) ptr,
                    cnt = inout(reg) cnt,
                    needle = in(reg) needle as u32,
                    t1 = out(reg) _,
                    t2 = out(reg) _,
                    t3 = out(reg) _,
                    t4 = out(reg) _,
                    sum = out(reg) chunk_sum,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v8") _,
                    options(nostack),
                );
            }
            total += chunk_sum;
            rem -= blocks * 64;
        }

        // Scalar tail (< 64 bytes)
        let tail = unsafe { core::slice::from_raw_parts(ptr, rem) };
        for &b in tail {
            total += usize::from(b == needle);
        }
        total
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        buf.iter().filter(|&&b| b == needle).count()
    }
}

/// Branchless UTF-8-safe in-place ASCII lowercase using 16-byte ARM64 NEON `asm!`.
///
/// Only transforms ASCII `'A'..='Z'` (`0x41..=0x5A`); multibyte UTF-8 bytes (`>= 0x80`)
/// are mathematically untouched because unsigned `(b - 65) >= 63 >= 26`.
#[inline]
pub fn ascii_lower_in_place_neon(buf: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        let mut ptr = buf.as_mut_ptr();
        let mut blocks = buf.len() / 16;
        let rem = buf.len() % 16;

        if blocks > 0 {
            unsafe {
                asm!(
                    "movi v0.16b, #65",
                    "movi v1.16b, #26",
                    "movi v2.16b, #32",
                    "2:",
                    "ld1 {{v3.16b}}, [{ptr}]",
                    "sub v4.16b, v3.16b, v0.16b",
                    "cmhi v4.16b, v1.16b, v4.16b",
                    "and v4.16b, v4.16b, v2.16b",
                    "orr v3.16b, v3.16b, v4.16b",
                    "st1 {{v3.16b}}, [{ptr}], #16",
                    "subs {blocks}, {blocks}, #1",
                    "b.ne 2b",
                    ptr = inout(reg) ptr,
                    blocks = inout(reg) blocks,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
                    options(nostack),
                );
            }
        }

        let tail = unsafe { core::slice::from_raw_parts_mut(ptr, rem) };
        for b in tail {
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

/// Branchless UTF-8-safe in-place ASCII uppercase using 16-byte ARM64 NEON `asm!`.
#[inline]
pub fn ascii_upper_in_place_neon(buf: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        let mut ptr = buf.as_mut_ptr();
        let mut blocks = buf.len() / 16;
        let rem = buf.len() % 16;

        if blocks > 0 {
            unsafe {
                asm!(
                    "movi v0.16b, #97",
                    "movi v1.16b, #26",
                    "movi v2.16b, #32",
                    "2:",
                    "ld1 {{v3.16b}}, [{ptr}]",
                    "sub v4.16b, v3.16b, v0.16b",
                    "cmhi v4.16b, v1.16b, v4.16b",
                    "and v4.16b, v4.16b, v2.16b",
                    "eor v3.16b, v3.16b, v4.16b",
                    "st1 {{v3.16b}}, [{ptr}], #16",
                    "subs {blocks}, {blocks}, #1",
                    "b.ne 2b",
                    ptr = inout(reg) ptr,
                    blocks = inout(reg) blocks,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
                    options(nostack),
                );
            }
        }

        let tail = unsafe { core::slice::from_raw_parts_mut(ptr, rem) };
        for b in tail {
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

/// 4-way unrolled 64-byte/iter ARM64 NEON `i64` vector sum (`add.2d`).
#[inline]
pub fn sum_i64_neon(data: &[i64]) -> i64 {
    #[cfg(target_arch = "aarch64")]
    {
        let mut ptr = data.as_ptr();
        let mut blocks = data.len() / 8; // 8 x i64 = 64 bytes per iteration
        let rem = data.len() % 8;
        let mut acc: i64 = 0;

        if blocks > 0 {
            let mut vec_sum: i64;
            unsafe {
                asm!(
                    "eor v0.16b, v0.16b, v0.16b",
                    "eor v1.16b, v1.16b, v1.16b",
                    "eor v2.16b, v2.16b, v2.16b",
                    "eor v3.16b, v3.16b, v3.16b",
                    "2:",
                    "ld1 {{v4.2d, v5.2d, v6.2d, v7.2d}}, [{ptr}], #64",
                    "add v0.2d, v0.2d, v4.2d",
                    "add v1.2d, v1.2d, v5.2d",
                    "add v2.2d, v2.2d, v6.2d",
                    "add v3.2d, v3.2d, v7.2d",
                    "subs {blocks}, {blocks}, #1",
                    "b.ne 2b",
                    "add v0.2d, v0.2d, v1.2d",
                    "add v2.2d, v2.2d, v3.2d",
                    "add v0.2d, v0.2d, v2.2d",
                    "addp d0, v0.2d",
                    "fmov {out}, d0",
                    ptr = inout(reg) ptr,
                    blocks = inout(reg) blocks,
                    out = out(reg) vec_sum,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    options(nostack),
                );
            }
            acc = acc.wrapping_add(vec_sum);
        }

        let tail = unsafe { core::slice::from_raw_parts(ptr, rem) };
        for &v in tail {
            acc = acc.wrapping_add(v);
        }
        acc
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        data.iter().copied().fold(0i64, i64::wrapping_add)
    }
}

/// 4-way unrolled 64-byte/iter ARM64 NEON `f64` vector sum (`fadd.2d`).
#[inline]
pub fn sum_f64_neon(data: &[f64]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        let mut ptr = data.as_ptr();
        let mut blocks = data.len() / 8; // 8 x f64 = 64 bytes per iteration
        let rem = data.len() % 8;
        let mut acc: f64 = 0.0;

        if blocks > 0 {
            let mut vec_sum: f64;
            unsafe {
                asm!(
                    "eor v0.16b, v0.16b, v0.16b",
                    "eor v1.16b, v1.16b, v1.16b",
                    "eor v2.16b, v2.16b, v2.16b",
                    "eor v3.16b, v3.16b, v3.16b",
                    "2:",
                    "ld1 {{v4.2d, v5.2d, v6.2d, v7.2d}}, [{ptr}], #64",
                    "fadd v0.2d, v0.2d, v4.2d",
                    "fadd v1.2d, v1.2d, v5.2d",
                    "fadd v2.2d, v2.2d, v6.2d",
                    "fadd v3.2d, v3.2d, v7.2d",
                    "subs {blocks}, {blocks}, #1",
                    "b.ne 2b",
                    "fadd v0.2d, v0.2d, v1.2d",
                    "fadd v2.2d, v2.2d, v3.2d",
                    "fadd v0.2d, v0.2d, v2.2d",
                    "faddp d0, v0.2d",
                    ptr = inout(reg) ptr,
                    blocks = inout(reg) blocks,
                    out("d0") vec_sum,
                    out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    options(nostack),
                );
            }
            acc += vec_sum;
        }

        let tail = unsafe { core::slice::from_raw_parts(ptr, rem) };
        for &v in tail {
            acc += v;
        }
        acc
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        data.iter().sum()
    }
}

/// 4-way unrolled ARM64 NEON Fused Multiply-Add (`fmla.2d`) dot product.
#[inline]
pub fn dot_f64_neon(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        let mut pa = a.as_ptr();
        let mut pb = b.as_ptr();
        let mut blocks = n / 8;
        let rem = n % 8;
        let mut acc: f64 = 0.0;

        if blocks > 0 {
            let mut vec_sum: f64;
            unsafe {
                asm!(
                    "eor v0.16b, v0.16b, v0.16b",
                    "eor v1.16b, v1.16b, v1.16b",
                    "eor v2.16b, v2.16b, v2.16b",
                    "eor v3.16b, v3.16b, v3.16b",
                    "2:",
                    "ld1 {{v4.2d, v5.2d, v6.2d, v7.2d}}, [{pa}], #64",
                    "ld1 {{v8.2d, v9.2d, v10.2d, v11.2d}}, [{pb}], #64",
                    "fmla v0.2d, v4.2d, v8.2d",
                    "fmla v1.2d, v5.2d, v9.2d",
                    "fmla v2.2d, v6.2d, v10.2d",
                    "fmla v3.2d, v7.2d, v11.2d",
                    "subs {blocks}, {blocks}, #1",
                    "b.ne 2b",
                    "fadd v0.2d, v0.2d, v1.2d",
                    "fadd v2.2d, v2.2d, v3.2d",
                    "fadd v0.2d, v0.2d, v2.2d",
                    "faddp d0, v0.2d",
                    pa = inout(reg) pa,
                    pb = inout(reg) pb,
                    blocks = inout(reg) blocks,
                    out("d0") vec_sum,
                    out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                    options(nostack),
                );
            }
            acc += vec_sum;
        }

        let ta = unsafe { core::slice::from_raw_parts(pa, rem) };
        let tb = unsafe { core::slice::from_raw_parts(pb, rem) };
        for i in 0..rem {
            acc += ta[i] * tb[i];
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
    use alloc::vec;
    use alloc::vec::Vec;
    use super::*;

    #[test]
    fn test_count_byte_all_sizes() {
        for len in [0usize, 1, 15, 16, 63, 64, 65, 129, 16319, 16320, 16321, 50_000] {
            let mut data = vec![b'a'; len];
            let mut expected = 0usize;
            for i in (0..len).step_by(7) {
                data[i] = b'\n';
                expected += 1;
            }
            assert_eq!(count_byte_neon(&data, b'\n'), expected, "mismatch at len={len}");
        }
    }

    #[test]
    fn test_ascii_lower_upper_utf8_safe() {
        let orig = "HELLO Nushell 0.117! ♥全 APPLE SILICON M1 MAX — ZzAa09@#\n".repeat(17);
        let mut buf = orig.as_bytes().to_vec();
        ascii_lower_in_place_neon(&mut buf);
        assert_eq!(core::str::from_utf8(&buf).unwrap(), orig.to_ascii_lowercase());

        ascii_upper_in_place_neon(&mut buf);
        assert_eq!(core::str::from_utf8(&buf).unwrap(), orig.to_ascii_uppercase());
    }

    #[test]
    fn test_sum_i64_and_f64_and_dot() {
        let ints: Vec<i64> = (-500..=1503).collect();
        let expected_i: i64 = ints.iter().sum();
        assert_eq!(sum_i64_neon(&ints), expected_i);

        let floats: Vec<f64> = (0..1027).map(|i| (i as f64) * 0.25 - 10.0).collect();
        let expected_f: f64 = floats.iter().sum();
        assert!((sum_f64_neon(&floats) - expected_f).abs() < 1e-6);

        let b: Vec<f64> = (0..1027).map(|i| ((i % 13) as f64) + 0.5).collect();
        let expected_dot: f64 = floats.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot_f64_neon(&floats, &b) - expected_dot).abs() < 1e-5);
    }
}
