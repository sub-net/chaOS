#![no_std]

//! Hardware-accelerated IEEE 802.3 CRC32 (`0xEDB8_8320`, reflected).
//!
//! Uses runtime CPUID dispatch on x86_64 (works on Linux, UEFI, and bare-metal PVH
//! `x86_64-unknown-none` with zero soft-float ABI conflicts):
//! - Fast path (`>= 64` bytes + `PCLMULQDQ` + `SSE4.1`): 64-byte unrolled carry-less multiply
//!   SIMD folding + Barrett reduction (Intel whitepaper "Fast CRC Computation for Generic
//!   Polynomials Using PCLMULQDQ"), reaching ~19.9 GB/s on modern x86_64 CPUs.
//! - Fallback path (small frames, non-x86_64, or CPUs without `PCLMULQDQ` such as `qemu64`):
//!   compile-time slice-by-8 lookup tables (~2.0 GB/s, ~6.8x faster than bit-by-bit).
//!
//! # Interrupt / pre-SSE safety
//! On x86_64, [`crc32`] and [`crc32_update`] use SSE/PCLMULQDQ (`XMM0..XMM8`) for slices of
//! 64 bytes or more. Call [`crc32_slice8`] directly from interrupt handlers or before SSE is
//! enabled in `CR0`/`CR4`.

/// Compile-time slice-by-8 IEEE 802.3 CRC32 lookup tables (8 KiB in `.rodata`).
const CRC32_TABLES: [[u32; 256]; 8] = {
    const POLY: u32 = 0xEDB8_8320;
    let mut tables = [[0u32; 256]; 8];

    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 8 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = tables[t - 1][idx];
            tables[t][idx] = tables[0][(prev & 0xFF) as usize] ^ (prev >> 8);
            idx += 1;
        }
        t += 1;
    }

    tables
};

/// Compute standard IEEE 802.3 CRC32 over `data`.
#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

/// Update an existing IEEE 802.3 CRC32 accumulator with `data`.
#[inline]
pub fn crc32_update(initial: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if data.len() >= 64 && has_pclmulqdq_sse41() {
            let aligned_len = data.len() & !15;
            // SAFETY: CPUID verified PCLMULQDQ + SSE4.1 + SSE2, `aligned_len >= 64` and is a
            // multiple of 16 within `data`, and `chaOS` enables SSE/FXSR in CR4/CR0 before Rust.
            let crc = unsafe { __chaos_crc32_pclmulqdq(data.as_ptr(), aligned_len, initial) };
            return if aligned_len < data.len() {
                crc32_slice8(crc, &data[aligned_len..])
            } else {
                crc
            };
        }
    }
    crc32_slice8(initial, data)
}

/// Portable slice-by-8 IEEE 802.3 CRC32 (no SIMD required).
#[inline]
pub fn crc32_slice8(initial: u32, mut data: &[u8]) -> u32 {
    let mut crc = !initial;

    while data.len() >= 8 {
        let lo = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) ^ crc;
        let hi = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][((hi >> 24) & 0xFF) as usize];
        data = &data[8..];
    }

    for &b in data {
        crc = CRC32_TABLES[0][((crc ^ (b as u32)) & 0xFF) as usize] ^ (crc >> 8);
    }

    !crc
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_pclmulqdq_sse41() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};

    // 0 = unknown, 1 = unavailable, 2 = available
    static CACHED: AtomicU8 = AtomicU8::new(0);
    let state = CACHED.load(Ordering::Relaxed);
    if state != 0 {
        return state == 2;
    }

    let res = core::arch::x86_64::__cpuid(1);
    // ECX bit 1 = PCLMULQDQ, bit 19 = SSE4.1, EDX bit 26 = SSE2
    let supported =
        (res.ecx & (1 << 1)) != 0 && (res.ecx & (1 << 19)) != 0 && (res.edx & (1 << 26)) != 0;
    CACHED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
    supported
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    fn __chaos_crc32_pclmulqdq(ptr: *const u8, len: usize, initial: u32) -> u32;
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_crc32_pclmulqdq_asm {
    ($rodata_sec:expr, $text_sec:expr, $sym_meta:expr, $sym_end:expr) => {
        core::arch::global_asm!(concat!(
            $rodata_sec,
            r#"
.balign 16
__chaos_crc32_k1k2:
    .quad 0x0000000154442bd4
    .quad 0x00000001c6e41596
__chaos_crc32_k3k4:
    .quad 0x00000001751997d0
    .quad 0x00000000ccaa009e
__chaos_crc32_k5:
    .quad 0x0000000163cd6124
    .quad 0x0000000000000000
__chaos_crc32_polymu:
    .quad 0x00000001f7011641
    .quad 0x00000001db710641
__chaos_crc32_mask32:
    .quad 0x00000000ffffffff
    .quad 0x00000000ffffffff
.popsection
"#,
            $text_sec,
            "\n.balign 32\n.globl __chaos_crc32_pclmulqdq\n",
            $sym_meta,
            r#"
__chaos_crc32_pclmulqdq:
    not edx
    movd xmm4, edx
    movdqu xmm0, [rdi]
    pxor xmm0, xmm4
    movdqu xmm1, [rdi + 16]
    movdqu xmm2, [rdi + 32]
    movdqu xmm3, [rdi + 48]
    add rdi, 64
    sub rsi, 64

    movdqa xmm8, [rip + __chaos_crc32_k1k2]
    cmp rsi, 64
    jb 2f
.balign 16
1:
    movdqa xmm4, xmm0
    pclmulqdq xmm0, xmm8, 0x00
    pclmulqdq xmm4, xmm8, 0x11
    movdqu xmm5, [rdi]
    pxor xmm0, xmm4
    pxor xmm0, xmm5

    movdqa xmm4, xmm1
    pclmulqdq xmm1, xmm8, 0x00
    pclmulqdq xmm4, xmm8, 0x11
    movdqu xmm5, [rdi + 16]
    pxor xmm1, xmm4
    pxor xmm1, xmm5

    movdqa xmm4, xmm2
    pclmulqdq xmm2, xmm8, 0x00
    pclmulqdq xmm4, xmm8, 0x11
    movdqu xmm5, [rdi + 32]
    pxor xmm2, xmm4
    pxor xmm2, xmm5

    movdqa xmm4, xmm3
    pclmulqdq xmm3, xmm8, 0x00
    pclmulqdq xmm4, xmm8, 0x11
    movdqu xmm5, [rdi + 48]
    pxor xmm3, xmm4
    pxor xmm3, xmm5

    add rdi, 64
    sub rsi, 64
    cmp rsi, 64
    jae 1b

2:
    movdqa xmm8, [rip + __chaos_crc32_k3k4]

    movdqa xmm4, xmm0
    pclmulqdq xmm0, xmm8, 0x00
    pclmulqdq xmm4, xmm8, 0x11
    pxor xmm0, xmm4
    pxor xmm0, xmm1

    movdqa xmm4, xmm0
    pclmulqdq xmm0, xmm8, 0x00
    pclmulqdq xmm4, xmm8, 0x11
    pxor xmm0, xmm4
    pxor xmm0, xmm2

    movdqa xmm4, xmm0
    pclmulqdq xmm0, xmm8, 0x00
    pclmulqdq xmm4, xmm8, 0x11
    pxor xmm0, xmm4
    pxor xmm0, xmm3

    test rsi, rsi
    jz 4f
.balign 16
3:
    movdqa xmm4, xmm0
    pclmulqdq xmm0, xmm8, 0x00
    pclmulqdq xmm4, xmm8, 0x11
    movdqu xmm5, [rdi]
    pxor xmm0, xmm4
    pxor xmm0, xmm5
    add rdi, 16
    sub rsi, 16
    jnz 3b

4:
    movdqa xmm4, xmm0
    pclmulqdq xmm4, xmm8, 0x10
    psrldq xmm0, 8
    pxor xmm0, xmm4

    movdqa xmm6, [rip + __chaos_crc32_mask32]
    movdqa xmm4, xmm0
    psrldq xmm0, 4
    pand xmm4, xmm6
    pclmulqdq xmm4, [rip + __chaos_crc32_k5], 0x00
    pxor xmm0, xmm4

    movdqa xmm7, [rip + __chaos_crc32_polymu]
    movdqa xmm4, xmm0
    pand xmm4, xmm6
    pclmulqdq xmm4, xmm7, 0x00
    pand xmm4, xmm6
    pclmulqdq xmm4, xmm7, 0x10
    pxor xmm0, xmm4

    pextrd eax, xmm0, 1
    not eax
    ret
"#,
            $sym_end,
            "\n.popsection\n"
        ));
    };
}

#[cfg(all(target_arch = "x86_64", any(target_os = "uefi", target_os = "windows")))]
define_crc32_pclmulqdq_asm!(
    ".pushsection .rdata,\"dr\"\n",
    ".pushsection .text,\"xr\"\n",
    "",
    ""
);

#[cfg(all(target_arch = "x86_64", not(any(target_os = "uefi", target_os = "windows"))))]
define_crc32_pclmulqdq_asm!(
    ".pushsection .rodata\n",
    ".pushsection .text\n",
    ".hidden __chaos_crc32_pclmulqdq\n.type __chaos_crc32_pclmulqdq, @function\n",
    ".size __chaos_crc32_pclmulqdq, . - __chaos_crc32_pclmulqdq\n"
);

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32_reference(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
            }
        }
        !crc
    }

    #[test]
    fn ieee_test_vector_matches() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_slice8(0, b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn all_lengths_and_alignments_match_reference() {
        let mut buf = [0u8; 9216];
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for b in &mut buf {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (x >> 56) as u8;
        }

        for len in 0..=512 {
            let expected = crc32_reference(&buf[..len]);
            assert_eq!(crc32_slice8(0, &buf[..len]), expected, "slice8 len={len}");
            assert_eq!(crc32(&buf[..len]), expected, "crc32 len={len}");
        }

        for off in 0..16 {
            for len in [64, 65, 79, 80, 127, 128, 129, 1500, 4096, 8960, 8980, 9000] {
                let slice = &buf[off..off + len];
                let expected = crc32_reference(slice);
                assert_eq!(crc32_slice8(0, slice), expected, "slice8 off={off} len={len}");
                assert_eq!(crc32(slice), expected, "crc32 off={off} len={len}");
            }
        }

        // Incremental updates crossing the 64-byte PCLMULQDQ threshold.
        for split in [1, 15, 63, 64, 65, 128, 300] {
            let full = &buf[..512];
            let expected = crc32_reference(full);
            let partial = crc32_update(0, &full[..split]);
            assert_eq!(crc32_update(partial, &full[split..]), expected, "split={split}");
        }
    }
}
