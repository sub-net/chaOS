#![no_std]

//! Hardware-accelerated IEEE 802.3 CRC32 (`0xEDB8_8320`, reflected).
//!
//! Uses cached runtime `CPUID` + `xgetbv(0) & 0xE6` (XMM, YMM, opmask, ZMM_Hi256, Hi16_ZMM)
//! 4-tier dispatch on x86_64 (works on Linux, UEFI, and bare-metal PVH `x86_64-unknown-none`
//! with zero soft-float ABI conflicts, using `extern "sysv64"` assembly):
//! - Tier 4 (`>= 64` bytes + `AVX-512F/VL` + `VPCLMULQDQ` + `GFNI` + `xgetbv(0) & 0xE6 == 0xE6`):
//!   512-bit ZMM `VPCLMULQDQ` + `GFNI` (`vgf2p8affineqb`) folding + Barrett reduction.
//! - Tier 3 (`>= 64` bytes + `AVX-512F/VL` + `VPCLMULQDQ` + `xgetbv(0) & 0xE6 == 0xE6`):
//!   512-bit ZMM `VPCLMULQDQ` carry-less multiply folding + Barrett reduction.
//! - Tier 2 (`>= 64` bytes + `PCLMULQDQ` + `SSE4.1` + `SSE2`): 128-bit XMM unrolled carry-less
//!   multiply SIMD folding + Barrett reduction (Intel whitepaper "Fast CRC Computation for
//!   Generic Polynomials Using PCLMULQDQ").
//! - Tier 1 fallback (small `< 64`-byte frames, non-x86_64, or CPUs without `PCLMULQDQ` such as
//!   `qemu64`): compile-time slice-by-8 lookup tables ([`crc32_slice8`]).
//!
//! # Interrupt / pre-SSE safety
//! On x86_64, [`crc32`] and [`crc32_update`] use SSE/PCLMULQDQ (`XMM0..XMM8`), AVX-512
//! VPCLMULQDQ (`ZMM0..ZMM10`, `ZMM16..ZMM23`), or AVX-512 VPCLMULQDQ+GFNI (`ZMM0..ZMM31`, with
//! `vzeroupper` before returning on AVX-512 tiers) for slices of 64 bytes or more. Call
//! [`crc32_slice8`] directly from interrupt handlers or before SSE/AVX-512 state is enabled in
//! `CR0`/`CR4`/`XCR0`.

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
        if data.len() >= 64 {
            match simd_tier() {
                4 => {
                    // SAFETY: CPUID + xgetbv(0) verified AVX-512F/VL + VPCLMULQDQ + GFNI +
                    // ZMM/opmask OS state, `data.len() >= 64`, and the routine executes
                    // `vzeroupper` before returning.
                    return unsafe {
                        __chaos_crc32_vpclmul_gfni(data.as_ptr(), data.len(), initial)
                    };
                }
                3 => {
                    // SAFETY: CPUID + xgetbv(0) verified AVX-512F/VL + VPCLMULQDQ + ZMM/opmask
                    // OS state, `data.len() >= 64`, and the routine executes `vzeroupper` before
                    // returning.
                    return unsafe {
                        __chaos_crc32_vpclmulqdq(data.as_ptr(), data.len(), initial)
                    };
                }
                2 => {
                    let aligned_len = data.len() & !15;
                    // SAFETY: CPUID verified PCLMULQDQ + SSE4.1 + SSE2, `aligned_len >= 64` and is
                    // a multiple of 16 within `data`.
                    let crc =
                        unsafe { __chaos_crc32_pclmulqdq(data.as_ptr(), aligned_len, initial) };
                    return if aligned_len < data.len() {
                        crc32_slice8(crc, &data[aligned_len..])
                    } else {
                        crc
                    };
                }
                _ => {}
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if !data.is_empty() {
            let feats = aarch64_features();
            if (feats & (AARCH64_FEAT_CRC32 | AARCH64_FEAT_PMULL))
                == (AARCH64_FEAT_CRC32 | AARCH64_FEAT_PMULL)
                && data.len() >= 128
            {
                // SAFETY: Runtime check verified FEAT_PMULL + FEAT_CRC32 and `data.len() >= 128`.
                return unsafe { crc32_aarch64_pmull(initial, data) };
            }
            if (feats & AARCH64_FEAT_CRC32) != 0 {
                // SAFETY: Runtime check verified FEAT_CRC32 (`crc32b`/`h`/`w`/`x`).
                return unsafe { crc32_aarch64_hw(initial, data) };
            }
        }
    }
    crc32_slice8(initial, data)
}

/// Compile-time MSB-first CRC-32/MPEG-2 lookup table (polynomial `0x04C1_1DB7`, 1 KiB).
const CRC32_MPEG2_TABLE: [u32; 256] = {
    const POLY: u32 = 0x04C1_1DB7;
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ POLY;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute CRC-32/MPEG-2 (`poly = 0x04C1_1DB7`, `init = 0xFFFF_FFFF`, no reflect,
/// no final XOR) over a slice of 32-bit words processed MSB-first per word.
///
/// Uses the AArch64 64-bit fused `rbit` + `ror #32` + `crc32x` (with `rbit` +
/// `crc32w` edge handling) fast path when `FEAT_CRC32` is available, and a
/// portable table lookup otherwise.
#[inline]
pub fn crc32_mpeg2_words(words: &[u32]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if !words.is_empty() && aarch64_has_crc32() {
            // SAFETY: Runtime check verified FEAT_CRC32 (`crc32x`/`crc32w`).
            return unsafe { crc32_mpeg2_words_aarch64(words) };
        }
    }
    crc32_mpeg2_words_portable(words)
}

/// Portable CRC-32/MPEG-2 over 32-bit words processed MSB-first.
#[inline]
pub fn crc32_mpeg2_words_portable(words: &[u32]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &w in words {
        for b in w.to_be_bytes() {
            let idx = (((crc >> 24) as u8) ^ b) as usize;
            crc = (crc << 8) ^ CRC32_MPEG2_TABLE[idx];
        }
    }
    crc
}

/// Return `true` when hardware CRC32 acceleration is active on the current CPU.
///
/// - `aarch64`: runtime `ID_AA64ISAR0_EL1.CRC32 >= 1` (`FEAT_CRC32`) on bare-metal EL1,
///   or compile-time `target_feature = "crc"` on OS targets.
/// - `x86_64`: `CPUID` confirmed at least SSE4.1 + `PCLMULQDQ` (or AVX-512 `VPCLMULQDQ`/`GFNI`).
#[inline]
pub fn has_hw_crc32() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        aarch64_has_crc32()
    }
    #[cfg(target_arch = "x86_64")]
    {
        simd_tier() >= 2
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// Return `true` when ARMv8 `FEAT_PMULL` (`pmull`/`pmull2` 64x64->128-bit
/// carry-less multiply) acceleration is available on the current CPU.
///
/// - `aarch64`: runtime `ID_AA64ISAR0_EL1.AES >= 2` (`FEAT_PMULL`) on bare-metal EL1,
///   or compile-time `target_feature = "aes"` on OS targets.
/// - Other architectures: `false`.
#[inline]
pub fn has_hw_pmull() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        (aarch64_features() & AARCH64_FEAT_PMULL) != 0
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
const AARCH64_FEAT_INIT: u8 = 1 << 0;
#[cfg(target_arch = "aarch64")]
const AARCH64_FEAT_CRC32: u8 = 1 << 1;
#[cfg(target_arch = "aarch64")]
const AARCH64_FEAT_PMULL: u8 = 1 << 2;

/// Runtime detection of ARMv8 `FEAT_CRC32` (`ID_AA64ISAR0_EL1.CRC32 >= 1`) and
/// `FEAT_PMULL` (`ID_AA64ISAR0_EL1.AES >= 2`).
///
/// On bare-metal EL1 (`target_os = "none"`), reads `ID_AA64ISAR0_EL1` once and
/// caches both feature bits in an `AtomicU8`. On other AArch64 OS targets, uses
/// compile-time `target_feature` checks to avoid trapping on EL1 sysregs.
#[cfg(target_arch = "aarch64")]
#[inline]
fn aarch64_features() -> u8 {
    #[cfg(target_os = "none")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        // Bit 0: initialized, Bit 1: FEAT_CRC32, Bit 2: FEAT_PMULL
        static CACHED: AtomicU8 = AtomicU8::new(0);
        let state = CACHED.load(Ordering::Relaxed);
        if state != 0 {
            return state;
        }
        detect_aarch64_features(&CACHED)
    }
    #[cfg(not(target_os = "none"))]
    {
        let mut mask = AARCH64_FEAT_INIT;
        if cfg!(target_feature = "crc") {
            mask |= AARCH64_FEAT_CRC32;
        }
        if cfg!(target_feature = "aes") {
            mask |= AARCH64_FEAT_PMULL;
        }
        mask
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "none"))]
#[cold]
#[inline(never)]
fn detect_aarch64_features(cached: &core::sync::atomic::AtomicU8) -> u8 {
    use core::sync::atomic::Ordering;

    let isar0: u64;
    // SAFETY: `ID_AA64ISAR0_EL1` is an architectural read-only feature register at EL1+.
    unsafe {
        core::arch::asm!(
            "mrs {val}, id_aa64isar0_el1",
            val = out(reg) isar0,
            options(nomem, nostack, preserves_flags),
        );
    }
    let mut mask = AARCH64_FEAT_INIT;
    if ((isar0 >> 16) & 0xF) >= 1 {
        mask |= AARCH64_FEAT_CRC32;
    }
    if ((isar0 >> 4) & 0xF) >= 2 {
        mask |= AARCH64_FEAT_PMULL;
    }
    cached.store(mask, Ordering::Relaxed);
    mask
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn aarch64_has_crc32() -> bool {
    (aarch64_features() & AARCH64_FEAT_CRC32) != 0
}

/// IEEE 802.3 reflected GF(2) folding constants for AArch64 `FEAT_PMULL`
/// (`k64` = 512-bit fold, `k48` = 384-bit, `k32` = 256-bit, `k16` = 128-bit).
#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
struct Aarch64PmullConstants {
    k64: [u64; 2],
    k48: [u64; 2],
    k32: [u64; 2],
    k16: [u64; 2],
}

#[cfg(target_arch = "aarch64")]
static AARCH64_PMULL_CONSTS: Aarch64PmullConstants = Aarch64PmullConstants {
    k64: [0x0000_0001_5444_2bd4, 0x0000_0001_c6e4_1596],
    k48: [0x0000_0000_3db1_ecdc, 0x0000_0001_7435_9406],
    k32: [0x0000_0000_f1da_05aa, 0x0000_0001_5a54_6366],
    k16: [0x0000_0001_7519_97d0, 0x0000_0000_ccaa_009e],
};

/// Hardware IEEE 802.3 CRC32 using ARMv8 `FEAT_PMULL` 4-way 128-bit parallel
/// `pmull`/`pmull2` folding + `FEAT_CRC32` (`crc32x`/`w`/`h`/`b`) finish.
///
/// Aligns `p` to 16 bytes up front so every vector `ldp q` / `ldr q` and every
/// tail `ldr x`/`ldr w`/`ldrh`/`ldrb` is strictly naturally aligned under
/// `+strict-align`. Uses only caller-saved NEON registers (`v0..v7`, `v16..v23`)
/// for zero stack spills.
///
/// # Safety
/// Caller must ensure `FEAT_PMULL` and `FEAT_CRC32` are supported and
/// `data.len() >= 128`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes,crc")]
unsafe fn crc32_aarch64_pmull(initial: u32, data: &[u8]) -> u32 {
    let mut crc = !initial;
    let mut p = data.as_ptr();
    let mut len = data.len();
    let consts = &raw const AARCH64_PMULL_CONSTS;

    // SAFETY: `len >= 128`, `consts` is 16-byte aligned, and `FEAT_PMULL` + `FEAT_CRC32`
    // were verified at runtime. Aligns `p` to 16 bytes up front (consuming 0..15 bytes,
    // leaving `len >= 113 >= 64`) so every `ldp q`/`ldr q` and tail load is naturally aligned.
    unsafe {
        core::arch::asm!(
            // Align `p` to 16 bytes using naturally aligned crc32b/h/w/x
            "tbz {p}, #0, 10f",
            "ldrb {lo:w}, [{p}], #1",
            "crc32b {crc:w}, {crc:w}, {lo:w}",
            "sub {len}, {len}, #1",
            "10:",
            "tbz {p}, #1, 11f",
            "ldrh {lo:w}, [{p}], #2",
            "crc32h {crc:w}, {crc:w}, {lo:w}",
            "sub {len}, {len}, #2",
            "11:",
            "tbz {p}, #2, 12f",
            "ldr {lo:w}, [{p}], #4",
            "crc32w {crc:w}, {crc:w}, {lo:w}",
            "sub {len}, {len}, #4",
            "12:",
            "tbz {p}, #3, 13f",
            "ldr {lo}, [{p}], #8",
            "crc32x {crc:w}, {crc:w}, {lo}",
            "sub {len}, {len}, #8",
            "13:",

            // Load initial 64 bytes and XOR running CRC into lane 0
            "ldp q0, q1, [{p}], #32",
            "ldp q2, q3, [{p}], #32",
            "fmov s4, {crc:w}",
            "eor v0.16b, v0.16b, v4.16b",

            // 4-way 128-bit parallel 64 B/iter fold loop (bottom-tested, 1 branch/iter)
            "subs {len}, {len}, #128",
            "b.lo 2f",
            "ldr q20, [{consts}]",
            ".p2align 4",
            "1:",
            "ldp q16, q17, [{p}], #32",
            "pmull v4.1q, v0.1d, v20.1d",
            "pmull2 v0.1q, v0.2d, v20.2d",
            "pmull v5.1q, v1.1d, v20.1d",
            "pmull2 v1.1q, v1.2d, v20.2d",
            "ldp q18, q19, [{p}], #32",
            "pmull v6.1q, v2.1d, v20.1d",
            "pmull2 v2.1q, v2.2d, v20.2d",
            "pmull v7.1q, v3.1d, v20.1d",
            "pmull2 v3.1q, v3.2d, v20.2d",
            "eor v0.16b, v0.16b, v4.16b",
            "eor v1.16b, v1.16b, v5.16b",
            "eor v2.16b, v2.16b, v6.16b",
            "eor v3.16b, v3.16b, v7.16b",
            "eor v0.16b, v0.16b, v16.16b",
            "eor v1.16b, v1.16b, v17.16b",
            "eor v2.16b, v2.16b, v18.16b",
            "eor v3.16b, v3.16b, v19.16b",
            "subs {len}, {len}, #64",
            "b.hs 1b",

            "2:",
            "add {len}, {len}, #64",

            // Parallel 4->1 reduction (64 B -> 16 B): v0*k48 ^ v1*k32 ^ v2*k16 ^ v3 -> v0
            "ldp q21, q22, [{consts}, #16]",
            "ldr q23, [{consts}, #48]",
            "pmull v4.1q, v0.1d, v21.1d",
            "pmull2 v0.1q, v0.2d, v21.2d",
            "pmull v5.1q, v1.1d, v22.1d",
            "pmull2 v1.1q, v1.2d, v22.2d",
            "pmull v6.1q, v2.1d, v23.1d",
            "pmull2 v2.1q, v2.2d, v23.2d",
            "eor v0.16b, v0.16b, v4.16b",
            "eor v1.16b, v1.16b, v5.16b",
            "eor v2.16b, v2.16b, v6.16b",
            "eor v0.16b, v0.16b, v1.16b",
            "eor v2.16b, v2.16b, v3.16b",
            "eor v0.16b, v0.16b, v2.16b",

            // Fold remaining 16-byte blocks (0..3 iterations) with k16 in v23
            "subs {len}, {len}, #16",
            "b.lo 4f",
            "3:",
            "ldr q16, [{p}], #16",
            "pmull v4.1q, v0.1d, v23.1d",
            "pmull2 v0.1q, v0.2d, v23.2d",
            "eor v0.16b, v0.16b, v4.16b",
            "eor v0.16b, v0.16b, v16.16b",
            "subs {len}, {len}, #16",
            "b.hs 3b",

            "4:",
            "add {len}, {len}, #16",

            // Finish 128-bit folded vector via two hardware IEEE crc32x instructions
            "umov {lo}, v0.d[0]",
            "umov {hi}, v0.d[1]",
            "crc32x {crc:w}, wzr, {lo}",
            "crc32x {crc:w}, {crc:w}, {hi}",
            p = inout(reg) p,
            len = inout(reg) len,
            crc = inout(reg) crc,
            consts = in(reg) consts,
            lo = out(reg) _,
            hi = out(reg) _,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            options(nostack, readonly),
        );
    }

    // `p` is still 16-byte aligned and `0 <= len < 16`; every tail load is naturally aligned.
    if len >= 8 {
        let x = unsafe { (p as *const u64).read() };
        unsafe {
            core::arch::asm!(
                "crc32x {crc:w}, {crc:w}, {x:x}",
                crc = inout(reg) crc,
                x = in(reg) x,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(8) };
        len -= 8;
    }
    if len >= 4 {
        let w = unsafe { (p as *const u32).read() };
        unsafe {
            core::arch::asm!(
                "crc32w {crc:w}, {crc:w}, {w:w}",
                crc = inout(reg) crc,
                w = in(reg) w,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(4) };
        len -= 4;
    }
    if len >= 2 {
        let h = unsafe { (p as *const u16).read() };
        unsafe {
            core::arch::asm!(
                "crc32h {crc:w}, {crc:w}, {h:w}",
                crc = inout(reg) crc,
                h = in(reg) h as u32,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(2) };
        len -= 2;
    }
    if len >= 1 {
        let b = unsafe { p.read() };
        unsafe {
            core::arch::asm!(
                "crc32b {crc:w}, {crc:w}, {b:w}",
                crc = inout(reg) crc,
                b = in(reg) b as u32,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    !crc
}

/// Hardware IEEE 802.3 CRC32 using ARMv8 `FEAT_CRC32` (`crc32x`/`w`/`h`/`b`,
/// strictly IEEE 802.3 `0xEDB8_8320`, NOT Castagnoli `crc32c*`).
///
/// Aligns the pointer naturally at every width (1 -> 2 -> 4 -> 8 B) so both the
/// 64-bit main loop and the `< 8` B tail execute strictly aligned `ldr x`/`ldr w`/
/// `ldrh`/`ldrb` loads with zero byte-reconstructed `read_unaligned` under `+strict-align`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_aarch64_hw(initial: u32, data: &[u8]) -> u32 {
    let mut crc = !initial;
    let mut p = data.as_ptr();
    let mut len = data.len();

    // Progressive alignment: after each step, either `len` is below the next width
    // or `p` is aligned to it, guaranteeing aligned loads in both the main loop and tail.
    if len >= 1 && ((p as usize) & 1) != 0 {
        let b = unsafe { p.read() };
        unsafe {
            core::arch::asm!(
                "crc32b {crc:w}, {crc:w}, {b:w}",
                crc = inout(reg) crc,
                b = in(reg) b as u32,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(1) };
        len -= 1;
    }
    if len >= 2 && ((p as usize) & 2) != 0 {
        let h = unsafe { (p as *const u16).read() };
        unsafe {
            core::arch::asm!(
                "crc32h {crc:w}, {crc:w}, {h:w}",
                crc = inout(reg) crc,
                h = in(reg) h as u32,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(2) };
        len -= 2;
    }
    if len >= 4 && ((p as usize) & 4) != 0 {
        let w = unsafe { (p as *const u32).read() };
        unsafe {
            core::arch::asm!(
                "crc32w {crc:w}, {crc:w}, {w:w}",
                crc = inout(reg) crc,
                w = in(reg) w,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(4) };
        len -= 4;
    }

    while len >= 32 {
        let x0 = unsafe { (p as *const u64).read() };
        let x1 = unsafe { (p.add(8) as *const u64).read() };
        let x2 = unsafe { (p.add(16) as *const u64).read() };
        let x3 = unsafe { (p.add(24) as *const u64).read() };
        unsafe {
            core::arch::asm!(
                "crc32x {crc:w}, {crc:w}, {x0:x}",
                "crc32x {crc:w}, {crc:w}, {x1:x}",
                "crc32x {crc:w}, {crc:w}, {x2:x}",
                "crc32x {crc:w}, {crc:w}, {x3:x}",
                crc = inout(reg) crc,
                x0 = in(reg) x0,
                x1 = in(reg) x1,
                x2 = in(reg) x2,
                x3 = in(reg) x3,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(32) };
        len -= 32;
    }

    while len >= 8 {
        let x = unsafe { (p as *const u64).read() };
        unsafe {
            core::arch::asm!(
                "crc32x {crc:w}, {crc:w}, {x:x}",
                crc = inout(reg) crc,
                x = in(reg) x,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(8) };
        len -= 8;
    }

    if len >= 4 {
        // SAFETY: Progressive alignment guarantees `(p & 7) == 0` whenever `len >= 4`.
        let w = unsafe { (p as *const u32).read() };
        unsafe {
            core::arch::asm!(
                "crc32w {crc:w}, {crc:w}, {w:w}",
                crc = inout(reg) crc,
                w = in(reg) w,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(4) };
        len -= 4;
    }

    if len >= 2 {
        // SAFETY: Progressive alignment guarantees `(p & 3) == 0` whenever `len >= 2`.
        let h = unsafe { (p as *const u16).read() };
        unsafe {
            core::arch::asm!(
                "crc32h {crc:w}, {crc:w}, {h:w}",
                crc = inout(reg) crc,
                h = in(reg) h as u32,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(2) };
        len -= 2;
    }

    if len >= 1 {
        let b = unsafe { p.read() };
        unsafe {
            core::arch::asm!(
                "crc32b {crc:w}, {crc:w}, {b:w}",
                crc = inout(reg) crc,
                b = in(reg) b as u32,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    !crc
}

/// Hardware CRC-32/MPEG-2 over 32-bit words via 64-bit 2-word fused
/// `rbit x; ror x, x, #32; crc32x` (4x unrolled = 8 words / 32 B per iter).
///
/// Exploits bit-reversal isomorphism: reversing every 32-bit word and the
/// accumulator maps MSB-first polynomial `0x04C1_1DB7` identically onto
/// LSB-first IEEE `crc32x`/`crc32w` (`0xEDB8_8320`). Loading a little-endian
/// 64-bit pair `(w1 << 32) | w0`, applying `rbit x` -> `(rbit(w0) << 32) | rbit(w1)`,
/// then `ror x, #32` -> `(rbit(w1) << 32) | rbit(w0)`, feeds `w0` then `w1`
/// MSB-first in a single `crc32x` instruction — halving serial `crc32` latency.
///
/// Handles an initial 4-byte-only-aligned word (`(ptr & 4) != 0`) before 64-bit
/// loads so `+strict-align` bare-metal targets remain fault-free.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_mpeg2_words_aarch64(words: &[u32]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut p = words.as_ptr();
    let mut len = words.len();

    // Peel 1 word if only 4-byte aligned so all subsequent 64-bit loads are 8-byte aligned.
    if len >= 1 && ((p as usize) & 4) != 0 {
        let w = unsafe { p.read() };
        let _rev: u32;
        unsafe {
            core::arch::asm!(
                "rbit {rev:w}, {w:w}",
                "crc32w {crc:w}, {crc:w}, {rev:w}",
                w = in(reg) w,
                rev = lateout(reg) _rev,
                crc = inout(reg) crc,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(1) };
        len -= 1;
    }

    // 4x unrolled 64-bit fused loop: 8 words (32 B) / iter, 1 branch / iter.
    if len >= 8 {
        unsafe {
            core::arch::asm!(
                "subs {len}, {len}, #8",
                ".p2align 4",
                "1:",
                "ldp {x0}, {x1}, [{p}], #16",
                "ldp {x2}, {x3}, [{p}], #16",
                "rbit {x0}, {x0}",
                "rbit {x1}, {x1}",
                "ror {x0}, {x0}, #32",
                "rbit {x2}, {x2}",
                "crc32x {crc:w}, {crc:w}, {x0}",
                "ror {x1}, {x1}, #32",
                "rbit {x3}, {x3}",
                "crc32x {crc:w}, {crc:w}, {x1}",
                "ror {x2}, {x2}, #32",
                "crc32x {crc:w}, {crc:w}, {x2}",
                "ror {x3}, {x3}, #32",
                "crc32x {crc:w}, {crc:w}, {x3}",
                "subs {len}, {len}, #8",
                "b.hs 1b",
                "add {len}, {len}, #8",
                p = inout(reg) p,
                len = inout(reg) len,
                crc = inout(reg) crc,
                x0 = out(reg) _,
                x1 = out(reg) _,
                x2 = out(reg) _,
                x3 = out(reg) _,
                options(nostack, readonly),
            );
        }
    }

    // Remaining 2-word pairs via fused 64-bit `rbit x; ror #32; crc32x` (8-byte aligned).
    while len >= 2 {
        let x = unsafe { (p as *const u64).read() };
        unsafe {
            core::arch::asm!(
                "rbit {x}, {x}",
                "ror {x}, {x}, #32",
                "crc32x {crc:w}, {crc:w}, {x}",
                x = inout(reg) x => _,
                crc = inout(reg) crc,
                options(nomem, nostack, preserves_flags),
            );
        }
        p = unsafe { p.add(2) };
        len -= 2;
    }

    // Final trailing odd word via `rbit w; crc32w`.
    if len == 1 {
        let w = unsafe { p.read() };
        let _rev: u32;
        unsafe {
            core::arch::asm!(
                "rbit {rev:w}, {w:w}",
                "crc32w {crc:w}, {crc:w}, {rev:w}",
                w = in(reg) w,
                rev = lateout(reg) _rev,
                crc = inout(reg) crc,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    crc.reverse_bits()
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

/// Return the cached runtime SIMD dispatch tier for x86_64 (`CPUID` + `xgetbv(0) & 0xE6`):
/// `1` = slice-by-8 fallback, `2` = SSE4.1+PCLMULQDQ, `3` = AVX-512F/VL+VPCLMULQDQ,
/// `4` = AVX-512F/VL+VPCLMULQDQ+GFNI.
#[cfg(target_arch = "x86_64")]
#[inline]
fn simd_tier() -> u8 {
    use core::sync::atomic::{AtomicU8, Ordering};

    // 0 = unknown, 1 = scalar, 2 = SSE4.1+PCLMULQDQ, 3 = AVX-512F/VL+VPCLMULQDQ,
    // 4 = AVX-512F/VL+VPCLMULQDQ+GFNI
    static CACHED: AtomicU8 = AtomicU8::new(0);
    let state = CACHED.load(Ordering::Relaxed);
    if state != 0 {
        return state;
    }
    detect_simd_tier(&CACHED)
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn detect_simd_tier(cached: &core::sync::atomic::AtomicU8) -> u8 {
    use core::sync::atomic::Ordering;

    let leaf0 = core::arch::x86_64::__cpuid(0);
    let leaf1 = core::arch::x86_64::__cpuid(1);
    // ECX bit 1 = PCLMULQDQ, bit 19 = SSE4.1, EDX bit 26 = SSE2
    let has_sse_pclmul = (leaf1.ecx & (1 << 1)) != 0
        && (leaf1.ecx & (1 << 19)) != 0
        && (leaf1.edx & (1 << 26)) != 0;

    let mut tier = if has_sse_pclmul { 2u8 } else { 1u8 };

    // Check SSSE3 (ECX.9), OSXSAVE (ECX.27), AVX (ECX.28) and CPUID leaf 7 availability
    if has_sse_pclmul
        && leaf0.eax >= 7
        && (leaf1.ecx & (1 << 9)) != 0
        && (leaf1.ecx & (1 << 27)) != 0
        && (leaf1.ecx & (1 << 28)) != 0
    {
        let eax: u32;
        let edx: u32;
        // SAFETY: OSXSAVE (CPUID.1:ECX.27) is set, so `xgetbv` for XCR0 is architectural.
        unsafe {
            core::arch::asm!(
                "xgetbv",
                in("ecx") 0u32,
                lateout("eax") eax,
                lateout("edx") edx,
                options(nomem, nostack, preserves_flags),
            );
        }
        let xcr0 = ((edx as u64) << 32) | (eax as u64);
        // XCR0 bits: XMM (1), YMM (2), opmask (5), ZMM_Hi256 (6), Hi16_ZMM (7) => 0xE6
        if (xcr0 & 0xE6) == 0xE6 {
            let leaf7 = core::arch::x86_64::__cpuid_count(7, 0);
            // EBX bit 5 = AVX2, bit 16 = AVX512F, bit 31 = AVX512VL; ECX bit 10 = VPCLMULQDQ, bit 8 = GFNI
            let has_avx512_vpclmul = (leaf7.ebx & (1 << 5)) != 0
                && (leaf7.ebx & (1 << 16)) != 0
                && (leaf7.ebx & (1 << 31)) != 0
                && (leaf7.ecx & (1 << 10)) != 0;
            if has_avx512_vpclmul {
                tier = if (leaf7.ecx & (1 << 8)) != 0 { 4 } else { 3 };
            }
        }
    }

    cached.store(tier, Ordering::Relaxed);
    tier
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    fn __chaos_crc32_pclmulqdq(ptr: *const u8, len: usize, initial: u32) -> u32;
    fn __chaos_crc32_vpclmulqdq(ptr: *const u8, len: usize, initial: u32) -> u32;
    fn __chaos_crc32_vpclmul_gfni(ptr: *const u8, len: usize, initial: u32) -> u32;
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_crc32_pclmulqdq_asm {
    ($rodata_sec:expr, $text_sec:expr, $sym_meta_sse:expr, $sym_end_sse:expr, $sym_meta_avx512:expr, $sym_end_avx512:expr, $sym_meta_gfni:expr, $sym_end_gfni:expr) => {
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
__chaos_crc32_polymu64:
    .quad 0xb4e5b025f7011641
    .quad 0x00000001db710641
__chaos_crc32_k128:
    .quad 0x00000001e88ef372
    .quad 0x000000014a7fe880
__chaos_crc32_k192:
    .quad 0x00000001821d8bc0
    .quad 0x000000012e958ac4
__chaos_crc32_k256:
    .quad 0x000000011542778a
    .quad 0x00000001322d1430
__chaos_crc32_k512:
    .quad 0x000000001072db28
    .quad 0x00000001d741f35c
__chaos_crc32_k2912:
    .quad 0x0000000015e13fb4
    .quad 0x00000001028fffa0
__chaos_crc32_k3008:
    .quad 0x0000000061701bca
    .quad 0x000000010ec2726a
__chaos_crc32_k2944:
    .quad 0x000000004c8b24b0
    .quad 0x000000000c46baec
__chaos_crc32_k2624:
    .quad 0x0000000091be8654
    .quad 0x000000011d246a5c
__chaos_crc32_k2560:
    .quad 0x00000001d8d16060
    .quad 0x0000000111978220
.balign 64
__chaos_crc32_gfni_m384:
    .quad 0x63b3226ab67ac59c
    .quad 0xdcba2bbea09f621b
    .quad 0x4df8923366d3f5b1
    .quad 0x35b6b1bd7a4102ee
    .quad 0x393f51b46988070f
    .quad 0x3658596cd9596dda
    .quad 0x44c5ac0248bf7e97
    .quad 0x5e8893ccacb06174
.balign 64
__chaos_crc32_zmm_mask:
    .fill 64, 1, 0x00
    .fill 64, 1, 0xff
    .fill 64, 1, 0x00
.balign 64
__chaos_crc32_gfni_mac:
    .quad 0x08fb619839915f5c
    .quad 0x3d399aa474978477
    .quad 0xd841665b6ff7fbdf
    .quad 0xb8c237998b1d3a7e
    .quad 0x52ad534488371a84
    .quad 0xad67f3983158269e
    .quad 0x4e44508913a4856c
    .quad 0x4e24f0ebd65a0c5c
    .quad 0xb8231dd9b2d54993
    .quad 0xef73769225984e9d
    .quad 0xbe33f0c89144a041
    .quad 0xfdb49e376f9b3d7b
    .quad 0x967f6071b138702d
    .quad 0xe87c2d89beecd8c8
    .quad 0xe58537095c2e5ccb
    .quad 0xb3285af1acaf5ffb
__chaos_crc32_gfni_mbc:
    .quad 0x7302647c8a838391
    .quad 0x575494a3108cdf13
    .quad 0x82b31e6549a78136
    .quad 0x34760d0c2c721a1e
    .quad 0xc6ff8d8c1801f4b9
    .quad 0xdcef88bc79beedab
    .quad 0xda37edeedd2d17c1
    .quad 0x2270d48204e1091a
    .quad 0x2380b4fffeadcc98
    .quad 0x2792aff3e7bfd3a6
    .quad 0x6c035e8913c8a54b
    .quad 0x3c5ba168d0a87af4
    .quad 0x61041b660ba3475a
    .quad 0x3ca52133bbfcf945
    .quad 0x7928aabbad03062c
    .quad 0xe0e2112b74fffe0b
__chaos_crc32_k_zmm_to_xmm:
    .quad 0x000000003db1ecdc
    .quad 0x0000000174359406
    .quad 0x00000000f1da05aa
    .quad 0x000000015a546366
    .quad 0x00000001751997d0
    .quad 0x00000000ccaa009e
    .quad 0x0000000000000000
    .quad 0x0000000000000000
__chaos_crc32_k_zmm_plus16:
    .quad 0x0000000154442bd4
    .quad 0x00000001c6e41596
    .quad 0x000000003db1ecdc
    .quad 0x0000000174359406
    .quad 0x00000000f1da05aa
    .quad 0x000000015a546366
    .quad 0x00000001751997d0
    .quad 0x00000000ccaa009e
__chaos_crc32_k_zmm_plus32:
    .quad 0x0000000154442bd4
    .quad 0x00000001c6e41596
    .quad 0x0000000154442bd4
    .quad 0x00000001c6e41596
    .quad 0x00000000f1da05aa
    .quad 0x000000015a546366
    .quad 0x00000000f1da05aa
    .quad 0x000000015a546366
__chaos_crc32_shuf:
    .byte 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    .byte 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    .byte 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07
    .byte 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f
    .byte 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    .byte 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
.popsection
"#,
            $text_sec,
            "\n.balign 32\n.globl __chaos_crc32_pclmulqdq\n",
            $sym_meta_sse,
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
            $sym_end_sse,
            "\n.balign 32\n.globl __chaos_crc32_vpclmulqdq\n",
            $sym_meta_avx512,
            r#"
__chaos_crc32_vpclmulqdq:
    not edx
    vmovd xmm16, edx

    cmp rsi, 512
    jb 20f

    vmovdqu64 zmm0, zmmword ptr [rdi]
    vpxord zmm0, zmm0, zmm16
    vmovdqu64 zmm1, zmmword ptr [rdi + 64]
    vmovdqu64 zmm2, zmmword ptr [rdi + 128]
    vmovdqu64 zmm3, zmmword ptr [rdi + 192]
    vmovdqu64 zmm4, zmmword ptr [rdi + 256]
    vmovdqu64 zmm5, zmmword ptr [rdi + 320]
    vmovdqu64 zmm6, zmmword ptr [rdi + 384]
    vmovdqu64 zmm7, zmmword ptr [rdi + 448]
    add rdi, 512
    sub rsi, 512

    vbroadcasti32x4 zmm8, xmmword ptr [rip + __chaos_crc32_k512]
    cmp rsi, 512
    jb 22f

.balign 64
21:
    vpclmulqdq zmm16, zmm0, zmm8, 0x00
    vpclmulqdq zmm0,  zmm0, zmm8, 0x11
    vpternlogd zmm0,  zmm16, zmmword ptr [rdi], 0x96

    vpclmulqdq zmm17, zmm1, zmm8, 0x00
    vpclmulqdq zmm1,  zmm1, zmm8, 0x11
    vpternlogd zmm1,  zmm17, zmmword ptr [rdi + 64], 0x96

    vpclmulqdq zmm18, zmm2, zmm8, 0x00
    vpclmulqdq zmm2,  zmm2, zmm8, 0x11
    vpternlogd zmm2,  zmm18, zmmword ptr [rdi + 128], 0x96

    vpclmulqdq zmm19, zmm3, zmm8, 0x00
    vpclmulqdq zmm3,  zmm3, zmm8, 0x11
    vpternlogd zmm3,  zmm19, zmmword ptr [rdi + 192], 0x96

    vpclmulqdq zmm20, zmm4, zmm8, 0x00
    vpclmulqdq zmm4,  zmm4, zmm8, 0x11
    vpternlogd zmm4,  zmm20, zmmword ptr [rdi + 256], 0x96

    vpclmulqdq zmm21, zmm5, zmm8, 0x00
    vpclmulqdq zmm5,  zmm5, zmm8, 0x11
    vpternlogd zmm5,  zmm21, zmmword ptr [rdi + 320], 0x96

    vpclmulqdq zmm22, zmm6, zmm8, 0x00
    vpclmulqdq zmm6,  zmm6, zmm8, 0x11
    vpternlogd zmm6,  zmm22, zmmword ptr [rdi + 384], 0x96

    vpclmulqdq zmm23, zmm7, zmm8, 0x00
    vpclmulqdq zmm7,  zmm7, zmm8, 0x11
    vpternlogd zmm7,  zmm23, zmmword ptr [rdi + 448], 0x96

    add rdi, 512
    sub rsi, 512
    cmp rsi, 512
    jae 21b

22:
    cmp rsi, 256
    jb 25f

    // Parallel k512(zmm0..3) ^ [rdi..+256] and k256(zmm4..7) -> zmm0..3
    vpclmulqdq zmm16, zmm0, zmm8, 0x00
    vpclmulqdq zmm0,  zmm0, zmm8, 0x11
    vpternlogd zmm0,  zmm16, zmmword ptr [rdi], 0x96

    vpclmulqdq zmm17, zmm1, zmm8, 0x00
    vpclmulqdq zmm1,  zmm1, zmm8, 0x11
    vpternlogd zmm1,  zmm17, zmmword ptr [rdi + 64], 0x96

    vpclmulqdq zmm18, zmm2, zmm8, 0x00
    vpclmulqdq zmm2,  zmm2, zmm8, 0x11
    vpternlogd zmm2,  zmm18, zmmword ptr [rdi + 128], 0x96

    vpclmulqdq zmm19, zmm3, zmm8, 0x00
    vpclmulqdq zmm3,  zmm3, zmm8, 0x11
    vpternlogd zmm3,  zmm19, zmmword ptr [rdi + 192], 0x96

    vbroadcasti32x4 zmm8, xmmword ptr [rip + __chaos_crc32_k256]
    vpclmulqdq zmm20, zmm4, zmm8, 0x00
    vpclmulqdq zmm4,  zmm4, zmm8, 0x11
    vpternlogd zmm0,  zmm4, zmm20, 0x96

    vpclmulqdq zmm21, zmm5, zmm8, 0x00
    vpclmulqdq zmm5,  zmm5, zmm8, 0x11
    vpternlogd zmm1,  zmm5, zmm21, 0x96

    vpclmulqdq zmm22, zmm6, zmm8, 0x00
    vpclmulqdq zmm6,  zmm6, zmm8, 0x11
    vpternlogd zmm2,  zmm6, zmm22, 0x96

    vpclmulqdq zmm23, zmm7, zmm8, 0x00
    vpclmulqdq zmm7,  zmm7, zmm8, 0x11
    vpternlogd zmm3,  zmm7, zmm23, 0x96

    add rdi, 256
    sub rsi, 256
    jmp 12f

25:
    vbroadcasti32x4 zmm8, xmmword ptr [rip + __chaos_crc32_k256]
    vpclmulqdq zmm16, zmm0, zmm8, 0x00
    vpclmulqdq zmm0,  zmm0, zmm8, 0x11
    vpternlogd zmm0,  zmm16, zmm4, 0x96

    vpclmulqdq zmm17, zmm1, zmm8, 0x00
    vpclmulqdq zmm1,  zmm1, zmm8, 0x11
    vpternlogd zmm1,  zmm17, zmm5, 0x96

    vpclmulqdq zmm18, zmm2, zmm8, 0x00
    vpclmulqdq zmm2,  zmm2, zmm8, 0x11
    vpternlogd zmm2,  zmm18, zmm6, 0x96

    vpclmulqdq zmm19, zmm3, zmm8, 0x00
    vpclmulqdq zmm3,  zmm3, zmm8, 0x11
    vpternlogd zmm3,  zmm19, zmm7, 0x96
    jmp 12f

20:
    cmp rsi, 256
    jb 13f

    vmovdqu64 zmm0, zmmword ptr [rdi]
    vpxord zmm0, zmm0, zmm16
    vmovdqu64 zmm1, zmmword ptr [rdi + 64]
    vmovdqu64 zmm2, zmmword ptr [rdi + 128]
    vmovdqu64 zmm3, zmmword ptr [rdi + 192]
    add rdi, 256
    sub rsi, 256

12:
    vbroadcasti32x4 zmm8, xmmword ptr [rip + __chaos_crc32_k192]
    vbroadcasti32x4 zmm9, xmmword ptr [rip + __chaos_crc32_k128]
    vbroadcasti32x4 zmm10, xmmword ptr [rip + __chaos_crc32_k1k2]

    vpclmulqdq zmm4, zmm0, zmm8, 0x00
    vpclmulqdq zmm0, zmm0, zmm8, 0x11
    vpclmulqdq zmm5, zmm1, zmm9, 0x00
    vpclmulqdq zmm1, zmm1, zmm9, 0x11
    vpclmulqdq zmm6, zmm2, zmm10, 0x00
    vpclmulqdq zmm2, zmm2, zmm10, 0x11

    vpternlogd zmm0, zmm4, zmm3, 0x96
    vpternlogd zmm1, zmm5, zmm2, 0x96
    vpternlogd zmm0, zmm1, zmm6, 0x96
    jmp 14f

13:
    vmovdqu64 zmm0, zmmword ptr [rdi]
    vpxord zmm0, zmm0, zmm16
    add rdi, 64
    sub rsi, 64
    cmp rsi, 64
    jb 16f
    vbroadcasti32x4 zmm10, xmmword ptr [rip + __chaos_crc32_k1k2]
    jmp 15f

14:
.L_vpclmul_tail64:
    cmp rsi, 64
    jb 16f
.balign 16
15:
    vpclmulqdq zmm4, zmm0, zmm10, 0x00
    vpclmulqdq zmm0, zmm0, zmm10, 0x11
    vpternlogd zmm0, zmm4, zmmword ptr [rdi], 0x96
    add rdi, 64
    sub rsi, 64
    cmp rsi, 64
    jae 15b

16:
    vmovdqa xmm8, xmmword ptr [rip + __chaos_crc32_k3k4]
    cmp rsi, 32
    jae 25f
    cmp rsi, 16
    jb 24f

    // 16 <= rsi <= 31: parallel zmm0 (64B) -> xmm0 (16B) ^ [rdi..+16]
    vmovdqu64 zmm9, zmmword ptr [rip + __chaos_crc32_k_zmm_plus16]
    vpclmulqdq zmm4, zmm0, zmm9, 0x00
    vpclmulqdq zmm5, zmm0, zmm9, 0x11
    vpxord zmm4, zmm4, zmm5
    vextracti64x4 ymm5, zmm4, 1
    vpxord ymm4, ymm4, ymm5
    vextracti128 xmm0, ymm4, 1
    vpternlogd xmm0, xmm4, xmmword ptr [rdi], 0x96
    add rdi, 16
    sub rsi, 16
    jmp 18f

25:
    // 32 <= rsi <= 63: parallel zmm0 (64B) -> ymm4 (32B) ^ [rdi..+32] (zero serial 16B loop)
    vmovdqu64 zmm9, zmmword ptr [rip + __chaos_crc32_k_zmm_plus32]
    vpclmulqdq zmm4, zmm0, zmm9, 0x00
    vpclmulqdq zmm5, zmm0, zmm9, 0x11
    vpxord zmm4, zmm4, zmm5
    vextracti64x4 ymm5, zmm4, 1
    vpternlogd ymm4, ymm5, ymmword ptr [rdi], 0x96
    add rdi, 32
    sub rsi, 32
    cmp rsi, 16
    jb 26f

    // 48 <= orig_rsi <= 63: parallel ymm4 (32B) -> xmm0 (16B) ^ [rdi..+16]
    vmovdqu ymm9, ymmword ptr [rip + __chaos_crc32_k_zmm_plus16 + 32]
    vpclmulqdq ymm5, ymm4, ymm9, 0x00
    vpclmulqdq ymm4, ymm4, ymm9, 0x11
    vpxor ymm4, ymm4, ymm5
    vextracti128 xmm0, ymm4, 1
    vpternlogd xmm0, xmm4, xmmword ptr [rdi], 0x96
    add rdi, 16
    sub rsi, 16
    jmp 18f

26:
    // 32 <= orig_rsi <= 47: fold ymm4 lane0 by k16 (xmm8) into lane1 -> xmm0
    vextracti128 xmm5, ymm4, 1
    vpclmulqdq xmm0, xmm4, xmm8, 0x00
    vpclmulqdq xmm4, xmm4, xmm8, 0x11
    vpternlogd xmm0, xmm4, xmm5, 0x96
    jmp 18f

24:
    vmovdqu64 zmm9, zmmword ptr [rip + __chaos_crc32_k_zmm_to_xmm]
    vpclmulqdq zmm4, zmm0, zmm9, 0x00
    vpclmulqdq zmm5, zmm0, zmm9, 0x11
    vpxord zmm4, zmm4, zmm5
    vextracti64x4 ymm5, zmm4, 1
    vpxord ymm4, ymm4, ymm5
    vextracti128 xmm5, ymm4, 1
    vextracti32x4 xmm0, zmm0, 3
    vpternlogd xmm0, xmm4, xmm5, 0x96

18:
    test rsi, rsi
    jz 19f

    vmovdqu xmm1, xmmword ptr [rdi + rsi - 16]
    lea rax, [rip + __chaos_crc32_shuf]
    add rax, rsi
    vmovdqu xmm3, xmmword ptr [rax]
    vpshufb xmm2, xmm0, xmmword ptr [rax + 16]
    vpshufb xmm0, xmm0, xmm3
    vpblendvb xmm2, xmm1, xmm2, xmm3
    cmp rsi, 8
    ja 28f
    vpclmulqdq xmm0, xmm0, xmm8, 0x11
    vpxor xmm0, xmm0, xmm2
    jmp 19f
28:
    vpclmulqdq xmm4, xmm0, xmm8, 0x00
    vpclmulqdq xmm0, xmm0, xmm8, 0x11
    vpternlogd xmm0, xmm4, xmm2, 0x96

19:
    vpclmulqdq xmm4, xmm0, xmm8, 0x10
    vpsrldq xmm0, xmm0, 8
    vpxor xmm0, xmm0, xmm4

    vmovdqa xmm7, xmmword ptr [rip + __chaos_crc32_polymu64]
    vpclmulqdq xmm4, xmm0, xmm7, 0x00
    vpclmulqdq xmm4, xmm4, xmm7, 0x10
    vpxor xmm0, xmm0, xmm4

    vpextrd eax, xmm0, 2
    not eax
    vzeroupper
    ret
"#,
            $sym_end_avx512,
            "\n.balign 32\n.globl __chaos_crc32_vpclmul_gfni\n",
            $sym_meta_gfni,
            r#"
// Compact zero-multiply sparse 4-term fold (D=5879, max_cp=2, ZERO 3-copy!)
// fused with All-Register 2-Step Companion GFNI (384B/iter, 8 M_384 mats in zmm16..23)
// + 4-ZMM VPCLMULQDQ (256B/iter, zmm0..3, k256 in zmm8).
// d1=2919, d2=5587, d3=5879; start=64, K=2880 -> p0=2944 (64B-aligned!), V_len=6016, chunk=8960.
.macro sp1 dst, pv, p1, off
    vmovdqu64 \dst, zmmword ptr [\pv + \off]
    vpxord \dst, \dst, zmmword ptr [\p1 + \off]
.endm

.macro sp2 dst, tmp, pv, p1, p2, off
    vmovdqu64 \dst, zmmword ptr [\p1 + \off]
    vmovdqu64 \tmp, zmmword ptr [\p2 + \off]
    vpternlogd \dst, \tmp, zmmword ptr [\pv + \off], 0x96
.endm

.macro gfni_chain_clmul1 s0,s1,s2,s3, acc
    vgf2p8affineqb zmm4, \s0, zmm16, 0
    vgf2p8affineqb zmm5, \s1, zmm17, 0
    vpclmulqdq zmm9, \acc, zmm8, 0x00
    vpternlogd \s2, zmm4, zmm5, 0x96

    vgf2p8affineqb zmm4, \s0, zmm18, 0
    vgf2p8affineqb zmm5, \s1, zmm19, 0
    vpclmulqdq \acc, \acc, zmm8, 0x11
    vpternlogd \s3, zmm4, zmm5, 0x96

    vgf2p8affineqb zmm4, \s0, zmm22, 0
    vgf2p8affineqb \s0,  \s0, zmm20, 0
    vpternlogd \acc, zmm9, zmm10, 0x96
    vgf2p8affineqb zmm5, \s1, zmm21, 0
    vgf2p8affineqb \s1,  \s1, zmm23, 0
    vpternlogd \s0, zmm5, zmm6, 0x96
    vpternlogd \s1, zmm4, zmm7, 0x96
.endm

.macro gfni_chain_clmul2 s0,s1,s2,s3, accA, accB
    vgf2p8affineqb zmm4, \s0, zmm16, 0
    vgf2p8affineqb zmm5, \s1, zmm17, 0
    vpclmulqdq zmm9, \accA, zmm8, 0x00
    vpternlogd \s2, zmm4, zmm5, 0x96

    vgf2p8affineqb zmm4, \s0, zmm18, 0
    vgf2p8affineqb zmm5, \s1, zmm19, 0
    vpclmulqdq \accA, \accA, zmm8, 0x11
    vpternlogd \s3, zmm4, zmm5, 0x96
    vpternlogd \accA, zmm9, zmm10, 0x96

    vgf2p8affineqb zmm4, \s0, zmm22, 0
    vgf2p8affineqb \s0,  \s0, zmm20, 0
    vpclmulqdq zmm9, \accB, zmm8, 0x00
    vgf2p8affineqb zmm5, \s1, zmm21, 0
    vgf2p8affineqb \s1,  \s1, zmm23, 0
    vpclmulqdq \accB, \accB, zmm8, 0x11
    vpternlogd \s0, zmm5, zmm6, 0x96
    vpternlogd \s1, zmm4, zmm7, 0x96
    vpternlogd \accB, zmm9, zmm11, 0x96
.endm

__chaos_crc32_vpclmul_gfni:
    cmp rsi, 8959
    jb __chaos_crc32_vpclmulqdq

    not edx
    vmovd xmm2, edx
    lea r11, [rip + __chaos_crc32_zmm_mask]

    // Peel m = (-rdi) & 31 bytes so rdi is 32B-aligned -> rax (+2912) & rdx (+6368) have 0 split loads!
    mov eax, edi
    neg eax
    and eax, 31
    jz .L_sp5879_aligned

    vmovdqa xmm8, xmmword ptr [rip + __chaos_crc32_k3k4]
    vmovdqu xmm0, xmmword ptr [rdi]
    vpxor   xmm0, xmm0, xmm2
    lea rcx, [rip + __chaos_crc32_shuf]
    cmp eax, 16
    ja .L_peel_gt16

    vpshufb xmm0, xmm0, xmmword ptr [rcx + rax]
    vpshufb xmm2, xmm2, xmmword ptr [rcx + rax + 16]
    vpclmulqdq xmm1, xmm0, xmm8, 0x00
    vpclmulqdq xmm0, xmm0, xmm8, 0x11
    add rdi, rax
    sub rsi, rax
    vpternlogd xmm0, xmm1, xmm2, 0x96
    vpxord zmm0, zmm0, zmmword ptr [rdi]
    jmp .L_sp5879_gfni_chunk

.L_peel_gt16:
    lea r8d, [rax - 16]
    vpshufb xmm0, xmm0, xmmword ptr [rcx + r8]
    vpshufb xmm2, xmm2, xmmword ptr [rcx + r8 + 16]
    vpclmulqdq xmm1, xmm0, xmm8, 0x00
    vpclmulqdq xmm0, xmm0, xmm8, 0x11
    vpternlogd xmm0, xmm1, xmm2, 0x96
    vpxor xmm0, xmm0, xmmword ptr [rdi + r8]
    vpclmulqdq xmm1, xmm0, xmm8, 0x00
    vpclmulqdq xmm0, xmm0, xmm8, 0x11
    add rdi, rax
    sub rsi, rax
    vpxor  xmm0, xmm0, xmm1
    vpxord zmm0, zmm0, zmmword ptr [rdi]
    jmp .L_sp5879_gfni_chunk

.L_sp5879_aligned:
    vmovdqu64 zmm0, zmmword ptr [rdi]
    vpxord zmm0, zmm0, zmm2

.L_sp5879_gfni_chunk:
    lea rax, [rdi + 2912]
    lea r8,  [rdi - 7]
    lea rdx, [rdi + 6368]
    lea r9,  [rdi + 781]
    lea r10, [rdi + 489]

    // Broadcast M_384 (8 matrices) into zmm16..zmm23
    lea rcx, [rip + __chaos_crc32_gfni_m384]
    vpbroadcastq zmm16, qword ptr [rcx + 0]
    vpbroadcastq zmm17, qword ptr [rcx + 8]
    vpbroadcastq zmm18, qword ptr [rcx + 16]
    vpbroadcastq zmm19, qword ptr [rcx + 24]
    vpbroadcastq zmm20, qword ptr [rcx + 32]
    vpbroadcastq zmm21, qword ptr [rcx + 40]
    vpbroadcastq zmm22, qword ptr [rcx + 48]
    vpbroadcastq zmm23, qword ptr [rcx + 56]

    // GFNI Init V[0..768): V[0] is 0-copy (k2912(zmm0) ^ [rax]); V[64] is Copy1 & keep_last 57 [+57]; V[128..704] pure 1-copy
    vbroadcasti32x4 zmm9, xmmword ptr [rip + __chaos_crc32_k2912]
    vbroadcasti32x4 zmm8, xmmword ptr [rip + __chaos_crc32_k256]
    vpclmulqdq zmm4,  zmm0, zmm9, 0x00
    vpclmulqdq zmm12, zmm0, zmm9, 0x11
    vpternlogd zmm12, zmm4, zmmword ptr [rax], 0x96

    vmovdqu64 zmm13, zmmword ptr [r8 + 64]
    vpandq    zmm13, zmm13, zmmword ptr [r11 + 57]
    vpxord    zmm13, zmm13, zmmword ptr [rax + 64]
    sp1 zmm24, rax, r8, 128
    sp1 zmm25, rax, r8, 192
    sp1 zmm28, rax, r8, 256
    sp1 zmm29, rax, r8, 320
    sp1 zmm14, rax, r8, 384
    sp1 zmm15, rax, r8, 448
    sp1 zmm26, rax, r8, 512
    sp1 zmm27, rax, r8, 576
    sp1 zmm30, rax, r8, 640
    sp1 zmm31, rax, r8, 704

    // CLMUL Init V[3456..3712) (2-copy r9, r10)
    sp2 zmm0, zmm4, rdx, r9, r10, 0
    sp2 zmm1, zmm5, rdx, r9, r10, 64
    sp2 zmm2, zmm4, rdx, r9, r10, 128
    sp2 zmm3, zmm5, rdx, r9, r10, 192

    add rax, 768
    add r8,  768
    add rdx, 256
    add r9,  256
    add r10, 256

    // Compact 2-phase loop (5 iters: 0,1,2,3,4 — exits right after Phase 0 of trip 3 = Iter 4!):
    // GFNI V[768..2688) (100% pure 1cp r8!) || CLMUL V[3712..4992) (100% pure 2cp r9,r10!)
    mov ecx, 3
.balign 32
40:
    // Phase 0 (Iters 0, 2, 4)
    sp1 zmm6,  rax, r8, 0
    sp1 zmm7,  rax, r8, 64
    sp2 zmm10, zmm4, rdx, r9, r10, 0
    gfni_chain_clmul1 zmm12,zmm13,zmm14,zmm15, zmm0

    sp1 zmm6,  rax, r8, 128
    sp1 zmm7,  rax, r8, 192
    sp2 zmm10, zmm4, rdx, r9, r10, 64
    sp2 zmm11, zmm5, rdx, r9, r10, 128
    gfni_chain_clmul2 zmm24,zmm25,zmm26,zmm27, zmm1, zmm2

    sp1 zmm6,  rax, r8, 256
    sp1 zmm7,  rax, r8, 320
    sp2 zmm10, zmm4, rdx, r9, r10, 192
    gfni_chain_clmul1 zmm28,zmm29,zmm30,zmm31, zmm3

    dec ecx
    jz 41f

    // Phase 1 (Iters 1, 3)
    sp1 zmm6,  rax, r8, 384
    sp1 zmm7,  rax, r8, 448
    sp2 zmm10, zmm4, rdx, r9, r10, 256
    gfni_chain_clmul1 zmm14,zmm15,zmm12,zmm13, zmm0

    sp1 zmm6,  rax, r8, 512
    sp1 zmm7,  rax, r8, 576
    sp2 zmm10, zmm4, rdx, r9, r10, 320
    sp2 zmm11, zmm5, rdx, r9, r10, 384
    gfni_chain_clmul2 zmm26,zmm27,zmm24,zmm25, zmm1, zmm2

    sp1 zmm6,  rax, r8, 640
    sp1 zmm7,  rax, r8, 704
    sp2 zmm10, zmm4, rdx, r9, r10, 448
    gfni_chain_clmul1 zmm30,zmm31,zmm28,zmm29, zmm3

    add rax, 768
    add r8,  768
    add rdx, 512
    add r9,  512
    add r10, 512
    jmp 40b

41:
    // Now rax=V[2304], r8=C1[2304], rdx=V[4736], r9=C2[4736], r10=C3[4736].
    // For V_GFNI = 2304 + off: Copy2 is [r9 - 2432 + off], Copy3 is [r10 - 2432 + off].

    // === Iter 5 (Phase 1): GFNI V[2688..3072) (2cp transitions, ZERO 3-copy!) || CLMUL V[4992..5248) (2cp) ===
    // V=2688 (+384): Copy1 + (Copy2 & keep_last 13 [+13])
    vmovdqu64  zmm6, zmmword ptr [r9 - 2048]
    vpandq     zmm6, zmm6, zmmword ptr [r11 + 13]
    vmovdqu64  zmm4, zmmword ptr [r8 + 384]
    vpternlogd zmm6, zmm4, zmmword ptr [rax + 384], 0x96
    vmovdqu64  zmm7, zmmword ptr [r8 + 448]
    vmovdqu64  zmm5, zmmword ptr [r9 - 1984]
    vpternlogd zmm7, zmm5, zmmword ptr [rax + 448], 0x96
    sp2 zmm10, zmm4, rdx, r9, r10, 256
    gfni_chain_clmul1 zmm14,zmm15,zmm12,zmm13, zmm0

    vmovdqu64  zmm6, zmmword ptr [r8 + 512]
    vmovdqu64  zmm4, zmmword ptr [r9 - 1920]
    vpternlogd zmm6, zmm4, zmmword ptr [rax + 512], 0x96
    // V=2880 (+576): (Copy1 & keep_first 39 [+89]) + Copy2
    vmovdqu64  zmm7, zmmword ptr [r8 + 576]
    vpandq     zmm7, zmm7, zmmword ptr [r11 + 89]
    vmovdqu64  zmm5, zmmword ptr [r9 - 1856]
    vpternlogd zmm7, zmm5, zmmword ptr [rax + 576], 0x96
    sp2 zmm10, zmm4, rdx, r9, r10, 320
    sp2 zmm11, zmm5, rdx, r9, r10, 384
    gfni_chain_clmul2 zmm26,zmm27,zmm24,zmm25, zmm1, zmm2

    // V=2944 (+640): Copy2 ONLY (1-copy!)
    vmovdqu64  zmm6, zmmword ptr [rax + 640]
    vpxord     zmm6, zmm6, zmmword ptr [r9 - 1792]
    // V=3008 (+704): Copy2 + (Copy3 & keep_last 41 [+41])
    vmovdqu64  zmm7, zmmword ptr [r10 - 1728]
    vpandq     zmm7, zmm7, zmmword ptr [r11 + 41]
    vmovdqu64  zmm5, zmmword ptr [r9 - 1728]
    vpternlogd zmm7, zmm5, zmmword ptr [rax + 704], 0x96
    sp2 zmm10, zmm4, rdx, r9, r10, 448
    gfni_chain_clmul1 zmm30,zmm31,zmm28,zmm29, zmm3

    // === Iter 6 (Phase 0): GFNI V[3072..3456) (2cp r9,r10) || CLMUL V[5248..5504) (2cp r9,r10) ===
    vmovdqu64  zmm6, zmmword ptr [r9 - 1664]
    vmovdqu64  zmm4, zmmword ptr [r10 - 1664]
    vpternlogd zmm6, zmm4, zmmword ptr [rax + 768], 0x96
    vmovdqu64  zmm7, zmmword ptr [r9 - 1600]
    vmovdqu64  zmm5, zmmword ptr [r10 - 1600]
    vpternlogd zmm7, zmm5, zmmword ptr [rax + 832], 0x96
    sp2 zmm10, zmm4, rdx, r9, r10, 512
    gfni_chain_clmul1 zmm12,zmm13,zmm14,zmm15, zmm0

    vmovdqu64  zmm6, zmmword ptr [r9 - 1536]
    vmovdqu64  zmm4, zmmword ptr [r10 - 1536]
    vpternlogd zmm6, zmm4, zmmword ptr [rax + 896], 0x96
    vmovdqu64  zmm7, zmmword ptr [r9 - 1472]
    vmovdqu64  zmm5, zmmword ptr [r10 - 1472]
    vpternlogd zmm7, zmm5, zmmword ptr [rax + 960], 0x96
    sp2 zmm10, zmm4, rdx, r9, r10, 576
    sp2 zmm11, zmm5, rdx, r9, r10, 640
    gfni_chain_clmul2 zmm24,zmm25,zmm26,zmm27, zmm1, zmm2

    vmovdqu64  zmm6, zmmword ptr [r9 - 1408]
    vmovdqu64  zmm4, zmmword ptr [r10 - 1408]
    vpternlogd zmm6, zmm4, zmmword ptr [rax + 1024], 0x96
    vmovdqu64  zmm7, zmmword ptr [r9 - 1344]
    vmovdqu64  zmm5, zmmword ptr [r10 - 1344]
    vpternlogd zmm7, zmm5, zmmword ptr [rax + 1088], 0x96
    sp2 zmm10, zmm4, rdx, r9, r10, 704
    gfni_chain_clmul1 zmm28,zmm29,zmm30,zmm31, zmm3

    // === Stage 3a (Fused!): CLMUL V[5504..6016) (8 ZMM) + C:4->1 (22 clmul) || GFNI M_AC+M_BC (32 gf2) ===
    lea rcx, [rip + __chaos_crc32_gfni_mac]

    // M_AC Row 0 || V[5504] (2cp)
    sp2 zmm10, zmm4, rdx, r9, r10, 768
    vgf2p8affineqb zmm16, zmm14, qword ptr [rcx + 0]{{1to8}}, 0
    vgf2p8affineqb zmm17, zmm15, qword ptr [rcx + 8]{{1to8}}, 0
    vpclmulqdq zmm9, zmm0, zmm8, 0x00
    vgf2p8affineqb zmm18, zmm12, qword ptr [rcx + 16]{{1to8}}, 0
    vgf2p8affineqb zmm19, zmm13, qword ptr [rcx + 24]{{1to8}}, 0
    vpclmulqdq zmm0, zmm0, zmm8, 0x11
    vpternlogd zmm30, zmm16, zmm17, 0x96
    vpternlogd zmm30, zmm18, zmm19, 0x96
    vpternlogd zmm0,  zmm9,  zmm10, 0x96

    // M_AC Row 1 || V[5568]: (Copy2 & keep_first 19 [+109]) + Copy3
    vmovdqu64  zmm10, zmmword ptr [r9 + 832]
    vpandq     zmm10, zmm10, zmmword ptr [r11 + 109]
    vmovdqu64  zmm4,  zmmword ptr [r10 + 832]
    vpternlogd zmm10, zmm4, zmmword ptr [rdx + 832], 0x96
    vgf2p8affineqb zmm16, zmm14, qword ptr [rcx + 32]{{1to8}}, 0
    vgf2p8affineqb zmm17, zmm15, qword ptr [rcx + 40]{{1to8}}, 0
    vpclmulqdq zmm9, zmm1, zmm8, 0x00
    vgf2p8affineqb zmm18, zmm12, qword ptr [rcx + 48]{{1to8}}, 0
    vgf2p8affineqb zmm19, zmm13, qword ptr [rcx + 56]{{1to8}}, 0
    vpclmulqdq zmm1, zmm1, zmm8, 0x11
    vpternlogd zmm31, zmm16, zmm17, 0x96
    vpternlogd zmm31, zmm18, zmm19, 0x96
    vpternlogd zmm1,  zmm9,  zmm10, 0x96

    // M_AC Row 2 || V[5632] (1cp r10)
    sp1 zmm10, rdx, r10, 896
    vgf2p8affineqb zmm16, zmm14, qword ptr [rcx + 64]{{1to8}}, 0
    vgf2p8affineqb zmm17, zmm15, qword ptr [rcx + 72]{{1to8}}, 0
    vpclmulqdq zmm9, zmm2, zmm8, 0x00
    vgf2p8affineqb zmm18, zmm12, qword ptr [rcx + 80]{{1to8}}, 0
    vgf2p8affineqb zmm19, zmm13, qword ptr [rcx + 88]{{1to8}}, 0
    vpclmulqdq zmm2, zmm2, zmm8, 0x11
    vpternlogd zmm28, zmm16, zmm17, 0x96
    vpternlogd zmm28, zmm18, zmm19, 0x96
    vpternlogd zmm2,  zmm9,  zmm10, 0x96

    // M_AC Row 3 || V[5696] (1cp r10)
    sp1 zmm10, rdx, r10, 960
    vgf2p8affineqb zmm16, zmm14, qword ptr [rcx + 96]{{1to8}}, 0
    vgf2p8affineqb zmm17, zmm15, qword ptr [rcx + 104]{{1to8}}, 0
    vpclmulqdq zmm9, zmm3, zmm8, 0x00
    vgf2p8affineqb zmm18, zmm12, qword ptr [rcx + 112]{{1to8}}, 0
    vgf2p8affineqb zmm19, zmm13, qword ptr [rcx + 120]{{1to8}}, 0
    vpclmulqdq zmm3, zmm3, zmm8, 0x11
    vpternlogd zmm29, zmm16, zmm17, 0x96
    vpternlogd zmm29, zmm18, zmm19, 0x96
    vpternlogd zmm3,  zmm9,  zmm10, 0x96

    // M_BC Row 0 || V[5760] (1cp r10) + V[5824] (Copy3 & keep_first 55 [+73])
    sp1 zmm10, rdx, r10, 1024
    vmovdqu64 zmm11, zmmword ptr [r10 + 1088]
    vpandq    zmm11, zmm11, zmmword ptr [r11 + 73]
    vpxord    zmm11, zmm11, zmmword ptr [rdx + 1088]
    vgf2p8affineqb zmm16, zmm26, qword ptr [rcx + 128]{{1to8}}, 0
    vgf2p8affineqb zmm17, zmm27, qword ptr [rcx + 136]{{1to8}}, 0
    vpclmulqdq zmm9, zmm0, zmm8, 0x00
    vpclmulqdq zmm0, zmm0, zmm8, 0x11
    vgf2p8affineqb zmm18, zmm24, qword ptr [rcx + 144]{{1to8}}, 0
    vgf2p8affineqb zmm19, zmm25, qword ptr [rcx + 152]{{1to8}}, 0
    vpternlogd zmm0,  zmm9,  zmm10, 0x96
    vpclmulqdq zmm9, zmm1, zmm8, 0x00
    vpclmulqdq zmm1, zmm1, zmm8, 0x11
    vpternlogd zmm30, zmm16, zmm17, 0x96
    vpternlogd zmm30, zmm18, zmm19, 0x96
    vpternlogd zmm1,  zmm9,  zmm11, 0x96

    // M_BC Row 1 || V[5888] (0cp) + V[5952] (0cp)
    vgf2p8affineqb zmm16, zmm26, qword ptr [rcx + 160]{{1to8}}, 0
    vgf2p8affineqb zmm17, zmm27, qword ptr [rcx + 168]{{1to8}}, 0
    vpclmulqdq zmm9, zmm2, zmm8, 0x00
    vpclmulqdq zmm2, zmm2, zmm8, 0x11
    vgf2p8affineqb zmm18, zmm24, qword ptr [rcx + 176]{{1to8}}, 0
    vgf2p8affineqb zmm19, zmm25, qword ptr [rcx + 184]{{1to8}}, 0
    vpternlogd zmm2,  zmm9,  zmmword ptr [rdx + 1152], 0x96
    vpclmulqdq zmm9, zmm3, zmm8, 0x00
    vpclmulqdq zmm3, zmm3, zmm8, 0x11
    vpternlogd zmm31, zmm16, zmm17, 0x96
    vpternlogd zmm31, zmm18, zmm19, 0x96
    vpternlogd zmm3,  zmm9,  zmmword ptr [rdx + 1216], 0x96

    // M_BC Row 2 + 3 || C:4->1 (k192(zmm0), k128(zmm1), k1k2(zmm2) -> zmm3)
    vbroadcasti32x4 zmm8,  xmmword ptr [rip + __chaos_crc32_k192]
    vbroadcasti32x4 zmm9,  xmmword ptr [rip + __chaos_crc32_k128]
    vbroadcasti32x4 zmm10, xmmword ptr [rip + __chaos_crc32_k1k2]

    vgf2p8affineqb zmm16, zmm26, qword ptr [rcx + 192]{{1to8}}, 0
    vgf2p8affineqb zmm17, zmm27, qword ptr [rcx + 200]{{1to8}}, 0
    vpclmulqdq zmm4, zmm0, zmm8, 0x00
    vpclmulqdq zmm0, zmm0, zmm8, 0x11
    vgf2p8affineqb zmm18, zmm24, qword ptr [rcx + 208]{{1to8}}, 0
    vgf2p8affineqb zmm19, zmm25, qword ptr [rcx + 216]{{1to8}}, 0
    vpclmulqdq zmm5, zmm1, zmm9, 0x00
    vpclmulqdq zmm1, zmm1, zmm9, 0x11
    vpternlogd zmm28, zmm16, zmm17, 0x96
    vpternlogd zmm28, zmm18, zmm19, 0x96

    // M_BC Row 3 || k1k2(zmm2) + k3008(zmm30) overlapped!
    vbroadcasti32x4 zmm8, xmmword ptr [rip + __chaos_crc32_k3008]
    vgf2p8affineqb zmm16, zmm26, qword ptr [rcx + 224]{{1to8}}, 0
    vgf2p8affineqb zmm17, zmm27, qword ptr [rcx + 232]{{1to8}}, 0
    vpclmulqdq zmm6, zmm2,  zmm10, 0x00
    vpclmulqdq zmm2, zmm2,  zmm10, 0x11
    vgf2p8affineqb zmm18, zmm24, qword ptr [rcx + 240]{{1to8}}, 0
    vgf2p8affineqb zmm19, zmm25, qword ptr [rcx + 248]{{1to8}}, 0
    vpclmulqdq zmm7,  zmm30, zmm8, 0x00
    vpclmulqdq zmm30, zmm30, zmm8, 0x11
    vpternlogd zmm29, zmm16, zmm17, 0x96
    vpternlogd zmm29, zmm18, zmm19, 0x96

    vpternlogd zmm0, zmm4, zmm3, 0x96
    vpternlogd zmm1, zmm5, zmm2, 0x96
    vpternlogd zmm0, zmm1, zmm6, 0x96

    // === Stage 3b: Fold remaining G_C (zmm31=2944B, zmm28=2624B, zmm29=2560B) + zmm30 into zmm0 ===
    vbroadcasti32x4 zmm9,  xmmword ptr [rip + __chaos_crc32_k2944]
    vbroadcasti32x4 zmm11, xmmword ptr [rip + __chaos_crc32_k2624]
    vbroadcasti32x4 zmm12, xmmword ptr [rip + __chaos_crc32_k2560]

    vpclmulqdq zmm17, zmm31, zmm9,  0x00
    vpclmulqdq zmm31, zmm31, zmm9,  0x11
    vpclmulqdq zmm18, zmm28, zmm11, 0x00
    vpclmulqdq zmm28, zmm28, zmm11, 0x11
    vpclmulqdq zmm19, zmm29, zmm12, 0x00
    vpclmulqdq zmm29, zmm29, zmm12, 0x11

    vpternlogd zmm0,  zmm7,  zmm30, 0x96
    vpternlogd zmm31, zmm17, zmm18, 0x96
    vpternlogd zmm28, zmm19, zmm29, 0x96
    vpternlogd zmm0,  zmm31, zmm28, 0x96

    add rdi, 8928
    sub rsi, 8928
    cmp rsi, 8928
    jb .L_vpclmul_tail64

    // Multi-chunk continuation (>= 17856 B): fold zmm0 by 64B into next chunk's [rdi]
    vpclmulqdq zmm17, zmm0, zmm10, 0x00
    vpclmulqdq zmm0,  zmm0, zmm10, 0x11
    vpternlogd zmm0,  zmm17, zmmword ptr [rdi], 0x96
    jmp .L_sp5879_gfni_chunk
"#,
            $sym_end_gfni,
            "\n.popsection\n"
        ));
    };
}

#[cfg(all(target_arch = "x86_64", any(target_os = "uefi", target_os = "windows")))]
define_crc32_pclmulqdq_asm!(
    ".pushsection .rdata,\"dr\"\n",
    ".pushsection .text,\"xr\"\n",
    "",
    "",
    "",
    "",
    "",
    ""
);

#[cfg(all(target_arch = "x86_64", not(any(target_os = "uefi", target_os = "windows"))))]
define_crc32_pclmulqdq_asm!(
    ".pushsection .rodata\n",
    ".pushsection .text\n",
    ".hidden __chaos_crc32_pclmulqdq\n.type __chaos_crc32_pclmulqdq, @function\n",
    ".size __chaos_crc32_pclmulqdq, . - __chaos_crc32_pclmulqdq\n",
    ".hidden __chaos_crc32_vpclmulqdq\n.type __chaos_crc32_vpclmulqdq, @function\n",
    ".size __chaos_crc32_vpclmulqdq, . - __chaos_crc32_vpclmulqdq\n",
    ".hidden __chaos_crc32_vpclmul_gfni\n.type __chaos_crc32_vpclmul_gfni, @function\n",
    ".size __chaos_crc32_vpclmul_gfni, . - __chaos_crc32_vpclmul_gfni\n"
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

    fn crc32_mpeg2_reference(words: &[u32]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &w in words {
            for bit in (0..32).rev() {
                let xbit = (w >> bit) & 1;
                let c31 = (crc >> 31) & 1;
                crc <<= 1;
                if (c31 ^ xbit) != 0 {
                    crc ^= 0x04C1_1DB7;
                }
            }
        }
        crc
    }

    #[test]
    fn mpeg2_words_vectors_and_rbit_isomorphism_match() {
        let zero250 = [0u32; 250];
        let cases: &[(&[u32], u32)] = &[
            (&[], 0xFFFF_FFFF),
            (&[0], 0xC704_DD7B),
            (&[0x1234_5678, 0xDEAD_BEEF], 0xD92B_271B),
            (&zero250, 0xFE17_2F9F),
        ];

        for &(words, expected) in cases {
            assert_eq!(crc32_mpeg2_reference(words), expected);
            assert_eq!(crc32_mpeg2_words_portable(words), expected);
            assert_eq!(crc32_mpeg2_words(words), expected);

            // Verify bit-reversed IEEE CRC32 isomorphism used by AArch64 `rbit`+`crc32w`.
            let mut rcrc = 0xFFFF_FFFFu32;
            for &w in words {
                rcrc = !crc32_slice8(!rcrc, &w.reverse_bits().to_le_bytes());
            }
            assert_eq!(rcrc.reverse_bits(), expected);
        }

        // Verify 64-bit 2-word fused `rbit x; ror #32; crc32x` isomorphism across lengths 0..=255
        // and both 8-byte-aligned and 4-byte-aligned starts.
        let mut buf = [0u32; 257];
        let mut state = 0x1357_9BDF_2468_ACE0u64;
        for w in &mut buf {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *w = (state >> 32) as u32;
        }
        for start in [0usize, 1usize] {
            for len in 0..=255usize {
                let slice = &buf[start..start + len];
                let expected = crc32_mpeg2_words_portable(slice);
                assert_eq!(crc32_mpeg2_words(slice), expected, "start={start} len={len}");

                let mut rcrc = 0xFFFF_FFFFu32;
                let mut i = 0usize;
                if start == 1 && i < slice.len() {
                    rcrc = !crc32_slice8(!rcrc, &slice[i].reverse_bits().to_le_bytes());
                    i += 1;
                }
                while i + 2 <= slice.len() {
                    let pair = ((slice[i + 1] as u64) << 32) | (slice[i] as u64);
                    let fused = pair.reverse_bits().rotate_right(32);
                    rcrc = !crc32_slice8(!rcrc, &fused.to_le_bytes());
                    i += 2;
                }
                if i < slice.len() {
                    rcrc = !crc32_slice8(!rcrc, &slice[i].reverse_bits().to_le_bytes());
                }
                assert_eq!(
                    rcrc.reverse_bits(),
                    expected,
                    "fused isomorphism start={start} len={len}"
                );
            }
        }
        let _ = has_hw_pmull();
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

        for off in 0..32 {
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

        // Multi-chunk & non-zero initial tests across sparse 8960B boundary
        let mut big = [0u8; 20000];
        for (i, b) in big.iter_mut().enumerate() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (x >> 56) as u8 ^ (i as u8);
        }
        for &len in &[8959usize, 8960, 8979, 8980, 8981, 9000, 17960, 18000, 20000] {
            let expected = crc32_reference(&big[..len]);
            assert_eq!(crc32(&big[..len]), expected, "big len={len}");
            let partial = crc32(&big[..137]);
            assert_eq!(crc32_update(partial, &big[137..len]), expected, "big update len={len}");
        }
    }
}
