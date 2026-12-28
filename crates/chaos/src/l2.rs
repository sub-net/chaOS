//! Raw Layer-2 Ethernet fabric (`feature = "l2-fabric"`): zero-IP, zero-TCP
//! VirtIO-net 1.0 DMA frame transport using IEEE Local Experimental EtherType `0x88B5`.
//!
//! Designed for dedicated MikroTik hardware-switched L2 VLANs (MTU 9000 jumbo frames)
//! connecting `chaOS` unikernels across Proxmox VE hosts with zero L3 attack surface
//! and sub-50 us wire-speed replication / RPC.

use chaos_dma::DmaAllocator;
use chaos_pci::{Ecam, PciDevice};

use crate::virtio::net_rings::{
    ETH_HDR_LEN, VIRTIO_NET_HDR_LEN, VirtioNetRxRing as RxRing, VirtioNetTxRing as TxRing,
    init_virtio_net_rings,
};

/// IEEE 802 Local Experimental EtherType 1 used by `chaOS` raw L2 fabric frames.
pub const ETHERTYPE_CHAOS_FABRIC: u16 = 0x88B5;
/// Ethernet broadcast destination MAC (`ff:ff:ff:ff:ff:ff`).
pub const BROADCAST_MAC: [u8; 6] = [0xFF; 6];
/// 2-byte `chaOS` fabric protocol magic (`"CF"`).
pub const FABRIC_MAGIC: [u8; 2] = *b"CF";
/// Current `chaOS` fabric wire header version.
pub const FABRIC_VERSION: u8 = 1;

/// `magic(2) + version(1) + msg_type(1) + cluster_id(2) + payload_len(2) + seq(8)`.
pub const FABRIC_HDR_LEN: usize = 16;
/// Trailing IEEE 802.3 CRC32 integrity tag.
pub const FABRIC_CRC_LEN: usize = 4;

const MIN_FRAME_LEN: usize = ETH_HDR_LEN + FABRIC_HDR_LEN + FABRIC_CRC_LEN; // 34

/// Little-endian 5-byte prefix at `frame[12..17]`:
/// `[0x88, 0xB5, b'C', b'F', FABRIC_VERSION]` = `0x0000_0001_4643_B588`.
const EXPECTED_HDR_5B_MASK: u64 = 0x0000_00FF_FFFF_FFFF;
const EXPECTED_HDR_5B_VAL: u64 = 0x0000_0001_4643_B588;
const FABRIC_HDR_PREFIX_U64: u64 =
    (FABRIC_MAGIC[0] as u64) | ((FABRIC_MAGIC[1] as u64) << 8) | ((FABRIC_VERSION as u64) << 16);

/// Decoded zero-copy view of one received `chaOS` raw L2 fabric frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FabricFrame<'a> {
    pub src_mac: [u8; 6],
    pub dst_mac: [u8; 6],
    pub msg_type: u8,
    pub cluster_id: u16,
    pub seq: u64,
    pub payload: &'a [u8],
}

// ============================================================================
// Compact IEEE 802.3 CRC32 (Scalar 1 KiB + SSE4.1/PCLMUL + AVX-512 VPCLMUL)
// ============================================================================

/// Compact 1 KiB IEEE 802.3 CRC32 lookup table (scalar fallback & `< 16`-byte tail).
const CRC32_T0: [u32; 256] = {
    const POLY: u32 = 0xEDB8_8320;
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ POLY
            } else {
                c >> 1
            };
            b += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

#[inline]
fn crc32_scalar_update(initial: u32, data: &[u8]) -> u32 {
    let mut crc = !initial;
    for &b in data {
        crc = CRC32_T0[((crc ^ (b as u32)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct CrcConsts {
    // 0: 64B init XOR mask (~0 in dword 0, zeros in dwords 1..15)
    init_mask: [u32; 16],
    // 64: k_zmm_to_xmm (64B): [k48, k32, k16, 0]
    k_zmm_to_xmm: [u64; 8],
    // 128: k_zmm_plus16 (64B): [k64, k48, k32, k16]
    k_zmm_plus16: [u64; 8],
    // 192: k_zmm_plus32 (64B): [k64, k64, k32, k32]
    k_zmm_plus32: [u64; 8],
    // 256: k16 (16B), k64 (16B), k128 (16B), k192 (16B)
    k16: [u64; 2],
    k64: [u64; 2],
    k128: [u64; 2],
    k192: [u64; 2],
    // 320: k256 (16B), k512 (16B), polymu64 (16B), k3456 (16B)
    k256: [u64; 2],
    k512: [u64; 2],
    polymu64: [u64; 2],
    k3456: [u64; 2],
    // 384: shuf48 (48B) + k2304 (16B)
    shuf: [u8; 48],
    k2304: [u64; 2],
    // 448: linear 0..127 (128B) for 64B alignment peel via VBMI vpermb/vpermt2b
    linear: [u8; 128],
    // 576: zmm_mask (192B): [0x00;64], [0xFF;64], [0x00;64] for P2 sparse boundary masks
    zmm_mask: [u8; 192],
    // 768: init_slide (80B): [0x00;16], [0xFF;4], [0x00;60] for branchless 16..63B RX init XOR
    init_slide: [u8; 80],
    // 848: k320 (16B), k384 (16B), k448 (16B) for parallel 7-way 8->1 fold
    k320: [u64; 2],
    k384: [u64; 2],
    k448: [u64; 2],
}

#[cfg(target_arch = "x86_64")]
const OFF_INIT_MASK: usize = 0;
#[cfg(target_arch = "x86_64")]
const OFF_K_ZMM_TO_XMM: usize = 64;
#[cfg(target_arch = "x86_64")]
const OFF_K_ZMM_PLUS16: usize = 128;
#[cfg(target_arch = "x86_64")]
const OFF_K_YMM_32_16: usize = 160;
#[cfg(target_arch = "x86_64")]
const OFF_K_ZMM_PLUS32: usize = 192;
#[cfg(target_arch = "x86_64")]
const OFF_K16: usize = 256;
#[cfg(target_arch = "x86_64")]
const OFF_K64: usize = 272;
#[cfg(target_arch = "x86_64")]
const OFF_K128: usize = 288;
#[cfg(target_arch = "x86_64")]
const OFF_K192: usize = 304;
#[cfg(target_arch = "x86_64")]
const OFF_K256: usize = 320;
#[cfg(target_arch = "x86_64")]
const OFF_K512: usize = 336;
#[cfg(target_arch = "x86_64")]
const OFF_POLYMU64: usize = 352;
#[cfg(target_arch = "x86_64")]
const OFF_K3456: usize = 368;
#[cfg(target_arch = "x86_64")]
const OFF_SHUF: usize = 384;
#[cfg(target_arch = "x86_64")]
const OFF_K2304: usize = 432;
#[cfg(target_arch = "x86_64")]
const OFF_LINEAR: usize = 448;
#[cfg(target_arch = "x86_64")]
const OFF_ZMM_MASK: usize = 576;
#[cfg(target_arch = "x86_64")]
const OFF_INIT_SLIDE: usize = 768;
#[cfg(target_arch = "x86_64")]
const OFF_K320: usize = 848;
#[cfg(target_arch = "x86_64")]
const OFF_K384: usize = 864;
#[cfg(target_arch = "x86_64")]
const OFF_K448: usize = 880;

#[cfg(target_arch = "x86_64")]
static CRC_CONSTS: CrcConsts = {
    let mut shuf = [0x80u8; 48];
    let mut s = 0usize;
    while s < 16 {
        shuf[16 + s] = s as u8;
        s += 1;
    }

    let mut linear = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        linear[i] = i as u8;
        i += 1;
    }

    let mut zmm_mask = [0u8; 192];
    let mut m = 0usize;
    while m < 64 {
        zmm_mask[64 + m] = 0xFF;
        m += 1;
    }

    let mut init_slide = [0u8; 80];
    init_slide[16] = 0xFF;
    init_slide[17] = 0xFF;
    init_slide[18] = 0xFF;
    init_slide[19] = 0xFF;

    CrcConsts {
        init_mask: [0xFFFF_FFFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        k_zmm_to_xmm: [
            0x0000_0000_3db1_ecdc,
            0x0000_0001_7435_9406,
            0x0000_0000_f1da_05aa,
            0x0000_0001_5a54_6366,
            0x0000_0001_7519_97d0,
            0x0000_0000_ccaa_009e,
            0,
            0,
        ],
        k_zmm_plus16: [
            0x0000_0001_5444_2bd4,
            0x0000_0001_c6e4_1596,
            0x0000_0000_3db1_ecdc,
            0x0000_0001_7435_9406,
            0x0000_0000_f1da_05aa,
            0x0000_0001_5a54_6366,
            0x0000_0001_7519_97d0,
            0x0000_0000_ccaa_009e,
        ],
        k_zmm_plus32: [
            0x0000_0001_5444_2bd4,
            0x0000_0001_c6e4_1596,
            0x0000_0001_5444_2bd4,
            0x0000_0001_c6e4_1596,
            0x0000_0000_f1da_05aa,
            0x0000_0001_5a54_6366,
            0x0000_0000_f1da_05aa,
            0x0000_0001_5a54_6366,
        ],
        k16: [0x0000_0001_7519_97d0, 0x0000_0000_ccaa_009e],
        k64: [0x0000_0001_5444_2bd4, 0x0000_0001_c6e4_1596],
        k128: [0x0000_0001_e88e_f372, 0x0000_0001_4a7f_e880],
        k192: [0x0000_0001_821d_8bc0, 0x0000_0001_2e95_8ac4],
        k256: [0x0000_0001_1542_778a, 0x0000_0001_322d_1430],
        k512: [0x0000_0000_1072_db28, 0x0000_0001_d741_f35c],
        polymu64: [0xb4e5_b025_f701_1641, 0x0000_0001_db71_0641],
        k3456: [0x0000_0001_d464_493a, 0x0000_0000_e9c0_9bb0],
        shuf,
        k2304: [0x0000_0000_5a50_a058, 0x0000_0001_e225_d878],
        linear,
        zmm_mask,
        init_slide,
        k320: [0x0000_0000_0e9b_d5cc, 0x0000_0001_15b8_7256],
        k384: [0x0000_0001_f795_25b0, 0x0000_0000_d313_43ea],
        k448: [0x0000_0000_ad0d_2bb2, 0x0000_0000_cd66_9a40],
    }
};

/// Cached runtime CPUID + XCR0 dispatch tier:
/// - `1`: scalar fallback
/// - `2`: SSE2 + SSSE3 + SSE4.1 + PCLMULQDQ
/// - `3`: AVX2 + AVX512F + AVX512DQ + AVX512BW + AVX512VL + AVX512VBMI + VPCLMULQDQ + XCR0(0xE6)
#[cfg(target_arch = "x86_64")]
static SIMD_TIER: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn simd_tier() -> u8 {
    use core::sync::atomic::Ordering;
    let t = SIMD_TIER.load(Ordering::Relaxed);
    if t != 0 {
        return t;
    }
    detect_simd_tier(&SIMD_TIER)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn simd_tier_is_avx512() -> bool {
    use core::sync::atomic::Ordering;
    SIMD_TIER.load(Ordering::Relaxed) == 3
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn detect_simd_tier(cached: &core::sync::atomic::AtomicU8) -> u8 {
    use core::sync::atomic::Ordering;

    let leaf0 = core::arch::x86_64::__cpuid(0);
    let leaf1 = core::arch::x86_64::__cpuid(1);

    // SSE2 (EDX.26), PCLMULQDQ (ECX.1), SSSE3 (ECX.9), SSE4.1 (ECX.19)
    let has_sse_pclmul = (leaf1.edx & (1 << 26)) != 0
        && (leaf1.ecx & (1 << 1)) != 0
        && (leaf1.ecx & (1 << 9)) != 0
        && (leaf1.ecx & (1 << 19)) != 0;

    let mut tier = if has_sse_pclmul { 2u8 } else { 1u8 };

    // OSXSAVE (ECX.27), AVX (ECX.28), leaf 7 available
    if has_sse_pclmul
        && leaf0.eax >= 7
        && (leaf1.ecx & (1 << 27)) != 0
        && (leaf1.ecx & (1 << 28)) != 0
    {
        let eax: u32;
        let edx: u32;
        // SAFETY: OSXSAVE (CPUID.1:ECX.27) is set, so `xgetbv(0)` is architectural.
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
        // XCR0 bits: XMM(1), YMM(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7) == 0xE6
        if (xcr0 & 0xE6) == 0xE6 {
            let leaf7 = core::arch::x86_64::__cpuid_count(7, 0);
            // EBX: AVX2(5), AVX512F(16), AVX512DQ(17), AVX512BW(30), AVX512VL(31)
            // ECX: AVX512VBMI(1), VPCLMULQDQ(10)
            let req_ebx = (1u32 << 5) | (1u32 << 16) | (1u32 << 17) | (1u32 << 30) | (1u32 << 31);
            let req_ecx = (1u32 << 1) | (1u32 << 10);
            if (leaf7.ebx & req_ebx) == req_ebx && (leaf7.ecx & req_ecx) == req_ecx {
                tier = 3;
            }
        }
    }

    cached.store(tier, Ordering::Relaxed);
    tier
}

/// AVX-512 VPCLMULQDQ IEEE CRC32 for `len >= 16` (`initial == 0`).
/// - `16..=31`: pure 128-bit VEX/EVEX XMM (no `vzeroupper` needed!).
/// - `32..=63`: 256-bit YMM (`vzeroupper` on exit).
/// - `64..`: streaming 1/2/3/4/8-ZMM VPCLMULQDQ with 64B-aligned loads for `>= 2048B`.
///
/// Args (sysv64): rdi = ptr, rsi = len (>= 16).
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn crc32_avx512(ptr: *const u8, len: usize) -> u32 {
    core::arch::naked_asm!(
        ".balign 64",
        "lea rdx, [rip + {consts}]",
        "cmp rsi, 64",
        "jae 2f",

        // --- Short path: 16 <= len <= 63 (ONLY xmm0..8 + ymm16..19/zmm16..19 -> ZERO vzeroupper!) ---
        "vmovdqa xmm8, xmmword ptr [rdx + {off_k16}]",
        "cmp rsi, 32",
        "jae 11f",

        // 16 <= len <= 31: pure 128-bit XMM -> NO vzeroupper, ZERO rem==0 branch, ZERO vpblendvb!
        "vmovdqu xmm0, xmmword ptr [rdi]",
        "sub rsi, 16",
        "vpshufb xmm0, xmm0, xmmword ptr [rdx + rsi + {off_shuf}]",
        "vpxor xmm0, xmm0, xmmword ptr [rdx + rsi + {off_islide}]",
        "vmovdqu xmm1, xmmword ptr [rdi + rsi]",
        "vpxor xmm1, xmm1, xmmword ptr [rdx + rsi + {off_islide} + 16]",
        "vpclmulqdq xmm4, xmm0, xmm8, 0x00",
        "vpclmulqdq xmm0, xmm0, xmm8, 0x11",
        "vpternlogd xmm0, xmm4, xmm1, 0x96",

        // Pure 128-bit XMM Barrett exit (upper ymm0..15 untouched -> NO vzeroupper!)
        "190:",
        "vpclmulqdq xmm4, xmm0, xmm8, 0x10",
        "vpsrldq xmm0, xmm0, 8",
        "vpxor xmm0, xmm0, xmm4",
        "vmovdqa xmm7, xmmword ptr [rdx + {off_poly}]",
        "vpclmulqdq xmm4, xmm0, xmm7, 0x00",
        "vpclmulqdq xmm4, xmm4, xmm7, 0x10",
        "vpxor xmm0, xmm0, xmm4",
        "vpextrd eax, xmm0, 2",
        "not eax",
        "ret",

        // 32 <= len <= 63: 1-stage parallel fold in ymm16..19/zmm16..19 (ZERO rem==0 branch, ZERO vzeroupper!)
        "11:",
        "vmovdqu64 xmm16, xmmword ptr [rdi]",
        "cmp rsi, 48",
        "jae 12f",

        // 32 <= len <= 47 (rem = rsi - 32 in 0..15)
        "sub rsi, 32",
        "vpshufb xmm16, xmm16, xmmword ptr [rdx + rsi + {off_shuf}]",
        "vinserti32x4 ymm16, ymm16, xmmword ptr [rdi + rsi], 1",
        "vpxord ymm16, ymm16, ymmword ptr [rdx + rsi + {off_islide}]",
        "vmovdqu64 ymm19, ymmword ptr [rdx + {off_kymm}]",
        "vpclmulqdq ymm17, ymm16, ymm19, 0x00",
        "vpclmulqdq ymm16, ymm16, ymm19, 0x11",
        "vpxord ymm16, ymm16, ymm17",
        "vextracti32x4 xmm0, ymm16, 1",
        "vpternlogd xmm0, xmm16, xmmword ptr [rdi + rsi + 16], 0x96",
        "jmp 190b",

        // 48 <= len <= 63 (rem = rsi - 48 in 0..15)
        "12:",
        "sub rsi, 48",
        "vpshufb xmm16, xmm16, xmmword ptr [rdx + rsi + {off_shuf}]",
        "vshufi64x2 zmm16, zmm16, zmm16, 0x00",
        "vmovdqu64 ymm17, ymmword ptr [rdi + rsi]",
        "valignq zmm16, zmm17, zmm16, 6",
        "vpxord zmm16, zmm16, zmmword ptr [rdx + rsi + {off_islide}]",
        "vmovdqa64 zmm19, zmmword ptr [rdx + {off_kzmm}]",
        "vpclmulqdq zmm17, zmm16, zmm19, 0x00",
        "vpclmulqdq zmm16, zmm16, zmm19, 0x11",
        "vpxord zmm16, zmm16, zmm17",
        "vextracti64x4 ymm17, zmm16, 1",
        "vpxord ymm16, ymm16, ymm17",
        "vextracti32x4 xmm0, ymm16, 1",
        "vpternlogd xmm0, xmm16, xmmword ptr [rdi + rsi + 32], 0x96",
        "jmp 190b",

        // --- Large path: len >= 64 ---
        "2:",
        "cmp rsi, 512",
        "jb 4f",

        // Peel 64B alignment only for >= 2048B
        "cmp rsi, 2048",
        "jb 21f",

        "vmovdqu64 zmm0, zmmword ptr [rdi]",
        "vpxord zmm0, zmm0, zmmword ptr [rdx + {off_init}]",
        "add rdi, 64",
        "sub rsi, 64",
        "mov eax, edi",
        "neg eax",
        "and eax, 63",
        "jz 20f",
        "mov ecx, 64",
        "sub ecx, eax",
        "mov r8, -1",
        "shl r8, cl",
        "kmovq k2, r8",
        "vmovdqu64 zmm1, zmmword ptr [rdi]",
        "vmovdqu64 zmm2, zmmword ptr [rdx + rax + {off_lin}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [rdx + {off_k64}]",
        "vpermb zmm3 {{k2}}{{z}}, zmm2, zmm0",
        "vpermt2b zmm0, zmm2, zmm1",
        "vpclmulqdq zmm4, zmm3, zmm10, 0x00",
        "vpclmulqdq zmm3, zmm3, zmm10, 0x11",
        "vpternlogd zmm0, zmm3, zmm4, 0x96",
        "add rdi, rax",
        "sub rsi, rax",

        "20:",
        "cmp rsi, 6016",
        "jae 80f",

        "vmovdqa64 zmm1, zmmword ptr [rdi]",
        "vmovdqa64 zmm2, zmmword ptr [rdi + 64]",
        "vmovdqa64 zmm3, zmmword ptr [rdi + 128]",
        "vmovdqa64 zmm4, zmmword ptr [rdi + 192]",
        "vmovdqa64 zmm5, zmmword ptr [rdi + 256]",
        "vmovdqa64 zmm6, zmmword ptr [rdi + 320]",
        "vmovdqa64 zmm7, zmmword ptr [rdi + 384]",
        "add rdi, 448",
        "sub rsi, 448",
        "jmp 22f",

        "21:",
        "vmovdqu64 zmm0, zmmword ptr [rdi]",
        "vpxord zmm0, zmm0, zmmword ptr [rdx + {off_init}]",
        "vmovdqu64 zmm1, zmmword ptr [rdi + 64]",
        "vmovdqu64 zmm2, zmmword ptr [rdi + 128]",
        "vmovdqu64 zmm3, zmmword ptr [rdi + 192]",
        "vmovdqu64 zmm4, zmmword ptr [rdi + 256]",
        "vmovdqu64 zmm5, zmmword ptr [rdi + 320]",
        "vmovdqu64 zmm6, zmmword ptr [rdi + 384]",
        "vmovdqu64 zmm7, zmmword ptr [rdi + 448]",
        "add rdi, 512",
        "sub rsi, 512",

        "22:",
        "vbroadcasti32x4 zmm8, xmmword ptr [rdx + {off_k512}]",
        "cmp rsi, 512",
        "jb 30f",
        ".balign 32",
        "3:",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmmword ptr [rdi], 0x96",

        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmmword ptr [rdi + 64], 0x96",

        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vpternlogd zmm2,  zmm18, zmmword ptr [rdi + 128], 0x96",

        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vpternlogd zmm3,  zmm19, zmmword ptr [rdi + 192], 0x96",

        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm4,  zmm20, zmmword ptr [rdi + 256], 0x96",

        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm5,  zmm21, zmmword ptr [rdi + 320], 0x96",

        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm6,  zmm22, zmmword ptr [rdi + 384], 0x96",

        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm7,  zmm23, zmmword ptr [rdi + 448], 0x96",

        "add rdi, 512",
        "sub rsi, 512",
        "cmp rsi, 512",
        "jae 3b",

        "30:",
        "cmp rsi, 256",
        "jb 31f",

        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmmword ptr [rdi], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmmword ptr [rdi + 64], 0x96",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vpternlogd zmm2,  zmm18, zmmword ptr [rdi + 128], 0x96",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vpternlogd zmm3,  zmm19, zmmword ptr [rdi + 192], 0x96",

        "vbroadcasti32x4 zmm8, xmmword ptr [rdx + {off_k256}]",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm0,  zmm4, zmm20, 0x96",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm1,  zmm5, zmm21, 0x96",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm2,  zmm6, zmm22, 0x96",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm3,  zmm7, zmm23, 0x96",

        "add rdi, 256",
        "sub rsi, 256",
        "jmp 5f",

        "31:",
        // Parallel 7-way 8 -> 1 ZMM fold (k448..k64) -> saves 5 cycles latency over serial 8->4->1!
        "vbroadcasti32x4 zmm11, xmmword ptr [rdx + {off_k448}]",
        "vbroadcasti32x4 zmm12, xmmword ptr [rdx + {off_k384}]",
        "vbroadcasti32x4 zmm13, xmmword ptr [rdx + {off_k320}]",
        "vbroadcasti32x4 zmm14, xmmword ptr [rdx + {off_k256}]",
        "vbroadcasti32x4 zmm8,  xmmword ptr [rdx + {off_k192}]",
        "vbroadcasti32x4 zmm9,  xmmword ptr [rdx + {off_k128}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [rdx + {off_k64}]",
        "vpclmulqdq zmm16, zmm0, zmm11, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm11, 0x11",
        "vpclmulqdq zmm17, zmm1, zmm12, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm12, 0x11",
        "vpclmulqdq zmm18, zmm2, zmm13, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm13, 0x11",
        "vpclmulqdq zmm19, zmm3, zmm14, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm14, 0x11",
        "vpclmulqdq zmm20, zmm4, zmm8,  0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8,  0x11",
        "vpclmulqdq zmm21, zmm5, zmm9,  0x00",
        "vpclmulqdq zmm5,  zmm5, zmm9,  0x11",
        "vpclmulqdq zmm22, zmm6, zmm10, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm10, 0x11",
        "vpternlogd zmm0,  zmm16, zmm7,  0x96",
        "vpternlogd zmm1,  zmm17, zmm2,  0x96",
        "vpternlogd zmm3,  zmm19, zmm18, 0x96",
        "vpternlogd zmm4,  zmm20, zmm5,  0x96",
        "vpternlogd zmm6,  zmm22, zmm21, 0x96",
        "vpternlogd zmm0,  zmm1,  zmm3,  0x96",
        "vpternlogd zmm0,  zmm4,  zmm6,  0x96",
        "jmp 7f",

        // 64 <= len < 512
        "4:",
        "cmp rsi, 256",
        "jb 6f",

        "vmovdqu64 zmm0, zmmword ptr [rdi]",
        "vpxord zmm0, zmm0, zmmword ptr [rdx + {off_init}]",
        "vmovdqu64 zmm1, zmmword ptr [rdi + 64]",
        "vmovdqu64 zmm2, zmmword ptr [rdi + 128]",
        "vmovdqu64 zmm3, zmmword ptr [rdi + 192]",
        "add rdi, 256",
        "sub rsi, 256",

        "5:",
        "vbroadcasti32x4 zmm8,  xmmword ptr [rdx + {off_k192}]",
        "vbroadcasti32x4 zmm9,  xmmword ptr [rdx + {off_k128}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [rdx + {off_k64}]",
        "vpclmulqdq zmm4, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm8, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm9, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm9, 0x11",
        "vpclmulqdq zmm6, zmm2, zmm10, 0x00",
        "vpclmulqdq zmm2, zmm2, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmm3, 0x96",
        "vpternlogd zmm1, zmm5, zmm2, 0x96",
        "vpternlogd zmm0, zmm1, zmm6, 0x96",
        "jmp 7f",

        // 64 <= len < 256: parallel 1/2/3-ZMM fold
        "6:",
        "vmovdqu64 zmm0, zmmword ptr [rdi]",
        "vpxord zmm0, zmm0, zmmword ptr [rdx + {off_init}]",
        "cmp rsi, 192",
        "jae 63f",
        "cmp rsi, 128",
        "jae 62f",
        "add rdi, 64",
        "sub rsi, 64",
        "jmp 16f",

        "63:",
        "vbroadcasti32x4 zmm9,  xmmword ptr [rdx + {off_k128}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [rdx + {off_k64}]",
        "vmovdqu64 zmm1, zmmword ptr [rdi + 64]",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm9, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm10, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmmword ptr [rdi + 128], 0x96",
        "vpternlogd zmm0, zmm1, zmm5, 0x96",
        "add rdi, 192",
        "sub rsi, 192",
        "jmp 16f",

        "62:",
        "vbroadcasti32x4 zmm10, xmmword ptr [rdx + {off_k64}]",
        "vpclmulqdq zmm4, zmm0, zmm10, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmmword ptr [rdi + 64], 0x96",
        "add rdi, 128",
        "sub rsi, 128",
        "jmp 16f",

        // Remaining 0..255B after 4-ZMM fold
        "7:",
        "cmp rsi, 128",
        "jae 72f",
        "cmp rsi, 64",
        "jb 16f",
        "vpclmulqdq zmm4, zmm0, zmm10, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmmword ptr [rdi], 0x96",
        "add rdi, 64",
        "sub rsi, 64",
        "jmp 16f",

        "72:",
        "cmp rsi, 192",
        "jae 73f",
        "vmovdqu64 zmm1, zmmword ptr [rdi]",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm9, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm10, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmmword ptr [rdi + 64], 0x96",
        "vpternlogd zmm0, zmm1, zmm5, 0x96",
        "add rdi, 128",
        "sub rsi, 128",
        "jmp 16f",

        "73:",
        "vmovdqu64 zmm1, zmmword ptr [rdi]",
        "vmovdqu64 zmm2, zmmword ptr [rdi + 64]",
        "vpclmulqdq zmm4, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm8, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm9, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm9, 0x11",
        "vpclmulqdq zmm6, zmm2, zmm10, 0x00",
        "vpclmulqdq zmm2, zmm2, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmmword ptr [rdi + 128], 0x96",
        "vpternlogd zmm1, zmm5, zmm2, 0x96",
        "vpternlogd zmm0, zmm1, zmm6, 0x96",
        "add rdi, 192",
        "sub rsi, 192",

        // Tail 0..63B: parallel ZMM -> YMM/XMM fold
        "16:",
        "vmovdqa xmm8, xmmword ptr [rdx + {off_k16}]",
        "cmp rsi, 32",
        "jae 25f",
        "cmp rsi, 16",
        "jb 24f",

        "vmovdqu64 zmm9, zmmword ptr [rdx + {off_kp16}]",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm5, zmm0, zmm9, 0x11",
        "vpxord zmm4, zmm4, zmm5",
        "vextracti64x4 ymm5, zmm4, 1",
        "vpxord ymm4, ymm4, ymm5",
        "vextracti128 xmm0, ymm4, 1",
        "vpternlogd xmm0, xmm4, xmmword ptr [rdi], 0x96",
        "add rdi, 16",
        "sub rsi, 16",
        "jmp 18f",

        "25:",
        "vmovdqu64 zmm9, zmmword ptr [rdx + {off_kp32}]",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm5, zmm0, zmm9, 0x11",
        "vpxord zmm4, zmm4, zmm5",
        "vextracti64x4 ymm5, zmm4, 1",
        "vpternlogd ymm4, ymm5, ymmword ptr [rdi], 0x96",
        "add rdi, 32",
        "sub rsi, 32",
        "cmp rsi, 16",
        "jb 26f",

        "vmovdqu ymm9, ymmword ptr [rdx + {off_kymm}]",
        "vpclmulqdq ymm5, ymm4, ymm9, 0x00",
        "vpclmulqdq ymm4, ymm4, ymm9, 0x11",
        "vpxor ymm4, ymm4, ymm5",
        "vextracti128 xmm0, ymm4, 1",
        "vpternlogd xmm0, xmm4, xmmword ptr [rdi], 0x96",
        "add rdi, 16",
        "sub rsi, 16",
        "jmp 18f",

        "26:",
        "vextracti128 xmm5, ymm4, 1",
        "vpclmulqdq xmm0, xmm4, xmm8, 0x00",
        "vpclmulqdq xmm4, xmm4, xmm8, 0x11",
        "vpternlogd xmm0, xmm4, xmm5, 0x96",
        "jmp 18f",

        "24:",
        "vmovdqu64 zmm9, zmmword ptr [rdx + {off_kzmm}]",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm5, zmm0, zmm9, 0x11",
        "vpxord zmm4, zmm4, zmm5",
        "vextracti64x4 ymm5, zmm4, 1",
        "vpxord ymm4, ymm4, ymm5",
        "vextracti128 xmm5, ymm4, 1",
        "vextracti32x4 xmm0, zmm0, 3",
        "vpternlogd xmm0, xmm4, xmm5, 0x96",

        "18:",
        "test rsi, rsi",
        "jz 19f",
        "vmovdqu xmm1, xmmword ptr [rdi + rsi - 16]",
        "lea rax, [rdx + rsi + {off_shuf}]",
        "vmovdqu xmm3, xmmword ptr [rax]",
        "vpshufb xmm2, xmm0, xmmword ptr [rax + 16]",
        "vpshufb xmm0, xmm0, xmm3",
        "vpblendvb xmm2, xmm1, xmm2, xmm3",
        "vpclmulqdq xmm4, xmm0, xmm8, 0x00",
        "vpclmulqdq xmm0, xmm0, xmm8, 0x11",
        "vpternlogd xmm0, xmm4, xmm2, 0x96",

        "19:",
        "vpclmulqdq xmm4, xmm0, xmm8, 0x10",
        "vpsrldq xmm0, xmm0, 8",
        "vpxor xmm0, xmm0, xmm4",

        "vmovdqa xmm7, xmmword ptr [rdx + {off_poly}]",
        "vpclmulqdq xmm4, xmm0, xmm7, 0x00",
        "vpclmulqdq xmm4, xmm4, xmm7, 0x10",
        "vpxor xmm0, xmm0, xmm4",

        "vpextrd eax, xmm0, 2",
        "not eax",
        "vzeroupper",
        "ret",

        // === P2 Cluster End-Cancel Sparse Fold (d = 3408, 3424, 3616, 3650) ===
        // 1 + x^(8*3408) + x^(8*3424) + x^(8*3616) + x^(8*3650) == 0 mod P(x).
        // Cancels trailing K bytes (K=3392 for rsi>=7168, K=2240 for 6016<=rsi<7168) into V = 3712 + 512*m.
        // Covers ALL >= 6144B (6144B, 8192B, 8959..8980B = 15/16 jumbo + both 8980B edge frames!).
        // Entry: rdi is 64B-aligned, zmm0 = preceding 64B state, rsi >= 6016, rdx = &CRC_CONSTS.
        ".balign 32",
        "80:",
        "mov r8, rdi",
        "cmp rsi, 7168",
        "jb 801f",
        // K = 3392 (n_main = 5, k_shift = k3456)
        "mov rcx, 3392",
        "lea r9, [rdx + {off_k3456}]",
        "lea r10, [rsi - 7168]",
        "shr r10, 9",
        "mov r11d, 5",
        "jmp 802f",

        "801:",
        // K = 2240 (n_main = 3, k_shift = k2304)
        "mov rcx, 2240",
        "lea r9, [rdx + {off_k2304}]",
        "lea r10, [rsi - 6016]",
        "shr r10, 9",
        "mov r11d, 3",

        "802:",
        "vbroadcasti32x4 zmm10, xmmword ptr [rdx + {off_k64}]",
        "vbroadcasti32x4 zmm8,  xmmword ptr [rdx + {off_k512}]",
        "vpxord zmm24, zmm24, zmm24",
        "vpxord zmm26, zmm26, zmm26",
        "vpxord zmm27, zmm27, zmm27",

        "test r10, r10",
        "jnz 805f",

        // m == 0: B[0..512) IS the Transition Start Block (v = V - 3712 = 0)!
        // j=0: zmm0 = k64(zmm0_peel) ^ B[0] ^ (c4 & keep_last 2)
        "vmovdqu64 zmm12, zmmword ptr [r8 + 3650]",
        "vpandq    zmm12, zmm12, zmmword ptr [rdx + {off_zmask} + 2]",
        "vpxord    zmm12, zmm12, zmmword ptr [r8]",
        "vpclmulqdq zmm16, zmm0, zmm10, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm10, 0x11",
        "vpternlogd zmm0,  zmm16, zmm12, 0x96",

        // j=1: c3 start (keep_last 32) -> zmm25, c4 unmasked
        "vmovdqu64 zmm25, zmmword ptr [r8 + 64 + 3616]",
        "vpandq    zmm25, zmm25, zmmword ptr [rdx + {off_zmask} + 32]",
        "vmovdqu64 zmm1,  zmmword ptr [r8 + 64 + 3650]",
        "vpternlogd zmm1, zmm25, zmmword ptr [r8 + 64], 0x96",

        // j=2: c3 -> zmm26, c4 unmasked (c1=c2=0)
        "vmovdqu64 zmm26, zmmword ptr [r8 + 128 + 3616]",
        "vmovdqu64 zmm2,  zmmword ptr [r8 + 128 + 3650]",
        "vpternlogd zmm2, zmm26, zmmword ptr [r8 + 128], 0x96",

        // j=3: c3 -> zmm27, c4 unmasked (c1=c2=0)
        "vmovdqu64 zmm27, zmmword ptr [r8 + 192 + 3616]",
        "vmovdqu64 zmm3,  zmmword ptr [r8 + 192 + 3650]",
        "vpternlogd zmm3, zmm27, zmmword ptr [r8 + 192], 0x96",

        // j=4: m4=zmm24(0), m3=zmm25 -> c3 -> zmm24
        "valignq   zmm4,  zmm25, zmm24, 6",
        "vmovdqu64 zmm24, zmmword ptr [r8 + 256 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 256 + 3650]",
        "vpternlogd zmm4, zmm25, zmm24, 0x96",
        "vpternlogd zmm4, zmm13, zmmword ptr [r8 + 256], 0x96",

        // j=5: m4=zmm25, m3=zmm26 -> c3 -> zmm25
        "valignq   zmm5,  zmm26, zmm25, 6",
        "vmovdqu64 zmm25, zmmword ptr [r8 + 320 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 320 + 3650]",
        "vpternlogd zmm5, zmm26, zmm25, 0x96",
        "vpternlogd zmm5, zmm13, zmmword ptr [r8 + 320], 0x96",

        // j=6: m4=zmm26, m3=zmm27 -> c3 -> zmm26
        "valignq   zmm6,  zmm27, zmm26, 6",
        "vmovdqu64 zmm26, zmmword ptr [r8 + 384 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 384 + 3650]",
        "vpternlogd zmm6, zmm27, zmm26, 0x96",
        "vpternlogd zmm6, zmm13, zmmword ptr [r8 + 384], 0x96",

        // j=7: m4=zmm27, m3=zmm24 -> c3 -> zmm27
        "valignq   zmm7,  zmm24, zmm27, 6",
        "vmovdqu64 zmm27, zmmword ptr [r8 + 448 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 448 + 3650]",
        "vpternlogd zmm7, zmm24, zmm27, 0x96",
        "vpternlogd zmm7, zmm13, zmmword ptr [r8 + 448], 0x96",
        "add r8, 512",
        "jmp 82f",

        // m >= 1: init B[0..512), run (m - 1) pure 0-copy 512B blocks, then Transition Start Block
        "805:",
        "vpclmulqdq zmm16, zmm0, zmm10, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm10, 0x11",
        "vpternlogd zmm0,  zmm16, zmmword ptr [r8], 0x96",
        "vmovdqa64 zmm1, zmmword ptr [r8 + 64]",
        "vmovdqa64 zmm2, zmmword ptr [r8 + 128]",
        "vmovdqa64 zmm3, zmmword ptr [r8 + 192]",
        "vmovdqa64 zmm4, zmmword ptr [r8 + 256]",
        "vmovdqa64 zmm5, zmmword ptr [r8 + 320]",
        "vmovdqa64 zmm6, zmmword ptr [r8 + 384]",
        "vmovdqa64 zmm7, zmmword ptr [r8 + 448]",
        "add r8, 512",
        "dec r10",
        "jz 815f",
        ".balign 32",
        "81:",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmmword ptr [r8], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmmword ptr [r8 + 64], 0x96",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vpternlogd zmm2,  zmm18, zmmword ptr [r8 + 128], 0x96",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vpternlogd zmm3,  zmm19, zmmword ptr [r8 + 192], 0x96",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm4,  zmm20, zmmword ptr [r8 + 256], 0x96",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm5,  zmm21, zmmword ptr [r8 + 320], 0x96",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm6,  zmm22, zmmword ptr [r8 + 384], 0x96",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm7,  zmm23, zmmword ptr [r8 + 448], 0x96",
        "add r8, 512",
        "dec r10",
        "jnz 81b",

        // Transition Start Block (512B at v = V - 3712): j=0 c4 start, j=1 c3 start, j=2..7 ramp up ring
        "815:",
        "vmovdqu64 zmm12, zmmword ptr [r8 + 3650]",
        "vpandq    zmm12, zmm12, zmmword ptr [rdx + {off_zmask} + 2]",
        "vpxord    zmm12, zmm12, zmmword ptr [r8]",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmm12, 0x96",

        "vmovdqu64 zmm25, zmmword ptr [r8 + 64 + 3616]",
        "vpandq    zmm25, zmm25, zmmword ptr [rdx + {off_zmask} + 32]",
        "vmovdqu64 zmm12, zmmword ptr [r8 + 64 + 3650]",
        "vpternlogd zmm12, zmm25, zmmword ptr [r8 + 64], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmm12, 0x96",

        "vmovdqu64 zmm26, zmmword ptr [r8 + 128 + 3616]",
        "vmovdqu64 zmm12, zmmword ptr [r8 + 128 + 3650]",
        "vpternlogd zmm12, zmm26, zmmword ptr [r8 + 128], 0x96",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vpternlogd zmm2,  zmm18, zmm12, 0x96",

        "vmovdqu64 zmm27, zmmword ptr [r8 + 192 + 3616]",
        "vmovdqu64 zmm12, zmmword ptr [r8 + 192 + 3650]",
        "vpternlogd zmm12, zmm27, zmmword ptr [r8 + 192], 0x96",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vpternlogd zmm3,  zmm19, zmm12, 0x96",

        "valignq   zmm12, zmm25, zmm24, 6",
        "vmovdqu64 zmm24, zmmword ptr [r8 + 256 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 256 + 3650]",
        "vpternlogd zmm12, zmm25, zmm24, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 256], 0x96",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm4,  zmm20, zmm12, 0x96",

        "valignq   zmm12, zmm26, zmm25, 6",
        "vmovdqu64 zmm25, zmmword ptr [r8 + 320 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 320 + 3650]",
        "vpternlogd zmm12, zmm26, zmm25, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 320], 0x96",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm5,  zmm21, zmm12, 0x96",

        "valignq   zmm12, zmm27, zmm26, 6",
        "vmovdqu64 zmm26, zmmword ptr [r8 + 384 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 384 + 3650]",
        "vpternlogd zmm12, zmm27, zmm26, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 384], 0x96",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm6,  zmm22, zmm12, 0x96",

        "valignq   zmm12, zmm24, zmm27, 6",
        "vmovdqu64 zmm27, zmmword ptr [r8 + 448 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 448 + 3650]",
        "vpternlogd zmm12, zmm24, zmm27, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 448], 0x96",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm7,  zmm23, zmm12, 0x96",
        "add r8, 512",

        // Main 512B P2 Loop (r11d iters: 5 for K=3392, 3 for K=2240)
        ".balign 32",
        "82:",
        "valignq   zmm12, zmm25, zmm24, 6",
        "vmovdqu64 zmm24, zmmword ptr [r8 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 3650]",
        "vpternlogd zmm12, zmm25, zmm24, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8], 0x96",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmm12, 0x96",

        "valignq   zmm12, zmm26, zmm25, 6",
        "vmovdqu64 zmm25, zmmword ptr [r8 + 64 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 64 + 3650]",
        "vpternlogd zmm12, zmm26, zmm25, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 64], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmm12, 0x96",

        "valignq   zmm12, zmm27, zmm26, 6",
        "vmovdqu64 zmm26, zmmword ptr [r8 + 128 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 128 + 3650]",
        "vpternlogd zmm12, zmm27, zmm26, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 128], 0x96",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vpternlogd zmm2,  zmm18, zmm12, 0x96",

        "valignq   zmm12, zmm24, zmm27, 6",
        "vmovdqu64 zmm27, zmmword ptr [r8 + 192 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 192 + 3650]",
        "vpternlogd zmm12, zmm24, zmm27, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 192], 0x96",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vpternlogd zmm3,  zmm19, zmm12, 0x96",

        "valignq   zmm12, zmm25, zmm24, 6",
        "vmovdqu64 zmm24, zmmword ptr [r8 + 256 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 256 + 3650]",
        "vpternlogd zmm12, zmm25, zmm24, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 256], 0x96",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm4,  zmm20, zmm12, 0x96",

        "valignq   zmm12, zmm26, zmm25, 6",
        "vmovdqu64 zmm25, zmmword ptr [r8 + 320 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 320 + 3650]",
        "vpternlogd zmm12, zmm26, zmm25, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 320], 0x96",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm5,  zmm21, zmm12, 0x96",

        "valignq   zmm12, zmm27, zmm26, 6",
        "vmovdqu64 zmm26, zmmword ptr [r8 + 384 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 384 + 3650]",
        "vpternlogd zmm12, zmm27, zmm26, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 384], 0x96",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm6,  zmm22, zmm12, 0x96",

        "valignq   zmm12, zmm24, zmm27, 6",
        "vmovdqu64 zmm27, zmmword ptr [r8 + 448 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 448 + 3650]",
        "vpternlogd zmm12, zmm24, zmm27, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 448], 0x96",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm7,  zmm23, zmm12, 0x96",

        "add r8, 512",
        "dec r11d",
        "jnz 82b",

        "cmp ecx, 3392",
        "jne 830f",

        // K == 3392 End Block (640B = 10 ZMMs -> reaches V exactly!):
        // j=0..4 full 4-copy, j=5 c4 end (keep_first 62), j=6 c3 end (keep_first 32), j=7 Drain 0, +2 ZMMs Drain 1 & 2!
        "valignq   zmm12, zmm25, zmm24, 6",
        "vmovdqu64 zmm24, zmmword ptr [r8 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 3650]",
        "vpternlogd zmm12, zmm25, zmm24, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8], 0x96",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmm12, 0x96",

        "valignq   zmm12, zmm26, zmm25, 6",
        "vmovdqu64 zmm25, zmmword ptr [r8 + 64 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 64 + 3650]",
        "vpternlogd zmm12, zmm26, zmm25, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 64], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmm12, 0x96",

        "valignq   zmm12, zmm27, zmm26, 6",
        "vmovdqu64 zmm26, zmmword ptr [r8 + 128 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 128 + 3650]",
        "vpternlogd zmm12, zmm27, zmm26, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 128], 0x96",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vpternlogd zmm2,  zmm18, zmm12, 0x96",

        "valignq   zmm12, zmm24, zmm27, 6",
        "vmovdqu64 zmm27, zmmword ptr [r8 + 192 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 192 + 3650]",
        "vpternlogd zmm12, zmm24, zmm27, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 192], 0x96",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vpternlogd zmm3,  zmm19, zmm12, 0x96",

        "valignq   zmm12, zmm25, zmm24, 6",
        "vmovdqu64 zmm24, zmmword ptr [r8 + 256 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 256 + 3650]",
        "vpternlogd zmm12, zmm25, zmm24, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 256], 0x96",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm4,  zmm20, zmm12, 0x96",

        // j=5: c4 masked keep_first(62) [+66]
        "valignq   zmm12, zmm26, zmm25, 6",
        "vmovdqu64 zmm25, zmmword ptr [r8 + 320 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 320 + 3650]",
        "vpandq    zmm13, zmm13, zmmword ptr [rdx + {off_zmask} + 66]",
        "vpternlogd zmm12, zmm26, zmm25, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 320], 0x96",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm5,  zmm21, zmm12, 0x96",

        // j=6: c3 masked keep_first(32) [+96], c4=0
        "valignq   zmm12, zmm27, zmm26, 6",
        "vmovdqu64 zmm26, zmmword ptr [r8 + 384 + 3616]",
        "vpandq    zmm26, zmm26, zmmword ptr [rdx + {off_zmask} + 96]",
        "vpternlogd zmm12, zmm27, zmm26, 0x96",
        "vpxord    zmm12, zmm12, zmmword ptr [r8 + 384]",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm6,  zmm22, zmm12, 0x96",

        // j=7: Drain 0
        "valignq   zmm12, zmm24, zmm27, 6",
        "vpternlogd zmm12, zmm24, zmmword ptr [r8 + 448], 0x96",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm7,  zmm23, zmm12, 0x96",

        // Final 2 ZMMs (V-128, V-64): Drain 1 -> zmm0, Drain 2 -> zmm1!
        "valignq   zmm12, zmm25, zmm24, 6",
        "vpternlogd zmm12, zmm25, zmmword ptr [r8 + 512], 0x96",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmm12, 0x96",

        "valignq   zmm12, zmm26, zmm25, 6",
        "vpternlogd zmm12, zmm26, zmmword ptr [r8 + 576], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmm12, 0x96",
        "add r8, 640",
        "jmp 84f",

        // K == 2240 End Block (512B) + 2x 512B 0-copy + 2x 64B 0-copy -> reaches V!
        "830:",
        "valignq   zmm12, zmm25, zmm24, 6",
        "vmovdqu64 zmm24, zmmword ptr [r8 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 3650]",
        "vpternlogd zmm12, zmm25, zmm24, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8], 0x96",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmm12, 0x96",

        "valignq   zmm12, zmm26, zmm25, 6",
        "vmovdqu64 zmm25, zmmword ptr [r8 + 64 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 64 + 3650]",
        "vpternlogd zmm12, zmm26, zmm25, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 64], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmm12, 0x96",

        "valignq   zmm12, zmm27, zmm26, 6",
        "vmovdqu64 zmm26, zmmword ptr [r8 + 128 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 128 + 3650]",
        "vpternlogd zmm12, zmm27, zmm26, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 128], 0x96",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vpternlogd zmm2,  zmm18, zmm12, 0x96",

        // j=3: c4 masked keep_first(62) [+66]
        "valignq   zmm12, zmm24, zmm27, 6",
        "vmovdqu64 zmm27, zmmword ptr [r8 + 192 + 3616]",
        "vmovdqu64 zmm13, zmmword ptr [r8 + 192 + 3650]",
        "vpandq    zmm13, zmm13, zmmword ptr [rdx + {off_zmask} + 66]",
        "vpternlogd zmm12, zmm24, zmm27, 0x96",
        "vpternlogd zmm12, zmm13, zmmword ptr [r8 + 192], 0x96",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vpternlogd zmm3,  zmm19, zmm12, 0x96",

        // j=4: c3 masked keep_first(32) [+96], c4=0
        "valignq   zmm12, zmm25, zmm24, 6",
        "vmovdqu64 zmm24, zmmword ptr [r8 + 256 + 3616]",
        "vpandq    zmm24, zmm24, zmmword ptr [rdx + {off_zmask} + 96]",
        "vpternlogd zmm12, zmm25, zmm24, 0x96",
        "vpxord    zmm12, zmm12, zmmword ptr [r8 + 256]",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm4,  zmm20, zmm12, 0x96",

        // j=5, 6, 7: Drain 0, 1, 2
        "valignq   zmm12, zmm26, zmm25, 6",
        "vpternlogd zmm12, zmm26, zmmword ptr [r8 + 320], 0x96",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm5,  zmm21, zmm12, 0x96",

        "valignq   zmm12, zmm27, zmm26, 6",
        "vpternlogd zmm12, zmm27, zmmword ptr [r8 + 384], 0x96",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm6,  zmm22, zmm12, 0x96",

        "valignq   zmm12, zmm24, zmm27, 6",
        "vpternlogd zmm12, zmm24, zmmword ptr [r8 + 448], 0x96",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm7,  zmm23, zmm12, 0x96",
        "add r8, 512",

        // 2 pure 0-copy 512B blocks + 2 ZMMs (128B) -> reaches V!
        "mov r11d, 2",
        "831:",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmmword ptr [r8], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmmword ptr [r8 + 64], 0x96",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vpternlogd zmm2,  zmm18, zmmword ptr [r8 + 128], 0x96",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vpternlogd zmm3,  zmm19, zmmword ptr [r8 + 192], 0x96",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm4,  zmm20, zmmword ptr [r8 + 256], 0x96",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm5,  zmm21, zmmword ptr [r8 + 320], 0x96",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm6,  zmm22, zmmword ptr [r8 + 384], 0x96",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm7,  zmm23, zmmword ptr [r8 + 448], 0x96",
        "add r8, 512",
        "dec r11d",
        "jnz 831b",

        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vpternlogd zmm0,  zmm16, zmmword ptr [r8], 0x96",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vpternlogd zmm1,  zmm17, zmmword ptr [r8 + 64], 0x96",
        "add r8, 128",

        // Now r8 == B + V! Parallel 7-way 8->1 fold of (zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, zmm0, zmm1) -> zmm0!
        "84:",
        "vbroadcasti32x4 zmm12, xmmword ptr [rdx + {off_k448}]",
        "vbroadcasti32x4 zmm13, xmmword ptr [rdx + {off_k384}]",
        "vbroadcasti32x4 zmm14, xmmword ptr [rdx + {off_k320}]",
        "vbroadcasti32x4 zmm11, xmmword ptr [rdx + {off_k256}]",
        "vbroadcasti32x4 zmm8,  xmmword ptr [rdx + {off_k192}]",
        "vbroadcasti32x4 zmm9,  xmmword ptr [rdx + {off_k128}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [rdx + {off_k64}]",
        "vpclmulqdq zmm16, zmm2, zmm12, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm12, 0x11",
        "vpclmulqdq zmm17, zmm3, zmm13, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm13, 0x11",
        "vpclmulqdq zmm18, zmm4, zmm14, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm14, 0x11",
        "vpclmulqdq zmm19, zmm5, zmm11, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm11, 0x11",
        "vpclmulqdq zmm20, zmm6, zmm8,  0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8,  0x11",
        "vpclmulqdq zmm21, zmm7, zmm9,  0x00",
        "vpclmulqdq zmm7,  zmm7, zmm9,  0x11",
        "vpclmulqdq zmm22, zmm0, zmm10, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm10, 0x11",
        "vpternlogd zmm0,  zmm22, zmm1,  0x96",
        "vpternlogd zmm2,  zmm16, zmm3,  0x96",
        "vpternlogd zmm4,  zmm18, zmm17, 0x96",
        "vpternlogd zmm5,  zmm19, zmm6,  0x96",
        "vpternlogd zmm7,  zmm21, zmm20, 0x96",
        "vpternlogd zmm0,  zmm2,  zmm4,  0x96",
        "vpternlogd zmm0,  zmm5,  zmm7,  0x96",

        // Shared P1/P2 epilogue: Advance r8 += K -> B + V + K, fold zmm0 by k_{K+64} into [B + V + K], then tail!
        "845:",
        "add r8, rcx",
        "lea rax, [rdi + rsi]",
        "vbroadcasti32x4 zmm12, xmmword ptr [r9]",
        "vpclmulqdq zmm4, zmm0, zmm12, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm12, 0x11",
        "vpternlogd zmm0, zmm4, zmmword ptr [r8], 0x96",
        "lea rdi, [r8 + 64]",
        "mov rsi, rax",
        "sub rsi, rdi",
        // Remaining rsi is in 0..511; if >= 256, fold 4 ZMMs so rsi < 256, then jump to 7b!
        "cmp rsi, 256",
        "jb 7b",
        "vmovdqa64 zmm1, zmmword ptr [rdi]",
        "vmovdqa64 zmm2, zmmword ptr [rdi + 64]",
        "vmovdqa64 zmm3, zmmword ptr [rdi + 128]",
        "vpclmulqdq zmm4, zmm0, zmm11, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm11, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm8, 0x11",
        "vpclmulqdq zmm6, zmm2, zmm9, 0x00",
        "vpclmulqdq zmm2, zmm2, zmm9, 0x11",
        "vpclmulqdq zmm7, zmm3, zmm10, 0x00",
        "vpclmulqdq zmm3, zmm3, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmmword ptr [rdi + 192], 0x96",
        "vpternlogd zmm1, zmm5, zmm2, 0x96",
        "vpternlogd zmm0, zmm1, zmm6, 0x96",
        "vpternlogd zmm0, zmm3, zmm7, 0x96",
        "add rdi, 256",
        "sub rsi, 256",
        "jmp 7b",
        consts = sym CRC_CONSTS,
        off_init = const OFF_INIT_MASK,
        off_kzmm = const OFF_K_ZMM_TO_XMM,
        off_kp16 = const OFF_K_ZMM_PLUS16,
        off_kymm = const OFF_K_YMM_32_16,
        off_kp32 = const OFF_K_ZMM_PLUS32,
        off_k16 = const OFF_K16,
        off_k64 = const OFF_K64,
        off_k128 = const OFF_K128,
        off_k192 = const OFF_K192,
        off_k256 = const OFF_K256,
        off_k320 = const OFF_K320,
        off_k384 = const OFF_K384,
        off_k448 = const OFF_K448,
        off_k512 = const OFF_K512,
        off_k3456 = const OFF_K3456,
        off_k2304 = const OFF_K2304,
        off_poly = const OFF_POLYMU64,
        off_shuf = const OFF_SHUF,
        off_lin = const OFF_LINEAR,
        off_zmask = const OFF_ZMM_MASK,
        off_islide = const OFF_INIT_SLIDE,
    );
}

/// Fused single-pass AVX-512 VPCLMULQDQ fabric header + payload copy + CRC32 store.
/// - `0..=31B`: pure 128-bit XMM (no `vzeroupper`, zero masked stores, zero store-forwarding stalls!).
/// - `32..=48B`: 256-bit YMM (`vzeroupper` on exit).
/// - `> 48B`: fast `valignq` header+payload stitch + 1/2/3/4/8-ZMM fused copy+CRC32 with 64B-aligned stores for `>= 2048B`.
///
/// Args (sysv64):
///   rdi = dst_hdr (`dst + 14`)
///   rsi = payload_ptr
///   rdx = plen (`0..=65535`)
///   rcx = hdr_lo (8B)
///   r8  = hdr_hi (8B)
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn encode_fused_avx512(
    dst_hdr: *mut u8,
    payload: *const u8,
    plen: usize,
    hdr_lo: u64,
    hdr_hi: u64,
) {
    core::arch::naked_asm!(
        ".balign 64",
        "lea r9, [rip + {consts}]",
        "vmovq xmm1, rcx",
        "vpinsrq xmm1, xmm1, r8, 1",
        "vmovdqu xmmword ptr [rdi], xmm1",
        "lea r11, [rdi + rdx + 16]",

        "cmp rdx, 48",
        "ja 2f",

        // --- Fast Short TX: 0 <= plen <= 48 ---
        "vmovdqa xmm8, xmmword ptr [r9 + {off_k16}]",
        "cmp rdx, 16",
        "jae 10f",

        // 0 <= plen <= 15 (pure 128-bit XMM -> NO vzeroupper!)
        "vpxor xmm0, xmm1, xmmword ptr [r9 + {off_init}]",
        "cmp rdx, 8",
        "jb 100f",

        // 8 <= plen <= 15: 2x unmasked 8B copy + exact register stitch via shrd!
        "mov rax, qword ptr [rsi]",
        "mov r10, qword ptr [rsi + rdx - 8]",
        "mov qword ptr [rdi + 16], rax",
        "mov qword ptr [rdi + rdx + 8], r10",
        "lea ecx, [edx - 8]",
        "shl ecx, 3",
        "shrd r8, rax, cl",
        "vmovq xmm2, r8",
        "vpinsrq xmm2, xmm2, r10, 1",
        "vpshufb xmm0, xmm0, xmmword ptr [r9 + rdx + {off_shuf}]",
        "vpclmulqdq xmm4, xmm0, xmm8, 0x00",
        "vpclmulqdq xmm0, xmm0, xmm8, 0x11",
        "vpternlogd xmm0, xmm4, xmm2, 0x96",

        // Pure 128-bit XMM Barrett exit (NO vzeroupper!)
        "190:",
        "vpclmulqdq xmm4, xmm0, xmm8, 0x10",
        "vpsrldq xmm0, xmm0, 8",
        "vpxor xmm0, xmm0, xmm4",
        "vmovdqa xmm7, xmmword ptr [r9 + {off_poly}]",
        "vpclmulqdq xmm4, xmm0, xmm7, 0x00",
        "vpclmulqdq xmm4, xmm4, xmm7, 0x10",
        "vpxor xmm0, xmm0, xmm4",
        "vpextrd eax, xmm0, 2",
        "not eax",
        "mov dword ptr [r11], eax",
        "ret",

        "100:",
        "test rdx, rdx",
        "jz 190b",
        "cmp rdx, 4",
        "jb 101f",
        // 4 <= plen <= 7
        "mov eax, dword ptr [rsi]",
        "mov r10d, dword ptr [rsi + rdx - 4]",
        "mov dword ptr [rdi + 16], eax",
        "mov dword ptr [rdi + rdx + 12], r10d",
        "mov rdi, rcx",
        "lea ecx, [edx - 4]",
        "shl ecx, 3",
        "shl r10, cl",
        "or rax, r10",
        "mov rcx, rdi",
        "jmp 103f",

        // 1 <= plen <= 3
        "101:",
        "movzx eax, byte ptr [rsi]",
        "mov byte ptr [rdi + 16], al",
        "cmp rdx, 1",
        "je 103f",
        "movzx r10d, word ptr [rsi + rdx - 2]",
        "mov word ptr [rdi + rdx + 14], r10w",
        "cmp rdx, 2",
        "je 104f",
        "shl r10d, 8",
        "or eax, r10d",
        "jmp 103f",
        "104:",
        "mov eax, r10d",

        "103:",
        "mov r10d, 0xffffffff",
        "xor rcx, r10",
        "mov rsi, rcx",
        "mov rdi, rcx",
        "lea ecx, [edx * 8]",
        "shrd rdi, r8, cl",
        "shrd r8, rax, cl",
        "vmovq xmm2, rdi",
        "vpinsrq xmm2, xmm2, r8, 1",
        "neg ecx",
        "add ecx, 64",
        "shl rsi, cl",
        "vmovq xmm0, rsi",
        "vpclmulqdq xmm0, xmm0, xmm8, 0x10",
        "vpxor xmm0, xmm0, xmm2",
        "jmp 190b",

        // 16 <= plen <= 48
        "10:",
        "vpxor xmm1, xmm1, xmmword ptr [r9 + {off_init}]",
        "cmp rdx, 32",
        "jae 12f",

        // 16 <= plen <= 31: 1-stage parallel fold in ymm16..19 -> ZERO rem==0 branch, ZERO vzeroupper!
        "vmovdqu xmm2, xmmword ptr [rsi]",
        "vmovdqu xmm3, xmmword ptr [rsi + rdx - 16]",
        "vmovdqu xmmword ptr [rdi + 16], xmm2",
        "vmovdqu xmmword ptr [rdi + rdx], xmm3",
        "sub rdx, 16",
        "vmovdqu xmm4, xmmword ptr [r9 + rdx + {off_shuf}]",
        "vpshufb xmm16, xmm1, xmm4",
        "vpshufb xmm5, xmm2, xmm4",
        "vpshufb xmm0, xmm1, xmmword ptr [r9 + rdx + {off_shuf} + 16]",
        "vpxor xmm0, xmm0, xmm5",
        "vinserti32x4 ymm16, ymm16, xmm0, 1",
        "vmovdqu64 ymm19, ymmword ptr [r9 + {off_kymm}]",
        "vpclmulqdq ymm17, ymm16, ymm19, 0x00",
        "vpclmulqdq ymm16, ymm16, ymm19, 0x11",
        "vpxord ymm16, ymm16, ymm17",
        "vextracti32x4 xmm0, ymm16, 1",
        "vpternlogd xmm0, xmm16, xmm3, 0x96",
        "jmp 190b",

        // 32 <= plen <= 48: 1-stage parallel fold in zmm16..21 -> ZERO rem==0/16 branches, ZERO vzeroupper!
        "12:",
        "vmovdqu64 ymm17, ymmword ptr [rsi]",
        "vmovdqu xmm3, xmmword ptr [rsi + rdx - 16]",
        "vmovdqu64 ymmword ptr [rdi + 16], ymm17",
        "vmovdqu xmmword ptr [rdi + rdx], xmm3",
        "sub rdx, 32",
        "vinserti32x4 ymm16, ymm1, xmm17, 1",
        "vbroadcasti32x4 ymm18, xmmword ptr [r9 + rdx + {off_shuf}]",
        "vbroadcasti32x4 ymm19, xmmword ptr [r9 + rdx + {off_shuf} + 16]",
        "vpshufb ymm20, ymm16, ymm19",
        "vpshufb ymm21, ymm17, ymm18",
        "vpxord ymm20, ymm20, ymm21",
        "vpshufb xmm16, xmm16, xmm18",
        "vshufi64x2 zmm16, zmm16, zmm16, 0x00",
        "valignq zmm16, zmm20, zmm16, 6",
        "vmovdqa64 zmm19, zmmword ptr [r9 + {off_kzmm}]",
        "vpclmulqdq zmm17, zmm16, zmm19, 0x00",
        "vpclmulqdq zmm16, zmm16, zmm19, 0x11",
        "vpxord zmm16, zmm16, zmm17",
        "vextracti64x4 ymm17, zmm16, 1",
        "vpxord ymm16, ymm16, ymm17",
        "vextracti32x4 xmm0, ymm16, 1",
        "vpternlogd xmm0, xmm16, xmm3, 0x96",
        "jmp 190b",

        // --- Large TX: plen > 48 ---
        "2:",
        "vpxor xmm1, xmm1, xmmword ptr [r9 + {off_init}]",
        "cmp rdx, 64",
        "jb 200f",
        // Fast 64B load+store + 2-insn valignq stitch (plen >= 64 -> 99% of large frames!)
        "vmovdqu64 zmm2, zmmword ptr [rsi]",
        "vshufi64x2 zmm1, zmm1, zmm1, 0x00",
        "vmovdqu64 zmmword ptr [rdi + 16], zmm2",
        "valignq zmm0, zmm2, zmm1, 6",
        "jmp 201f",

        "200:",
        // 49 <= plen <= 63
        "vmovdqu ymm2, ymmword ptr [rsi]",
        "vmovdqu xmm3, xmmword ptr [rsi + 32]",
        "vmovdqu ymmword ptr [rdi + 16], ymm2",
        "vmovdqu xmmword ptr [rdi + 48], xmm3",
        "vinserti128 ymm0, ymm1, xmm2, 1",
        "vextracti128 xmm4, ymm2, 1",
        "vinserti128 ymm4, ymm4, xmm3, 1",
        "vinserti64x4 zmm0, zmm0, ymm4, 1",

        "201:",
        "add rsi, 48",
        "add rdi, 64",
        "sub rdx, 48",

        "cmp rdx, 448",
        "jb 4f",

        // Peel 64B dst alignment only for >= 2048B
        "cmp rdx, 2048",
        "jb 21f",

        "mov eax, edi",
        "neg eax",
        "and eax, 63",
        "jz 20f",
        "mov ecx, 64",
        "sub ecx, eax",
        "mov r8, -1",
        "shl r8, cl",
        "kmovq k2, r8",
        "vmovdqu64 zmm1, zmmword ptr [rsi]",
        "vmovdqu64 zmmword ptr [rdi], zmm1",
        "vmovdqu64 zmm2, zmmword ptr [r9 + rax + {off_lin}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [r9 + {off_k64}]",
        "vpermb zmm3 {{k2}}{{z}}, zmm2, zmm0",
        "vpermt2b zmm0, zmm2, zmm1",
        "vpclmulqdq zmm4, zmm3, zmm10, 0x00",
        "vpclmulqdq zmm3, zmm3, zmm10, 0x11",
        "vpternlogd zmm0, zmm3, zmm4, 0x96",
        "add rsi, rax",
        "add rdi, rax",
        "sub rdx, rax",

        "20:",
        "vmovdqu64 zmm1, zmmword ptr [rsi]",
        "vmovdqu64 zmm2, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm3, zmmword ptr [rsi + 128]",
        "vmovdqu64 zmm4, zmmword ptr [rsi + 192]",
        "vmovdqu64 zmm5, zmmword ptr [rsi + 256]",
        "vmovdqu64 zmm6, zmmword ptr [rsi + 320]",
        "vmovdqu64 zmm7, zmmword ptr [rsi + 384]",
        "vmovdqa64 zmmword ptr [rdi], zmm1",
        "vmovdqa64 zmmword ptr [rdi + 64], zmm2",
        "vmovdqa64 zmmword ptr [rdi + 128], zmm3",
        "vmovdqa64 zmmword ptr [rdi + 192], zmm4",
        "vmovdqa64 zmmword ptr [rdi + 256], zmm5",
        "vmovdqa64 zmmword ptr [rdi + 320], zmm6",
        "vmovdqa64 zmmword ptr [rdi + 384], zmm7",
        "add rsi, 448",
        "add rdi, 448",
        "sub rdx, 448",
        "jmp 22f",

        "21:",
        "vmovdqu64 zmm1, zmmword ptr [rsi]",
        "vmovdqu64 zmm2, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm3, zmmword ptr [rsi + 128]",
        "vmovdqu64 zmm4, zmmword ptr [rsi + 192]",
        "vmovdqu64 zmm5, zmmword ptr [rsi + 256]",
        "vmovdqu64 zmm6, zmmword ptr [rsi + 320]",
        "vmovdqu64 zmm7, zmmword ptr [rsi + 384]",
        "vmovdqu64 zmmword ptr [rdi], zmm1",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm2",
        "vmovdqu64 zmmword ptr [rdi + 128], zmm3",
        "vmovdqu64 zmmword ptr [rdi + 192], zmm4",
        "vmovdqu64 zmmword ptr [rdi + 256], zmm5",
        "vmovdqu64 zmmword ptr [rdi + 320], zmm6",
        "vmovdqu64 zmmword ptr [rdi + 384], zmm7",
        "add rsi, 448",
        "add rdi, 448",
        "sub rdx, 448",

        "22:",
        "vbroadcasti32x4 zmm8, xmmword ptr [r9 + {off_k512}]",
        "cmp rdx, 512",
        "jb 30f",
        ".balign 32",
        "3:",
        "vmovdqu64 zmm24, zmmword ptr [rsi]",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi], zmm24",
        "vpternlogd zmm0,  zmm16, zmm24, 0x96",

        "vmovdqu64 zmm25, zmmword ptr [rsi + 64]",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm25",
        "vpternlogd zmm1,  zmm17, zmm25, 0x96",

        "vmovdqu64 zmm26, zmmword ptr [rsi + 128]",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 128], zmm26",
        "vpternlogd zmm2,  zmm18, zmm26, 0x96",

        "vmovdqu64 zmm27, zmmword ptr [rsi + 192]",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 192], zmm27",
        "vpternlogd zmm3,  zmm19, zmm27, 0x96",

        "vmovdqu64 zmm28, zmmword ptr [rsi + 256]",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 256], zmm28",
        "vpternlogd zmm4,  zmm20, zmm28, 0x96",

        "vmovdqu64 zmm29, zmmword ptr [rsi + 320]",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 320], zmm29",
        "vpternlogd zmm5,  zmm21, zmm29, 0x96",

        "vmovdqu64 zmm30, zmmword ptr [rsi + 384]",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 384], zmm30",
        "vpternlogd zmm6,  zmm22, zmm30, 0x96",

        "vmovdqu64 zmm31, zmmword ptr [rsi + 448]",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 448], zmm31",
        "vpternlogd zmm7,  zmm23, zmm31, 0x96",

        "add rsi, 512",
        "add rdi, 512",
        "sub rdx, 512",
        "cmp rdx, 512",
        "jae 3b",

        "30:",
        "cmp rdx, 256",
        "jb 31f",

        "vmovdqu64 zmm24, zmmword ptr [rsi]",
        "vpclmulqdq zmm16, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi], zmm24",
        "vpternlogd zmm0,  zmm16, zmm24, 0x96",

        "vmovdqu64 zmm25, zmmword ptr [rsi + 64]",
        "vpclmulqdq zmm17, zmm1, zmm8, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm25",
        "vpternlogd zmm1,  zmm17, zmm25, 0x96",

        "vmovdqu64 zmm26, zmmword ptr [rsi + 128]",
        "vpclmulqdq zmm18, zmm2, zmm8, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 128], zmm26",
        "vpternlogd zmm2,  zmm18, zmm26, 0x96",

        "vmovdqu64 zmm27, zmmword ptr [rsi + 192]",
        "vpclmulqdq zmm19, zmm3, zmm8, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm8, 0x11",
        "vmovdqu64 zmmword ptr [rdi + 192], zmm27",
        "vpternlogd zmm3,  zmm19, zmm27, 0x96",

        "vbroadcasti32x4 zmm8, xmmword ptr [r9 + {off_k256}]",
        "vpclmulqdq zmm20, zmm4, zmm8, 0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8, 0x11",
        "vpternlogd zmm0,  zmm4, zmm20, 0x96",
        "vpclmulqdq zmm21, zmm5, zmm8, 0x00",
        "vpclmulqdq zmm5,  zmm5, zmm8, 0x11",
        "vpternlogd zmm1,  zmm5, zmm21, 0x96",
        "vpclmulqdq zmm22, zmm6, zmm8, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm8, 0x11",
        "vpternlogd zmm2,  zmm6, zmm22, 0x96",
        "vpclmulqdq zmm23, zmm7, zmm8, 0x00",
        "vpclmulqdq zmm7,  zmm7, zmm8, 0x11",
        "vpternlogd zmm3,  zmm7, zmm23, 0x96",

        "add rsi, 256",
        "add rdi, 256",
        "sub rdx, 256",
        "jmp 5f",

        "31:",
        // Parallel 7-way 8 -> 1 ZMM fold (k448..k64) -> saves 5 cycles latency over serial 8->4->1!
        "vbroadcasti32x4 zmm11, xmmword ptr [r9 + {off_k448}]",
        "vbroadcasti32x4 zmm12, xmmword ptr [r9 + {off_k384}]",
        "vbroadcasti32x4 zmm13, xmmword ptr [r9 + {off_k320}]",
        "vbroadcasti32x4 zmm14, xmmword ptr [r9 + {off_k256}]",
        "vbroadcasti32x4 zmm8,  xmmword ptr [r9 + {off_k192}]",
        "vbroadcasti32x4 zmm9,  xmmword ptr [r9 + {off_k128}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [r9 + {off_k64}]",
        "vpclmulqdq zmm16, zmm0, zmm11, 0x00",
        "vpclmulqdq zmm0,  zmm0, zmm11, 0x11",
        "vpclmulqdq zmm17, zmm1, zmm12, 0x00",
        "vpclmulqdq zmm1,  zmm1, zmm12, 0x11",
        "vpclmulqdq zmm18, zmm2, zmm13, 0x00",
        "vpclmulqdq zmm2,  zmm2, zmm13, 0x11",
        "vpclmulqdq zmm19, zmm3, zmm14, 0x00",
        "vpclmulqdq zmm3,  zmm3, zmm14, 0x11",
        "vpclmulqdq zmm20, zmm4, zmm8,  0x00",
        "vpclmulqdq zmm4,  zmm4, zmm8,  0x11",
        "vpclmulqdq zmm21, zmm5, zmm9,  0x00",
        "vpclmulqdq zmm5,  zmm5, zmm9,  0x11",
        "vpclmulqdq zmm22, zmm6, zmm10, 0x00",
        "vpclmulqdq zmm6,  zmm6, zmm10, 0x11",
        "vpternlogd zmm0,  zmm16, zmm7,  0x96",
        "vpternlogd zmm1,  zmm17, zmm2,  0x96",
        "vpternlogd zmm3,  zmm19, zmm18, 0x96",
        "vpternlogd zmm4,  zmm20, zmm5,  0x96",
        "vpternlogd zmm6,  zmm22, zmm21, 0x96",
        "vpternlogd zmm0,  zmm1,  zmm3,  0x96",
        "vpternlogd zmm0,  zmm4,  zmm6,  0x96",
        "jmp 7f",

        "4:",
        "cmp rdx, 192",
        "jb 6f",

        "vmovdqu64 zmm1, zmmword ptr [rsi]",
        "vmovdqu64 zmm2, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm3, zmmword ptr [rsi + 128]",
        "vmovdqu64 zmmword ptr [rdi], zmm1",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm2",
        "vmovdqu64 zmmword ptr [rdi + 128], zmm3",
        "add rsi, 192",
        "add rdi, 192",
        "sub rdx, 192",

        "5:",
        "vbroadcasti32x4 zmm8,  xmmword ptr [r9 + {off_k192}]",
        "vbroadcasti32x4 zmm9,  xmmword ptr [r9 + {off_k128}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [r9 + {off_k64}]",
        "vpclmulqdq zmm4, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm8, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm9, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm9, 0x11",
        "vpclmulqdq zmm6, zmm2, zmm10, 0x00",
        "vpclmulqdq zmm2, zmm2, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmm3, 0x96",
        "vpternlogd zmm1, zmm5, zmm2, 0x96",
        "vpternlogd zmm0, zmm1, zmm6, 0x96",
        "jmp 7f",

        "6:",
        "cmp rdx, 128",
        "jae 62f",
        "cmp rdx, 64",
        "jb 16f",
        "vbroadcasti32x4 zmm10, xmmword ptr [r9 + {off_k64}]",
        "vmovdqu64 zmm24, zmmword ptr [rsi]",
        "vpclmulqdq zmm4, zmm0, zmm10, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm10, 0x11",
        "vmovdqu64 zmmword ptr [rdi], zmm24",
        "vpternlogd zmm0, zmm4, zmm24, 0x96",
        "add rsi, 64",
        "add rdi, 64",
        "sub rdx, 64",
        "jmp 16f",

        "62:",
        "vbroadcasti32x4 zmm9,  xmmword ptr [r9 + {off_k128}]",
        "vbroadcasti32x4 zmm10, xmmword ptr [r9 + {off_k64}]",
        "vmovdqu64 zmm1, zmmword ptr [rsi]",
        "vmovdqu64 zmm24, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmmword ptr [rdi], zmm1",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm24",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm9, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm10, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmm24, 0x96",
        "vpternlogd zmm0, zmm1, zmm5, 0x96",
        "add rsi, 128",
        "add rdi, 128",
        "sub rdx, 128",
        "jmp 16f",

        "7:",
        "cmp rdx, 128",
        "jae 72f",
        "cmp rdx, 64",
        "jb 16f",
        "vmovdqu64 zmm24, zmmword ptr [rsi]",
        "vpclmulqdq zmm4, zmm0, zmm10, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm10, 0x11",
        "vmovdqu64 zmmword ptr [rdi], zmm24",
        "vpternlogd zmm0, zmm4, zmm24, 0x96",
        "add rsi, 64",
        "add rdi, 64",
        "sub rdx, 64",
        "jmp 16f",

        "72:",
        "cmp rdx, 192",
        "jae 73f",
        "vmovdqu64 zmm1, zmmword ptr [rsi]",
        "vmovdqu64 zmm24, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmmword ptr [rdi], zmm1",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm24",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm9, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm10, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmm24, 0x96",
        "vpternlogd zmm0, zmm1, zmm5, 0x96",
        "add rsi, 128",
        "add rdi, 128",
        "sub rdx, 128",
        "jmp 16f",

        "73:",
        "vmovdqu64 zmm1, zmmword ptr [rsi]",
        "vmovdqu64 zmm2, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm24, zmmword ptr [rsi + 128]",
        "vmovdqu64 zmmword ptr [rdi], zmm1",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm2",
        "vmovdqu64 zmmword ptr [rdi + 128], zmm24",
        "vpclmulqdq zmm4, zmm0, zmm8, 0x00",
        "vpclmulqdq zmm0, zmm0, zmm8, 0x11",
        "vpclmulqdq zmm5, zmm1, zmm9, 0x00",
        "vpclmulqdq zmm1, zmm1, zmm9, 0x11",
        "vpclmulqdq zmm6, zmm2, zmm10, 0x00",
        "vpclmulqdq zmm2, zmm2, zmm10, 0x11",
        "vpternlogd zmm0, zmm4, zmm24, 0x96",
        "vpternlogd zmm1, zmm5, zmm2, 0x96",
        "vpternlogd zmm0, zmm1, zmm6, 0x96",
        "add rsi, 192",
        "add rdi, 192",
        "sub rdx, 192",

        // Tail 0..63B: fused unmasked copy + parallel ZMM->YMM/XMM fold
        "16:",
        "vmovdqa xmm8, xmmword ptr [r9 + {off_k16}]",
        "cmp rdx, 32",
        "jae 25f",
        "cmp rdx, 16",
        "jb 24f",

        "vmovdqu xmm1, xmmword ptr [rsi]",
        "vmovdqu xmmword ptr [rdi], xmm1",
        "vmovdqu64 zmm9, zmmword ptr [r9 + {off_kp16}]",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm5, zmm0, zmm9, 0x11",
        "vpxord zmm4, zmm4, zmm5",
        "vextracti64x4 ymm5, zmm4, 1",
        "vpxord ymm4, ymm4, ymm5",
        "vextracti128 xmm0, ymm4, 1",
        "vpternlogd xmm0, xmm4, xmm1, 0x96",
        "add rsi, 16",
        "add rdi, 16",
        "sub rdx, 16",
        "jmp 18f",

        "25:",
        "vmovdqu ymm1, ymmword ptr [rsi]",
        "vmovdqu ymmword ptr [rdi], ymm1",
        "vmovdqu64 zmm9, zmmword ptr [r9 + {off_kp32}]",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm5, zmm0, zmm9, 0x11",
        "vpxord zmm4, zmm4, zmm5",
        "vextracti64x4 ymm5, zmm4, 1",
        "vpternlogd ymm4, ymm5, ymm1, 0x96",
        "add rsi, 32",
        "add rdi, 32",
        "sub rdx, 32",
        "cmp rdx, 16",
        "jb 26f",

        "vmovdqu xmm1, xmmword ptr [rsi]",
        "vmovdqu xmmword ptr [rdi], xmm1",
        "vmovdqu ymm9, ymmword ptr [r9 + {off_kymm}]",
        "vpclmulqdq ymm5, ymm4, ymm9, 0x00",
        "vpclmulqdq ymm4, ymm4, ymm9, 0x11",
        "vpxor ymm4, ymm4, ymm5",
        "vextracti128 xmm0, ymm4, 1",
        "vpternlogd xmm0, xmm4, xmm1, 0x96",
        "add rsi, 16",
        "add rdi, 16",
        "sub rdx, 16",
        "jmp 18f",

        "26:",
        "vextracti128 xmm5, ymm4, 1",
        "vpclmulqdq xmm0, xmm4, xmm8, 0x00",
        "vpclmulqdq xmm4, xmm4, xmm8, 0x11",
        "vpternlogd xmm0, xmm4, xmm5, 0x96",
        "jmp 18f",

        "24:",
        "vmovdqu64 zmm9, zmmword ptr [r9 + {off_kzmm}]",
        "vpclmulqdq zmm4, zmm0, zmm9, 0x00",
        "vpclmulqdq zmm5, zmm0, zmm9, 0x11",
        "vpxord zmm4, zmm4, zmm5",
        "vextracti64x4 ymm5, zmm4, 1",
        "vpxord ymm4, ymm4, ymm5",
        "vextracti128 xmm5, ymm4, 1",
        "vextracti32x4 xmm0, zmm0, 3",
        "vpternlogd xmm0, xmm4, xmm5, 0x96",

        "18:",
        "test rdx, rdx",
        "jz 19f",
        "vmovdqu xmm1, xmmword ptr [rsi + rdx - 16]",
        "vmovdqu xmmword ptr [rdi + rdx - 16], xmm1",
        "lea rax, [r9 + rdx + {off_shuf}]",
        "vmovdqu xmm3, xmmword ptr [rax]",
        "vpshufb xmm2, xmm0, xmmword ptr [rax + 16]",
        "vpshufb xmm0, xmm0, xmm3",
        "vpblendvb xmm2, xmm1, xmm2, xmm3",
        "vpclmulqdq xmm4, xmm0, xmm8, 0x00",
        "vpclmulqdq xmm0, xmm0, xmm8, 0x11",
        "vpternlogd xmm0, xmm4, xmm2, 0x96",

        "19:",
        "vpclmulqdq xmm4, xmm0, xmm8, 0x10",
        "vpsrldq xmm0, xmm0, 8",
        "vpxor xmm0, xmm0, xmm4",

        "vmovdqa xmm7, xmmword ptr [r9 + {off_poly}]",
        "vpclmulqdq xmm4, xmm0, xmm7, 0x00",
        "vpclmulqdq xmm4, xmm4, xmm7, 0x10",
        "vpxor xmm0, xmm0, xmm4",

        "vpextrd eax, xmm0, 2",
        "not eax",
        "mov dword ptr [r11], eax",
        "vzeroupper",
        "ret",
        consts = sym CRC_CONSTS,
        off_init = const OFF_INIT_MASK,
        off_kzmm = const OFF_K_ZMM_TO_XMM,
        off_kp16 = const OFF_K_ZMM_PLUS16,
        off_kymm = const OFF_K_YMM_32_16,
        off_kp32 = const OFF_K_ZMM_PLUS32,
        off_k16 = const OFF_K16,
        off_k64 = const OFF_K64,
        off_k128 = const OFF_K128,
        off_k192 = const OFF_K192,
        off_k256 = const OFF_K256,
        off_k320 = const OFF_K320,
        off_k384 = const OFF_K384,
        off_k448 = const OFF_K448,
        off_k512 = const OFF_K512,
        off_poly = const OFF_POLYMU64,
        off_shuf = const OFF_SHUF,
        off_lin = const OFF_LINEAR,
    );
}

/// SSE4.1 + SSSE3 + PCLMULQDQ IEEE CRC32 for `len >= 16` (`initial == 0`).
/// Args (sysv64): rdi = ptr, rsi = len (>= 16).
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn crc32_pclmul_sse(ptr: *const u8, len: usize) -> u32 {
    core::arch::naked_asm!(
        "lea rdx, [rip + {consts}]",
        "movdqu xmm0, xmmword ptr [rdi]",
        "pxor xmm0, xmmword ptr [rdx + {off_init}]",
        "cmp rsi, 64",
        "jb 2f",

        "movdqu xmm1, xmmword ptr [rdi + 16]",
        "movdqu xmm2, xmmword ptr [rdi + 32]",
        "movdqu xmm3, xmmword ptr [rdi + 48]",
        "add rdi, 64",
        "sub rsi, 64",

        "movdqa xmm8, xmmword ptr [rdx + {off_k64}]",
        "cmp rsi, 64",
        "jb 11f",
        ".balign 16",
        "10:",
        "movdqa xmm4, xmm0",
        "pclmulqdq xmm0, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "movdqu xmm5, xmmword ptr [rdi]",
        "pxor xmm0, xmm4",
        "pxor xmm0, xmm5",

        "movdqa xmm4, xmm1",
        "pclmulqdq xmm1, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "movdqu xmm5, xmmword ptr [rdi + 16]",
        "pxor xmm1, xmm4",
        "pxor xmm1, xmm5",

        "movdqa xmm4, xmm2",
        "pclmulqdq xmm2, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "movdqu xmm5, xmmword ptr [rdi + 32]",
        "pxor xmm2, xmm4",
        "pxor xmm2, xmm5",

        "movdqa xmm4, xmm3",
        "pclmulqdq xmm3, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "movdqu xmm5, xmmword ptr [rdi + 48]",
        "pxor xmm3, xmm4",
        "pxor xmm3, xmm5",

        "add rdi, 64",
        "sub rsi, 64",
        "cmp rsi, 64",
        "jae 10b",

        "11:",
        "movdqa xmm8, xmmword ptr [rdx + {off_k16}]",
        "movdqa xmm4, xmm0",
        "pclmulqdq xmm0, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "pxor xmm0, xmm4",
        "pxor xmm0, xmm1",

        "movdqa xmm4, xmm0",
        "pclmulqdq xmm0, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "pxor xmm0, xmm4",
        "pxor xmm0, xmm2",

        "movdqa xmm4, xmm0",
        "pclmulqdq xmm0, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "pxor xmm0, xmm4",
        "pxor xmm0, xmm3",
        "jmp 3f",

        "2:",
        "add rdi, 16",
        "sub rsi, 16",
        "movdqa xmm8, xmmword ptr [rdx + {off_k16}]",

        "3:",
        "cmp rsi, 16",
        "jb 4f",
        ".balign 16",
        "30:",
        "movdqa xmm4, xmm0",
        "pclmulqdq xmm0, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "movdqu xmm5, xmmword ptr [rdi]",
        "pxor xmm0, xmm4",
        "pxor xmm0, xmm5",
        "add rdi, 16",
        "sub rsi, 16",
        "cmp rsi, 16",
        "jae 30b",

        "4:",
        "test rsi, rsi",
        "jz 5f",
        "movdqu xmm1, xmmword ptr [rdi + rsi - 16]",
        "lea rax, [rdx + rsi + {off_shuf}]",
        "movdqu xmm3, xmmword ptr [rax]",
        "movdqu xmm5, xmmword ptr [rax + 16]",
        "movdqa xmm2, xmm0",
        "pshufb xmm2, xmm5",
        "pshufb xmm0, xmm3",
        "movdqa xmm4, xmm0",
        "movdqa xmm0, xmm3",
        "pblendvb xmm1, xmm2",
        "movdqa xmm0, xmm4",
        "pclmulqdq xmm0, xmm8, 0x00",
        "pclmulqdq xmm4, xmm8, 0x11",
        "pxor xmm0, xmm4",
        "pxor xmm0, xmm1",

        "5:",
        "movdqa xmm4, xmm0",
        "pclmulqdq xmm4, xmm8, 0x10",
        "psrldq xmm0, 8",
        "pxor xmm0, xmm4",

        "movdqa xmm7, xmmword ptr [rdx + {off_poly}]",
        "movdqa xmm4, xmm0",
        "pclmulqdq xmm4, xmm7, 0x00",
        "pclmulqdq xmm4, xmm7, 0x10",
        "pxor xmm0, xmm4",

        "pextrd eax, xmm0, 2",
        "not eax",
        "ret",
        consts = sym CRC_CONSTS,
        off_init = const OFF_INIT_MASK,
        off_k16 = const OFF_K16,
        off_k64 = const OFF_K64,
        off_poly = const OFF_POLYMU64,
        off_shuf = const OFF_SHUF,
    );
}

#[cold]
#[inline(never)]
fn crc32_ge16_slow(ptr: *const u8, len: usize) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        let tier = simd_tier();
        if tier == 3 {
            // SAFETY: `len >= 16` and runtime CPUID + XCR0 guard verified Tier 3.
            return unsafe { crc32_avx512(ptr, len) };
        }
        if tier == 2 {
            // SAFETY: `len >= 16` and runtime CPUID guard verified SSE2 + SSSE3 + SSE4.1 + PCLMULQDQ.
            return unsafe { crc32_pclmul_sse(ptr, len) };
        }
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    crc32_scalar_update(0, slice)
}

/// Standard IEEE 802.3 CRC32 (runtime-dispatched AVX-512 VPCLMULQDQ / SSE4.1 PCLMULQDQ / scalar).
#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        let len = data.len();
        if len >= 16 {
            if simd_tier_is_avx512() {
                // SAFETY: CPUID + xgetbv(0) verified AVX2+AVX512F/DQ/BW/VL/VBMI+VPCLMULQDQ+XCR0(0xE6),
                // `len >= 16`; `16..=63` touches only XMM0..8 + YMM/ZMM16..19, `>= 64` executes `vzeroupper`.
                return unsafe { crc32_avx512(data.as_ptr(), len) };
            }
            return crc32_ge16_slow(data.as_ptr(), len);
        }
    }
    crc32_scalar_update(0, data)
}

#[inline(always)]
fn crc32_ge16(ptr: *const u8, len: usize) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_tier_is_avx512() {
            // SAFETY: `len >= 16` and runtime CPUID + XCR0 guard verified Tier 3.
            return unsafe { crc32_avx512(ptr, len) };
        }
        crc32_ge16_slow(ptr, len)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
        crc32_scalar_update(0, slice)
    }
}

#[inline(always)]
fn pack_fabric_hdr_lo(cluster_id: u16, msg_type: u8, payload_len: usize) -> u64 {
    FABRIC_HDR_PREFIX_U64
        | ((msg_type as u64) << 24)
        | ((cluster_id as u64) << 32)
        | ((payload_len as u64) << 48)
}

#[inline(always)]
unsafe fn write_eth_header(dst_ptr: *mut u8, dst_mac: [u8; 6], src_mac: [u8; 6]) {
    unsafe {
        core::ptr::copy_nonoverlapping(dst_mac.as_ptr(), dst_ptr, 6);
        core::ptr::copy_nonoverlapping(src_mac.as_ptr(), dst_ptr.add(6), 6);
        core::ptr::write_unaligned(dst_ptr.add(12) as *mut u16, ETHERTYPE_CHAOS_FABRIC.to_be());
    }
}

/// Write Ethernet II header, `chaOS` fabric header, and trailing CRC32 around a payload
/// already placed at `dst[ETH_HDR_LEN + FABRIC_HDR_LEN..][..payload_len]`.
#[inline]
fn write_fabric_envelope(
    dst: &mut [u8],
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    cluster_id: u16,
    msg_type: u8,
    seq: u64,
    payload_len: usize,
) -> usize {
    let p_end = ETH_HDR_LEN + FABRIC_HDR_LEN + payload_len;
    let total = p_end + FABRIC_CRC_LEN;
    debug_assert!(dst.len() >= total);
    let hdr_lo = pack_fabric_hdr_lo(cluster_id, msg_type, payload_len);
    unsafe {
        let p = dst.as_mut_ptr();
        write_eth_header(p, dst_mac, src_mac);
        core::ptr::write_unaligned(p.add(ETH_HDR_LEN) as *mut u64, hdr_lo.to_le());
        core::ptr::write_unaligned(p.add(ETH_HDR_LEN + 8) as *mut u64, seq.to_le());
        let sum = crc32_ge16(p.add(ETH_HDR_LEN), FABRIC_HDR_LEN + payload_len);
        core::ptr::write_unaligned(p.add(p_end) as *mut u32, sum.to_le());
    }
    total
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_fabric_frame_slow(
    dst: &mut [u8],
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    cluster_id: u16,
    msg_type: u8,
    seq: u64,
    payload: &[u8],
    hdr_lo: u64,
) -> usize {
    let plen = payload.len();
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == 3 {
        unsafe {
            let dp = dst.as_mut_ptr();
            write_eth_header(dp, dst_mac, src_mac);
            encode_fused_avx512(dp.add(ETH_HDR_LEN), payload.as_ptr(), plen, hdr_lo, seq);
        }
        return MIN_FRAME_LEN + plen;
    }

    let _ = hdr_lo;
    unsafe {
        let dp = dst.as_mut_ptr();
        core::ptr::copy_nonoverlapping(
            payload.as_ptr(),
            dp.add(ETH_HDR_LEN + FABRIC_HDR_LEN),
            plen,
        );
    }
    write_fabric_envelope(dst, dst_mac, src_mac, cluster_id, msg_type, seq, plen)
}

/// Encode a complete Ethernet + `chaOS` fabric frame (`0x88B5`) into `dst`, returning total bytes written.
#[inline]
pub fn encode_fabric_frame(
    dst: &mut [u8],
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    cluster_id: u16,
    msg_type: u8,
    seq: u64,
    payload: &[u8],
) -> Option<usize> {
    let plen = payload.len();
    if plen > u16::MAX as usize {
        return None;
    }
    let total = MIN_FRAME_LEN + plen;
    if dst.len() < total {
        return None;
    }

    let hdr_lo = pack_fabric_hdr_lo(cluster_id, msg_type, plen);

    #[cfg(target_arch = "x86_64")]
    if simd_tier_is_avx512() {
        // SAFETY: `dst.len() >= 34 + plen`, `payload.len() == plen`, and Tier 3 CPUID + XCR0
        // verified AVX2 + AVX-512F/DQ/BW/VL/VBMI + VPCLMULQDQ.
        unsafe {
            let dp = dst.as_mut_ptr();
            write_eth_header(dp, dst_mac, src_mac);
            encode_fused_avx512(dp.add(ETH_HDR_LEN), payload.as_ptr(), plen, hdr_lo, seq);
        }
        return Some(total);
    }

    Some(encode_fabric_frame_slow(
        dst, dst_mac, src_mac, cluster_id, msg_type, seq, payload, hdr_lo,
    ))
}

/// Decode and CRC32-validate a raw Ethernet frame as a `chaOS` fabric (`0x88B5`) message.
#[inline(always)]
pub fn decode_fabric_frame(frame: &[u8]) -> Option<FabricFrame<'_>> {
    let flen = frame.len();
    if flen < MIN_FRAME_LEN {
        return None;
    }

    let ptr = frame.as_ptr();
    // SAFETY: `flen >= 34`, so bytes `0..34` are strictly in-bounds.
    let w12 = unsafe { u64::from_le(core::ptr::read_unaligned(ptr.add(12) as *const u64)) };
    if (w12 & EXPECTED_HDR_5B_MASK) != EXPECTED_HDR_5B_VAL {
        return None;
    }

    let payload_len =
        unsafe { u16::from_le(core::ptr::read_unaligned(ptr.add(20) as *const u16)) } as usize;
    if payload_len > flen - MIN_FRAME_LEN {
        return None;
    }

    let crc_len = FABRIC_HDR_LEN + payload_len;
    let p_end = ETH_HDR_LEN + crc_len;
    let expected = unsafe { u32::from_le(core::ptr::read_unaligned(ptr.add(p_end) as *const u32)) };
    if crc32_ge16(unsafe { ptr.add(ETH_HDR_LEN) }, crc_len) != expected {
        return None;
    }

    let msg_type = (w12 >> 40) as u8;
    let cluster_id = (w12 >> 48) as u16;
    let seq = unsafe { u64::from_le(core::ptr::read_unaligned(ptr.add(22) as *const u64)) };
    let mut dst_mac = [0u8; 6];
    let mut src_mac = [0u8; 6];
    unsafe {
        core::ptr::copy_nonoverlapping(ptr, dst_mac.as_mut_ptr(), 6);
        core::ptr::copy_nonoverlapping(ptr.add(6), src_mac.as_mut_ptr(), 6);
    }

    Some(FabricFrame {
        src_mac,
        dst_mac,
        msg_type,
        cluster_id,
        seq,
        payload: unsafe {
            core::slice::from_raw_parts(ptr.add(ETH_HDR_LEN + FABRIC_HDR_LEN), payload_len)
        },
    })
}

/// Polling zero-IP raw Layer-2 Ethernet fabric over `virtio-net-pci`.
pub struct L2Fabric {
    pub pci: PciDevice,
    mac: [u8; 6],
    ip_mtu: usize,
    rx: RxRing,
    tx: TxRing,
    tx_seq: u64,
    tx_frames: u64,
    rx_frames: u64,
    rx_dropped: u64,
}

impl L2Fabric {
    #[inline]
    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    #[inline]
    pub fn ip_mtu(&self) -> usize {
        self.ip_mtu
    }

    /// Maximum single-frame payload bytes (e.g. `8980` bytes on an MTU 9000 fabric VLAN).
    #[inline]
    pub fn max_payload_len(&self) -> usize {
        self.ip_mtu.saturating_sub(FABRIC_HDR_LEN + FABRIC_CRC_LEN)
    }

    #[inline]
    pub fn tx_frames(&self) -> u64 {
        self.tx_frames
    }

    #[inline]
    pub fn rx_frames(&self) -> u64 {
        self.rx_frames
    }

    #[inline]
    pub fn rx_dropped(&self) -> u64 {
        self.rx_dropped
    }

    /// Return `true` when at least one completed RX frame is waiting in the virtqueue.
    #[inline]
    pub fn has_rx_ready(&self) -> bool {
        self.rx.queue.has_used()
    }

    /// Return `true` when the RX virtqueue is wired to a PCI MSI-X wakeup vector.
    #[inline]
    pub fn rx_irq_capable(&self) -> bool {
        self.rx.queue.irq_capable()
    }

    /// Enable (`true`) or suppress (`false`) RX virtqueue MSI-X wakeups.
    #[inline]
    pub fn set_rx_irq(&mut self, enable: bool) {
        self.rx.queue.set_interrupts(enable);
    }

    /// Encode a payload directly into a VirtIO TX DMA slot (zero intermediate copy) and ring the doorbell.
    #[inline]
    pub fn send_with<F>(
        &mut self,
        dst_mac: [u8; 6],
        cluster_id: u16,
        msg_type: u8,
        write_payload: F,
    ) -> Option<u64>
    where
        F: FnOnce(&mut [u8]) -> Option<usize>,
    {
        let seq = self.send_with_queued(dst_mac, cluster_id, msg_type, write_payload)?;
        self.tx.queue.notify();
        Some(seq)
    }

    /// Encode a payload directly into a VirtIO TX DMA slot without ringing the doorbell yet.
    ///
    /// Call [`Self::flush_tx`] after queuing a burst of frames to amortize KVM VMEXIT cost.
    pub fn send_with_queued<F>(
        &mut self,
        dst_mac: [u8; 6],
        cluster_id: u16,
        msg_type: u8,
        write_payload: F,
    ) -> Option<u64>
    where
        F: FnOnce(&mut [u8]) -> Option<usize>,
    {
        let max_payload = self.max_payload_len();
        let desc_idx = self.tx.pop_free()?;
        let seq = self.tx_seq.wrapping_add(1);
        let mac = self.mac;
        let frame_len = {
            let slot = self.tx.slot_slice_mut(desc_idx);
            slot[..VIRTIO_NET_HDR_LEN].fill(0);
            let dst = &mut slot[VIRTIO_NET_HDR_LEN..];
            let p_start = ETH_HDR_LEN + FABRIC_HDR_LEN;
            let avail = dst
                .len()
                .saturating_sub(p_start + FABRIC_CRC_LEN)
                .min(max_payload);
            if let Some(payload_len) = write_payload(&mut dst[p_start..p_start + avail]) {
                if payload_len > avail || payload_len > u16::MAX as usize {
                    None
                } else {
                    Some(write_fabric_envelope(
                        dst,
                        dst_mac,
                        mac,
                        cluster_id,
                        msg_type,
                        seq,
                        payload_len,
                    ))
                }
            } else {
                None
            }
        };
        let Some(frame_len) = frame_len else {
            self.tx.push_free(desc_idx);
            return None;
        };
        let phys = self.tx.slot_phys(desc_idx);
        let total = (VIRTIO_NET_HDR_LEN + frame_len) as u32;
        self.tx.queue.push_desc(desc_idx, phys, total, false);
        self.tx_seq = seq;
        self.tx_frames = self.tx_frames.saturating_add(1);
        Some(seq)
    }

    /// Ring the TX virtqueue doorbell for all frames queued via [`Self::send_with_queued`] or [`Self::send_queued`].
    #[inline]
    pub fn flush_tx(&self) {
        self.tx.queue.notify();
    }

    /// Queue one `chaOS` raw L2 fabric frame (`0x88B5`) to `dst_mac` without ringing the TX doorbell.
    #[inline]
    pub fn send_queued(
        &mut self,
        dst_mac: [u8; 6],
        cluster_id: u16,
        msg_type: u8,
        payload: &[u8],
    ) -> Option<u64> {
        let max_payload = self.max_payload_len();
        if payload.len() > max_payload {
            return None;
        }
        let desc_idx = self.tx.pop_free()?;
        let seq = self.tx_seq.wrapping_add(1);
        let mac = self.mac;
        let frame_len = {
            let slot = self.tx.slot_slice_mut(desc_idx);
            slot[..VIRTIO_NET_HDR_LEN].fill(0);
            let dst = &mut slot[VIRTIO_NET_HDR_LEN..];
            encode_fabric_frame(dst, dst_mac, mac, cluster_id, msg_type, seq, payload)
        };
        let Some(frame_len) = frame_len else {
            self.tx.push_free(desc_idx);
            return None;
        };
        let phys = self.tx.slot_phys(desc_idx);
        let total = (VIRTIO_NET_HDR_LEN + frame_len) as u32;
        self.tx.queue.push_desc(desc_idx, phys, total, false);
        self.tx_seq = seq;
        self.tx_frames = self.tx_frames.saturating_add(1);
        Some(seq)
    }

    /// Transmit one `chaOS` raw L2 fabric frame (`0x88B5`) to `dst_mac`.
    /// Returns the assigned monotonic sequence number on success.
    #[inline]
    pub fn send(
        &mut self,
        dst_mac: [u8; 6],
        cluster_id: u16,
        msg_type: u8,
        payload: &[u8],
    ) -> Option<u64> {
        let seq = self.send_queued(dst_mac, cluster_id, msg_type, payload)?;
        self.flush_tx();
        Some(seq)
    }

    /// Queue one broadcast `chaOS` raw L2 fabric frame without ringing the TX doorbell.
    #[inline]
    pub fn broadcast_queued(
        &mut self,
        cluster_id: u16,
        msg_type: u8,
        payload: &[u8],
    ) -> Option<u64> {
        self.send_queued(BROADCAST_MAC, cluster_id, msg_type, payload)
    }

    /// Broadcast one `chaOS` raw L2 fabric frame across the dedicated L2 VLAN.
    #[inline]
    pub fn broadcast(&mut self, cluster_id: u16, msg_type: u8, payload: &[u8]) -> Option<u64> {
        self.send(BROADCAST_MAC, cluster_id, msg_type, payload)
    }

    /// Poll RX virtqueue and invoke `on_frame` for every valid `0x88B5` fabric frame addressed
    /// to our unicast MAC or broadcast. Frames sent by our own MAC (loopback), addressed to other
    /// stations, or failing CRC32 are ignored/dropped automatically.
    pub fn poll_recv<F>(&mut self, mut on_frame: F) -> usize
    where
        F: FnMut(FabricFrame<'_>),
    {
        self.tx.reclaim();
        let mut delivered = 0usize;
        let mut recycled = 0usize;
        while let Some((rx_idx, used_len)) = self.rx.queue.poll_used() {
            let frame_len = (used_len as usize).saturating_sub(VIRTIO_NET_HDR_LEN);
            let max_frame = self.rx.slot_size.saturating_sub(VIRTIO_NET_HDR_LEN);
            let end = VIRTIO_NET_HDR_LEN + frame_len.min(max_frame);
            {
                let raw = &self.rx.slot_slice(rx_idx)[VIRTIO_NET_HDR_LEN..end];
                if let Some(frame) = decode_fabric_frame(raw) {
                    if frame.src_mac != self.mac
                        && (frame.dst_mac == self.mac || frame.dst_mac == BROADCAST_MAC)
                    {
                        self.rx_frames = self.rx_frames.saturating_add(1);
                        delivered += 1;
                        on_frame(frame);
                    }
                } else {
                    self.rx_dropped = self.rx_dropped.saturating_add(1);
                }
            }
            self.rx.recycle_no_notify(rx_idx);
            recycled += 1;
        }
        if recycled > 0 {
            self.rx.notify();
        }
        delivered
    }
}

/// Probe and initialize a `virtio-net-pci` NIC in pure raw Layer-2 fabric mode.
pub fn init_l2_fabric(ecam: &Ecam, pci: PciDevice, dma: &mut DmaAllocator) -> Option<L2Fabric> {
    let rings = init_virtio_net_rings(ecam, pci, [0x52, 0x54, 0x00, 0x88, 0xB5, 0x01], dma)?;
    let mac = rings.mac;
    let ip_mtu = rings.ip_mtu;
    let rx_irq = rings.rx_irq;

    let fabric = L2Fabric {
        pci,
        mac,
        ip_mtu,
        rx: rings.rx,
        tx: rings.tx,
        tx_seq: 0,
        tx_frames: 0,
        rx_frames: 0,
        rx_dropped: 0,
    };

    crate::kprintln!(
        "[l2]   virtio-net {:02x}:{:02x}.{} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} mtu={} ethertype={:#06x} max_payload={}B msix={} (raw L2 fabric ready)",
        pci.addr.bus,
        pci.addr.dev,
        pci.addr.func,
        mac[0],
        mac[1],
        mac[2],
        mac[3],
        mac[4],
        mac[5],
        ip_mtu,
        ETHERTYPE_CHAOS_FABRIC,
        fabric.max_payload_len(),
        if rx_irq { "on" } else { "off" },
    );
    Some(fabric)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fabric_frame_roundtrip_and_crc_tamper_rejection() {
        let mut wire = [0u8; 256];
        let src = [0x02, 0xca, 0xfe, 0x00, 0x00, 0x01];
        let dst = BROADCAST_MAC;
        let payload = b"wal-record-payload-42";

        let n = encode_fabric_frame(&mut wire, dst, src, 7, 1, 99, payload).unwrap();
        let dec = decode_fabric_frame(&wire[..n]).unwrap();
        assert_eq!(dec.src_mac, src);
        assert_eq!(dec.dst_mac, dst);
        assert_eq!(dec.cluster_id, 7);
        assert_eq!(dec.msg_type, 1);
        assert_eq!(dec.seq, 99);
        assert_eq!(dec.payload, payload);

        // Flip 1 bit in payload -> CRC32 must reject
        wire[ETH_HDR_LEN + FABRIC_HDR_LEN] ^= 0x01;
        assert_eq!(decode_fabric_frame(&wire[..n]), None);
    }

    #[test]
    fn crc32_tiers_match_scalar_all_lengths() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        let mut buf = [0u8; 4096];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i.wrapping_mul(73).wrapping_add(19) ^ (i >> 3)) as u8;
        }
        for len in 0..=600 {
            let exp = crc32_scalar_update(0, &buf[..len]);
            assert_eq!(crc32(&buf[..len]), exp, "crc32 mismatch len={len}");
            #[cfg(target_arch = "x86_64")]
            if len >= 16 && simd_tier() >= 2 {
                let sse = unsafe { crc32_pclmul_sse(buf.as_ptr(), len) };
                assert_eq!(sse, exp, "sse crc32 mismatch len={len}");
            }
        }
        for &len in &[1024usize, 1480, 2048, 2049, 2500, 4096] {
            let exp = crc32_scalar_update(0, &buf[..len]);
            assert_eq!(crc32(&buf[..len]), exp, "crc32 mismatch len={len}");
        }
        // Exhaustive sparse 4-term fold boundary & alignment verification
        let mut big = [0u8; 18500];
        for (i, b) in big.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131).wrapping_add(7) ^ (i >> 5)) as u8;
        }
        for off in [0usize, 1, 7, 14, 15, 31, 32, 47, 63] {
            for &len in &[
                8064usize, 8128, 8192, 8208, 8832, 8959, 8960, 8975, 8976, 8995, 8996, 9024, 10000,
                18000,
            ] {
                let slice = &big[off..off + len];
                let exp = crc32_scalar_update(0, slice);
                assert_eq!(
                    crc32(slice),
                    exp,
                    "sparse crc32 mismatch off={off} len={len}"
                );
            }
        }
    }
}
