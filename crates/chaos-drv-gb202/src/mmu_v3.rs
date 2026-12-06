//! NVIDIA Blackwell (`GB202`/`GB100`) & Hopper (`GH100`) 6-level 57-bit MMU V3
//! page-table entry encoders and VF MMU TLB invalidation.
//!
//! Ported from MIT-licensed `nvdriver` (Copyright (c) 2026 QuixiAI / Eric Hartford).
//! Matches NVIDIA `uvm_blackwell_mmu.c` / `uvm_hopper_mmu.c` / `dev_mmu.h`:
//! - Depth 0: PDE4 (`[56:56]`, 1 bit, 2 x 8 B, 4 KiB-aligned)
//! - Depth 1: PDE3 (`[55:47]`, 9 bits, 512 x 8 B, 4 KiB)
//! - Depth 2: PDE2 (`[46:38]`, 9 bits, or 256 GiB leaf PTE on Blackwell discrete)
//! - Depth 3: PDE1 (`[37:29]`, 9 bits, or 512 MiB leaf PTE)
//! - Depth 4: PDE0 (`[28:21]`, 8 bits, 256 dual entries x 16 B: low = BIG 64K / 2 MiB leaf, high = SMALL 4K)
//! - Depth 5: PTE_64K (`[20:16]`, 5 bits, 256 B) / PTE_4K (`[20:12]`, 9 bits, 4 KiB)

use chaos_pci::MmioRegion;

pub const PAGE_4K: u64 = 1 << 12;
pub const PAGE_64K: u64 = 1 << 16;
pub const PAGE_2M: u64 = 1 << 21;
pub const PAGE_512M: u64 = 1 << 29;
pub const PAGE_256G: u64 = 1 << 38;
pub const NUM_VA_BITS: u32 = 57;

/// Supported page-size bitmask for Blackwell discrete (`GB202` / `GB100`).
pub const BLACKWELL_PAGE_SIZES: u64 = PAGE_256G | PAGE_512M | PAGE_2M | PAGE_64K | PAGE_4K;

/// Turing–Blackwell VF PRI MMU TLB invalidation registers.
pub const NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB: usize = 0x00B8_30A0;
pub const NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_UPDB: usize = 0x00B8_30A4;
pub const NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE: usize = 0x00B8_30B0;

/// Memory access protection for MMU V3 PTEs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    ReadOnly,
    ReadWrite,
    ReadWriteAtomic,
}

/// `NV_MMU_VER3_PTE_APERTURE_*` (bits 2:1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Video,
    Peer(u8),
    SystemCoherent,
    SystemNonCoherent,
}

/// `NV_MMU_VER3_PDE_APERTURE_*` (bits 2:1).
pub const PDE_APERTURE_INVALID: u64 = 0 << 1;
pub const PDE_APERTURE_VIDEO_MEMORY: u64 = 1 << 1;
pub const PDE_APERTURE_SYSTEM_COHERENT_MEMORY: u64 = 2 << 1;
pub const PDE_APERTURE_SYSTEM_NON_COHERENT_MEMORY: u64 = 3 << 1;

/// `NV_MMU_VER3_PDE_PCF_*` (bits 5:3).
pub const PDE_PCF_VALID_CACHED_ATS_ALLOWED: u64 = 0x0;
pub const PDE_PCF_VALID_UNCACHED_ATS_ALLOWED: u64 = 0x1;
pub const PDE_PCF_VALID_CACHED_ATS_NOT_ALLOWED: u64 = 0x2;
pub const PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED: u64 = 0x3;
pub const PDE_PCF_INVALID_ATS_ALLOWED: u64 = 0x0;
pub const PDE_PCF_SPARSE_ATS_ALLOWED: u64 = 0x1;
pub const PDE_PCF_INVALID_ATS_NOT_ALLOWED: u64 = 0x2;
pub const PDE_PCF_SPARSE_ATS_NOT_ALLOWED: u64 = 0x3;

pub const PTE_VALID_TRUE: u64 = 1 << 0;

/// Invalid PTE PCF encodings (`VALID = 0`).
pub const PTE_PCF_INVALID: u64 = 0x00;
pub const PTE_PCF_SPARSE: u64 = 0x01;
pub const PTE_PCF_MAPPING_NOWHERE: u64 = 0x02;
pub const PTE_PCF_NO_VALID_4KB_PAGE: u64 = 0x03;

/// Valid PTE PCF encodings (`VALID = 1`).
pub const PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACE: u64 = 0x00;
pub const PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE: u64 = 0x01;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACE: u64 = 0x08;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACE: u64 = 0x09;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACE: u64 = 0x0C;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACE: u64 = 0x0D;
pub const PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD: u64 = 0x10;
pub const PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD: u64 = 0x11;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACD: u64 = 0x18;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD: u64 = 0x19;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACD: u64 = 0x1C;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD: u64 = 0x1D;
pub const PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD: u64 = 0x1F;

/// `NV_MMU_PTE_KIND_*` (bits 11:8).
pub const PTE_KIND_PITCH: u64 = 0x0;
pub const PTE_KIND_GENERIC_MEMORY: u64 = 0x6;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xF;

/// Extract the 6 Blackwell 57-bit VA indices `(pde4, pde3, pde2, pde1, pde0, pte4k)`.
#[inline]
pub const fn va_indices_4k(va: u64) -> (u16, u16, u16, u16, u16, u16) {
    (
        ((va >> 56) & 0x1) as u16,
        ((va >> 47) & 0x1FF) as u16,
        ((va >> 38) & 0x1FF) as u16,
        ((va >> 29) & 0x1FF) as u16,
        ((va >> 21) & 0xFF) as u16,
        ((va >> 12) & 0x1FF) as u16,
    )
}

#[inline]
pub const fn pte_pcf(prot: Protection, cached: bool, access_counters_enabled: bool) -> u64 {
    match (access_counters_enabled, prot, cached) {
        (true, Protection::ReadOnly, true) => PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACE,
        (true, Protection::ReadOnly, false) => PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACE,
        (true, Protection::ReadWrite, true) => PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACE,
        (true, Protection::ReadWrite, false) => PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACE,
        (true, Protection::ReadWriteAtomic, true) => PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACE,
        (true, Protection::ReadWriteAtomic, false) => PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE,
        (false, Protection::ReadOnly, true) => PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACD,
        (false, Protection::ReadOnly, false) => PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD,
        (false, Protection::ReadWrite, true) => PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACD,
        (false, Protection::ReadWrite, false) => PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD,
        (false, Protection::ReadWriteAtomic, true) => PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD,
        (false, Protection::ReadWriteAtomic, false) => PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD,
    }
}

/// Encode a 64-bit MMU V3 leaf PTE (4 KiB, 64 KiB, 2 MiB, 512 MiB, or 256 GiB).
#[inline]
pub const fn make_pte(
    aperture: Aperture,
    phys: u64,
    prot: Protection,
    cached: bool,
    access_counters_enabled: bool,
) -> u64 {
    let ap_bits: u64 = match aperture {
        Aperture::Video => 0,
        Aperture::Peer(_) => 1,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNonCoherent => 3,
    };
    let pcf = pte_pcf(prot, cached, access_counters_enabled);
    let shifted = phys >> 12;
    let addr_bits = match aperture {
        Aperture::Video => (shifted & 0x0FFF_FFFF) << 12,
        Aperture::Peer(_) | Aperture::SystemCoherent | Aperture::SystemNonCoherent => {
            (shifted & 0x00FF_FFFF_FFFF) << 12
        }
    };
    let peer_bits = match aperture {
        Aperture::Peer(id) => ((id as u64) & 0x7) << 61,
        _ => 0,
    };
    PTE_VALID_TRUE
        | (ap_bits << 1)
        | (pcf << 3)
        | (PTE_KIND_GENERIC_MEMORY << 8)
        | addr_bits
        | peer_bits
}

/// Encode an MMU V3 PTE matching NVIDIA's kernel-side `kgmmuTranslatePtePcfFromSw_GH100`
/// (supports explicit `kind`, e.g. `PTE_KIND_SMSKED_MESSAGE = 0xF` for the Blackwell BAR1 doorbell).
#[inline]
pub const fn make_rm_pte(
    phys: u64,
    sysmem: bool,
    kind: u8,
    privileged: bool,
    read_only: bool,
) -> u64 {
    let pcf: u64 = 0x10
        | if sysmem { 0x1 } else { 0 }
        | if privileged { 0x2 } else { 0 }
        | if read_only { 0xC } else { 0 };
    PTE_VALID_TRUE
        | if sysmem { 2 << 1 } else { 0 }
        | (pcf << 3)
        | (((kind as u64) & 0xF) << 8)
        | (phys & 0x000F_FFFF_FFFF_F000)
}

#[inline]
pub const fn make_sparse_pte() -> u64 {
    PTE_PCF_SPARSE << 3
}

#[inline]
pub const fn unmapped_pte(page_size: u64) -> u64 {
    if page_size == PAGE_64K {
        PTE_PCF_NO_VALID_4KB_PAGE << 3
    } else {
        0
    }
}

#[inline]
pub const fn poisoned_pte() -> u64 {
    const POISON_ADDR: u64 = 0x002B_AD00_0000;
    PTE_VALID_TRUE
        | (PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD << 3)
        | (PTE_KIND_GENERIC_MEMORY << 8)
        | (((POISON_ADDR >> 12) & 0x0FFF_FFFF) << 12)
}

/// Encode a 64-bit single PDE (`PDE4`, `PDE3`, `PDE2`, `PDE1`).
#[inline]
pub const fn make_single_pde(phys: Option<(u64, bool)>, ats_allowed: bool) -> u64 {
    let pcf = match (phys.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut bits = pcf << 3;
    if let Some((addr, is_video)) = phys {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        bits |= ap | (((addr >> 12) & 0x00FF_FFFF_FFFF) << 12);
    }
    bits
}

/// Encode a 128-bit dual PDE (`PDE0`: `[big_64k_half, small_4k_half]`).
///
/// Note that `BIG` uses 256-byte alignment (`addr >> 8` in bits `[51:8]`) while
/// `SMALL` uses 4 KiB alignment (`addr >> 12` in bits `[51:12]`).
#[inline]
pub const fn make_dual_pde(
    big: Option<(u64, bool)>,
    small: Option<(u64, bool)>,
    ats_allowed: bool,
) -> [u64; 2] {
    let big_pcf = match (big.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut big_bits = big_pcf << 3;
    if let Some((addr, is_video)) = big {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        big_bits |= ap | (((addr >> 8) & 0x0FFF_FFFF_FFFF) << 8);
    }

    let small_pcf = match (small.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut small_bits = small_pcf << 3;
    if let Some((addr, is_video)) = small {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        small_bits |= ap | (((addr >> 12) & 0x00FF_FFFF_FFFF) << 12);
    }

    [big_bits, small_bits]
}

/// Issue a VF PRI MMU TLB invalidation on Blackwell (`0x00B8_30A0..0x00B8_30B0`).
/// Pass `pdb_phys = 0` to invalidate all PDBs (`ALL_PDB`). Returns `true` if the
/// hardware trigger bit cleared within `max_polls`.
pub fn invalidate_tlb(bar0: &MmioRegion, pdb_phys: u64, is_sysmem: bool, max_polls: u32) -> bool {
    let mut idle = false;
    for _ in 0..max_polls {
        let v = bar0.read32(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE);
        if v == 0xFFFF_FFFF && crate::gpu::bar0_bus_lost(bar0) {
            return false;
        }
        if (v & (1 << 31)) == 0 {
            idle = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !idle {
        return false;
    }

    if pdb_phys != 0 {
        let ap_bit = if is_sysmem { 1u32 << 1 } else { 0 };
        let pdb_lo = (((pdb_phys >> 12) as u32) << 4) | ap_bit;
        let pdb_hi = ((pdb_phys >> 40) & 0x000F_FFFF) as u32;
        bar0.write32(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB, pdb_lo);
        bar0.write32(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_UPDB, pdb_hi);
    }

    let mut trigger = (1u32 << 31) | 1; // TRIGGER | ALL_VA
    if pdb_phys == 0 {
        trigger |= 1 << 1; // ALL_PDB
    }
    bar0.write32(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE, trigger);

    for _ in 0..max_polls {
        let v = bar0.read32(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE);
        if v == 0xFFFF_FFFF && crate::gpu::bar0_bus_lost(bar0) {
            return false;
        }
        if (v & (1 << 31)) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmu_v3_pde_and_pte_encodings_match_blackwell_spec() {
        // Video PTE: VALID=1, APERTURE=0 (VID), PCF=0x10 (RW_ATOMIC_CACHED_ACD), KIND=6
        let vid_pte = make_pte(Aperture::Video, 0x1_2345_0000, Protection::ReadWriteAtomic, true, false);
        assert_eq!(vid_pte & 1, 1);
        assert_eq!((vid_pte >> 1) & 3, 0);
        assert_eq!((vid_pte >> 3) & 0x1F, 0x10);
        assert_eq!((vid_pte >> 8) & 0xF, PTE_KIND_GENERIC_MEMORY);
        assert_eq!((vid_pte >> 12) & 0x0FFF_FFFF, 0x12_3450);

        // Coherent sysmem PTE: APERTURE=2 (SYS_COH), 40-bit phys page number
        let sys_pte = make_pte(Aperture::SystemCoherent, 0x0000_0008_0001_2000, Protection::ReadWrite, true, false);
        assert_eq!((sys_pte >> 1) & 3, 2);
        assert_eq!((sys_pte >> 12) & 0x00FF_FFFF_FFFF, 0x80_0012);

        // Single PDE vs Dual PDE: VID aperture is 1 in PDE (0x2), BIG uses >> 8 shift
        let pde = make_single_pde(Some((0x0010_2000, true)), false);
        assert_eq!(pde & 1, 0); // IS_PTE = 0
        assert_eq!(pde & 0x6, PDE_APERTURE_VIDEO_MEMORY);
        assert_eq!((pde >> 12) & 0x00FF_FFFF_FFFF, 0x102);

        let [big, small] = make_dual_pde(Some((0x0020_0100, true)), Some((0x0030_4000, false)), false);
        assert_eq!(big & 0x6, PDE_APERTURE_VIDEO_MEMORY);
        assert_eq!(big & !0xFF, 0x0020_0100);
        assert_eq!(small & 0x6, PDE_APERTURE_SYSTEM_COHERENT_MEMORY);
        assert_eq!(small & !0xFFF, 0x0030_4000);

        // Unmapped 64K PTE must carry NO_VALID_4KB_PAGE (0x18)
        assert_eq!(unmapped_pte(PAGE_64K), 0x18);
        assert_eq!(unmapped_pte(PAGE_4K), 0);
    }
}
