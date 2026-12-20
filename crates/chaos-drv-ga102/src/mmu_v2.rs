//! Exact NVIDIA 5-level MMU V2 page-table entry encoders for Ampere (`GA102`).
//!
//! Layout matches NVIDIA MIT `open-gpu-kernel-modules` `uvm_turing_mmu.c` /
//! `dev_mmu.h` (`MMU_FMT_VERSION_2`, 49-bit GPU virtual address space):
//! - Depth 0: `PDE3` (VA bits `48:47`, `4` entries x `8 B`)
//! - Depth 1: `PDE2` (VA bits `46:38`, `512` entries x `8 B`)
//! - Depth 2: `PDE1` (VA bits `37:29`, `512` entries x `8 B`)
//! - Depth 3: `PDE0` (VA bits `28:21`, `256` dual entries x `16 B`: low 8 B = BIG 64K / 2M PTE, high 8 B = SMALL 4K)
//! - Depth 4: `PTE_4K` (VA bits `20:12`, `512` entries x `8 B`)

use chaos_pci::MmioRegion;

pub const PAGE_4K: u64 = 0x1000;
pub const PAGE_64K: u64 = 0x1_0000;
pub const PAGE_2M: u64 = 0x20_0000;

/// Ampere MMU V2 PTE kind codes (`NV_MMU_PTE_KIND_*`).
pub const PTE_KIND_PITCH: u32 = 0x00;
pub const PTE_KIND_GENERIC_MEMORY: u32 = 0x06;
pub const PTE_KIND_SMSKED_MESSAGE: u32 = 0x07;

/// Turing/Ampere VF MMU TLB invalidate registers (`kgmmuCommitTlbInvalidate_TU102`).
pub const NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB: usize = 0x00B8_30A0;
pub const NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_UPPER_PDB: usize = 0x00B8_30A4;
pub const NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE: usize = 0x00B8_30B0;

/// PDE / Dual-PDE aperture bits (`[2:1]` for PDE3/PDE2/PDE1/PDE0-BIG, `[66:65]` for PDE0-SMALL).
pub const PDE_APERTURE_INVALID: u64 = 0 << 1;
pub const PDE_APERTURE_VID_MEM: u64 = 1 << 1;
pub const PDE_APERTURE_SYS_MEM_COH: u64 = 2 << 1;
pub const PDE_APERTURE_SYS_MEM_NCOH: u64 = 3 << 1;
/// Volatile bit for PDEs (`[3]`).
pub const PDE_VOL_TRUE: u64 = 1 << 3;
/// Dual-PDE BIG page size = 64 KiB (`NV_MMU_VER2_DUAL_PDE_IS_PDE_TRUE = 0` when bit 0 == 0).
pub const DUAL_PDE_BIG_SIZE_64K: u64 = 0;

/// PTE V2 bitfields (`NV_MMU_VER2_PTE_*`).
pub const PTE_VALID_TRUE: u64 = 1 << 0;
pub const PTE_APERTURE_VID_MEM: u64 = 0 << 1;
pub const PTE_APERTURE_PEER_MEM: u64 = 1 << 1;
pub const PTE_APERTURE_SYS_MEM_COH: u64 = 2 << 1;
pub const PTE_APERTURE_SYS_MEM_NCOH: u64 = 3 << 1;
pub const PTE_VOL_TRUE: u64 = 1 << 3;
pub const PTE_PRIVILEGE_TRUE: u64 = 1 << 5;
pub const PTE_READ_ONLY_TRUE: u64 = 1 << 6;
pub const PTE_ATOMIC_DISABLE_TRUE: u64 = 1 << 7;

/// Physical address shift in V2 PDE/PTE entries (`bits [39:8]` hold `phys >> 12`, shifted left 8).
pub const ADDR_SHIFT: u32 = 8;

/// Target memory aperture for a page table or leaf mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    VidMem,
    SysMemCoh,
    SysMemNCoh,
}

/// Extract the 5 MMU V2 indices `(pde3, pde2, pde1, pde0, pte4k)` for a 49-bit GPU VA.
#[inline]
pub const fn va_indices_4k(va: u64) -> (usize, usize, usize, usize, usize) {
    (
        ((va >> 47) & 0x3) as usize,
        ((va >> 38) & 0x1FF) as usize,
        ((va >> 29) & 0x1FF) as usize,
        ((va >> 21) & 0xFF) as usize,
        ((va >> 12) & 0x1FF) as usize,
    )
}

/// Encode a single 8-byte V2 PDE (`PDE3`, `PDE2`, `PDE1`, or one half of `PDE0`).
/// `child_phys` must be 4 KiB-aligned.
#[inline]
pub const fn encode_pde(child_phys: u64, aperture: Aperture, volatile: bool) -> u64 {
    let ap = match aperture {
        Aperture::VidMem => PDE_APERTURE_VID_MEM,
        Aperture::SysMemCoh => PDE_APERTURE_SYS_MEM_COH,
        Aperture::SysMemNCoh => PDE_APERTURE_SYS_MEM_NCOH,
    };
    let vol = if volatile { PDE_VOL_TRUE } else { 0 };
    let addr_field = (child_phys >> 12) << ADDR_SHIFT;
    ap | vol | addr_field
}

/// Encode a 16-byte `PDE0` dual entry pointing to a 4 KiB page table (`small_pt_phys`)
/// and optional 64 KiB page table (`big_pt_phys`).
#[inline]
pub const fn encode_dual_pde0(
    big_pt_phys: Option<(u64, Aperture)>,
    small_pt_phys: Option<(u64, Aperture)>,
) -> [u64; 2] {
    let lo = match big_pt_phys {
        Some((p, ap)) => encode_pde(p, ap, matches!(ap, Aperture::SysMemCoh | Aperture::SysMemNCoh))
            | DUAL_PDE_BIG_SIZE_64K,
        None => PDE_APERTURE_INVALID,
    };
    let hi = match small_pt_phys {
        Some((p, ap)) => encode_pde(p, ap, matches!(ap, Aperture::SysMemCoh | Aperture::SysMemNCoh)),
        None => PDE_APERTURE_INVALID,
    };
    [lo, hi]
}

/// Encode an 8-byte V2 leaf PTE (`4 KiB`, `64 KiB`, or `2 MiB` inside `PDE0[0]`).
/// `phys` must be aligned to the page size; `kind` is `0` for pitch memory.
#[inline]
pub const fn encode_pte(
    phys: u64,
    aperture: Aperture,
    volatile: bool,
    read_only: bool,
    kind: u8,
) -> u64 {
    let ap = match aperture {
        Aperture::VidMem => PTE_APERTURE_VID_MEM,
        Aperture::SysMemCoh => PTE_APERTURE_SYS_MEM_COH,
        Aperture::SysMemNCoh => PTE_APERTURE_SYS_MEM_NCOH,
    };
    let vol = if volatile { PTE_VOL_TRUE } else { 0 };
    let ro = if read_only { PTE_READ_ONLY_TRUE } else { 0 };
    let addr_field = (phys >> 12) << ADDR_SHIFT;
    let kind_field = (kind as u64) << 56;
    PTE_VALID_TRUE | ap | vol | ro | addr_field | kind_field
}

/// Encode an 8-byte V2 leaf PTE (`4 KiB`, `64 KiB`, or `2 MiB` inside `PDE0[0]`)
/// matching GSP-RM's privilege and read-only bits.
#[inline]
pub const fn make_rm_pte(
    phys: u64,
    is_sysmem: bool,
    kind: u8,
    priv_only: bool,
    read_only: bool,
) -> u64 {
    let ap = if is_sysmem {
        PTE_APERTURE_SYS_MEM_COH
    } else {
        PTE_APERTURE_VID_MEM
    };
    let vol = if is_sysmem { PTE_VOL_TRUE } else { 0 };
    let priv_bit = if priv_only { PTE_PRIVILEGE_TRUE } else { 0 };
    let ro = if read_only { PTE_READ_ONLY_TRUE } else { 0 };
    let addr_field = (phys >> 12) << ADDR_SHIFT;
    let kind_field = (kind as u64) << 56;
    PTE_VALID_TRUE | ap | vol | priv_bit | ro | addr_field | kind_field
}

/// Issue a VF MMU TLB invalidation for `pdb_phys` (`0` = all PDBs) and wait for hardware completion.
pub fn invalidate_tlb(bar0: &MmioRegion, pdb_phys: u64, is_sysmem: bool, max_polls: u32) -> bool {
    let wait_idle = || {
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
    };
    if !wait_idle() {
        return false;
    }
    if pdb_phys != 0 {
        let ap_bit = if is_sysmem { 1u32 << 1 } else { 0 };
        let pdb_lo = (((pdb_phys >> 12) as u32) << 4) | ap_bit;
        let pdb_hi = ((pdb_phys >> 40) & 0x000F_FFFF) as u32;
        bar0.write32(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB, pdb_lo);
        bar0.write32(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_UPPER_PDB, pdb_hi);
    }
    let mut trigger = (1u32 << 31) | 1; // TRIGGER | ALL_VA
    if pdb_phys == 0 {
        trigger |= 1 << 1; // ALL_PDB
    }
    bar0.write32(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE, trigger);
    wait_idle()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn va_indices_split_49_bits() {
        let va = (3u64 << 47) | (0x123u64 << 38) | (0x155u64 << 29) | (0xABu64 << 21) | (0x1FEu64 << 12);
        assert_eq!(va_indices_4k(va), (3, 0x123, 0x155, 0xAB, 0x1FE));
    }

    #[test]
    fn encode_vidmem_pde_and_pte() {
        let pde = encode_pde(0x0400_1000, Aperture::VidMem, false);
        assert_eq!(pde & 0xF, PDE_APERTURE_VID_MEM);
        assert_eq!((pde >> ADDR_SHIFT) << 12, 0x0400_1000);

        let pte = encode_pte(0x1_2345_6000, Aperture::SysMemCoh, true, true, 0);
        assert_ne!(pte & PTE_VALID_TRUE, 0);
        assert_eq!(pte & (3 << 1), PTE_APERTURE_SYS_MEM_COH);
        assert_ne!(pte & PTE_VOL_TRUE, 0);
        assert_ne!(pte & PTE_READ_ONLY_TRUE, 0);
        assert_eq!(((pte >> ADDR_SHIFT) & 0x00FF_FFFF_FFFF) << 12, 0x1_2345_6000);
    }
}
