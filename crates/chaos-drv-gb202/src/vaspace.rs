//! Blackwell (`GB202`) 6-level 57-bit MMU V3 VASpace page-table management,
//! split-VAS PDE copying, and BAR1 VF SMSKED doorbell mapping.

use chaos_pci::MmioRegion;

use crate::mmu_v3::{
    self, PAGE_2M, PAGE_512M, PDE_APERTURE_VIDEO_MEMORY, PTE_KIND_GENERIC_MEMORY, PTE_KIND_PITCH,
    PTE_KIND_SMSKED_MESSAGE, make_dual_pde, make_rm_pte, make_single_pde, va_indices_4k,
};
use crate::rm_client::ExecError;
use crate::vram::{Bar0Vram, VramBumpAlloc};

/// GSP-RM split-VAS server-reserved VA range (`SPLIT_VAS_SERVER_RM_MANAGED_VA_*`).
pub const SPLIT_VAS_START: u64 = 0x0000_0001_0000_0000;
pub const SPLIT_VAS_SIZE: u64 = 0x0000_0000_2000_0000;

/// Client-owned GPU virtual address base for Ring-0 channels (disjoint from `SPLIT_VAS_START`).
pub const CLIENT_VA_BASE: u64 = 0x0000_0002_0000_0000;

/// Reserved 40-bit VA region for kernel-mapped GR global and per-TSG context buffers.
pub const KERNEL_CTX_VA_START: u64 = 0x0000_00F0_0000_0000;
pub const KERNEL_CTX_TSG_VA_BASE: u64 = 0x0000_00F1_0000_0000;
/// 4 GiB-aligned SM virtual windows for Hopper/Blackwell compute channels.
pub const SHADER_SMEM_WINDOW_VA: u64 = 0x0000_0004_0000_0000;
pub const SHADER_LMEM_WINDOW_VA: u64 = 0x0000_0008_0000_0000;

/// Minimal 6-level Blackwell MMU V3 page-table tree rooted in VRAM.
pub struct MmuV3Space {
    pub pd4: u64,
    pub pd3: u64,
    pub pd2: u64,
    pub pd1: u64,
    pub split_pd0: u64,
    pub client_pd0: u64,
    pub client_pt4k: u64,
}

impl MmuV3Space {
    /// Allocate the 5 split-VAS page directories (`PD4..PD0`) covering `SPLIT_VAS_START`
    /// plus a dedicated `PD0` + `PT4K` subtree for `[CLIENT_VA_BASE, CLIENT_VA_BASE + 2 MiB)`.
    pub fn alloc_and_encode_split_vas(
        vram: &Bar0Vram<'_>,
        alloc: &mut VramBumpAlloc,
        copy_pdes_params: &mut [u8; 0xB8],
    ) -> Result<Self, ExecError> {
        let pd4 = alloc.alloc_zeroed_4k(vram)?;
        let pd3 = alloc.alloc_zeroed_4k(vram)?;
        let pd2 = alloc.alloc_zeroed_4k(vram)?;
        let pd1 = alloc.alloc_zeroed_4k(vram)?;
        let split_pd0 = alloc.alloc_zeroed_4k(vram)?;
        let client_pd0 = alloc.alloc_zeroed_4k(vram)?;
        let client_pt4k = alloc.alloc_zeroed_4k(vram)?;

        let (s4, s3, s2, s1, _, _) = va_indices_4k(SPLIT_VAS_START);
        let (c4, c3, c2, c1, c0, _) = va_indices_4k(CLIENT_VA_BASE);
        debug_assert_eq!((s4, s3, s2), (c4, c3, c2));
        debug_assert_ne!(s1, c1);

        vram.wr64(pd4 + (s4 as u64) * 8, make_single_pde(Some((pd3, true)), false));
        vram.wr64(pd3 + (s3 as u64) * 8, make_single_pde(Some((pd2, true)), false));
        vram.wr64(pd2 + (s2 as u64) * 8, make_single_pde(Some((pd1, true)), false));
        vram.wr64(pd1 + (s1 as u64) * 8, make_single_pde(Some((split_pd0, true)), false));

        vram.wr64(pd1 + (c1 as u64) * 8, make_single_pde(Some((client_pd0, true)), false));
        let [big, small] = make_dual_pde(None, Some((client_pt4k, true)), false);
        vram.wr64(client_pd0 + (c0 as u64) * 16, big);
        vram.wr64(client_pd0 + (c0 as u64) * 16 + 8, small);

        vram.fb_flush()?;

        encode_copy_server_reserved_pdes([pd4, pd3, pd2, pd1, split_pd0], copy_pdes_params);

        Ok(Self {
            pd4,
            pd3,
            pd2,
            pd1,
            split_pd0,
            client_pd0,
            client_pt4k,
        })
    }

    /// Map one 4 KiB page inside `[CLIENT_VA_BASE, CLIENT_VA_BASE + 2 MiB)`.
    pub fn map_client_4k(
        &self,
        vram: &Bar0Vram<'_>,
        gpu_va: u64,
        phys_addr: u64,
        is_vram: bool,
    ) -> Result<(), ExecError> {
        if !(CLIENT_VA_BASE..CLIENT_VA_BASE + PAGE_2M).contains(&gpu_va)
            || (gpu_va & 0xFFF) != 0
            || (phys_addr & 0xFFF) != 0
        {
            return Err(ExecError::InvalidArgument);
        }
        let (_, _, _, _, _, pte_idx) = va_indices_4k(gpu_va);
        let kind = if is_vram {
            PTE_KIND_GENERIC_MEMORY as u8
        } else {
            PTE_KIND_PITCH as u8
        };
        let pte = make_rm_pte(phys_addr, !is_vram, kind, false, false);
        vram.wr64(self.client_pt4k + (pte_idx as u64) * 8, pte);
        Ok(())
    }
}

/// Allocate the 5 split-VAS page directories (`PD4..PD0`) covering `SPLIT_VAS_START`
/// and encode `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS`. Returns `pd4`.
pub fn alloc_split_vas_root(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    copy_pdes_params: &mut [u8; 0xB8],
) -> Result<u64, ExecError> {
    let pd4 = alloc.alloc_zeroed_4k(vram)?;
    let pd3 = alloc.alloc_zeroed_4k(vram)?;
    let pd2 = alloc.alloc_zeroed_4k(vram)?;
    let pd1 = alloc.alloc_zeroed_4k(vram)?;
    let split_pd0 = alloc.alloc_zeroed_4k(vram)?;

    let (s4, s3, s2, s1, _, _) = va_indices_4k(SPLIT_VAS_START);
    vram.wr64(pd4 + (s4 as u64) * 8, make_single_pde(Some((pd3, true)), false));
    vram.wr64(pd3 + (s3 as u64) * 8, make_single_pde(Some((pd2, true)), false));
    vram.wr64(pd2 + (s2 as u64) * 8, make_single_pde(Some((pd1, true)), false));
    vram.wr64(pd1 + (s1 as u64) * 8, make_single_pde(Some((split_pd0, true)), false));
    vram.fb_flush()?;

    encode_copy_server_reserved_pdes([pd4, pd3, pd2, pd1, split_pd0], copy_pdes_params);
    Ok(pd4)
}

#[inline]
fn ensure_single_pde_child(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    table_phys: u64,
    idx: u16,
) -> Result<u64, ExecError> {
    let entry_addr = table_phys + (idx as u64) * 8;
    let cur = vram.rd64(entry_addr);
    if (cur & 0x6) != 0 {
        // Must be a VRAM PDE (`IS_PTE == 0`, `APERTURE == VIDEO_MEMORY`).
        if (cur & 1) != 0 || (cur & 0x6) != PDE_APERTURE_VIDEO_MEMORY {
            return Err(ExecError::InvalidPageTable);
        }
        return Ok(cur & 0x000F_FFFF_FFFF_F000);
    }
    let child = alloc.alloc_zeroed_4k(vram)?;
    vram.wr64(entry_addr, make_single_pde(Some((child, true)), false));
    Ok(child)
}

/// Walk (and lazily allocate) the 6-level Blackwell MMU V3 tree from `pd4` down to `PT4K`
/// for `gpu_va` and return the physical address of the 4 KiB `PT4K` table.
pub fn ensure_pt4k_for_va(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    pd4: u64,
    gpu_va: u64,
) -> Result<u64, ExecError> {
    let (i4, i3, i2, i1, i0, _) = va_indices_4k(gpu_va);
    let pd3 = ensure_single_pde_child(vram, alloc, pd4, i4)?;
    let pd2 = ensure_single_pde_child(vram, alloc, pd3, i3)?;
    let pd1 = ensure_single_pde_child(vram, alloc, pd2, i2)?;
    let pd0 = ensure_single_pde_child(vram, alloc, pd1, i1)?;

    let dual_addr = pd0 + (i0 as u64) * 16;
    let big = vram.rd64(dual_addr);
    // Reject collision with an existing 2 MiB leaf PTE (`IS_PTE == 1`) in this dual PDE slot.
    if (big & 1) != 0 {
        return Err(ExecError::InvalidPageTable);
    }
    let small = vram.rd64(dual_addr + 8);
    if (small & 0x6) != 0 {
        if (small & 1) != 0 || (small & 0x6) != PDE_APERTURE_VIDEO_MEMORY {
            return Err(ExecError::InvalidPageTable);
        }
        return Ok(small & 0x000F_FFFF_FFFF_F000);
    }
    let pt4k = alloc.alloc_zeroed_4k(vram)?;
    let [big_inv, small_val] = make_dual_pde(None, Some((pt4k, true)), false);
    if (big & 0x6) == 0 {
        vram.wr64(dual_addr, big_inv);
    }
    vram.wr64(dual_addr + 8, small_val);
    Ok(pt4k)
}

/// Map `[gpu_va .. gpu_va + size)` -> `[phys .. phys + size)` in 4 KiB MMU V3 pages.
#[allow(clippy::too_many_arguments)]
pub fn map_range_4k(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    pd4: u64,
    gpu_va: u64,
    phys: u64,
    size: u64,
    is_vram: bool,
    priv_only: bool,
    read_only: bool,
) -> Result<(), ExecError> {
    if (gpu_va & 0xFFF) != 0 || (phys & 0xFFF) != 0 || (size & 0xFFF) != 0 {
        return Err(ExecError::InvalidArgument);
    }
    gpu_va.checked_add(size).ok_or(ExecError::InvalidArgument)?;
    phys.checked_add(size).ok_or(ExecError::InvalidArgument)?;

    let mut cached_2m = u64::MAX;
    let mut cached_pt4k = 0u64;
    let mut off = 0u64;
    while off < size {
        let va = gpu_va + off;
        let bucket_2m = va >> 21;
        if bucket_2m != cached_2m {
            cached_pt4k = ensure_pt4k_for_va(vram, alloc, pd4, va)?;
            cached_2m = bucket_2m;
        }
        let pte_idx = (va >> 12) & 0x1FF;
        let kind = if is_vram {
            PTE_KIND_GENERIC_MEMORY as u8
        } else {
            PTE_KIND_PITCH as u8
        };
        let pte = make_rm_pte(phys + off, !is_vram, kind, priv_only, read_only);
        vram.wr64(cached_pt4k + pte_idx * 8, pte);
        off += 0x1000;
    }
    Ok(())
}

/// Map `[gpu_va .. gpu_va + size)` -> `[phys .. phys + size)` in 2 MiB MMU V3 huge pages
/// (written directly into `PD0[i0].low` with `PD0[i0].high = 0`). Both `gpu_va`, `phys`,
/// and `size` must be 2 MiB-aligned.
#[allow(clippy::too_many_arguments)]
pub fn map_range_2m(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    pd4: u64,
    gpu_va: u64,
    phys: u64,
    size: u64,
    is_vram: bool,
    priv_only: bool,
    read_only: bool,
) -> Result<(), ExecError> {
    if (gpu_va & (PAGE_2M - 1)) != 0
        || (phys & (PAGE_2M - 1)) != 0
        || (size & (PAGE_2M - 1)) != 0
    {
        return Err(ExecError::InvalidArgument);
    }
    gpu_va.checked_add(size).ok_or(ExecError::InvalidArgument)?;
    phys.checked_add(size).ok_or(ExecError::InvalidArgument)?;

    let kind = if is_vram {
        PTE_KIND_GENERIC_MEMORY as u8
    } else {
        PTE_KIND_PITCH as u8
    };
    let mut cached_512m = u64::MAX;
    let mut cached_pd0 = 0u64;
    let mut off = 0u64;
    while off < size {
        let va = gpu_va + off;
        let bucket_512m = va >> 29;
        if bucket_512m != cached_512m {
            let (i4, i3, i2, i1, _, _) = va_indices_4k(va);
            let pd3 = ensure_single_pde_child(vram, alloc, pd4, i4)?;
            let pd2 = ensure_single_pde_child(vram, alloc, pd3, i3)?;
            let pd1 = ensure_single_pde_child(vram, alloc, pd2, i2)?;
            cached_pd0 = ensure_single_pde_child(vram, alloc, pd1, i1)?;
            cached_512m = bucket_512m;
        }
        let i0 = (va >> 21) & 0xFF;
        let dual_addr = cached_pd0 + i0 * 16;
        // Reject collision with an existing 4 KiB PT or 64 KiB BIG PT in this dual PDE slot.
        let existing_big = vram.rd64(dual_addr);
        let existing_small = vram.rd64(dual_addr + 8);
        if (existing_small & 0x6) != 0 || ((existing_big & 1) == 0 && (existing_big & 0x6) != 0) {
            return Err(ExecError::InvalidPageTable);
        }
        let pte = make_rm_pte(phys + off, !is_vram, kind, priv_only, read_only);
        vram.wr64(dual_addr, pte);
        vram.wr64(dual_addr + 8, 0);
        off += PAGE_2M;
    }
    Ok(())
}

/// Map `[gpu_va .. gpu_va + size)` -> `[phys .. phys + size)` in 512 MiB MMU V3 huge pages
/// (written directly as leaf PTEs into `PD1[i1]`). `gpu_va`, `phys`, and `size` must all be
/// 512 MiB-aligned (`PAGE_512M`).
#[allow(clippy::too_many_arguments)]
pub fn map_range_512m(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    pd4: u64,
    gpu_va: u64,
    phys: u64,
    size: u64,
    is_vram: bool,
    priv_only: bool,
    read_only: bool,
) -> Result<(), ExecError> {
    if (gpu_va & (PAGE_512M - 1)) != 0
        || (phys & (PAGE_512M - 1)) != 0
        || (size & (PAGE_512M - 1)) != 0
    {
        return Err(ExecError::InvalidArgument);
    }
    gpu_va.checked_add(size).ok_or(ExecError::InvalidArgument)?;
    phys.checked_add(size).ok_or(ExecError::InvalidArgument)?;

    let kind = if is_vram {
        PTE_KIND_GENERIC_MEMORY as u8
    } else {
        PTE_KIND_PITCH as u8
    };
    let mut cached_256g = u64::MAX;
    let mut cached_pd1 = 0u64;
    let mut off = 0u64;
    while off < size {
        let va = gpu_va + off;
        let bucket_256g = va >> 38;
        if bucket_256g != cached_256g {
            let (i4, i3, i2, _, _, _) = va_indices_4k(va);
            let pd3 = ensure_single_pde_child(vram, alloc, pd4, i4)?;
            let pd2 = ensure_single_pde_child(vram, alloc, pd3, i3)?;
            cached_pd1 = ensure_single_pde_child(vram, alloc, pd2, i2)?;
            cached_256g = bucket_256g;
        }
        let i1 = (va >> 29) & 0x1FF;
        let entry_addr = cached_pd1 + i1 * 8;
        // Reject collision with an existing non-leaf PD0 child pointer (`IS_PTE == 0`, `AP != 0`).
        let existing = vram.rd64(entry_addr);
        if (existing & 1) == 0 && (existing & 0x6) != 0 {
            return Err(ExecError::InvalidPageTable);
        }
        let pte = make_rm_pte(phys + off, !is_vram, kind, priv_only, read_only);
        vram.wr64(entry_addr, pte);
        off += PAGE_512M;
    }
    Ok(())
}
/// at `BAR1 + 0x0` under GSP-RM's `bar1_pde` (`PD4` root), walking existing page directories
/// via [`ensure_pt4k_for_va`] so pre-existing GSP-RM BAR1 mappings are preserved.
pub fn map_bar1_doorbell_at_zero(
    bar0: &MmioRegion,
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    bar1_pd4: u64,
) -> Result<(), ExecError> {
    const VF_DOORBELL_PAGE: u64 = 0x3_0000;
    let pt = ensure_pt4k_for_va(vram, alloc, bar1_pd4, 0)?;

    for i in 0..16u64 {
        let reg = VF_DOORBELL_PAGE + (i << 12);
        vram.wr64(
            pt + i * 8,
            make_rm_pte(reg, true, PTE_KIND_SMSKED_MESSAGE as u8, false, false),
        );
    }
    let _ = vram.rd32(pt);
    vram.fb_flush()?;
    if !mmu_v3::invalidate_tlb(bar0, 0, false, 100_000) {
        return Err(ExecError::TlbInvalidateTimeout);
    }
    Ok(())
}

/// Encode `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` (`0xB8` bytes) for Blackwell MMU V3.
pub fn encode_copy_server_reserved_pdes(pds: [u64; 5], out: &mut [u8; 0xB8]) {
    const SHIFTS: [u32; 5] = [56, 47, 38, 29, 21];
    out.fill(0);
    out[0x08..0x10].copy_from_slice(&0x0020_0000u64.to_le_bytes()); // pageSize = 2 MiB
    out[0x10..0x18].copy_from_slice(&SPLIT_VAS_START.to_le_bytes());
    out[0x18..0x20].copy_from_slice(&(SPLIT_VAS_START + SPLIT_VAS_SIZE - 1).to_le_bytes());
    out[0x20..0x24].copy_from_slice(&5u32.to_le_bytes()); // numLevelsToCopy = 5 (PD4..PD0)
    for (i, (&pd, &shift)) in pds.iter().zip(SHIFTS.iter()).enumerate() {
        let base = 0x28 + i * 24;
        let size: u64 = if i == 0 { 0x10 } else { 0x1000 };
        out[base..base + 8].copy_from_slice(&pd.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&size.to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&1u32.to_le_bytes()); // aperture = VIDMEM
        out[base + 20..base + 24].copy_from_slice(&shift.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_vas_copy_pdes_encoding_matches_mmu_v3() {
        let mut out = [0u8; 0xB8];
        let pds = [0x400_0000, 0x400_1000, 0x400_2000, 0x400_3000, 0x400_4000];
        encode_copy_server_reserved_pdes(pds, &mut out);
        assert_eq!(u64::from_le_bytes(out[0x08..0x10].try_into().unwrap()), 0x20_0000);
        assert_eq!(u64::from_le_bytes(out[0x10..0x18].try_into().unwrap()), SPLIT_VAS_START);
        assert_eq!(u32::from_le_bytes(out[0x20..0x24].try_into().unwrap()), 5);
        // Level 0 (PD4): size 0x10, shift 56
        assert_eq!(u64::from_le_bytes(out[0x28..0x30].try_into().unwrap()), 0x400_0000);
        assert_eq!(u64::from_le_bytes(out[0x30..0x38].try_into().unwrap()), 0x10);
        assert_eq!(u32::from_le_bytes(out[0x3C..0x40].try_into().unwrap()), 56);
        // Level 4 (PD0): size 0x1000, shift 21
        let l4 = 0x28 + 4 * 24;
        assert_eq!(u64::from_le_bytes(out[l4..l4 + 8].try_into().unwrap()), 0x400_4000);
        assert_eq!(u64::from_le_bytes(out[l4 + 8..l4 + 16].try_into().unwrap()), 0x1000);
        assert_eq!(u32::from_le_bytes(out[l4 + 20..l4 + 24].try_into().unwrap()), 21);
    }
}
