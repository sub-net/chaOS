//! Clean-room Intel Battlemage (Xe2-HPG) 5-level PPGTT (`vm_max_level = 4`).
//!
//! On discrete Xe2-HPG (BMG-G31 / BMG-G21), the GPU MMU walks 5 page-table levels
//! (`PML5 [56:48] -> PML4 [47:39] -> PDPT [38:30] -> PD [29:21] -> PT [20:12]`)
//! backed by local device memory (BAR2 VRAM, 0-based GDDR6 DPA offsets). Leaf PTEs map
//! either coherent host system memory (`DM = 0`) or local GDDR6 VRAM (`XE_PPGTT_PTE_DM = 1 << 11`).
//!
//! Bit encodings follow Intel's MIT-licensed Linux `drm/xe` headers (`regs/xe_gtt_defs.h`,
//! `xe_pci.c`, `xe_vm.c`, `xe_pt.c`).

use chaos_dma::PAGE_SIZE;

use crate::ggtt::PAT_IDX_VRAM_UC;

/// Page-table entry valid/present bit (`XE_PAGE_PRESENT`).
pub const PPGTT_PRESENT: u64 = 1 << 0;
/// Page-table entry read/write bit (`XE_PAGE_RW`).
pub const PPGTT_RW: u64 = 1 << 1;
/// Xe2 PPGTT leaf PTE local device memory / VRAM bit (`XE_PPGTT_PTE_DM`).
pub const PPGTT_PTE_DM: u64 = 1 << 11;

/// Xe2 PPGTT PAT index bits (`regs/xe_gtt_defs.h`).
pub const PPGTT_PTE_PAT0: u64 = 1 << 3;
pub const PPGTT_PTE_PAT1: u64 = 1 << 4;
pub const PPGTT_PTE_PAT2: u64 = 1 << 7;
/// Xe2 PPGTT PAT bit 2 for 2 MiB PDE / 1 GiB PDPE leaf entries (`XE_PPGTT_PDE_PDPE_PAT2`).
pub const PPGTT_PDE_PAT2: u64 = 1 << 12;
pub const PPGTT_PTE_PAT3: u64 = 1 << 62;
pub const PPGTT_PTE_PAT4: u64 = 1 << 61;

/// Xe2 PPGTT Level-1 PDE 2 MiB huge-page leaf selector (`XE_PDE_PS_2M`).
pub const PPGTT_PDE_PS_2M: u64 = 1 << 7;
/// Size of one 2 MiB PPGTT huge page in bytes.
pub const HUGE_PAGE_2M: u64 = 2 * 1024 * 1024;

/// Default BAR2 VRAM offset reserved for PPGTT page-table pages (4 MiB into GDDR6).
pub const VRAM_PPGTT_BASE: u64 = 0x0040_0000;

/// Maximum number of 4 KiB VRAM page-table pages managed by one `Ppgtt` instance (1 MiB total,
/// `0x0040_0000..0x0050_0000`, well below `VRAM_CCS_ISA_BASE = 0x0100_0000`).
/// With 2 MiB leaf PDEs, 35 pages map the full 32 GiB of B70 GDDR6 VRAM.
pub const MAX_PT_PAGES: usize = 256;
const ENTRIES_PER_PAGE: usize = PAGE_SIZE / 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PpgttError {
    InvalidVramRegion,
    InvalidAlign,
    VaOutOfRange,
    TablePoolExhausted,
}

/// Encode PAT bits `[1:0]` for intermediate PDE/PDPE/PML4E/PML5E entries (`pde_encode_pat_index`).
#[inline]
pub const fn pde_pat_bits(pat_index: u8) -> u64 {
    let mut bits = 0u64;
    if (pat_index & 1) != 0 {
        bits |= PPGTT_PTE_PAT0;
    }
    if (pat_index & 2) != 0 {
        bits |= PPGTT_PTE_PAT1;
    }
    bits
}

/// Encode PAT bits `[4:0]` for 4 KiB leaf PTE entries (`pte_encode_pat_index`, level 0).
#[inline]
pub const fn pte_pat_bits(pat_index: u8) -> u64 {
    let mut bits = 0u64;
    if (pat_index & (1 << 0)) != 0 {
        bits |= PPGTT_PTE_PAT0;
    }
    if (pat_index & (1 << 1)) != 0 {
        bits |= PPGTT_PTE_PAT1;
    }
    if (pat_index & (1 << 2)) != 0 {
        bits |= PPGTT_PTE_PAT2;
    }
    if (pat_index & (1 << 3)) != 0 {
        bits |= PPGTT_PTE_PAT3;
    }
    if (pat_index & (1 << 4)) != 0 {
        bits |= PPGTT_PTE_PAT4;
    }
    bits
}

/// Encode PAT bits `[4:0]` for 2 MiB PDE / 1 GiB PDPE leaf entries (`pte_encode_pat_index`, level >= 1).
#[inline]
pub const fn pde_leaf_pat_bits(pat_index: u8) -> u64 {
    let mut bits = 0u64;
    if (pat_index & (1 << 0)) != 0 {
        bits |= PPGTT_PTE_PAT0;
    }
    if (pat_index & (1 << 1)) != 0 {
        bits |= PPGTT_PTE_PAT1;
    }
    if (pat_index & (1 << 2)) != 0 {
        bits |= PPGTT_PDE_PAT2;
    }
    if (pat_index & (1 << 3)) != 0 {
        bits |= PPGTT_PTE_PAT3;
    }
    if (pat_index & (1 << 4)) != 0 {
        bits |= PPGTT_PTE_PAT4;
    }
    bits
}

/// Encode an Xe2 PPGTT directory entry pointing to a 4 KiB VRAM child table (`xelp_pde_encode_bo`).
#[inline]
pub const fn encode_pde(child_vram_dpa: u64, pat_index: u8) -> u64 {
    (child_vram_dpa & !0xFFF) | PPGTT_PRESENT | PPGTT_RW | pde_pat_bits(pat_index)
}

/// Encode a 2 MiB Xe2 PPGTT leaf PDE pointing to device-local VRAM (`PS_2M = 1`, `DM = 1`, 2 MiB-aligned `vram_offset`).
#[inline]
pub const fn encode_pde_vram_2m(vram_offset: u64, pat_index: u8) -> u64 {
    (vram_offset & !(HUGE_PAGE_2M - 1))
        | PPGTT_PRESENT
        | PPGTT_RW
        | PPGTT_PDE_PS_2M
        | PPGTT_PTE_DM
        | pde_leaf_pat_bits(pat_index)
}

/// Encode a 4 KiB Xe2 PPGTT leaf PTE pointing to host system memory (`DM = 0`).
#[inline]
pub const fn encode_pte_sysmem(phys: u64, pat_index: u8) -> u64 {
    (phys & !0xFFF) | PPGTT_PRESENT | PPGTT_RW | pte_pat_bits(pat_index)
}

/// Encode a 4 KiB Xe2 PPGTT leaf PTE pointing to device-local VRAM (`DM = 1`, 0-based `vram_offset`).
#[inline]
pub const fn encode_pte_vram(vram_offset: u64, pat_index: u8) -> u64 {
    (vram_offset & !0xFFF) | PPGTT_PRESENT | PPGTT_RW | PPGTT_PTE_DM | pte_pat_bits(pat_index)
}

/// Bare-metal 5-level Xe2 PPGTT (`L4 PML5 -> L3 PML4 -> L2 PDPT -> L1 PD -> L0 PT`)
/// with page-table pages placed directly in BAR2 GDDR6 VRAM.
pub struct Ppgtt {
    bar2_addr: u64,
    vram_base_off: u64,
    page_count: usize,
}

impl Ppgtt {
    /// Initialize a fresh 5-level Xe2 PPGTT in BAR2 VRAM starting at `vram_base_off`.
    ///
    /// # Safety
    /// Caller must ensure `[bar2_addr + vram_base_off, bar2_addr + vram_base_off + 128 KiB)` is
    /// valid, writable, identity-mapped BAR2 VRAM (or aligned backing memory in unit tests).
    pub unsafe fn new_in_vram(
        bar2_addr: u64,
        bar2_size: u64,
        vram_base_off: u64,
    ) -> Result<Self, PpgttError> {
        let pool_bytes = (MAX_PT_PAGES * PAGE_SIZE) as u64;
        if bar2_addr == 0
            || ((bar2_addr | vram_base_off) & 0xFFF) != 0
            || vram_base_off.checked_add(pool_bytes).is_none_or(|e| e > bar2_size)
        {
            return Err(PpgttError::InvalidVramRegion);
        }

        let mut ppgtt = Self {
            bar2_addr,
            vram_base_off,
            page_count: 0,
        };
        // Allocate and zero page 0 = L4 (PML5) root table.
        let _root = ppgtt.alloc_pt_page()?;
        ppgtt.fence();
        Ok(ppgtt)
    }

    /// 0-based GDDR6 DPA of page `page_idx`.
    #[inline]
    const fn page_dpa(&self, page_idx: usize) -> u64 {
        self.vram_base_off + (page_idx as u64) * (PAGE_SIZE as u64)
    }

    /// Host CPU pointer to page `page_idx` inside BAR2 VRAM.
    #[inline]
    const fn page_ptr(&self, page_idx: usize) -> *mut u64 {
        (self.bar2_addr + self.page_dpa(page_idx)) as usize as *mut u64
    }

    /// 0-based GDDR6 DPA of the L4 (`PML5`) root page.
    pub const fn root_dpa(&self) -> u64 {
        self.page_dpa(0)
    }

    /// 64-bit root descriptor written to `CTX_PDP0_UDW` / `CTX_PDP0_LDW` (`PTBP`) in an Xe2 LRC.
    pub const fn pdp4_descriptor(&self) -> u64 {
        encode_pde(self.root_dpa(), PAT_IDX_VRAM_UC)
    }

    /// Number of 4 KiB VRAM page-table pages currently allocated from the pool.
    pub const fn pt_pages_used(&self) -> usize {
        self.page_count
    }

    fn alloc_pt_page(&mut self) -> Result<usize, PpgttError> {
        if self.page_count >= MAX_PT_PAGES {
            return Err(PpgttError::TablePoolExhausted);
        }
        let idx = self.page_count;
        let ptr = self.page_ptr(idx);
        for slot in 0..ENTRIES_PER_PAGE {
            unsafe { core::ptr::write_volatile(ptr.add(slot), 0) };
        }
        self.page_count += 1;
        Ok(idx)
    }

    fn find_page_by_dpa(&self, dpa: u64) -> Option<usize> {
        let aligned = dpa & !0xFFF;
        if aligned < self.vram_base_off {
            return None;
        }
        let delta = aligned - self.vram_base_off;
        if (delta & 0xFFF) != 0 {
            return None;
        }
        let idx = (delta / PAGE_SIZE as u64) as usize;
        if idx < self.page_count {
            Some(idx)
        } else {
            None
        }
    }

    #[inline]
    fn read_entry(&self, page_idx: usize, slot: usize) -> u64 {
        unsafe { core::ptr::read_volatile(self.page_ptr(page_idx).add(slot)) }
    }

    #[inline]
    fn write_entry(&self, page_idx: usize, slot: usize, val: u64) {
        unsafe { core::ptr::write_volatile(self.page_ptr(page_idx).add(slot), val) };
    }

    fn ensure_child(&mut self, parent_idx: usize, slot: usize) -> Result<usize, PpgttError> {
        let cur = self.read_entry(parent_idx, slot);
        if (cur & PPGTT_PRESENT) != 0 {
            if (cur & PPGTT_PDE_PS_2M) != 0 {
                return Err(PpgttError::InvalidAlign);
            }
            let child_dpa = cur & 0x0000_FFFF_FFFF_F000;
            return self
                .find_page_by_dpa(child_dpa)
                .ok_or(PpgttError::TablePoolExhausted);
        }
        let child_idx = self.alloc_pt_page()?;
        let pde = encode_pde(self.page_dpa(child_idx), PAT_IDX_VRAM_UC);
        self.write_entry(parent_idx, slot, pde);
        Ok(child_idx)
    }

    /// Fence + posting read from BAR2 VRAM so all page-table writes are globally visible to GPU MMU.
    pub fn fence(&self) {
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let _ = self.read_entry(0, 0);
    }

    /// Map a single 4 KiB page at GPU VA `gpu_va` (`< 1 << 48`) to a pre-encoded leaf `pte`.
    pub fn map_page_raw(&mut self, gpu_va: u64, pte: u64) -> Result<(), PpgttError> {
        if (gpu_va & 0xFFF) != 0 {
            return Err(PpgttError::InvalidAlign);
        }
        if gpu_va >= (1u64 << 48) {
            return Err(PpgttError::VaOutOfRange);
        }
        let l4_slot = ((gpu_va >> 48) & 0x1FF) as usize; // 0 for 48-bit VAs
        let l3_slot = ((gpu_va >> 39) & 0x1FF) as usize;
        let l2_slot = ((gpu_va >> 30) & 0x1FF) as usize;
        let l1_slot = ((gpu_va >> 21) & 0x1FF) as usize;
        let l0_slot = ((gpu_va >> 12) & 0x1FF) as usize;
        debug_assert!(l0_slot < ENTRIES_PER_PAGE);

        let pml4_idx = self.ensure_child(0, l4_slot)?;
        let pdpt_idx = self.ensure_child(pml4_idx, l3_slot)?;
        let pd_idx = self.ensure_child(pdpt_idx, l2_slot)?;
        let pt_idx = self.ensure_child(pd_idx, l1_slot)?;
        self.write_entry(pt_idx, l0_slot, pte);
        Ok(())
    }

    /// Map contiguous host system memory `[phys_base, phys_base + byte_len)` at `gpu_va`.
    pub fn map_sysmem_4k(
        &mut self,
        gpu_va: u64,
        phys_base: u64,
        byte_len: usize,
        pat_index: u8,
    ) -> Result<(), PpgttError> {
        if ((gpu_va | phys_base) & 0xFFF) != 0 {
            return Err(PpgttError::InvalidAlign);
        }
        let pages = byte_len.div_ceil(PAGE_SIZE).max(1);
        for i in 0..pages {
            let off = (i as u64) * (PAGE_SIZE as u64);
            let pte = encode_pte_sysmem(phys_base + off, pat_index);
            self.map_page_raw(gpu_va + off, pte)?;
        }
        self.fence();
        Ok(())
    }

    /// Map a single 2 MiB huge page at 2 MiB-aligned GPU VA `gpu_va` (`< 1 << 48`) using a Level-1 leaf PDE.
    pub fn map_page_2m_raw(&mut self, gpu_va: u64, pde_leaf: u64) -> Result<(), PpgttError> {
        if (gpu_va & (HUGE_PAGE_2M - 1)) != 0 {
            return Err(PpgttError::InvalidAlign);
        }
        if gpu_va >= (1u64 << 48) {
            return Err(PpgttError::VaOutOfRange);
        }
        let l4_slot = ((gpu_va >> 48) & 0x1FF) as usize;
        let l3_slot = ((gpu_va >> 39) & 0x1FF) as usize;
        let l2_slot = ((gpu_va >> 30) & 0x1FF) as usize;
        let l1_slot = ((gpu_va >> 21) & 0x1FF) as usize;

        let pml4_idx = self.ensure_child(0, l4_slot)?;
        let pdpt_idx = self.ensure_child(pml4_idx, l3_slot)?;
        let pd_idx = self.ensure_child(pdpt_idx, l2_slot)?;
        self.write_entry(pd_idx, l1_slot, pde_leaf);
        Ok(())
    }

    /// Map contiguous local VRAM (`vram_offset` is 0-based GPU GDDR6 offset) using 2 MiB leaf PDEs.
    pub fn map_vram_2m(
        &mut self,
        gpu_va: u64,
        vram_offset: u64,
        byte_len: usize,
        pat_index: u8,
    ) -> Result<(), PpgttError> {
        let mask = HUGE_PAGE_2M - 1;
        if ((gpu_va | vram_offset) & mask) != 0 {
            return Err(PpgttError::InvalidAlign);
        }
        let pages = (byte_len as u64).div_ceil(HUGE_PAGE_2M).max(1);
        for i in 0..pages {
            let off = i * HUGE_PAGE_2M;
            let pde = encode_pde_vram_2m(vram_offset + off, pat_index);
            self.map_page_2m_raw(gpu_va + off, pde)?;
        }
        self.fence();
        Ok(())
    }

    /// Map contiguous local VRAM using 2 MiB huge-page leaf PDEs wherever both `gpu_va` and
    /// `vram_offset` are 2 MiB-aligned with `>= 2 MiB` remaining, and 4 KiB PTEs for unaligned
    /// head/tail slices.
    pub fn map_vram_auto(
        &mut self,
        gpu_va: u64,
        vram_offset: u64,
        byte_len: usize,
        pat_index: u8,
    ) -> Result<(), PpgttError> {
        if ((gpu_va | vram_offset) & 0xFFF) != 0 {
            return Err(PpgttError::InvalidAlign);
        }
        let total = (byte_len.div_ceil(PAGE_SIZE).max(1) as u64) * (PAGE_SIZE as u64);
        let mut off = 0u64;
        let mask_2m = HUGE_PAGE_2M - 1;
        while off < total {
            let cur_va = gpu_va + off;
            let cur_vram = vram_offset + off;
            let rem = total - off;
            if ((cur_va | cur_vram) & mask_2m) == 0 && rem >= HUGE_PAGE_2M {
                let pde = encode_pde_vram_2m(cur_vram, pat_index);
                self.map_page_2m_raw(cur_va, pde)?;
                off += HUGE_PAGE_2M;
            } else {
                let pte = encode_pte_vram(cur_vram, pat_index);
                self.map_page_raw(cur_va, pte)?;
                off += PAGE_SIZE as u64;
            }
        }
        self.fence();
        Ok(())
    }

    /// Map contiguous local VRAM (`vram_offset` is 0-based GPU GDDR6 offset) at `gpu_va`.
    pub fn map_vram_4k(
        &mut self,
        gpu_va: u64,
        vram_offset: u64,
        byte_len: usize,
        pat_index: u8,
    ) -> Result<(), PpgttError> {
        if ((gpu_va | vram_offset) & 0xFFF) != 0 {
            return Err(PpgttError::InvalidAlign);
        }
        let pages = byte_len.div_ceil(PAGE_SIZE).max(1);
        for i in 0..pages {
            let off = (i as u64) * (PAGE_SIZE as u64);
            let pte = encode_pte_vram(vram_offset + off, pat_index);
            self.map_page_raw(gpu_va + off, pte)?;
        }
        self.fence();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggtt::PAT_IDX_SYSMEM_UC_COH1;

    extern crate alloc;
    use alloc::alloc::{Layout, alloc_zeroed, dealloc};

    #[test]
    fn build_5level_xe2_vram_ppgtt_sysmem_and_vram_mappings() {
        let total = MAX_PT_PAGES * PAGE_SIZE;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };

        let mut ppgtt = unsafe { Ppgtt::new_in_vram(raw as u64, total as u64, 0) }.unwrap();
        let fence_va = 0x0000_0001_0000_0000u64;
        let vram_va = 0x0000_0002_0000_0000u64;
        ppgtt
            .map_sysmem_4k(fence_va, 0x0012_3000, 4096, PAT_IDX_SYSMEM_UC_COH1)
            .unwrap();
        ppgtt
            .map_vram_4k(vram_va, 0x0030_0000, 8192, PAT_IDX_VRAM_UC)
            .unwrap();

        let pdp4 = ppgtt.pdp4_descriptor();
        assert_eq!(pdp4 & PPGTT_PRESENT, PPGTT_PRESENT);
        assert_eq!(pdp4 & PPGTT_RW, PPGTT_RW);
        assert_eq!(pdp4 & PPGTT_PTE_DM, 0);

        // Walk 5 levels from L4 (page 0) -> L3 -> L2 -> L1 -> L0 for vram_va (0x2_0000_0000).
        let read_page = |dpa: u64| unsafe {
            core::slice::from_raw_parts((raw as u64 + (dpa & !0xFFF)) as *const u64, 512)
        };
        let pml5 = read_page(ppgtt.root_dpa());
        let pml4 = read_page(pml5[0]);
        let pdpt = read_page(pml4[0]);
        let pd = read_page(pdpt[8]); // 0x2_0000_0000 >> 30 = 8
        let pt = read_page(pd[0]);
        assert_eq!(pt[0] & 0x0000_FFFF_FFFF_F000, 0x0030_0000);
        assert_ne!(pt[0] & PPGTT_PTE_DM, 0);
        assert_eq!(pt[1] & 0x0000_FFFF_FFFF_F000, 0x0030_1000);

        unsafe { dealloc(raw, layout) };
    }

    #[test]
    fn map_32gib_vram_with_2m_huge_pages_fits_pool() {
        let total = MAX_PT_PAGES * PAGE_SIZE;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };

        let mut ppgtt = unsafe { Ppgtt::new_in_vram(raw as u64, total as u64, 0) }.unwrap();
        let base_va = 0x0000_0010_0000_0000u64;
        // Map 32 GiB in 1 GiB chunks via 2 MiB leaf PDEs (pat_index = 4 tests PAT2 -> bit 12).
        for gib in 0..32u64 {
            let off = gib * (1024 * 1024 * 1024);
            ppgtt
                .map_vram_auto(base_va + off, off, 1024 * 1024 * 1024, 4)
                .unwrap();
        }
        // 1 PML5 + 1 PML4 + 1 PDPT + 32 PDs = 35 PT pages (well under MAX_PT_PAGES = 256).
        assert_eq!(ppgtt.pt_pages_used(), 35);

        let pde = encode_pde_vram_2m(0x0020_0000, 4);
        assert_eq!(pde & PPGTT_PDE_PS_2M, PPGTT_PDE_PS_2M);
        assert_eq!(pde & PPGTT_PTE_DM, PPGTT_PTE_DM);
        assert_eq!(pde & PPGTT_PDE_PAT2, PPGTT_PDE_PAT2);
        assert_eq!(pde & !(HUGE_PAGE_2M - 1) & 0x0000_FFFF_FFE0_0000, 0x0020_0000);

        unsafe { dealloc(raw, layout) };
    }
}
