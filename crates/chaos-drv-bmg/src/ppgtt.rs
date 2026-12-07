//! Clean-room Intel Battlemage (Xe2-HPG) 4-level 48-bit Per-Process GTT (PPGTT).
//!
//! Maps GPU virtual addresses (`[47:12]`) to host coherent system memory (fences, batch buffers,
//! kernels) and device-local BAR2 VRAM (`XE_PPGTT_PTE_DM = 1 << 11`, 0-based GDDR6 byte offsets).
//!
//! Bit encodings follow Intel's MIT-licensed Linux `drm/xe` headers (`regs/xe_gtt_defs.h`, `xe_vm.c`).

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE};

use crate::ggtt::{PAT_IDX_SYSMEM_UC_COH1, clflush_range};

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
pub const PPGTT_PTE_PAT3: u64 = 1 << 62;
pub const PPGTT_PTE_PAT4: u64 = 1 << 61;

/// Maximum number of 4 KiB page-table pages tracked by one `Ppgtt` instance.
/// 1 PML4 + 1 PDPT + 1 PD + up to 29 PT pages covers up to 58 MiB of 4 KiB mappings.
const MAX_PT_PAGES: usize = 32;
const ENTRIES_PER_PAGE: usize = PAGE_SIZE / 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PpgttError {
    Dma(DmaError),
    InvalidAlign,
    VaOutOfRange,
    TablePoolExhausted,
}

/// Encode PAT bits `[1:0]` for intermediate PDE/PDPE/PML4E entries (`pde_encode_pat_index`).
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

/// Encode a 48-bit Xe2 PPGTT directory entry pointing to a 4 KiB system-memory child table.
#[inline]
pub const fn encode_pde(child_phys: u64, pat_index: u8) -> u64 {
    (child_phys & !0xFFF) | PPGTT_PRESENT | PPGTT_RW | pde_pat_bits(pat_index)
}

/// Encode a 4 KiB Xe2 PPGTT leaf PTE pointing to host system memory.
#[inline]
pub const fn encode_pte_sysmem(phys: u64, pat_index: u8) -> u64 {
    (phys & !0xFFF) | PPGTT_PRESENT | PPGTT_RW | pte_pat_bits(pat_index)
}

/// Encode a 4 KiB Xe2 PPGTT leaf PTE pointing to device-local VRAM (`vram_offset` is 0-based).
#[inline]
pub const fn encode_pte_vram(vram_offset: u64, pat_index: u8) -> u64 {
    (vram_offset & !0xFFF) | PPGTT_PRESENT | PPGTT_RW | PPGTT_PTE_DM | pte_pat_bits(pat_index)
}

/// Bare-metal 4-level 48-bit Xe2 PPGTT backed by coherent system memory page tables.
pub struct Ppgtt {
    pages: [Option<DmaBuf>; MAX_PT_PAGES],
    page_count: usize,
    pml4_idx: usize,
}

impl Ppgtt {
    /// Allocate a fresh 4-level PPGTT with an empty 4 KiB PML4 root page.
    pub fn new(dma: &mut DmaAllocator) -> Result<Self, PpgttError> {
        let root = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(PpgttError::Dma)?;
        clflush_range(root.ptr(), PAGE_SIZE);
        let mut pages: [Option<DmaBuf>; MAX_PT_PAGES] = [const { None }; MAX_PT_PAGES];
        pages[0] = Some(root);
        Ok(Self {
            pages,
            page_count: 1,
            pml4_idx: 0,
        })
    }

    /// Physical address of the 4 KiB PML4 root page.
    pub fn pml4_phys(&self) -> u64 {
        self.pages[self.pml4_idx].as_ref().unwrap().phys()
    }

    /// 64-bit PDP4 root descriptor written to `CTX_PDP0_UDW` / `CTX_PDP0_LDW` in an LRC.
    pub fn pdp4_descriptor(&self) -> u64 {
        encode_pde(self.pml4_phys(), PAT_IDX_SYSMEM_UC_COH1)
    }

    fn alloc_pt_page(&mut self, dma: &mut DmaAllocator) -> Result<usize, PpgttError> {
        if self.page_count >= MAX_PT_PAGES {
            return Err(PpgttError::TablePoolExhausted);
        }
        let buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(PpgttError::Dma)?;
        clflush_range(buf.ptr(), PAGE_SIZE);
        let idx = self.page_count;
        self.pages[idx] = Some(buf);
        self.page_count += 1;
        Ok(idx)
    }

    fn find_page_by_phys(&self, phys: u64) -> Option<usize> {
        let aligned = phys & !0xFFF;
        for i in 0..self.page_count {
            if let Some(ref b) = self.pages[i] {
                if b.phys() == aligned {
                    return Some(i);
                }
            }
        }
        None
    }

    #[inline]
    fn read_entry(&self, page_idx: usize, slot: usize) -> u64 {
        let ptr = self.pages[page_idx].as_ref().unwrap().ptr() as *const u64;
        unsafe { core::ptr::read_volatile(ptr.add(slot)) }
    }

    #[inline]
    fn write_entry(&self, page_idx: usize, slot: usize, val: u64) {
        let ptr = self.pages[page_idx].as_ref().unwrap().ptr() as *mut u64;
        unsafe { core::ptr::write_volatile(ptr.add(slot), val) };
    }

    fn ensure_child(
        &mut self,
        dma: &mut DmaAllocator,
        parent_idx: usize,
        slot: usize,
    ) -> Result<usize, PpgttError> {
        let cur = self.read_entry(parent_idx, slot);
        if (cur & PPGTT_PRESENT) != 0 {
            let child_phys = cur & 0x0000_FFFF_FFFF_F000;
            if let Some(idx) = self.find_page_by_phys(child_phys) {
                return Ok(idx);
            }
            return Err(PpgttError::TablePoolExhausted);
        }
        let child_idx = self.alloc_pt_page(dma)?;
        let child_phys = self.pages[child_idx].as_ref().unwrap().phys();
        let pde = encode_pde(child_phys, PAT_IDX_SYSMEM_UC_COH1);
        self.write_entry(parent_idx, slot, pde);
        Ok(child_idx)
    }

    /// Map a single 4 KiB page at 48-bit GPU VA `gpu_va` to a pre-encoded leaf `pte`.
    pub fn map_page_raw(
        &mut self,
        dma: &mut DmaAllocator,
        gpu_va: u64,
        pte: u64,
    ) -> Result<(), PpgttError> {
        if (gpu_va & 0xFFF) != 0 {
            return Err(PpgttError::InvalidAlign);
        }
        if gpu_va >= (1u64 << 48) {
            return Err(PpgttError::VaOutOfRange);
        }
        let l3_slot = ((gpu_va >> 39) & 0x1FF) as usize;
        let l2_slot = ((gpu_va >> 30) & 0x1FF) as usize;
        let l1_slot = ((gpu_va >> 21) & 0x1FF) as usize;
        let l0_slot = ((gpu_va >> 12) & 0x1FF) as usize;
        debug_assert!(l0_slot < ENTRIES_PER_PAGE);

        let pdpt_idx = self.ensure_child(dma, self.pml4_idx, l3_slot)?;
        let pd_idx = self.ensure_child(dma, pdpt_idx, l2_slot)?;
        let pt_idx = self.ensure_child(dma, pd_idx, l1_slot)?;
        self.write_entry(pt_idx, l0_slot, pte);
        Ok(())
    }

    /// Map contiguous host system memory `[phys_base, phys_base + byte_len)` at `gpu_va`.
    pub fn map_sysmem_4k(
        &mut self,
        dma: &mut DmaAllocator,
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
            self.map_page_raw(dma, gpu_va + off, pte)?;
        }
        self.flush_all();
        Ok(())
    }

    /// Map contiguous local VRAM (`vram_offset` is 0-based GPU GDDR6 offset) at `gpu_va`.
    pub fn map_vram_4k(
        &mut self,
        dma: &mut DmaAllocator,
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
            self.map_page_raw(dma, gpu_va + off, pte)?;
        }
        self.flush_all();
        Ok(())
    }

    /// Flush all PPGTT page-table pages from CPU caches so GPU page-table walker observes updates.
    pub fn flush_all(&self) {
        for i in 0..self.page_count {
            if let Some(ref b) = self.pages[i] {
                clflush_range(b.ptr(), b.len());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::alloc::{Layout, alloc_zeroed, dealloc};

    #[test]
    fn build_4level_xe2_ppgtt_sysmem_and_vram_mappings() {
        let total = 256 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };

        let mut ppgtt = Ppgtt::new(&mut dma).unwrap();
        let fence_va = 0x0000_0001_0000_0000u64;
        let vram_va = 0x0000_0002_0000_0000u64;
        ppgtt
            .map_sysmem_4k(&mut dma, fence_va, 0x0012_3000, 4096, PAT_IDX_SYSMEM_UC_COH1)
            .unwrap();
        ppgtt
            .map_vram_4k(&mut dma, vram_va, 0x0030_0000, 8192, 1)
            .unwrap();

        let pdp4 = ppgtt.pdp4_descriptor();
        assert_eq!(pdp4 & PPGTT_PRESENT, PPGTT_PRESENT);
        assert_eq!(pdp4 & PPGTT_RW, PPGTT_RW);
        assert_eq!(pdp4 & (PPGTT_PTE_PAT0 | PPGTT_PTE_PAT1), PPGTT_PTE_PAT0 | PPGTT_PTE_PAT1);

        // Verify vram_va leaf PTE has PPGTT_PTE_DM (bit 11) set and maps 0x0030_0000 + 0x1000.
        let pml4 = unsafe { core::slice::from_raw_parts(ppgtt.pml4_phys() as *const u64, 512) };
        let pdpt_phys = pml4[0] & !0xFFF;
        let pdpt = unsafe { core::slice::from_raw_parts(pdpt_phys as *const u64, 512) };
        let pd_phys = pdpt[8] & !0xFFF; // 0x2_0000_0000 >> 30 = 8
        let pd = unsafe { core::slice::from_raw_parts(pd_phys as *const u64, 512) };
        let pt_phys = pd[0] & !0xFFF;
        let pt = unsafe { core::slice::from_raw_parts(pt_phys as *const u64, 512) };
        assert_eq!(pt[0] & 0x0000_FFFF_FFFF_F000, 0x0030_0000);
        assert_ne!(pt[0] & PPGTT_PTE_DM, 0);
        assert_eq!(pt[1] & 0x0000_FFFF_FFFF_F000, 0x0030_1000);

        unsafe { dealloc(raw, layout) };
    }
}
