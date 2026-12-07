//! Clean-room Intel Battlemage (Xe2-HPG) Global Graphics Translation Table (GGTT),
//! PAT/MOCS programming, and CPU cache coherency helpers.
//!
//! Hardware PTE bit definitions follow Intel's MIT-licensed Linux `drm/xe` headers
//! (`regs/xe_gtt_defs.h`, `xe_ggtt.c`, `xe_pat.c`, `xe_mocs.c`).

use chaos_dma::PAGE_SIZE;
use chaos_pci::MmioRegion;

use crate::gpu::{GGTT_OFFSET, GMD_ID_REG};

/// GGTT PTE bit 0: valid/present (`XE_PAGE_PRESENT`).
pub const GGTT_PTE_PRESENT: u64 = 1 << 0;
/// GGTT PTE bit 1: target is local device memory / VRAM (`XE_GGTT_PTE_DM` / `LM`).
pub const GGTT_PTE_LM: u64 = 1 << 1;
/// Xe2 GGTT PTE bit 52: PAT index bit 0 (`XELPG_GGTT_PTE_PAT0`).
pub const GGTT_PTE_PAT0: u64 = 1 << 52;
/// Xe2 GGTT PTE bit 53: PAT index bit 1 (`XELPG_GGTT_PTE_PAT1`).
pub const GGTT_PTE_PAT1: u64 = 1 << 53;

/// Start of dynamic GGTT bump allocations (64 MiB — clear of WOPCM, GuC FW, log, and ADS).
pub const GGTT_ALLOC_BASE: u64 = 0x0400_0000;
/// Exclusive upper bound of GuC-accessible GGTT (`GUC_GGTT_TOP` = ~4 GiB minus 18 MiB).
pub const GGTT_ALLOC_LIMIT: u64 = 0xFEE0_0000;

/// Xe2 Global MOCS table base (`XEHP_GLOBAL_MOCS(0)` = `0x4000`, 16 entries, 4 bytes each).
pub const XE2_GLOBAL_MOCS_BASE: usize = 0x0000_4000;
/// Xe2 PAT index 0..7 MMIO base (`_PAT_INDEX(0) = 0x4800`, 4 bytes each).
pub const XE2_PAT_INDEX_0: usize = 0x0000_4800;
/// Xe2 Page Table Access PAT register (`_PAT_PTA = 0x4820`).
pub const XE2_PAT_PTA: usize = 0x0000_4820;
/// Xe2 ATS PAT register (`_PAT_ATS = 0x47FC`).
pub const XE2_PAT_ATS: usize = 0x0000_47FC;

/// Xe2 PAT policy encodings: `L3[5:4]` (0=WB, 3=UC), `L4[3:2]` (0=WB, 3=UC), `COH[1:0]` (0=none, 2=1-way, 3=2-way).
pub const XE2_PAT_WB_COH0: u32 = 0x0C; // L3 WB, L4 UC, non-coherent (VRAM)
pub const XE2_PAT_WB_COH1: u32 = 0x0E; // L3 WB, L4 UC, 1-way CPU coherent (sysmem default)
pub const XE2_PAT_WB_COH2: u32 = 0x0F; // L3 WB, L4 UC, 2-way CPU coherent
pub const XE2_PAT_UC_COH0: u32 = 0x3C; // L3 UC, L4 UC, non-coherent (VRAM uncached)
pub const XE2_PAT_UC_COH1: u32 = 0x3E; // L3 UC, L4 UC, 1-way CPU coherent (CTB/LRC/rings/fences)

/// PAT indices programmed into `XE2_PAT_INDEX_0..3` for GGTT/PPGTT use.
pub const PAT_IDX_SYSMEM_WB_COH1: u8 = 0;
pub const PAT_IDX_VRAM_UC: u8 = 1;
pub const PAT_IDX_VRAM_WB: u8 = 2;
pub const PAT_IDX_SYSMEM_UC_COH1: u8 = 3;

/// Xe2 Global MOCS entries (`IG_PAT = 1 << 8`, `L3[5:4]`, `L4[3:2]`).
const MOCS_IG_PAT: u32 = 1 << 8;
const MOCS_L3_WB: u32 = 0 << 4;
const MOCS_L3_UC: u32 = 3 << 4;
const MOCS_L4_WB: u32 = 0 << 2;
const MOCS_L4_UC: u32 = 3 << 2;

/// Xe2 Global MOCS index 0: defer to PAT.
pub const XE2_MOCS_PAT_IDX: u8 = 0;
/// Xe2 Global MOCS index 3: uncached L3 + L4 (`IG_PAT | L3_UC | L4_UC`).
pub const XE2_MOCS_UC_IDX: u8 = 3;
/// Xe2 Global MOCS index 4: cached WB L3 + L4 (`IG_PAT | L3_WB | L4_WB`).
pub const XE2_MOCS_WB_IDX: u8 = 4;

/// CPU cache line stride for `clflush` DMA coherency flush.
#[cfg(target_arch = "x86_64")]
const CACHE_LINE_BYTES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgttError {
    Bar0MissingGgtt,
    InvalidRange,
    OutOfSpace,
}

/// Encode Xe2 GGTT PAT bits (`pat_index` in `0..=3`) into bits `[53:52]`.
#[inline]
pub const fn ggtt_pat_bits(pat_index: u8) -> u64 {
    let mut bits = 0u64;
    if (pat_index & 1) != 0 {
        bits |= GGTT_PTE_PAT0;
    }
    if (pat_index & 2) != 0 {
        bits |= GGTT_PTE_PAT1;
    }
    bits
}

/// Encode a 64-bit Xe2 GGTT PTE mapping a 4 KiB system-memory page with PAT index `0..=3`.
#[inline]
pub const fn ggtt_sysmem_pte_pat(phys_page: u64, pat_index: u8) -> u64 {
    (phys_page & !0xFFF) | GGTT_PTE_PRESENT | ggtt_pat_bits(pat_index)
}

/// Encode a 64-bit Xe2 GGTT PTE mapping a 4 KiB system-memory page with default PAT index 0.
#[inline]
pub const fn ggtt_sysmem_pte(phys_page: u64) -> u64 {
    ggtt_sysmem_pte_pat(phys_page, PAT_IDX_SYSMEM_WB_COH1)
}

/// Encode a 64-bit Xe2 GGTT PTE mapping a 4 KiB local VRAM page (`vram_offset` is 0-based GPU GDDR6 byte offset).
#[inline]
pub const fn ggtt_vram_pte_pat(vram_offset: u64, pat_index: u8) -> u64 {
    (vram_offset & !0xFFF) | GGTT_PTE_PRESENT | GGTT_PTE_LM | ggtt_pat_bits(pat_index)
}

/// Flush `[ptr, ptr + len)` from CPU caches and issue an `mfence` so GPU PCIe reads observe fresh data
/// and subsequent CPU reads observe fresh GPU writes.
#[inline]
pub fn clflush_range(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut off = 0usize;
        while off < len {
            core::arch::asm!(
                "clflush [{}]",
                in(reg) ptr.add(off),
                options(nostack, preserves_flags),
            );
            off += CACHE_LINE_BYTES;
        }
        core::arch::asm!("mfence", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ptr, len);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Program Xe2 PAT[0..6], `PAT_PTA`, `PAT_ATS`, and Global MOCS[0..5] registers (caller holds GT Forcewake).
pub fn init_xe2_pat_and_mocs(bar0: &MmioRegion) {
    let pats: [(usize, u32); 6] = [
        (0, XE2_PAT_WB_COH1), // sysmem WB 1-way coh (default pat=0)
        (1, XE2_PAT_UC_COH0), // VRAM UC non-coh
        (2, XE2_PAT_WB_COH0), // VRAM WB non-coh
        (3, XE2_PAT_UC_COH1), // sysmem UC 1-way coh (CTB/LRC/rings/fences)
        (4, XE2_PAT_WB_COH2), // sysmem WB 2-way coh
        (5, XE2_PAT_UC_COH1), // alias for xe2_pat_table[5]
    ];
    for (idx, val) in pats {
        bar0.write32(XE2_PAT_INDEX_0 + idx * 4, val);
    }
    bar0.write32(XE2_PAT_PTA, XE2_PAT_UC_COH1);
    bar0.write32(XE2_PAT_ATS, XE2_PAT_WB_COH2);

    // Program Global MOCS[0..16] matching Linux drm/xe `xe2_mocs_table`.
    let mocs_entries: [u32; 5] = [
        MOCS_L3_WB | MOCS_L4_UC,               // [0] defer to PAT
        MOCS_IG_PAT | MOCS_L3_WB | MOCS_L4_UC, // [1] L3 WB, L4 UC
        MOCS_IG_PAT | MOCS_L3_UC | MOCS_L4_WB, // [2] L3 UC, L4 WB
        MOCS_IG_PAT | MOCS_L3_UC | MOCS_L4_UC, // [3] UC L3 + L4 (GuC / fence / BLT)
        MOCS_IG_PAT | MOCS_L3_WB | MOCS_L4_WB, // [4] WB L3 + L4
    ];
    for i in 0..16usize {
        let val = if i < mocs_entries.len() {
            mocs_entries[i]
        } else {
            mocs_entries[3]
        };
        bar0.write32(XE2_GLOBAL_MOCS_BASE + i * 4, val);
    }
    let _ = bar0.read32(GMD_ID_REG);
}

fn validate_ggtt_range(
    bar0: &MmioRegion,
    ggtt_offset: u64,
    target_base: u64,
    byte_len: usize,
) -> Result<(usize, usize), GgttError> {
    let page_mask = (PAGE_SIZE as u64) - 1;
    if (ggtt_offset & page_mask) != 0 || (target_base & page_mask) != 0 {
        return Err(GgttError::InvalidRange);
    }
    let pages = byte_len.div_ceil(PAGE_SIZE).max(1);
    let span_bytes = (pages as u64)
        .checked_mul(PAGE_SIZE as u64)
        .ok_or(GgttError::InvalidRange)?;
    target_base
        .checked_add(span_bytes)
        .ok_or(GgttError::InvalidRange)?;
    let first_pte_idx =
        usize::try_from(ggtt_offset / PAGE_SIZE as u64).map_err(|_| GgttError::InvalidRange)?;
    let last_pte_idx = first_pte_idx
        .checked_add(pages)
        .ok_or(GgttError::InvalidRange)?;
    let pte_bytes = last_pte_idx.checked_mul(8).ok_or(GgttError::InvalidRange)?;
    let last_pte_end = GGTT_OFFSET
        .checked_add(pte_bytes)
        .ok_or(GgttError::InvalidRange)?;
    if last_pte_end > bar0.len() {
        return Err(GgttError::Bar0MissingGgtt);
    }
    Ok((first_pte_idx, pages))
}

/// Flush posted CPU writes to GGTT PTEs (`Wa_22019338487`: read RO `GMD_ID` to synchronize gunit).
#[inline]
fn flush_ggtt_writes(bar0: &MmioRegion) {
    let _ = bar0.read32(GMD_ID_REG);
}

/// Map a contiguous physical system-memory buffer at a fixed `ggtt_offset`.
pub fn map_sysmem_at(
    bar0: &MmioRegion,
    ggtt_offset: u64,
    phys_base: u64,
    byte_len: usize,
    pat_index: u8,
) -> Result<(), GgttError> {
    let (first_pte_idx, pages) = validate_ggtt_range(bar0, ggtt_offset, phys_base, byte_len)?;
    for i in 0..pages {
        let pte = ggtt_sysmem_pte_pat(phys_base + (i as u64) * (PAGE_SIZE as u64), pat_index);
        bar0.write64(GGTT_OFFSET + (first_pte_idx + i) * 8, pte);
    }
    flush_ggtt_writes(bar0);
    Ok(())
}

/// Map a contiguous local VRAM (GDDR6, 0-based `vram_offset`) range at a fixed `ggtt_offset`.
pub fn map_vram_at(
    bar0: &MmioRegion,
    ggtt_offset: u64,
    vram_offset: u64,
    byte_len: usize,
    pat_index: u8,
) -> Result<(), GgttError> {
    let (first_pte_idx, pages) = validate_ggtt_range(bar0, ggtt_offset, vram_offset, byte_len)?;
    for i in 0..pages {
        let pte = ggtt_vram_pte_pat(vram_offset + (i as u64) * (PAGE_SIZE as u64), pat_index);
        bar0.write64(GGTT_OFFSET + (first_pte_idx + i) * 8, pte);
    }
    flush_ggtt_writes(bar0);
    Ok(())
}

/// Simple bump allocator for GGTT virtual addresses above `0x0400_0000` (64 MiB).
#[derive(Debug, Clone, Copy)]
pub struct GgttAllocator {
    cursor: u64,
    limit: u64,
}

impl GgttAllocator {
    /// Create a GGTT bump allocator starting at `GGTT_ALLOC_BASE` (`0x0400_0000`)
    /// bounded by both `GGTT_ALLOC_LIMIT` and the actual BAR0 GGTT aperture size.
    pub fn new(bar0_len: usize) -> Result<Self, GgttError> {
        if bar0_len <= GGTT_OFFSET {
            return Err(GgttError::Bar0MissingGgtt);
        }
        let ggtt_table_bytes = (bar0_len - GGTT_OFFSET) as u64;
        let max_pages = ggtt_table_bytes / 8;
        let max_addr = max_pages
            .saturating_mul(PAGE_SIZE as u64)
            .min(GGTT_ALLOC_LIMIT);
        if max_addr <= GGTT_ALLOC_BASE {
            return Err(GgttError::OutOfSpace);
        }
        Ok(Self {
            cursor: GGTT_ALLOC_BASE,
            limit: max_addr,
        })
    }

    /// Create an allocator with explicit `[base, limit)` bounds (must be 4 KiB aligned).
    pub const fn with_range(base: u64, limit: u64) -> Self {
        Self {
            cursor: base,
            limit,
        }
    }

    pub const fn cursor(&self) -> u64 {
        self.cursor
    }

    pub const fn limit(&self) -> u64 {
        self.limit
    }

    /// Reserve a 4 KiB-aligned GGTT address span of at least `byte_len` bytes.
    pub fn alloc_range(&mut self, byte_len: usize, align: u64) -> Result<u64, GgttError> {
        let eff_align = align.max(PAGE_SIZE as u64);
        if !eff_align.is_power_of_two() {
            return Err(GgttError::InvalidRange);
        }
        let pages = byte_len.div_ceil(PAGE_SIZE).max(1);
        let span = (pages as u64)
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(GgttError::InvalidRange)?;
        let mask = eff_align - 1;
        let start = self
            .cursor
            .checked_add(mask)
            .ok_or(GgttError::OutOfSpace)?
            & !mask;
        let end = start.checked_add(span).ok_or(GgttError::OutOfSpace)?;
        if end > self.limit {
            return Err(GgttError::OutOfSpace);
        }
        self.cursor = end;
        Ok(start)
    }

    /// Allocate a GGTT span and map coherent system memory `[phys_base, phys_base + byte_len)` into it.
    pub fn map_sysmem(
        &mut self,
        bar0: &MmioRegion,
        phys_base: u64,
        byte_len: usize,
        pat_index: u8,
    ) -> Result<u64, GgttError> {
        let saved = self.cursor;
        let ggtt_addr = self.alloc_range(byte_len, PAGE_SIZE as u64)?;
        if let Err(e) = map_sysmem_at(bar0, ggtt_addr, phys_base, byte_len, pat_index) {
            self.cursor = saved;
            return Err(e);
        }
        Ok(ggtt_addr)
    }

    /// Allocate a GGTT span and map local VRAM `[vram_offset, vram_offset + byte_len)` into it.
    pub fn map_vram(
        &mut self,
        bar0: &MmioRegion,
        vram_offset: u64,
        byte_len: usize,
        pat_index: u8,
    ) -> Result<u64, GgttError> {
        let saved = self.cursor;
        let ggtt_addr = self.alloc_range(byte_len, PAGE_SIZE as u64)?;
        if let Err(e) = map_vram_at(bar0, ggtt_addr, vram_offset, byte_len, pat_index) {
            self.cursor = saved;
            return Err(e);
        }
        Ok(ggtt_addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_xe2_ggtt_sysmem_and_vram_ptes() {
        assert_eq!(ggtt_sysmem_pte(0x0178_1000), 0x0178_1001);
        assert_eq!(
            ggtt_sysmem_pte_pat(0x0178_1000, PAT_IDX_SYSMEM_UC_COH1),
            0x0178_1001 | GGTT_PTE_PAT0 | GGTT_PTE_PAT1
        );
        assert_eq!(
            ggtt_vram_pte_pat(0x0020_0000, PAT_IDX_VRAM_UC),
            0x0020_0000 | GGTT_PTE_PRESENT | GGTT_PTE_LM | GGTT_PTE_PAT0
        );

        let mut alloc = GgttAllocator::new(16 * 1024 * 1024).unwrap();
        assert_eq!(alloc.cursor(), GGTT_ALLOC_BASE);
        let a = alloc.alloc_range(4096, 4096).unwrap();
        let b = alloc.alloc_range(8192, 65536).unwrap();
        assert_eq!(a, GGTT_ALLOC_BASE);
        assert_eq!(b, GGTT_ALLOC_BASE + 65536);
    }
}
