//! Direct BAR0-window (`NV_PBUS_BAR0_WINDOW` + `PRAMIN`) GDDR6X VRAM accessor
//! and bump allocator for Ampere (`GA102`).

use chaos_pci::MmioRegion;

/// Ampere BAR0 PRAMIN window register (`NV_PBUS_BAR0_WINDOW`, 64 KiB granularity).
pub const NV_PBUS_BAR0_WINDOW: usize = 0x0000_1700;
/// 1 MiB BAR0 PRAMIN aperture mapped through `NV_PBUS_BAR0_WINDOW`.
pub const NV_PRAMIN_BASE: usize = 0x0070_0000;
/// `NV_UFLUSH_FB_FLUSH` on Turing/Ampere/Ada (write `1`, poll bits `[1:0] == 0`).
pub const NV_UFLUSH_FB_FLUSH: usize = 0x0007_0000;

/// Base physical VRAM offset for kernel-side page tables, instance blocks, and bounce buffers
/// (64 MiB into VRAM, safely below top-of-VRAM WPR2 carveout).
pub const KERNEL_VRAM_BASE: u64 = 0x0400_0000;
/// Disjoint VRAM pool base for compute smoke tests `[80 MiB .. 96 MiB)`.
pub const COMPUTE_VRAM_BASE: u64 = 0x0500_0000;
/// Smoke pool size (16 MiB).
pub const SMOKE_VRAM_SIZE: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramError {
    OutOfMemory,
    FbFlushTimeout,
}

#[inline]
pub(crate) const fn align_up(v: u64, align: u64) -> u64 {
    debug_assert!(align != 0 && align.is_power_of_two());
    let m = align - 1;
    (v + m) & !m
}

/// Direct BAR0-window (`NV_PBUS_BAR0_WINDOW` + `PRAMIN`) VRAM accessor for Ampere (`GA102`).
pub struct Bar0Vram<'a> {
    bar0: &'a MmioRegion,
}

impl<'a> Bar0Vram<'a> {
    pub const fn new(bar0: &'a MmioRegion) -> Self {
        Self { bar0 }
    }

    #[inline]
    fn select_window(&self, fb_addr: u64) -> usize {
        // NV_PBUS_BAR0_WINDOW_TARGET_VID_MEM = 0 (bits 25:24), BASE = fb_addr >> 16 (bits 23:0).
        let want = ((fb_addr >> 16) as u32) & 0x00FF_FFFF;
        if self.bar0.read32(NV_PBUS_BAR0_WINDOW) != want {
            self.bar0.write32(NV_PBUS_BAR0_WINDOW, want);
            let _ = self.bar0.read32(NV_PBUS_BAR0_WINDOW);
        }
        NV_PRAMIN_BASE + ((fb_addr & 0xFFFF) as usize)
    }

    #[inline]
    pub fn rd32(&self, fb_addr: u64) -> u32 {
        let off = self.select_window(fb_addr);
        self.bar0.read32(off)
    }

    #[inline]
    pub fn wr32(&self, fb_addr: u64, val: u32) {
        let off = self.select_window(fb_addr);
        self.bar0.write32(off, val);
    }

    #[inline]
    pub fn rd64(&self, fb_addr: u64) -> u64 {
        if (fb_addr & 0xFFFF) <= 0xFFF8 {
            let off = self.select_window(fb_addr);
            let lo = self.bar0.read32(off) as u64;
            let hi = self.bar0.read32(off + 4) as u64;
            lo | (hi << 32)
        } else {
            let lo = self.rd32(fb_addr) as u64;
            let hi = self.rd32(fb_addr + 4) as u64;
            lo | (hi << 32)
        }
    }

    #[inline]
    pub fn wr64(&self, fb_addr: u64, val: u64) {
        if (fb_addr & 0xFFFF) <= 0xFFF8 {
            let off = self.select_window(fb_addr);
            self.bar0.write32(off, val as u32);
            self.bar0.write32(off + 4, (val >> 32) as u32);
        } else {
            self.wr32(fb_addr, val as u32);
            self.wr32(fb_addr + 4, (val >> 32) as u32);
        }
    }

    pub fn zero_4k(&self, fb_addr: u64) {
        let base_off = self.select_window(fb_addr);
        for i in (0..4096).step_by(4) {
            self.bar0.write32(base_off + i, 0);
        }
    }

    pub fn zero_range(&self, fb_addr: u64, size: u64) {
        let mut off = 0u64;
        while off + 4096 <= size {
            self.zero_4k(fb_addr + off);
            off += 4096;
        }
        while off + 4 <= size {
            self.wr32(fb_addr + off, 0);
            off += 4;
        }
    }

    pub fn write_words(&self, fb_addr: u64, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            self.wr32(fb_addr + (i as u64) * 4, w);
        }
    }

    /// Trigger and wait for an `NV_UFLUSH_FB_FLUSH` completion so prior PRAMIN
    /// writes are visible to GPU engines.
    pub fn fb_flush(&self) -> Result<(), VramError> {
        self.bar0.write32(NV_UFLUSH_FB_FLUSH, 1);
        for _ in 0..200_000 {
            if (self.bar0.read32(NV_UFLUSH_FB_FLUSH) & 0x3) == 0 {
                return Ok(());
            }
            core::hint::spin_loop();
        }
        Err(VramError::FbFlushTimeout)
    }
}

/// Simple bump allocator inside a dedicated physical VRAM range.
pub struct VramBumpAlloc {
    base: u64,
    next: u64,
    end: u64,
}

impl VramBumpAlloc {
    pub const fn new(base: u64, size: u64) -> Self {
        Self {
            base,
            next: base,
            end: base.saturating_add(size),
        }
    }

    pub fn alloc_aligned(&mut self, size: u64, align: u64) -> Result<u64, VramError> {
        let aligned = align_up(self.next, align);
        let new_next = aligned.checked_add(size).ok_or(VramError::OutOfMemory)?;
        if new_next > self.end {
            return Err(VramError::OutOfMemory);
        }
        self.next = new_next;
        Ok(aligned)
    }

    pub fn alloc_zeroed_4k(&mut self, vram: &Bar0Vram<'_>) -> Result<u64, VramError> {
        let addr = self.alloc_aligned(0x1000, 0x1000)?;
        vram.zero_4k(addr);
        Ok(addr)
    }

    #[inline]
    pub const fn mark(&self) -> u64 {
        self.next
    }

    #[inline]
    pub fn rewind(&mut self, mark: u64) {
        if mark >= self.base && mark <= self.next {
            self.next = mark;
        }
    }

    #[inline]
    pub const fn used_bytes(&self) -> u64 {
        self.next.saturating_sub(self.base)
    }

    #[inline]
    pub const fn remaining(&self) -> u64 {
        self.end.saturating_sub(self.next)
    }

    #[inline]
    pub const fn remaining_bytes(&self) -> u64 {
        self.remaining()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bump_alloc_respects_alignment_and_limit() {
        let mut a = VramBumpAlloc::new(0x1000, 0x3000);
        assert_eq!(a.alloc_aligned(0x100, 0x1000).unwrap(), 0x1000);
        assert_eq!(a.alloc_aligned(0x100, 0x1000).unwrap(), 0x2000);
        assert_eq!(a.alloc_aligned(0x1000, 0x1000).unwrap(), 0x3000);
        assert_eq!(a.alloc_aligned(1, 1), Err(VramError::OutOfMemory));
    }
}
