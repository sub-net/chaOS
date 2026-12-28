//! Shared BAR0-window (`PBUS` / `XAL_EP` + `PRAMIN`) VRAM accessor and bump allocator.

use chaos_pci::MmioRegion;

/// Ampere/Turing/Ada BAR0 PRAMIN window register (`NV_PBUS_BAR0_WINDOW`, 64 KiB granularity).
pub const NV_PBUS_BAR0_WINDOW: usize = 0x0000_1700;
/// Hopper/Blackwell BAR0 VRAM window register (`NV_XAL_EP_BAR0_WINDOW`, 64 KiB granularity).
pub const NV_XAL_EP_BAR0_WINDOW: usize = 0x0010_FD40;
/// 1 MiB BAR0 PRAMIN aperture mapped through the BAR0 window register.
pub const NV_PRAMIN_BASE: usize = 0x0070_0000;
/// `NV_UFLUSH_FB_FLUSH` (write `1`, poll bits `[1:0] == 0`).
pub const NV_UFLUSH_FB_FLUSH: usize = 0x0007_0000;

/// Base physical VRAM offset for kernel-side page tables, instance blocks, and bounce buffers
/// (64 MiB into VRAM, below GSP-RM's top-of-VRAM WPR2 carveout).
pub const KERNEL_VRAM_BASE: u64 = 0x0400_0000;
/// Disjoint VRAM pool base for compute smoke test `[80 MiB .. 96 MiB)`.
pub const COMPUTE_VRAM_BASE: u64 = 0x0500_0000;
/// Non-overlapping VRAM pool size for compute smoke test (16 MiB, ending at `RUNTIME_VRAM_BASE` = 96 MiB).
pub const SMOKE_VRAM_SIZE: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramError {
    InvalidArgument,
    OutOfMemory,
    FbFlushTimeout,
}

/// Chip-specific BAR0 PRAMIN window register selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bar0Window {
    /// Turing/Ampere/Ada `NV_PBUS_BAR0_WINDOW` (`0x0000_1700`, 24-bit base `[23:0]`, target `VID_MEM = 0`).
    Pbus,
    /// Hopper/Blackwell `NV_XAL_EP_BAR0_WINDOW` (`0x0010_FD40`, 32-bit base).
    XalEp,
}

#[inline]
pub const fn align_up(v: u64, align: u64) -> u64 {
    debug_assert!(align != 0 && align.is_power_of_two());
    let m = align - 1;
    (v + m) & !m
}

/// Direct BAR0-window + `PRAMIN` VRAM accessor supporting both Ampere (`PBUS`) and
/// Blackwell (`XAL_EP`) window registers.
pub struct Bar0Vram<'a> {
    bar0: &'a MmioRegion,
    window: Bar0Window,
}

impl<'a> Bar0Vram<'a> {
    pub const fn new_with_window(bar0: &'a MmioRegion, window: Bar0Window) -> Self {
        Self { bar0, window }
    }

    pub const fn pbus(bar0: &'a MmioRegion) -> Self {
        Self::new_with_window(bar0, Bar0Window::Pbus)
    }

    pub const fn xal_ep(bar0: &'a MmioRegion) -> Self {
        Self::new_with_window(bar0, Bar0Window::XalEp)
    }

    #[inline]
    pub const fn window(&self) -> Bar0Window {
        self.window
    }

    #[inline]
    fn select_window(&self, fb_addr: u64) -> usize {
        let (reg, want) = match self.window {
            Bar0Window::Pbus => (NV_PBUS_BAR0_WINDOW, ((fb_addr >> 16) as u32) & 0x00FF_FFFF),
            Bar0Window::XalEp => (NV_XAL_EP_BAR0_WINDOW, (fb_addr >> 16) as u32),
        };
        if self.bar0.read32(reg) != want {
            self.bar0.write32(reg, want);
            let _ = self.bar0.read32(reg);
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
        debug_assert!(fb_addr.is_multiple_of(4096));
        let base_off = self.select_window(fb_addr);
        for i in (0..4096).step_by(4) {
            self.bar0.write32(base_off + i, 0);
        }
    }

    /// Zero arbitrary byte ranges in 64 KiB window-chunked bursts, handling unaligned
    /// starts and non-dword tails without dropping trailing bytes.
    pub fn zero_range(&self, fb_addr: u64, size: u64) {
        let mut off = 0u64;
        while off < size {
            let addr = fb_addr + off;
            let base_off = self.select_window(addr);
            let win_rem = 0x1_0000 - (addr & 0xFFFF);
            let chunk = (size - off).min(win_rem) as usize;
            let mut i = 0usize;
            while i < chunk && !(base_off + i).is_multiple_of(4) {
                self.bar0.write8(base_off + i, 0);
                i += 1;
            }
            while i + 4 <= chunk {
                self.bar0.write32(base_off + i, 0);
                i += 4;
            }
            while i < chunk {
                self.bar0.write8(base_off + i, 0);
                i += 1;
            }
            off += chunk as u64;
        }
    }

    /// Write 32-bit words into 4-byte-aligned VRAM in 64 KiB window-chunked bursts.
    pub fn write_words(&self, fb_addr: u64, words: &[u32]) {
        debug_assert!(fb_addr.is_multiple_of(4));
        let mut idx = 0usize;
        while idx < words.len() {
            let addr = fb_addr + (idx as u64) * 4;
            let base_off = self.select_window(addr);
            let win_rem_words = ((0x1_0000 - (addr & 0xFFFF)) / 4) as usize;
            let chunk = (words.len() - idx).min(win_rem_words.max(1));
            for i in 0..chunk {
                self.bar0.write32(base_off + i * 4, words[idx + i]);
            }
            idx += chunk;
        }
    }

    /// Write arbitrary bytes into VRAM in 64 KiB window-chunked bursts, safely handling
    /// unaligned start addresses and non-dword tail lengths without clobbering neighbors.
    pub fn write_bytes(&self, fb_addr: u64, bytes: &[u8]) {
        let mut off = 0usize;
        while off < bytes.len() {
            let addr = fb_addr + off as u64;
            let base_off = self.select_window(addr);
            let win_rem = (0x1_0000 - (addr & 0xFFFF)) as usize;
            let chunk = (bytes.len() - off).min(win_rem);
            let mut i = 0usize;
            while i < chunk && !(base_off + i).is_multiple_of(4) {
                self.bar0.write8(base_off + i, bytes[off + i]);
                i += 1;
            }
            while i + 4 <= chunk {
                let w = u32::from_le_bytes(bytes[off + i..off + i + 4].try_into().unwrap());
                self.bar0.write32(base_off + i, w);
                i += 4;
            }
            while i < chunk {
                self.bar0.write8(base_off + i, bytes[off + i]);
                i += 1;
            }
            off += chunk;
        }
    }

    /// Flush posted BAR0/PRAMIN writes to VRAM via `NV_UFLUSH_FB_FLUSH`.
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

/// Simple 4 KiB-aligned bump allocator inside client VRAM with checkpoint/rewind support.
pub struct VramBumpAlloc {
    base: u64,
    next: u64,
    limit: u64,
}

impl VramBumpAlloc {
    pub const fn new(base: u64, size: u64) -> Self {
        Self {
            base,
            next: base,
            limit: base.saturating_add(size),
        }
    }

    #[inline]
    pub const fn remaining_bytes(&self) -> u64 {
        self.limit.saturating_sub(self.next)
    }

    #[inline]
    pub const fn remaining(&self) -> u64 {
        self.remaining_bytes()
    }

    #[inline]
    pub const fn used_bytes(&self) -> u64 {
        self.next.saturating_sub(self.base)
    }

    #[inline]
    pub const fn mark(&self) -> u64 {
        self.next
    }

    /// Rewind the bump cursor back to a previously saved [`Self::mark`] to reclaim
    /// temporary VRAM allocations (e.g. golden GR context capture buffers).
    #[inline]
    pub fn rewind(&mut self, mark: u64) {
        if mark >= self.base && mark <= self.next {
            self.next = mark;
        }
    }

    pub fn alloc_zeroed_4k(&mut self, vram: &Bar0Vram<'_>) -> Result<u64, VramError> {
        let aligned = self.alloc_aligned(0x1000, 0x1000)?;
        vram.zero_4k(aligned);
        Ok(aligned)
    }

    /// Allocate `size` (> 0) bytes aligned to `align` (must be power of two) without BAR0 zeroing.
    pub fn alloc_aligned(&mut self, size: u64, align: u64) -> Result<u64, VramError> {
        if size == 0 || align == 0 || !align.is_power_of_two() {
            return Err(VramError::InvalidArgument);
        }
        let a = align.max(0x1000);
        let mask = a - 1;
        let aligned = self
            .next
            .checked_add(mask)
            .ok_or(VramError::OutOfMemory)?
            & !mask;
        let end = aligned.checked_add(size).ok_or(VramError::OutOfMemory)?;
        if end > self.limit {
            return Err(VramError::OutOfMemory);
        }
        self.next = end;
        Ok(aligned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_bump_alloc_mark_rewind_and_validation() {
        let mut alloc = VramBumpAlloc::new(COMPUTE_VRAM_BASE, SMOKE_VRAM_SIZE);
        assert_eq!(alloc.used_bytes(), 0);
        assert_eq!(alloc.remaining_bytes(), SMOKE_VRAM_SIZE);

        assert_eq!(alloc.alloc_aligned(0, 0x1000), Err(VramError::InvalidArgument));
        assert_eq!(alloc.alloc_aligned(0x1000, 0), Err(VramError::InvalidArgument));
        assert_eq!(alloc.alloc_aligned(0x1000, 3), Err(VramError::InvalidArgument));

        let a = alloc.alloc_aligned(0x1000, 0x1000).unwrap();
        assert_eq!(a, COMPUTE_VRAM_BASE);
        let mark = alloc.mark();
        let b = alloc.alloc_aligned(0x20_0000, 0x20_0000).unwrap();
        assert_eq!(b % 0x20_0000, 0);
        assert!(alloc.used_bytes() >= 0x20_1000);

        alloc.rewind(mark);
        assert_eq!(alloc.used_bytes(), 0x1000);
        assert_eq!(alloc.remaining_bytes(), SMOKE_VRAM_SIZE - 0x1000);

        let mut small = VramBumpAlloc::new(0x1000, 0x3000);
        assert_eq!(small.alloc_aligned(0x100, 0x1000).unwrap(), 0x1000);
        assert_eq!(small.alloc_aligned(0x100, 0x1000).unwrap(), 0x2000);
        assert_eq!(small.alloc_aligned(0x1000, 0x1000).unwrap(), 0x3000);
        assert_eq!(small.alloc_aligned(1, 1), Err(VramError::OutOfMemory));
    }
}
