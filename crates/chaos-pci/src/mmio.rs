//! Safe bounds-checked volatile MMIO region wrapper.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmioRegion {
    base: usize,
    len: usize,
}

impl MmioRegion {
    /// Wrap a physical/identity-mapped MMIO aperture.
    ///
    /// # Safety
    /// Caller must ensure `base..base+len` is mapped as valid MMIO memory for
    /// the duration of any reads or writes through this handle.
    pub const unsafe fn new(base: usize, len: usize) -> Self {
        Self { base, len }
    }

    pub const fn base(&self) -> usize {
        self.base
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn read32(&self, offset: usize) -> u32 {
        assert!(offset + 4 <= self.len, "MMIO read32 out of bounds");
        assert!(offset.is_multiple_of(4), "MMIO read32 unaligned");
        let ptr = (self.base + offset) as *const u32;
        unsafe { core::ptr::read_volatile(ptr) }
    }

    #[inline]
    pub fn write32(&self, offset: usize, val: u32) {
        assert!(offset + 4 <= self.len, "MMIO write32 out of bounds");
        assert!(offset.is_multiple_of(4), "MMIO write32 unaligned");
        let ptr = (self.base + offset) as *mut u32;
        unsafe { core::ptr::write_volatile(ptr, val) }
    }
}
