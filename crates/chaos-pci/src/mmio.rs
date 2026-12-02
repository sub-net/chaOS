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
    pub fn read8(&self, offset: usize) -> u8 {
        assert!(offset < self.len, "MMIO read8 out of bounds");
        let ptr = (self.base + offset) as *const u8;
        unsafe { core::ptr::read_volatile(ptr) }
    }

    #[inline]
    pub fn write8(&self, offset: usize, val: u8) {
        assert!(offset < self.len, "MMIO write8 out of bounds");
        let ptr = (self.base + offset) as *mut u8;
        unsafe { core::ptr::write_volatile(ptr, val) }
    }

    #[inline]
    pub fn read16(&self, offset: usize) -> u16 {
        assert!(offset + 2 <= self.len, "MMIO read16 out of bounds");
        assert!(offset.is_multiple_of(2), "MMIO read16 unaligned");
        let ptr = (self.base + offset) as *const u16;
        unsafe { core::ptr::read_volatile(ptr) }
    }

    #[inline]
    pub fn write16(&self, offset: usize, val: u16) {
        assert!(offset + 2 <= self.len, "MMIO write16 out of bounds");
        assert!(offset.is_multiple_of(2), "MMIO write16 unaligned");
        let ptr = (self.base + offset) as *mut u16;
        unsafe { core::ptr::write_volatile(ptr, val) }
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

    #[inline]
    pub fn read64(&self, offset: usize) -> u64 {
        assert!(offset + 8 <= self.len, "MMIO read64 out of bounds");
        assert!(offset.is_multiple_of(4), "MMIO read64 unaligned");
        let lo = self.read32(offset) as u64;
        let hi = self.read32(offset + 4) as u64;
        lo | (hi << 32)
    }

    #[inline]
    pub fn write64(&self, offset: usize, val: u64) {
        assert!(offset + 8 <= self.len, "MMIO write64 out of bounds");
        assert!(offset.is_multiple_of(4), "MMIO write64 unaligned");
        self.write32(offset, val as u32);
        self.write32(offset + 4, (val >> 32) as u32);
    }
}
