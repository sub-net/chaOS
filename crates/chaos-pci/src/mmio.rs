//! Safe bounds-checked volatile MMIO region wrapper.

use core::mem::{align_of, size_of};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmioRegion {
    base: usize,
    len: usize,
}

impl MmioRegion {
    /// Wrap a physical/identity-mapped MMIO aperture.
    ///
    /// # Safety
    /// Caller must ensure `base != 0`, `base + len` does not overflow `usize`,
    /// and `base..base+len` is mapped as valid MMIO memory for the duration of
    /// any reads or writes through this handle.
    pub const unsafe fn new(base: usize, len: usize) -> Self {
        assert!(base != 0, "MMIO base must be non-null");
        assert!(base.checked_add(len).is_some(), "MMIO region overflows usize");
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
    fn checked_ptr<T>(&self, offset: usize) -> *mut T {
        let end = offset
            .checked_add(size_of::<T>())
            .expect("MMIO offset overflow");
        assert!(end <= self.len, "MMIO access out of bounds");
        let addr = self.base + offset;
        assert!(addr.is_multiple_of(align_of::<T>()), "MMIO access unaligned");
        addr as *mut T
    }

    #[inline]
    pub fn read8(&self, offset: usize) -> u8 {
        unsafe { core::ptr::read_volatile(self.checked_ptr::<u8>(offset)) }
    }

    #[inline]
    pub fn write8(&self, offset: usize, val: u8) {
        unsafe { core::ptr::write_volatile(self.checked_ptr::<u8>(offset), val) }
    }

    #[inline]
    pub fn read16(&self, offset: usize) -> u16 {
        unsafe { core::ptr::read_volatile(self.checked_ptr::<u16>(offset)) }
    }

    #[inline]
    pub fn write16(&self, offset: usize, val: u16) {
        unsafe { core::ptr::write_volatile(self.checked_ptr::<u16>(offset), val) }
    }

    #[inline]
    pub fn read32(&self, offset: usize) -> u32 {
        unsafe { core::ptr::read_volatile(self.checked_ptr::<u32>(offset)) }
    }

    #[inline]
    pub fn write32(&self, offset: usize, val: u32) {
        unsafe { core::ptr::write_volatile(self.checked_ptr::<u32>(offset), val) }
    }

    /// Read a 64-bit little-endian MMIO register as two 32-bit accesses (low then high).
    ///
    /// Required by VirtIO 1.0+ PCI config space and 4-byte aligned MMIO registers.
    /// Not atomic against hardware updating the 64-bit register concurrently.
    #[inline]
    pub fn read64(&self, offset: usize) -> u64 {
        let lo = self.read32(offset) as u64;
        let hi = self.read32(offset.checked_add(4).expect("MMIO offset overflow")) as u64;
        lo | (hi << 32)
    }

    /// Write a 64-bit little-endian MMIO register as two 32-bit accesses (low then high).
    #[inline]
    pub fn write64(&self, offset: usize, val: u64) {
        self.write32(offset, val as u32);
        self.write32(
            offset.checked_add(4).expect("MMIO offset overflow"),
            (val >> 32) as u32,
        );
    }
}
