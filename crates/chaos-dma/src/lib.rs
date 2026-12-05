#![no_std]

//! Physical DMA bump allocator and Radix-3 page-table builder for `chaOS`.
//!
//! Operates on identity-mapped conventional physical RAM handed off from the
//! UEFI memory map after `ExitBootServices()`.

/// Standard 4 KiB GPU / GSP page size.
pub const PAGE_SIZE: usize = 4096;
/// 128 KiB alignment required for GSP WPR2 regions.
pub const WPR_ALIGN: usize = 128 * 1024;
/// Number of 64-bit physical addresses per 4 KiB Radix-3 table page.
const ENTRIES_PER_PAGE: usize = PAGE_SIZE / 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaError {
    InvalidAlign,
    OutOfMemory,
    TooLargeForRadix3,
}

/// Contiguous identity-mapped physical DMA allocation.
///
/// Intentionally not `Clone`/`Copy` so safe callers cannot create aliasing
/// `&mut [u8]` references to the same physical allocation.
#[derive(Debug)]
pub struct DmaBuf {
    phys: u64,
    ptr: *mut u8,
    len: usize,
}

impl DmaBuf {
    #[inline]
    pub const fn phys(&self) -> u64 {
        self.phys
    }

    #[inline]
    pub const fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the allocation as a shared byte slice.
    ///
    /// Callers must ensure no DMA device is concurrently mutating this buffer.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Borrow the allocation as a mutable byte slice.
    ///
    /// Callers must ensure no DMA device is concurrently accessing this buffer.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Interpret the start of this DMA buffer as a mutable `&mut T`.
    ///
    /// Returns `None` if `self.len < size_of::<T>()` or the base pointer is not
    /// aligned for `T`.
    ///
    /// # Safety
    /// Caller must ensure the current bytes of this buffer form a valid bit
    /// pattern for `T` and no DMA engine is concurrently accessing the memory.
    pub unsafe fn as_mut<T>(&mut self) -> Option<&mut T> {
        if self.len < core::mem::size_of::<T>() {
            return None;
        }
        if !(self.ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
            return None;
        }
        Some(unsafe { &mut *(self.ptr as *mut T) })
    }
}

/// Simple deterministic physical bump allocator over one contiguous RAM span.
pub struct DmaAllocator {
    base: u64,
    end: u64,
    cursor: u64,
}

impl DmaAllocator {
    /// Create an allocator over identity-mapped physical RAM `[base, base + len)`.
    ///
    /// # Safety
    /// Caller must guarantee `base != 0`, `base + len` does not overflow `u64`,
    /// and `[base, base + len)` is free, writable, identity-mapped RAM owned
    /// exclusively by this allocator.
    pub const unsafe fn new(base: u64, len: u64) -> Self {
        let end = match base.checked_add(len) {
            Some(end) if base != 0 => end,
            _ => base,
        };
        Self {
            base,
            end,
            cursor: base,
        }
    }

    pub const fn total_bytes(&self) -> u64 {
        self.end - self.base
    }

    pub const fn used_bytes(&self) -> u64 {
        self.cursor - self.base
    }

    pub const fn remaining_bytes(&self) -> u64 {
        self.end - self.cursor
    }

    fn alloc_raw(&mut self, len: usize, align: usize) -> Result<DmaBuf, DmaError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(DmaError::InvalidAlign);
        }
        if len > isize::MAX as usize {
            return Err(DmaError::OutOfMemory);
        }
        let mask = (align as u64) - 1;
        let aligned = self
            .cursor
            .checked_add(mask)
            .ok_or(DmaError::OutOfMemory)?
            & !mask;
        if aligned == 0 {
            return Err(DmaError::OutOfMemory);
        }
        let next = aligned
            .checked_add(len as u64)
            .ok_or(DmaError::OutOfMemory)?;
        if next > self.end {
            return Err(DmaError::OutOfMemory);
        }
        self.cursor = next;
        Ok(DmaBuf {
            phys: aligned,
            ptr: aligned as *mut u8,
            len,
        })
    }

    /// Allocate `len` zeroed bytes aligned to `align` (must be power of two).
    pub fn alloc_zeroed(&mut self, len: usize, align: usize) -> Result<DmaBuf, DmaError> {
        let buf = self.alloc_raw(len, align)?;
        if len > 0 {
            unsafe {
                core::ptr::write_bytes(buf.ptr, 0, len);
            }
        }
        Ok(buf)
    }

    /// Allocate `src.len()` bytes aligned to `align` and copy `src` into it.
    pub fn alloc_copy(&mut self, src: &[u8], align: usize) -> Result<DmaBuf, DmaError> {
        let mut buf = self.alloc_raw(src.len(), align)?;
        if !src.is_empty() {
            buf.as_mut_slice().copy_from_slice(src);
        }
        Ok(buf)
    }

    /// Build a 3-level Radix-3 page table describing a contiguous physical range
    /// `[data_phys, data_phys + data_len)` in 4 KiB pages, matching NVIDIA's
    /// `GspFwWprMeta::sysmemAddrOfRadix3Elf` format.
    ///
    /// A `data_len` of `0` maps one 4 KiB page at `data_phys`.
    /// Returns the physical address of the root (level 0) 4 KiB page.
    pub fn build_radix3(&mut self, data_phys: u64, data_len: usize) -> Result<u64, DmaError> {
        if data_phys == 0 || !data_phys.is_multiple_of(PAGE_SIZE as u64) {
            return Err(DmaError::InvalidAlign);
        }
        let page_count = data_len.div_ceil(PAGE_SIZE).max(1);
        let max_pages = ENTRIES_PER_PAGE * ENTRIES_PER_PAGE * ENTRIES_PER_PAGE;
        if page_count > max_pages {
            return Err(DmaError::TooLargeForRadix3);
        }
        let span_bytes = (page_count as u64)
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DmaError::TooLargeForRadix3)?;
        data_phys
            .checked_add(span_bytes)
            .ok_or(DmaError::TooLargeForRadix3)?;

        let l2_count = page_count.div_ceil(ENTRIES_PER_PAGE);
        let l1_count = l2_count.div_ceil(ENTRIES_PER_PAGE);

        let saved_cursor = self.cursor;
        let allocs = (|| {
            let root_buf = self.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
            let l1_buf = self.alloc_zeroed(l1_count * PAGE_SIZE, PAGE_SIZE)?;
            let l2_buf = self.alloc_zeroed(l2_count * PAGE_SIZE, PAGE_SIZE)?;
            Ok((root_buf, l1_buf, l2_buf))
        })();
        let (root_buf, l1_buf, l2_buf) = match allocs {
            Ok(v) => v,
            Err(e) => {
                self.cursor = saved_cursor;
                return Err(e);
            }
        };

        let root_entries =
            unsafe { core::slice::from_raw_parts_mut(root_buf.ptr as *mut u64, ENTRIES_PER_PAGE) };
        for (i, slot) in root_entries.iter_mut().enumerate().take(l1_count) {
            *slot = l1_buf.phys + (i * PAGE_SIZE) as u64;
        }

        let l1_entries = unsafe {
            core::slice::from_raw_parts_mut(l1_buf.ptr as *mut u64, l1_count * ENTRIES_PER_PAGE)
        };
        for (i, slot) in l1_entries.iter_mut().enumerate().take(l2_count) {
            *slot = l2_buf.phys + (i * PAGE_SIZE) as u64;
        }

        let l2_entries = unsafe {
            core::slice::from_raw_parts_mut(l2_buf.ptr as *mut u64, l2_count * ENTRIES_PER_PAGE)
        };
        for (i, slot) in l2_entries.iter_mut().enumerate().take(page_count) {
            *slot = data_phys + (i * PAGE_SIZE) as u64;
        }

        Ok(root_buf.phys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::alloc::{Layout, alloc_zeroed, dealloc};

    #[test]
    fn allocator_alignment_and_radix3_lookup() {
        let total = 256 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };

        let data = dma.alloc_zeroed(3 * PAGE_SIZE + 17, PAGE_SIZE).unwrap();
        assert_eq!(data.phys % PAGE_SIZE as u64, 0);

        let root_phys = dma.build_radix3(data.phys, data.len).unwrap();
        let root = unsafe { core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE) };
        let l1 = unsafe { core::slice::from_raw_parts(root[0] as *const u64, ENTRIES_PER_PAGE) };
        let l2 = unsafe { core::slice::from_raw_parts(l1[0] as *const u64, ENTRIES_PER_PAGE) };

        // 3*4096 + 17 rounds up to 4 pages.
        for i in 0..4u64 {
            assert_eq!(l2[i as usize], data.phys + i * PAGE_SIZE as u64);
        }
        assert_eq!(l2[4], 0);

        // Large alignment overflow must return OutOfMemory instead of wrapping to 0.
        assert_eq!(dma.alloc_zeroed(16, 1usize << 63).unwrap_err(), DmaError::OutOfMemory);

        // Partial OOM in build_radix3 rolls back cursor without leaking prior pages.
        let used_before = dma.used_bytes();
        assert_eq!(
            dma.build_radix3(data.phys, 512 * 1024 * 1024).unwrap_err(),
            DmaError::OutOfMemory
        );
        assert_eq!(dma.used_bytes(), used_before);

        unsafe { dealloc(raw, layout) };
    }
}
