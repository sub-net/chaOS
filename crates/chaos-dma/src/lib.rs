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
#[derive(Debug, Clone, Copy)]
pub struct DmaBuf {
    pub phys: u64,
    pub ptr: *mut u8,
    pub len: usize,
}

impl DmaBuf {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Interpret the start of this DMA buffer as a mutable `&mut T`.
    ///
    /// # Safety
    /// Caller must ensure `T` is valid for all-zero bit patterns (buffers are
    /// zeroed on allocation) and properly aligned.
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
    /// Caller must guarantee `[base, base + len)` is free, writable, identity-mapped
    /// RAM owned exclusively by this allocator.
    pub const unsafe fn new(base: u64, len: u64) -> Self {
        Self {
            base,
            end: base.saturating_add(len),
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

    /// Allocate `len` zeroed bytes aligned to `align` (must be power of two).
    pub fn alloc_zeroed(&mut self, len: usize, align: usize) -> Result<DmaBuf, DmaError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(DmaError::InvalidAlign);
        }
        let align_u64 = align as u64;
        let aligned = (self.cursor + (align_u64 - 1)) & !(align_u64 - 1);
        let next = aligned
            .checked_add(len as u64)
            .ok_or(DmaError::OutOfMemory)?;
        if next > self.end {
            return Err(DmaError::OutOfMemory);
        }
        self.cursor = next;
        let ptr = aligned as *mut u8;
        unsafe {
            core::ptr::write_bytes(ptr, 0, len);
        }
        Ok(DmaBuf {
            phys: aligned,
            ptr,
            len,
        })
    }

    /// Allocate `len` bytes aligned to `align` and copy `src` into it.
    pub fn alloc_copy(&mut self, src: &[u8], align: usize) -> Result<DmaBuf, DmaError> {
        let alloc_len = src.len().max(1);
        let mut buf = self.alloc_zeroed(alloc_len, align)?;
        buf.as_mut_slice()[..src.len()].copy_from_slice(src);
        buf.len = src.len();
        Ok(buf)
    }

    /// Build a 3-level Radix-3 page table describing a contiguous physical range
    /// `[data_phys, data_phys + data_len)` in 4 KiB pages, matching NVIDIA's
    /// `GspFwWprMeta::sysmemAddrOfRadix3Elf` format.
    ///
    /// Returns the physical address of the root (level 0) 4 KiB page.
    pub fn build_radix3(&mut self, data_phys: u64, data_len: usize) -> Result<u64, DmaError> {
        if !data_phys.is_multiple_of(PAGE_SIZE as u64) {
            return Err(DmaError::InvalidAlign);
        }
        let page_count = data_len.div_ceil(PAGE_SIZE).max(1);
        let max_pages = ENTRIES_PER_PAGE * ENTRIES_PER_PAGE * ENTRIES_PER_PAGE;
        if page_count > max_pages {
            return Err(DmaError::TooLargeForRadix3);
        }

        let l2_count = page_count.div_ceil(ENTRIES_PER_PAGE);
        let l1_count = l2_count.div_ceil(ENTRIES_PER_PAGE);

        let root_buf = self.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
        let l1_buf = self.alloc_zeroed(l1_count * PAGE_SIZE, PAGE_SIZE)?;
        let l2_buf = self.alloc_zeroed(l2_count * PAGE_SIZE, PAGE_SIZE)?;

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

        unsafe { dealloc(raw, layout) };
    }
}
