#![no_std]

//! Physical DMA bump allocator and Radix-3 page-table builder for `chaOS`.
//!
//! Operates on identity-mapped conventional physical RAM handed off from the
//! UEFI memory map after `ExitBootServices()`.

#[cfg(target_arch = "aarch64")]
mod simd_aarch64;
#[cfg(target_arch = "x86_64")]
mod simd_x86_64;

/// Standard 4 KiB GPU / GSP page size.
pub const PAGE_SIZE: usize = 4096;
/// 128 KiB alignment required for GSP WPR2 regions.
pub const WPR_ALIGN: usize = 128 * 1024;
/// Number of 64-bit physical addresses per 4 KiB Radix-3 table page.
const ENTRIES_PER_PAGE: usize = PAGE_SIZE / 8;
/// Maximum number of 4 KiB pages representable by a 3-level Radix-3 tree.
const MAX_RADIX3_PAGES: usize = ENTRIES_PER_PAGE * ENTRIES_PER_PAGE * ENTRIES_PER_PAGE;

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
    #[inline]
    pub unsafe fn as_mut<T>(&mut self) -> Option<&mut T> {
        if self.len < core::mem::size_of::<T>() {
            return None;
        }
        if !(self.ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
            return None;
        }
        Some(unsafe { &mut *(self.ptr as *mut T) })
    }

    /// Clean CPU data cache lines covering the subrange `[offset, offset + len)`
    /// to the Point of Coherency (`dc cvac` + `dsb sy`), rounding down/up to
    /// `CTR_EL0.DminLine`, before handing ownership to a DMA device.
    ///
    /// Out-of-bounds slices are safely clamped to `self.len`. No-op on
    /// cache-coherent x86_64 platforms.
    #[inline]
    pub fn clean_range(&self, offset: usize, len: usize) {
        let (_start, _clamped_len) = self.clamped_range(offset, len);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            dcache_clean_range(_start, _clamped_len);
        }
    }

    /// Clean and invalidate CPU data cache lines covering the subrange
    /// `[offset, offset + len)` (`dc civac` + `dsb sy`), rounding down/up to
    /// `CTR_EL0.DminLine`, after a DMA device finishes writing to it and before
    /// the CPU reads the updated bytes.
    ///
    /// Out-of-bounds slices are safely clamped to `self.len`. Uses `dc civac`
    /// (rather than `dc ivac`) so unaligned boundaries never discard adjacent
    /// dirty CPU data. No-op on cache-coherent x86_64 platforms.
    #[inline]
    pub fn invalidate_range(&self, offset: usize, len: usize) {
        let (_start, _clamped_len) = self.clamped_range(offset, len);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            dcache_clean_invalidate_range(_start, _clamped_len);
        }
    }

    /// Clean CPU data cache lines covering this DMA buffer to the Point of
    /// Coherency (`dc cvac` + `dsb sy`) before handing ownership to a DMA device.
    ///
    /// No-op on cache-coherent x86_64 platforms.
    #[inline]
    pub fn clean_for_device(&self) {
        self.clean_range(0, self.len);
    }

    /// Clean and invalidate CPU data cache lines covering this DMA buffer
    /// (`dc civac` + `dsb sy`) after a DMA device finishes writing to it and
    /// before the CPU reads the updated bytes.
    ///
    /// Uses `dc civac` (rather than `dc ivac`) so unaligned buffer boundaries
    /// never discard adjacent dirty CPU data. No-op on cache-coherent x86_64.
    #[inline]
    pub fn invalidate_for_cpu(&self) {
        self.invalidate_range(0, self.len);
    }

    #[inline]
    fn clamped_range(&self, offset: usize, len: usize) -> (usize, usize) {
        let start_off = offset.min(self.len);
        let avail = self.len - start_off;
        let clamped_len = len.min(avail);
        ((self.ptr as usize).saturating_add(start_off), clamped_len)
    }
}

/// Round byte span `[start, start + len)` outward (down/up) to `line_size`
/// cache-line boundaries (`line_size` must be a non-zero power of two).
///
/// Returns `(aligned_start, aligned_end)` with `aligned_start == aligned_end`
/// when `len == 0`.
#[inline]
pub const fn align_cache_range(start: usize, len: usize, line_size: usize) -> (usize, usize) {
    let mask = line_size - 1;
    let aligned_start = start & !mask;
    if len == 0 {
        return (aligned_start, aligned_start);
    }
    let end = start.saturating_add(len);
    let aligned_end = match end.checked_add(mask) {
        Some(v) => v & !mask,
        None => usize::MAX & !mask,
    };
    (aligned_start, aligned_end)
}

#[cfg(target_arch = "aarch64")]
static DCACHE_LINE_SIZE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[cfg(target_arch = "aarch64")]
#[cold]
#[inline(never)]
fn init_dcache_line_size() -> usize {
    let ctr: u64;
    unsafe {
        core::arch::asm!(
            "mrs {ctr}, ctr_el0",
            ctr = out(reg) ctr,
            options(nomem, nostack, preserves_flags),
        );
    }
    let shift = ((ctr >> 16) & 0xF) as u32;
    let line = (4usize << shift).max(16);
    DCACHE_LINE_SIZE.store(line, core::sync::atomic::Ordering::Relaxed);
    line
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dcache_line_size() -> usize {
    let cached = DCACHE_LINE_SIZE.load(core::sync::atomic::Ordering::Relaxed);
    if cached != 0 {
        cached
    } else {
        init_dcache_line_size()
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dcache_clean_range(start: usize, len: usize) {
    if len == 0 {
        unsafe {
            core::arch::asm!("dsb sy", options(nostack, preserves_flags));
        }
        return;
    }
    let line = dcache_line_size();
    let (addr, end) = align_cache_range(start, len, line);
    // Leading barrier ensures prior normal stores reach cache before `dc cvac`.
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    // `addr` and `end` are multiples of `line` with `end <= usize::MAX & !(line - 1)`,
    // so `addr + line` inside `addr < end` cannot wrap.
    if addr < end {
        unsafe {
            core::arch::asm!(
                "1:",
                "dc cvac, {addr}",
                "add {addr}, {addr}, {line}",
                "cmp {addr}, {end}",
                "b.lo 1b",
                addr = inout(reg) addr => _,
                end = in(reg) end,
                line = in(reg) line,
                options(nostack),
            );
        }
    }
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dcache_clean_invalidate_range(start: usize, len: usize) {
    if len == 0 {
        unsafe {
            core::arch::asm!("dsb sy", options(nostack, preserves_flags));
        }
        return;
    }
    let line = dcache_line_size();
    let (addr, end) = align_cache_range(start, len, line);
    // Leading barrier orders prior memory accesses before `dc civac`.
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    if addr < end {
        unsafe {
            core::arch::asm!(
                "1:",
                "dc civac, {addr}",
                "add {addr}, {addr}, {line}",
                "cmp {addr}, {end}",
                "b.lo 1b",
                addr = inout(reg) addr => _,
                end = in(reg) end,
                line = in(reg) line,
                options(nostack),
            );
        }
    }
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn fill_radix3_level_scalar(
    ptr: *mut u64,
    base_phys: u64,
    fill_count: usize,
    total_entries: usize,
) {
    let mut addr = base_phys;
    for i in 0..fill_count {
        unsafe {
            *ptr.add(i) = addr;
        }
        addr += PAGE_SIZE as u64;
    }
    let tail = total_entries - fill_count;
    if tail > 0 {
        unsafe {
            core::ptr::write_bytes(ptr.add(fill_count), 0, tail);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(never)]
pub(crate) unsafe fn fill_radix3_scalar(
    root_ptr: *mut u8,
    l1_count: usize,
    l2_count: usize,
    page_count: usize,
    data_phys: u64,
) {
    let root_phys = root_ptr as u64;
    let l1_phys = root_phys + PAGE_SIZE as u64;
    let l2_phys = l1_phys + (l1_count * PAGE_SIZE) as u64;

    unsafe {
        fill_radix3_level_scalar(root_ptr as *mut u64, l1_phys, l1_count, ENTRIES_PER_PAGE);
        fill_radix3_level_scalar(
            l1_phys as *mut u64,
            l2_phys,
            l2_count,
            l1_count * ENTRIES_PER_PAGE,
        );
        fill_radix3_level_scalar(
            l2_phys as *mut u64,
            data_phys,
            page_count,
            l2_count * ENTRIES_PER_PAGE,
        );
    }
}

#[inline(always)]
unsafe fn fast_zero_bytes(ptr: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        simd_x86_64::fast_zero_bytes(ptr, len);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        simd_aarch64::fast_zero_bytes(ptr, len);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    unsafe {
        core::ptr::write_bytes(ptr, 0, len);
    }
}

#[inline(always)]
unsafe fn fast_copy_bytes(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        simd_x86_64::fast_copy_bytes(dst, src, len);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        simd_aarch64::fast_copy_bytes(dst, src, len);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, len);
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
    #[inline]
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

    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.end - self.base
    }

    #[inline]
    pub const fn used_bytes(&self) -> u64 {
        self.cursor - self.base
    }

    #[inline]
    pub const fn remaining_bytes(&self) -> u64 {
        self.end - self.cursor
    }

    #[inline(always)]
    fn alloc_raw(&mut self, len: usize, align: usize) -> Result<DmaBuf, DmaError> {
        if !align.is_power_of_two() {
            return Err(DmaError::InvalidAlign);
        }
        if len > isize::MAX as usize {
            return Err(DmaError::OutOfMemory);
        }
        let mask = (align as u64) - 1;
        let aligned = self.cursor.checked_add(mask).ok_or(DmaError::OutOfMemory)? & !mask;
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
    #[inline]
    pub fn alloc_zeroed(&mut self, len: usize, align: usize) -> Result<DmaBuf, DmaError> {
        let buf = self.alloc_raw(len, align)?;
        if len > 0 {
            unsafe {
                fast_zero_bytes(buf.ptr, len);
            }
        }
        Ok(buf)
    }

    /// Allocate `src.len()` bytes aligned to `align` and copy `src` into it.
    #[inline]
    pub fn alloc_copy(&mut self, src: &[u8], align: usize) -> Result<DmaBuf, DmaError> {
        let len = src.len();
        let buf = self.alloc_raw(len, align)?;
        if len > 0 {
            unsafe {
                fast_copy_bytes(buf.ptr, src.as_ptr(), len);
            }
        }
        Ok(buf)
    }

    /// Build a 3-level Radix-3 page table describing a contiguous physical range
    /// `[data_phys, data_phys + data_len)` in 4 KiB pages, matching NVIDIA's
    /// `GspFwWprMeta::sysmemAddrOfRadix3Elf` format.
    ///
    /// A `data_len` of `0` maps one 4 KiB page at `data_phys`.
    /// Returns the physical address of the root (level 0) 4 KiB page.
    #[inline]
    pub fn build_radix3(&mut self, data_phys: u64, data_len: usize) -> Result<u64, DmaError> {
        if data_phys == 0 || (data_phys & ((PAGE_SIZE as u64) - 1)) != 0 {
            return Err(DmaError::InvalidAlign);
        }
        const MAX_RADIX3_BYTES: usize = MAX_RADIX3_PAGES * PAGE_SIZE;
        let page_count = if data_len == 0 {
            1
        } else if data_len > MAX_RADIX3_BYTES {
            return Err(DmaError::TooLargeForRadix3);
        } else {
            (data_len + PAGE_SIZE - 1) >> 12
        };
        let span_bytes = (page_count as u64) << 12;
        if data_phys.checked_add(span_bytes).is_none() {
            return Err(DmaError::TooLargeForRadix3);
        }

        let l2_count = (page_count + ENTRIES_PER_PAGE - 1) >> 9;
        let l1_count = (l2_count + ENTRIES_PER_PAGE - 1) >> 9;
        let total_bytes = (1 + l1_count + l2_count) << 12;

        let all_buf = self.alloc_raw(total_bytes, PAGE_SIZE)?;

        #[cfg(target_arch = "x86_64")]
        unsafe {
            simd_x86_64::fast_fill_radix3(all_buf.ptr, l1_count, l2_count, page_count, data_phys);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            simd_aarch64::fast_fill_radix3(all_buf.ptr, l1_count, l2_count, page_count, data_phys);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        unsafe {
            fill_radix3_scalar(all_buf.ptr, l1_count, l2_count, page_count, data_phys);
        }

        Ok(all_buf.phys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::alloc::{Layout, alloc, alloc_zeroed, dealloc};
    use alloc::vec;
    #[cfg(target_arch = "x86_64")]
    use core::sync::atomic::Ordering;

    #[test]
    fn allocator_alignment_and_radix3_lookup() {
        let total = 256 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };

        let data = dma.alloc_zeroed(3 * PAGE_SIZE + 17, PAGE_SIZE).unwrap();
        assert_eq!(data.phys % PAGE_SIZE as u64, 0);
        data.clean_for_device();
        data.invalidate_for_cpu();
        data.clean_range(0, 64);
        data.invalidate_range(17, 1514);
        data.clean_range(data.len(), 128);
        data.invalidate_range(data.len() + 64, 64);
        data.clean_range(64, 0);

        let root_phys = dma.build_radix3(data.phys, data.len).unwrap();
        let root =
            unsafe { core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE) };
        let l1 = unsafe { core::slice::from_raw_parts(root[0] as *const u64, ENTRIES_PER_PAGE) };
        let l2 = unsafe { core::slice::from_raw_parts(l1[0] as *const u64, ENTRIES_PER_PAGE) };

        // 3*4096 + 17 rounds up to 4 pages.
        for i in 0..4u64 {
            assert_eq!(l2[i as usize], data.phys + i * PAGE_SIZE as u64);
        }
        assert_eq!(l2[4], 0);

        // Large alignment overflow must return OutOfMemory instead of wrapping to 0.
        assert_eq!(
            dma.alloc_zeroed(16, 1usize << 63).unwrap_err(),
            DmaError::OutOfMemory
        );

        // Partial OOM in build_radix3 rolls back cursor without leaking prior pages.
        let used_before = dma.used_bytes();
        assert_eq!(
            dma.build_radix3(data.phys, 512 * 1024 * 1024).unwrap_err(),
            DmaError::OutOfMemory
        );
        assert_eq!(dma.used_bytes(), used_before);

        unsafe { dealloc(raw, layout) };
    }

    #[test]
    fn poisoned_zero_copy_and_radix3_edge_sizes() {
        let total = 16 * 1024 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc(layout) };
        let arena = unsafe { core::slice::from_raw_parts_mut(raw, total) };

        let sizes = [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255,
            256, 257, 319, 320, 321, 511, 512, 513, 4096, 8192,
        ];
        for &align in &[1usize, 8, 64, 4096] {
            arena.fill(0xA5);
            let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };
            for &sz in &sizes {
                let b = dma.alloc_zeroed(sz, align).unwrap();
                assert_eq!(b.phys() % align as u64, 0);
                assert!(b.as_slice().iter().all(|&x| x == 0), "zero fail sz={sz}");
                let src: alloc::vec::Vec<u8> =
                    (0..sz).map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8).collect();
                let c = dma.alloc_copy(&src, align).unwrap();
                assert_eq!(c.as_slice(), src.as_slice(), "copy fail sz={sz}");
            }
        }

        let page_counts = [
            0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 480, 488, 496, 504,
            511, 512, 513, 1024, 1025, 2049,
        ];
        for &pc in &page_counts {
            arena.fill(0xDE);
            let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };
            let data_phys = 0x1_0000_0000u64;
            let data_len = pc * PAGE_SIZE;
            let exp_pages = pc.max(1);
            let l2_count = exp_pages.div_ceil(ENTRIES_PER_PAGE);
            let l1_count = l2_count.div_ceil(ENTRIES_PER_PAGE);

            let root_phys = dma.build_radix3(data_phys, data_len).unwrap();
            let root =
                unsafe { core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE) };
            let l1_phys = root_phys + PAGE_SIZE as u64;
            let l2_phys = l1_phys + (l1_count * PAGE_SIZE) as u64;

            for (i, &got) in root.iter().enumerate() {
                let want = if i < l1_count {
                    l1_phys + (i * PAGE_SIZE) as u64
                } else {
                    0
                };
                assert_eq!(got, want, "root[{i}] mismatch pc={pc}");
            }
            let l1 = unsafe {
                core::slice::from_raw_parts(l1_phys as *const u64, l1_count * ENTRIES_PER_PAGE)
            };
            for (i, &got) in l1.iter().enumerate() {
                let want = if i < l2_count {
                    l2_phys + (i * PAGE_SIZE) as u64
                } else {
                    0
                };
                assert_eq!(got, want, "l1[{i}] mismatch pc={pc}");
            }
            let l2 = unsafe {
                core::slice::from_raw_parts(l2_phys as *const u64, l2_count * ENTRIES_PER_PAGE)
            };
            for (i, &got) in l2.iter().enumerate() {
                let want = if i < exp_pages {
                    data_phys + (i * PAGE_SIZE) as u64
                } else {
                    0
                };
                assert_eq!(got, want, "l2[{i}] mismatch pc={pc}");
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            let saved = simd_x86_64::detect_simd_level();
            for &lvl in &[simd_x86_64::SIMD_SCALAR, simd_x86_64::SIMD_AVX2] {
                if lvl == simd_x86_64::SIMD_AVX2 && saved < simd_x86_64::SIMD_AVX2 {
                    continue;
                }
                simd_x86_64::SIMD_LEVEL.store(lvl, Ordering::Relaxed);
                arena.fill(0xCC);
                let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };
                for &sz in &[1usize, 3, 7, 15, 16, 31, 32, 63, 64, 129, 257, 4096] {
                    let b = dma.alloc_zeroed(sz, 1).unwrap();
                    assert!(b.as_slice().iter().all(|&x| x == 0));
                    let src = vec![0x77u8; sz];
                    let c = dma.alloc_copy(&src, 1).unwrap();
                    assert_eq!(c.as_slice(), src.as_slice());
                }
                for &pc in &[1usize, 3, 4, 5, 17, 511, 512, 513] {
                    let root_phys = dma.build_radix3(0x2_0000_0000, pc * PAGE_SIZE).unwrap();
                    let root = unsafe {
                        core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE)
                    };
                    let l2_count = pc.div_ceil(ENTRIES_PER_PAGE);
                    let l1_count = l2_count.div_ceil(ENTRIES_PER_PAGE);
                    let l1_phys = root_phys + PAGE_SIZE as u64;
                    let l2_phys = l1_phys + (l1_count * PAGE_SIZE) as u64;
                    assert_eq!(root[0], l1_phys);
                    assert_eq!(root[l1_count], 0);
                    let l2 = unsafe {
                        core::slice::from_raw_parts(
                            l2_phys as *const u64,
                            l2_count * ENTRIES_PER_PAGE,
                        )
                    };
                    assert_eq!(l2[0], 0x2_0000_0000);
                    assert_eq!(l2[pc - 1], 0x2_0000_0000 + ((pc - 1) * PAGE_SIZE) as u64);
                    if pc < l2_count * ENTRIES_PER_PAGE {
                        assert_eq!(l2[pc], 0);
                    }
                }
            }
            simd_x86_64::SIMD_LEVEL.store(saved, Ordering::Relaxed);
        }

        unsafe { dealloc(raw, layout) };
    }

    #[test]
    fn radix3_multi_l1_mapping_over_1gib() {
        // 512 * 512 + 17 pages (> 1 GiB) => l2_count = 513, l1_count = 2.
        // Exercises the l1_count > 1 root branch across every supported SIMD tier.
        let page_count = ENTRIES_PER_PAGE * ENTRIES_PER_PAGE + 17;
        let l2_count = page_count.div_ceil(ENTRIES_PER_PAGE);
        let l1_count = l2_count.div_ceil(ENTRIES_PER_PAGE);
        assert_eq!(l2_count, 513);
        assert_eq!(l1_count, 2);

        let table_bytes = (1 + l1_count + l2_count) * PAGE_SIZE;
        let layout = Layout::from_size_align(table_bytes, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc(layout) };
        let arena = unsafe { core::slice::from_raw_parts_mut(raw, table_bytes) };
        let data_phys = 0x4_0000_0000u64;

        let verify_once = |arena: &mut [u8]| {
            arena.fill(0xEE);
            let mut dma = unsafe { DmaAllocator::new(raw as u64, table_bytes as u64) };
            let root_phys = dma
                .build_radix3(data_phys, page_count * PAGE_SIZE)
                .unwrap();
            let l1_phys = root_phys + PAGE_SIZE as u64;
            let l2_phys = l1_phys + (l1_count * PAGE_SIZE) as u64;

            let root =
                unsafe { core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE) };
            for (i, &got) in root.iter().enumerate() {
                let want = if i < l1_count {
                    l1_phys + (i * PAGE_SIZE) as u64
                } else {
                    0
                };
                assert_eq!(got, want, "root[{i}] mismatch");
            }

            let l1 = unsafe {
                core::slice::from_raw_parts(l1_phys as *const u64, l1_count * ENTRIES_PER_PAGE)
            };
            for (i, &got) in l1.iter().enumerate() {
                let want = if i < l2_count {
                    l2_phys + (i * PAGE_SIZE) as u64
                } else {
                    0
                };
                assert_eq!(got, want, "l1[{i}] mismatch");
            }

            let l2 = unsafe {
                core::slice::from_raw_parts(l2_phys as *const u64, l2_count * ENTRIES_PER_PAGE)
            };
            for &idx in &[
                0usize,
                1,
                511,
                512,
                ENTRIES_PER_PAGE * ENTRIES_PER_PAGE - 1,
                ENTRIES_PER_PAGE * ENTRIES_PER_PAGE,
                page_count - 1,
            ] {
                assert_eq!(
                    l2[idx],
                    data_phys + (idx * PAGE_SIZE) as u64,
                    "l2[{idx}] mismatch"
                );
            }
            for (idx, &got) in l2[page_count..].iter().enumerate() {
                assert_eq!(got, 0, "l2 tail[{}] not zeroed", page_count + idx);
            }
        };

        #[cfg(target_arch = "x86_64")]
        {
            let saved = simd_x86_64::detect_simd_level();
            for &lvl in &[
                simd_x86_64::SIMD_SCALAR,
                simd_x86_64::SIMD_AVX2,
                simd_x86_64::SIMD_AVX512,
            ] {
                if lvl > saved {
                    continue;
                }
                simd_x86_64::SIMD_LEVEL.store(lvl, Ordering::Relaxed);
                verify_once(arena);
            }
            simd_x86_64::SIMD_LEVEL.store(saved, Ordering::Relaxed);
        }
        #[cfg(not(target_arch = "x86_64"))]
        verify_once(arena);

        unsafe { dealloc(raw, layout) };
    }

    #[test]
    fn cache_range_alignment_and_clamping() {
        // Exact single 64-byte line.
        assert_eq!(align_cache_range(0x1000, 64, 64), (0x1000, 0x1040));
        // Unaligned start + length crossing into second 64-byte line.
        assert_eq!(align_cache_range(0x1005, 60, 64), (0x1000, 0x1080));
        // Single byte at end of line rounds down to start and up to next line.
        assert_eq!(align_cache_range(0x103F, 1, 64), (0x1000, 0x1040));
        // Zero-length span produces empty aligned range.
        assert_eq!(align_cache_range(0x1027, 0, 64), (0x1000, 0x1000));
        // 128-byte DminLine support.
        assert_eq!(align_cache_range(0x1040, 64, 128), (0x1000, 0x1080));

        // Clamping behavior on DmaBuf subranges.
        let layout = Layout::from_size_align(PAGE_SIZE, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, PAGE_SIZE as u64) };
        let buf = dma.alloc_zeroed(2048, 64).unwrap();
        let base = buf.ptr() as usize;
        assert_eq!(buf.clamped_range(512, 100), (base + 512, 100));
        assert_eq!(buf.clamped_range(2000, 500), (base + 2000, 48));
        assert_eq!(buf.clamped_range(4096, 64), (base + 2048, 0));
        unsafe { dealloc(raw, layout) };
    }
}
