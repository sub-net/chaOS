//! AArch64 NEON fast paths for DMA zeroing, copying, and Radix-3 page tables.
//!
//! Uses 64 B/iter NEON `ldp`/`stp` loops with branchless overlapping tails.
//! Intentionally never emits `dc zva` because DMA pools may be mapped Normal
//! Non-Cacheable, where `dc zva` faults with an alignment fault.

use core::arch::asm;

use super::{ENTRIES_PER_PAGE, PAGE_SIZE};

/// Zero `len` bytes starting at `ptr` using 64 B/iter NEON `stp` (never `dc zva`).
///
/// # Safety
/// `ptr..ptr+len` must be valid, writable, non-aliasing Normal memory.
#[inline(always)]
pub(crate) unsafe fn fast_zero_bytes(ptr: *mut u8, len: usize) {
    if len < 64 {
        unsafe {
            core::ptr::write_bytes(ptr, 0, len);
        }
        return;
    }

    let end = unsafe { ptr.add(len) };
    let loop_end = unsafe { end.sub(64) };

    unsafe {
        asm!(
            "movi v0.16b, #0",
            "1:",
            "stp q0, q0, [{p}], #32",
            "stp q0, q0, [{p}], #32",
            "cmp {p}, {loop_end}",
            "b.lo 1b",
            "stp q0, q0, [{loop_end}]",
            "stp q0, q0, [{loop_end}, #32]",
            p = inout(reg) ptr => _,
            loop_end = in(reg) loop_end,
            out("v0") _,
            options(nostack),
        );
    }
}

/// Copy `len` non-overlapping bytes from `src` to `dst` using 64 B/iter NEON `ldp`/`stp`.
///
/// # Safety
/// `src..src+len` and `dst..dst+len` must be valid, non-overlapping Normal memory.
#[inline(always)]
pub(crate) unsafe fn fast_copy_bytes(dst: *mut u8, src: *const u8, len: usize) {
    if len < 64 {
        unsafe {
            core::ptr::copy_nonoverlapping(src, dst, len);
        }
        return;
    }

    let d_tail = unsafe { dst.add(len - 64) };
    let s_tail = unsafe { src.add(len - 64) };

    unsafe {
        asm!(
            "1:",
            "cmp {d}, {d_tail}",
            "b.hs 2f",
            "ldp q0, q1, [{s}], #32",
            "ldp q2, q3, [{s}], #32",
            "stp q0, q1, [{d}], #32",
            "stp q2, q3, [{d}], #32",
            "b 1b",
            "2:",
            "ldp q0, q1, [{s_tail}]",
            "ldp q2, q3, [{s_tail}, #32]",
            "stp q0, q1, [{d_tail}]",
            "stp q2, q3, [{d_tail}, #32]",
            d = inout(reg) dst => _,
            s = inout(reg) src => _,
            d_tail = in(reg) d_tail,
            s_tail = in(reg) s_tail,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            options(nostack),
        );
    }
}

#[inline]
unsafe fn fill_radix3_level_neon(
    ptr: *mut u64,
    base_phys: u64,
    fill_count: usize,
    total_entries: usize,
) {
    let chunks8 = fill_count / 8;
    if chunks8 > 0 {
        let init: [u64; 8] = [
            base_phys,
            base_phys + PAGE_SIZE as u64,
            base_phys + 2 * PAGE_SIZE as u64,
            base_phys + 3 * PAGE_SIZE as u64,
            base_phys + 4 * PAGE_SIZE as u64,
            base_phys + 5 * PAGE_SIZE as u64,
            base_phys + 6 * PAGE_SIZE as u64,
            base_phys + 7 * PAGE_SIZE as u64,
        ];
        let step_val: u64 = (8 * PAGE_SIZE) as u64;

        unsafe {
            asm!(
                "ldp q0, q1, [{init}]",
                "ldp q2, q3, [{init}, #32]",
                "dup v4.2d, {step}",
                "1:",
                "stp q0, q1, [{p}], #32",
                "stp q2, q3, [{p}], #32",
                "add v0.2d, v0.2d, v4.2d",
                "add v1.2d, v1.2d, v4.2d",
                "add v2.2d, v2.2d, v4.2d",
                "add v3.2d, v3.2d, v4.2d",
                "subs {n}, {n}, #1",
                "b.ne 1b",
                init = in(reg) init.as_ptr(),
                step = in(reg) step_val,
                p = inout(reg) ptr => _,
                n = inout(reg) chunks8 => _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                options(nostack),
            );
        }
    }

    let filled = chunks8 * 8;
    let mut addr = base_phys + (filled * PAGE_SIZE) as u64;
    for i in filled..fill_count {
        unsafe {
            *ptr.add(i) = addr;
        }
        addr += PAGE_SIZE as u64;
    }

    let tail = total_entries - fill_count;
    if tail > 0 {
        unsafe {
            fast_zero_bytes(ptr.add(fill_count) as *mut u8, tail * 8);
        }
    }
}

/// Fill all 3 levels of a Radix-3 page table using 64 B/iter NEON `stp`.
///
/// # Safety
/// `root_ptr` must be 4 KiB-aligned and point to `(1 + l1_count + l2_count) * 4096`
/// writable bytes of identity-mapped RAM.
#[inline(never)]
pub(crate) unsafe fn fast_fill_radix3(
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
        fill_radix3_level_neon(root_ptr as *mut u64, l1_phys, l1_count, ENTRIES_PER_PAGE);
        fill_radix3_level_neon(
            l1_phys as *mut u64,
            l2_phys,
            l2_count,
            l1_count * ENTRIES_PER_PAGE,
        );
        fill_radix3_level_neon(
            l2_phys as *mut u64,
            data_phys,
            page_count,
            l2_count * ENTRIES_PER_PAGE,
        );
    }
}
