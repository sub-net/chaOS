//! Ring-0 x86_64 4-level identity page-table extension helper.
//!
//! Ensures physical apertures (RAM, ACPI NFIT NVDIMM, `virtio-pmem`, PCIe ECAM,
//! LAPIC, and device MMIO BARs placed above firmware's initial identity map) are
//! present in the active `CR3` before dereferencing them.

#[cfg(target_arch = "x86_64")]
use core::arch::asm;
#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicUsize, Ordering, fence};

#[cfg(target_arch = "x86_64")]
const PAGE_SIZE: usize = 4096;
#[cfg(target_arch = "x86_64")]
const PAGE_4K: u64 = 4096;
#[cfg(target_arch = "x86_64")]
const PAGE_2M: u64 = 2 * 1024 * 1024;
#[cfg(target_arch = "x86_64")]
const PAGE_1G: u64 = 1024 * 1024 * 1024;
#[cfg(target_arch = "x86_64")]
const PTE_PRESENT: u64 = 1 << 0;
#[cfg(target_arch = "x86_64")]
const PTE_WRITABLE: u64 = 1 << 1;
#[cfg(target_arch = "x86_64")]
const PTE_PWT: u64 = 1 << 3;
#[cfg(target_arch = "x86_64")]
const PTE_PCD: u64 = 1 << 4;
#[cfg(target_arch = "x86_64")]
const PTE_HUGE: u64 = 1 << 7;
#[cfg(target_arch = "x86_64")]
const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
#[cfg(target_arch = "x86_64")]
const MAX_CANONICAL_LOW: u64 = 0x0000_8000_0000_0000;
#[cfg(target_arch = "x86_64")]
const PT_POOL_PAGES: usize = 64;

#[cfg(target_arch = "x86_64")]
#[repr(C, align(4096))]
struct PtPool([[u64; 512]; PT_POOL_PAGES]);

#[cfg(target_arch = "x86_64")]
static mut PT_POOL: PtPool = PtPool([[0; 512]; PT_POOL_PAGES]);
#[cfg(target_arch = "x86_64")]
static PT_NEXT: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_arch = "x86_64")]
fn cpu_supports_1g_pages() -> bool {
    use core::arch::x86_64::__cpuid;
    let ext = __cpuid(0x8000_0000);
    ext.eax >= 0x8000_0001 && (__cpuid(0x8000_0001).edx & (1 << 26)) != 0
}

#[cfg(target_arch = "x86_64")]
unsafe fn alloc_pt_page() -> Option<u64> {
    let mut cur = PT_NEXT.load(Ordering::Acquire);
    let idx = loop {
        if cur >= PT_POOL_PAGES {
            return None;
        }
        match PT_NEXT.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(idx) => break idx,
            Err(observed) => cur = observed,
        }
    };
    let ptr = unsafe { core::ptr::addr_of_mut!(PT_POOL.0[idx]) as *mut u8 };
    unsafe { core::ptr::write_bytes(ptr, 0, PAGE_SIZE) };
    fence(Ordering::Release);
    Some(ptr as u64)
}

#[cfg(target_arch = "x86_64")]
unsafe fn ensure_identity_mapped_with_flags(base: u64, len: u64, extra_flags: u64) -> bool {
    if len == 0 {
        return false;
    }
    let Some(end) = base.checked_add(len) else {
        return false;
    };
    if end > MAX_CANONICAL_LOW {
        return false;
    }

    let has_1g = cpu_supports_1g_pages();

    let cr3: u64;
    let cr0_orig: u64;
    unsafe {
        asm!("mov {}, cr3", out(reg) cr3, options(nostack, preserves_flags));
        asm!("mov {}, cr0", out(reg) cr0_orig, options(nostack, preserves_flags));
    }

    // Temporarily clear CR0.WP (bit 16) in case firmware marked its page tables read-only.
    let wp_was_set = (cr0_orig & (1 << 16)) != 0;
    if wp_was_set {
        unsafe {
            asm!("mov cr0, {}", in(reg) cr0_orig & !(1u64 << 16), options(nostack));
        }
    }

    let pml4 = (cr3 & ADDR_MASK) as *mut u64;
    let mut modified = false;
    let mut ok = true;

    let mut addr = base & !(PAGE_2M - 1);
    while addr < end {
        let pml4_idx = ((addr >> 39) & 0x1FF) as usize;
        let pdpt_idx = ((addr >> 30) & 0x1FF) as usize;
        let pd_idx = ((addr >> 21) & 0x1FF) as usize;

        unsafe {
            let pml4e = core::ptr::read_volatile(pml4.add(pml4_idx));
            let pdpt_phys = if (pml4e & PTE_PRESENT) == 0 {
                let Some(new_pdpt) = alloc_pt_page() else {
                    ok = false;
                    break;
                };
                core::ptr::write_volatile(
                    pml4.add(pml4_idx),
                    new_pdpt | PTE_PRESENT | PTE_WRITABLE,
                );
                modified = true;
                new_pdpt
            } else {
                pml4e & ADDR_MASK
            };

            let pdpt = pdpt_phys as *mut u64;
            let pdpte = core::ptr::read_volatile(pdpt.add(pdpt_idx));
            if (pdpte & PTE_PRESENT) != 0 && (pdpte & PTE_HUGE) != 0 {
                // Already identity-mapped by a 1 GiB huge page; jump to next 1 GiB boundary.
                let next_1g = (addr & !(PAGE_1G - 1)).saturating_add(PAGE_1G);
                addr = next_1g;
                continue;
            }
            if has_1g
                && (pdpte & PTE_PRESENT) == 0
                && addr >= base
                && (addr & (PAGE_1G - 1)) == 0
                && end.saturating_sub(addr) >= PAGE_1G
            {
                // Map a 1 GiB huge page directly in PDPT so 32+ GiB apertures consume 0 PD pages.
                core::ptr::write_volatile(
                    pdpt.add(pdpt_idx),
                    addr | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE | extra_flags,
                );
                modified = true;
                addr = addr.saturating_add(PAGE_1G);
                continue;
            }

            let pd_phys = if (pdpte & PTE_PRESENT) == 0 {
                let Some(new_pd) = alloc_pt_page() else {
                    ok = false;
                    break;
                };
                core::ptr::write_volatile(
                    pdpt.add(pdpt_idx),
                    new_pd | PTE_PRESENT | PTE_WRITABLE,
                );
                modified = true;
                new_pd
            } else {
                pdpte & ADDR_MASK
            };

            let pd = pd_phys as *mut u64;
            let pde = core::ptr::read_volatile(pd.add(pd_idx));
            if (pde & PTE_PRESENT) == 0 {
                core::ptr::write_volatile(
                    pd.add(pd_idx),
                    addr | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE | extra_flags,
                );
                modified = true;
            } else if (pde & PTE_HUGE) == 0 {
                // Existing 4 KiB page table: populate any unmapped 4 KiB PTEs in `[base, end)`.
                let pt = (pde & ADDR_MASK) as *mut u64;
                let pt_start = base.max(addr) & !(PAGE_4K - 1);
                let pt_end = end.min(addr.saturating_add(PAGE_2M));
                let mut p4k = pt_start;
                while p4k < pt_end {
                    let pt_idx = ((p4k >> 12) & 0x1FF) as usize;
                    let pte = core::ptr::read_volatile(pt.add(pt_idx));
                    if (pte & PTE_PRESENT) == 0 {
                        core::ptr::write_volatile(
                            pt.add(pt_idx),
                            p4k | PTE_PRESENT | PTE_WRITABLE | extra_flags,
                        );
                        modified = true;
                    }
                    p4k = p4k.saturating_add(PAGE_4K);
                }
            }
        }

        addr = addr.saturating_add(PAGE_2M);
    }

    if modified {
        unsafe {
            asm!("mov cr3, {}", in(reg) cr3, options(nostack));
        }
    }
    if wp_was_set {
        unsafe {
            asm!("mov cr0, {}", in(reg) cr0_orig, options(nostack));
        }
    }

    ok
}

/// Ensure physical address range `[base, base + len)` is identity-mapped in `CR3`.
///
/// Existing mappings (1 GiB, 2 MiB, or 4 KiB) are preserved; unmapped spans are
/// populated with 1 GiB (when `pdpe1gb` is supported), 2 MiB, or 4 KiB pages.
///
/// # Safety
/// Must be called in Ring 0 after `ExitBootServices()` (or in PVH mode) with `CR3`
/// pointing to identity-mapped page tables.
#[cfg(target_arch = "x86_64")]
pub unsafe fn ensure_identity_mapped(base: u64, len: u64) -> bool {
    unsafe { ensure_identity_mapped_with_flags(base, len, 0) }
}

/// Ensure physical MMIO aperture `[phys_base, phys_base + len)` is identity-mapped
/// in `CR3` with uncacheable page-table flags (`PWT | PCD`) on newly created leaves.
///
/// # Safety
/// Must be called in Ring 0 after `ExitBootServices()` (or in PVH mode) with `CR3`
/// pointing to identity-mapped page tables.
#[cfg(target_arch = "x86_64")]
pub unsafe fn ensure_identity_mapped_mmio(phys_base: u64, len: u64) -> bool {
    unsafe { ensure_identity_mapped_with_flags(phys_base, len, PTE_PWT | PTE_PCD) }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub unsafe fn ensure_identity_mapped(_base: u64, len: u64) -> bool {
    len > 0
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub unsafe fn ensure_identity_mapped_mmio(_phys_base: u64, len: u64) -> bool {
    len > 0
}

#[cfg(target_arch = "aarch64")]
mod aarch64_mmu {
    use core::arch::asm;
    use core::sync::atomic::{AtomicUsize, Ordering, fence};

    const PAGE_SIZE: usize = 4096;
    const PAGE_4K: u64 = 4096;
    const PAGE_2M: u64 = 2 * 1024 * 1024;
    const PAGE_1G: u64 = 1024 * 1024 * 1024;

    const DESC_VALID: u64 = 1 << 0;
    const DESC_TABLE: u64 = 1 << 1; // Table at L0/L1/L2, or 4 KiB Page at L3
    const DESC_AF: u64 = 1 << 10;
    const DESC_SH_OSH: u64 = 0b10 << 8;
    const DESC_SH_ISH: u64 = 0b11 << 8;
    const DESC_PXN: u64 = 1 << 53;
    const DESC_UXN: u64 = 1 << 54;

    // MAIR_EL1 indices configured in arch/aarch64.rs:
    //   Attr0 = 0xFF (Normal WB-WA)
    //   Attr1 = 0x00 (Device-nGnRnE)
    //   Attr2 = 0x44 (Normal Non-Cacheable)
    const ATTR_NORMAL_WB: u64 = DESC_SH_ISH | DESC_AF | DESC_UXN;
    const ATTR_DEVICE_NGNRNE: u64 = (1 << 2) | DESC_AF | DESC_PXN | DESC_UXN;
    const ATTR_NORMAL_NC: u64 = (2 << 2) | DESC_SH_OSH | DESC_AF | DESC_PXN | DESC_UXN;

    const ADDR_MASK: u64 = 0x0000_FFFF_FFFF_F000;
    const MAX_VA_48BIT: u64 = 1u64 << 48;
    const PT_POOL_PAGES: usize = 64;

    #[repr(C, align(4096))]
    struct PtPool([[u64; 512]; PT_POOL_PAGES]);

    static mut PT_POOL: PtPool = PtPool([[0; 512]; PT_POOL_PAGES]);
    static PT_NEXT: AtomicUsize = AtomicUsize::new(0);

    unsafe fn alloc_pt_page() -> Option<u64> {
        let mut cur = PT_NEXT.load(Ordering::Acquire);
        let idx = loop {
            if cur >= PT_POOL_PAGES {
                return None;
            }
            match PT_NEXT.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(idx) => break idx,
                Err(observed) => cur = observed,
            }
        };
        let ptr = unsafe { core::ptr::addr_of_mut!(PT_POOL.0[idx]) as *mut u8 };
        unsafe { core::ptr::write_bytes(ptr, 0, PAGE_SIZE) };
        fence(Ordering::Release);
        Some(ptr as u64)
    }

    unsafe fn ensure_mapped_with_attr(base: u64, len: u64, leaf_attr: u64) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = base.checked_add(len) else {
            return false;
        };
        if end > MAX_VA_48BIT {
            return false;
        }

        let ttbr0 = crate::arch::ttbr0_el1();
        let l0 = (ttbr0 & ADDR_MASK) as *mut u64;
        if l0.is_null() {
            return false;
        }

        let mut modified = false;
        let mut ok = true;

        let mut addr = base & !(PAGE_2M - 1);
        while addr < end {
            let l0_idx = ((addr >> 39) & 0x1FF) as usize;
            let l1_idx = ((addr >> 30) & 0x1FF) as usize;
            let l2_idx = ((addr >> 21) & 0x1FF) as usize;

            unsafe {
                let l0e = core::ptr::read_volatile(l0.add(l0_idx));
                let l1_phys = if (l0e & DESC_VALID) == 0 {
                    let Some(new_l1) = alloc_pt_page() else {
                        ok = false;
                        break;
                    };
                    core::ptr::write_volatile(l0.add(l0_idx), new_l1 | DESC_VALID | DESC_TABLE);
                    modified = true;
                    new_l1
                } else {
                    l0e & ADDR_MASK
                };

                let l1 = l1_phys as *mut u64;
                let l1e = core::ptr::read_volatile(l1.add(l1_idx));
                if (l1e & DESC_VALID) != 0 && (l1e & DESC_TABLE) == 0 {
                    // Already mapped as a 1 GiB block.
                    addr = (addr & !(PAGE_1G - 1)).saturating_add(PAGE_1G);
                    continue;
                }
                if (l1e & DESC_VALID) == 0
                    && addr >= base
                    && (addr & (PAGE_1G - 1)) == 0
                    && end.saturating_sub(addr) >= PAGE_1G
                {
                    core::ptr::write_volatile(l1.add(l1_idx), addr | leaf_attr | DESC_VALID);
                    modified = true;
                    addr = addr.saturating_add(PAGE_1G);
                    continue;
                }

                let l2_phys = if (l1e & DESC_VALID) == 0 {
                    let Some(new_l2) = alloc_pt_page() else {
                        ok = false;
                        break;
                    };
                    core::ptr::write_volatile(l1.add(l1_idx), new_l2 | DESC_VALID | DESC_TABLE);
                    modified = true;
                    new_l2
                } else {
                    l1e & ADDR_MASK
                };

                let l2 = l2_phys as *mut u64;
                let l2e = core::ptr::read_volatile(l2.add(l2_idx));
                if (l2e & DESC_VALID) == 0 {
                    // 2 MiB block descriptor.
                    core::ptr::write_volatile(l2.add(l2_idx), addr | leaf_attr | DESC_VALID);
                    modified = true;
                } else if (l2e & DESC_TABLE) != 0 {
                    // Existing L3 4 KiB page table: populate any unmapped 4 KiB PTEs.
                    let l3 = (l2e & ADDR_MASK) as *mut u64;
                    let pt_start = base.max(addr) & !(PAGE_4K - 1);
                    let pt_end = end.min(addr.saturating_add(PAGE_2M));
                    let mut p4k = pt_start;
                    while p4k < pt_end {
                        let l3_idx = ((p4k >> 12) & 0x1FF) as usize;
                        let pte = core::ptr::read_volatile(l3.add(l3_idx));
                        if (pte & DESC_VALID) == 0 {
                            core::ptr::write_volatile(
                                l3.add(l3_idx),
                                p4k | leaf_attr | DESC_VALID | DESC_TABLE,
                            );
                            modified = true;
                        }
                        p4k = p4k.saturating_add(PAGE_4K);
                    }
                }
            }

            addr = addr.saturating_add(PAGE_2M);
        }

        if modified {
            unsafe {
                asm!(
                    "dsb ishst",
                    "tlbi vmalle1",
                    "dsb ish",
                    "isb",
                    options(nostack, preserves_flags),
                );
            }
        }

        ok
    }

    pub unsafe fn ensure_identity_mapped(base: u64, len: u64) -> bool {
        unsafe { ensure_mapped_with_attr(base, len, ATTR_NORMAL_WB) }
    }

    pub unsafe fn ensure_identity_mapped_mmio(phys_base: u64, len: u64) -> bool {
        unsafe { ensure_mapped_with_attr(phys_base, len, ATTR_DEVICE_NGNRNE) }
    }

    #[allow(dead_code)]
    pub unsafe fn ensure_identity_mapped_nc(phys_base: u64, len: u64) -> bool {
        unsafe { ensure_mapped_with_attr(phys_base, len, ATTR_NORMAL_NC) }
    }
}

/// Ensure physical address range `[base, base + len)` is identity-mapped in `TTBR0_EL1`
/// as Normal WB-WA Inner-Shareable memory.
///
/// # Safety
/// Must be called at EL1 with `TTBR0_EL1` pointing to identity-mapped 4-level page tables.
#[cfg(target_arch = "aarch64")]
pub unsafe fn ensure_identity_mapped(base: u64, len: u64) -> bool {
    unsafe { aarch64_mmu::ensure_identity_mapped(base, len) }
}

/// Ensure physical MMIO aperture `[phys_base, phys_base + len)` is identity-mapped in
/// `TTBR0_EL1` as Device-nGnRnE (`UXN | PXN`).
///
/// # Safety
/// Must be called at EL1 with `TTBR0_EL1` pointing to identity-mapped 4-level page tables.
#[cfg(target_arch = "aarch64")]
pub unsafe fn ensure_identity_mapped_mmio(phys_base: u64, len: u64) -> bool {
    unsafe { aarch64_mmu::ensure_identity_mapped_mmio(phys_base, len) }
}

/// Ensure physical range `[phys_base, phys_base + len)` is identity-mapped as
/// Normal Non-Cacheable memory (`MAIR_EL1` Attr2 = `0x44`) for non-coherent ARM64 DMA.
///
/// # Safety
/// Must be called at EL1 with `TTBR0_EL1` pointing to identity-mapped 4-level page tables.
#[cfg(target_arch = "aarch64")]
pub unsafe fn ensure_identity_mapped_nc(phys_base: u64, len: u64) -> bool {
    unsafe { aarch64_mmu::ensure_identity_mapped_nc(phys_base, len) }
}
