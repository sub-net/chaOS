//! Ring-0 x86_64 4-level identity page-table extension helper.
//!
//! Ensures high physical apertures (ACPI NFIT NVDIMM or `virtio-pmem` regions
//! placed above OVMF's initial identity map) are present in the active `CR3`
//! before exposing them as safe `&'static [u8]` slices.

#[cfg(target_arch = "x86_64")]
use core::arch::asm;

const PAGE_SIZE: usize = 4096;
const PAGE_2M: u64 = 2 * 1024 * 1024;
const PAGE_1G: u64 = 1024 * 1024 * 1024;
const PTE_PRESENT: u64 = 1 << 0;
const PTE_WRITABLE: u64 = 1 << 1;
const PTE_HUGE: u64 = 1 << 7;
const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
const MAX_CANONICAL_LOW: u64 = 0x0000_8000_0000_0000;
const PT_POOL_PAGES: usize = 64;

#[repr(C, align(4096))]
struct PtPool([[u64; 512]; PT_POOL_PAGES]);

#[cfg(target_arch = "x86_64")]
static mut PT_POOL: PtPool = PtPool([[0; 512]; PT_POOL_PAGES]);
#[cfg(target_arch = "x86_64")]
static mut PT_NEXT: usize = 0;

#[cfg(target_arch = "x86_64")]
unsafe fn alloc_pt_page() -> Option<u64> {
    unsafe {
        if PT_NEXT >= PT_POOL_PAGES {
            return None;
        }
        let idx = PT_NEXT;
        PT_NEXT += 1;
        let ptr = core::ptr::addr_of_mut!(PT_POOL.0[idx]) as *mut u8;
        core::ptr::write_bytes(ptr, 0, PAGE_SIZE);
        Some(ptr as u64)
    }
}

/// Ensure physical address range `[base, base + len)` is identity-mapped in `CR3`.
///
/// Existing OVMF mappings (1 GiB, 2 MiB, or 4 KiB) are left untouched; any
/// unmapped 2 MiB spans are filled with 2 MiB identity pages.
///
/// # Safety
/// Must be called in Ring 0 after `ExitBootServices()` with `CR3` pointing to
/// identity-mapped page tables.
#[cfg(target_arch = "x86_64")]
pub unsafe fn ensure_identity_mapped(base: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let Some(end) = base.checked_add(len) else {
        return false;
    };
    if end > MAX_CANONICAL_LOW {
        return false;
    }

    let cr3: u64;
    let cr0_orig: u64;
    unsafe {
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr0", out(reg) cr0_orig, options(nomem, nostack, preserves_flags));
    }

    // Temporarily clear CR0.WP (bit 16) in case OVMF marked its page tables read-only.
    let wp_was_set = (cr0_orig & (1 << 16)) != 0;
    if wp_was_set {
        unsafe {
            asm!("mov cr0, {}", in(reg) cr0_orig & !(1u64 << 16), options(nomem, nostack));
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
                addr = next_1g.min(end);
                continue;
            }
            if (pdpte & PTE_PRESENT) == 0
                && (addr & (PAGE_1G - 1)) == 0
                && end.saturating_sub(addr) >= PAGE_1G
            {
                // Map a 1 GiB huge page directly in PDPT so 32+ GiB apertures consume 0 PD pages.
                core::ptr::write_volatile(
                    pdpt.add(pdpt_idx),
                    addr | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE,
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
                    addr | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE,
                );
                modified = true;
            }
        }

        addr = addr.saturating_add(PAGE_2M);
    }

    if modified {
        unsafe {
            asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
        }
    }
    if wp_was_set {
        unsafe {
            asm!("mov cr0, {}", in(reg) cr0_orig, options(nomem, nostack));
        }
    }

    ok
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn ensure_identity_mapped(_base: u64, len: u64) -> bool {
    len > 0
}
