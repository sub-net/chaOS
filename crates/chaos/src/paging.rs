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

/// No-op Normal Non-Cacheable mapping helper on cache-coherent non-AArch64 targets.
///
/// # Safety
/// Always safe on non-AArch64 targets; signature matches the AArch64 implementation.
#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
pub unsafe fn ensure_identity_mapped_nc(_phys_base: u64, len: u64) -> bool {
    len > 0
}

#[cfg(target_arch = "aarch64")]
mod aarch64_mmu {
    use core::arch::{asm, global_asm};
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};

    const PAGE_SIZE: usize = 4096;
    const PAGE_4K: u64 = 4096;
    const PAGE_2M: u64 = 2 * 1024 * 1024;
    const PAGE_1G: u64 = 1024 * 1024 * 1024;

    const DESC_VALID: u64 = 1 << 0;
    const DESC_TABLE: u64 = 1 << 1; // Table at L0/L1/L2, or 4 KiB Page at L3
    const DESC_AF: u64 = 1 << 10;
    const DESC_SH_ISH: u64 = 0b11 << 8;
    const DESC_PXN: u64 = 1 << 53;
    const DESC_UXN: u64 = 1 << 54;

    // MAIR_EL1 indices configured in arch/aarch64.rs:
    //   Attr0 = 0xFF (Normal WB-WA)
    //   Attr1 = 0x00 (Device-nGnRnE)
    //   Attr2 = 0x44 (Normal Non-Cacheable)
    const ATTR_NORMAL_WB: u64 = DESC_SH_ISH | DESC_AF | DESC_UXN;
    const ATTR_DEVICE_NGNRNE: u64 = (1 << 2) | DESC_AF | DESC_PXN | DESC_UXN;
    const ATTR_NORMAL_NC: u64 = (2 << 2) | DESC_SH_ISH | DESC_AF | DESC_PXN | DESC_UXN;
    const ATTR_IDX_MASK: u64 = 0x7 << 2;

    const ADDR_MASK: u64 = 0x0000_FFFF_FFFF_F000;
    const MAX_VA_48BIT: u64 = 1u64 << 48;
    const HI_VA_BASE: u64 = 0xFFFF_0000_0000_0000;
    // TCR_EL1[31:16] with TTBR1 enabled: TG1=0b10 (4 KiB), SH1=0b11 (ISH),
    // ORGN1=0b01 (WB-WA), IRGN1=0b01 (WB-WA), EPD1=0, A1=0, T1SZ=16 (48-bit).
    const TCR_TTBR1_MASK: u64 = 0xFFFF_0000;
    const TCR_TTBR1_ENABLE: u64 = 0xB510_0000;
    const PT_POOL_PAGES: usize = 64;

    #[repr(C, align(4096))]
    struct PtPool([[u64; 512]; PT_POOL_PAGES]);

    /// Dedicated 7-page `TTBR1_EL1` table scratchpad (L0 + 2x L1 + 2x L2 + 2x L3)
    /// used exclusively during strict ARMv8.0 `BBM=0` live block splits.
    #[repr(C, align(4096))]
    struct Ttbr1Tables([[u64; 512]; 7]);

    static mut PT_POOL: PtPool = PtPool([[0; 512]; PT_POOL_PAGES]);
    static PT_NEXT: AtomicUsize = AtomicUsize::new(0);
    static mut TTBR1_TABLES: Ttbr1Tables = Ttbr1Tables([[0; 512]; 7]);
    static BBM_LOCK: AtomicBool = AtomicBool::new(false);

    // Zero-stack leaf trampoline mapped in TTBR1 high VA while breaking and replacing
    // a live TTBR0 L1/L2 block descriptor under strict ARMv8.0 BBM=0 rules.
    // Aligned to 64 B and 44 B long so it never straddles a 4 KiB page boundary.
    global_asm!(
        r#"
.section .text, "ax"
.balign 64
.globl __chaos_bbm_replace_entry
__chaos_bbm_replace_entry:
    str     xzr, [x0]
    dsb     ishst
    tlbi    vmalle1is
    dsb     ish
    isb
    str     x1, [x0]
    dsb     ishst
    tlbi    vmalle1is
    dsb     ish
    isb
    ret
"#
    );

    unsafe extern "C" {
        static __chaos_bbm_replace_entry: u8;
    }

    /// Map a single 4 KiB physical page `page_pa` at `HI_VA_BASE | page_pa` in
    /// `TTBR1_TABLES`, using table slot `slot` (0 or 1) for any unallocated L1/L2/L3.
    unsafe fn ttbr1_map_4k(page_pa: u64, leaf_flags: u64, slot: usize) {
        let l0 = unsafe { core::ptr::addr_of_mut!(TTBR1_TABLES.0[0]) as *mut u64 };
        let l1_slot = unsafe { core::ptr::addr_of_mut!(TTBR1_TABLES.0[1 + slot]) as *mut u64 };
        let l2_slot = unsafe { core::ptr::addr_of_mut!(TTBR1_TABLES.0[3 + slot]) as *mut u64 };
        let l3_slot = unsafe { core::ptr::addr_of_mut!(TTBR1_TABLES.0[5 + slot]) as *mut u64 };

        let l0_idx = ((page_pa >> 39) & 0x1FF) as usize;
        let l1_idx = ((page_pa >> 30) & 0x1FF) as usize;
        let l2_idx = ((page_pa >> 21) & 0x1FF) as usize;
        let l3_idx = ((page_pa >> 12) & 0x1FF) as usize;

        unsafe {
            let l0e = core::ptr::read_volatile(l0.add(l0_idx));
            let l1 = if (l0e & DESC_VALID) == 0 {
                core::ptr::write_volatile(
                    l0.add(l0_idx),
                    (l1_slot as u64) | DESC_VALID | DESC_TABLE,
                );
                l1_slot
            } else {
                (l0e & ADDR_MASK) as *mut u64
            };

            let l1e = core::ptr::read_volatile(l1.add(l1_idx));
            let l2 = if (l1e & DESC_VALID) == 0 {
                core::ptr::write_volatile(
                    l1.add(l1_idx),
                    (l2_slot as u64) | DESC_VALID | DESC_TABLE,
                );
                l2_slot
            } else {
                (l1e & ADDR_MASK) as *mut u64
            };

            let l2e = core::ptr::read_volatile(l2.add(l2_idx));
            let l3 = if (l2e & DESC_VALID) == 0 {
                core::ptr::write_volatile(
                    l2.add(l2_idx),
                    (l3_slot as u64) | DESC_VALID | DESC_TABLE,
                );
                l3_slot
            } else {
                (l2e & ADDR_MASK) as *mut u64
            };

            core::ptr::write_volatile(
                l3.add(l3_idx),
                (page_pa & ADDR_MASK) | leaf_flags | DESC_VALID | DESC_TABLE,
            );
        }
    }

    /// Replace a live `TTBR0_EL1` block descriptor at `entry_ptr` with `new_desc`
    /// using strict ARMv8.0 `BBM=0` Break-Before-Make executed from a temporary
    /// `TTBR1_EL1` high-VA mapping of the leaf trampoline and the target PT page.
    unsafe fn bbm_replace_ttbr0_entry(entry_ptr: *mut u64, new_desc: u64) {
        while BBM_LOCK
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }

        let orig_daif: u64;
        unsafe {
            asm!(
                "mrs {daif}, daif",
                "msr daifset, #0xf",
                "isb",
                daif = out(reg) orig_daif,
                options(nomem, nostack, preserves_flags),
            );
        }

        let tramp_phys = core::ptr::addr_of!(__chaos_bbm_replace_entry) as u64;
        let tramp_page = tramp_phys & !(PAGE_4K - 1);
        let entry_phys = entry_ptr as u64;
        let entry_page = entry_phys & !(PAGE_4K - 1);

        // Zero and populate the 7-page TTBR1 tables for ONLY the trampoline page
        // (Normal WB-WA ISH executable) and the target PT page (Normal WB-WA ISH RW).
        unsafe {
            let tbl_base = core::ptr::addr_of_mut!(TTBR1_TABLES.0) as *mut u8;
            core::ptr::write_bytes(tbl_base, 0, 7 * PAGE_SIZE);
            ttbr1_map_4k(tramp_page, ATTR_NORMAL_WB, 0);
            if entry_page != tramp_page {
                ttbr1_map_4k(entry_page, ATTR_NORMAL_WB | DESC_PXN, 1);
            }
            asm!("dsb ishst", options(nostack, preserves_flags));
        }

        let ttbr1_l0 = unsafe { core::ptr::addr_of!(TTBR1_TABLES.0[0]) } as u64;
        let hi_tramp = HI_VA_BASE | tramp_phys;
        let hi_entry = HI_VA_BASE | entry_phys;

        let orig_tcr: u64;
        unsafe {
            asm!(
                "mrs {tcr}, tcr_el1",
                tcr = out(reg) orig_tcr,
                options(nomem, nostack, preserves_flags),
            );
            let enable_tcr = (orig_tcr & !TCR_TTBR1_MASK) | TCR_TTBR1_ENABLE;
            asm!(
                "msr ttbr1_el1, {ttbr1}",
                "msr tcr_el1, {tcr}",
                "isb",
                "tlbi vmalle1is",
                "dsb ish",
                "isb",
                ttbr1 = in(reg) ttbr1_l0,
                tcr = in(reg) enable_tcr,
                options(nostack, preserves_flags),
            );

            // Execute zero-stack BBM in TTBR1 high VA; returns to low VA once new_desc is live.
            asm!(
                "blr x2",
                in("x0") hi_entry,
                in("x1") new_desc,
                in("x2") hi_tramp,
                out("x30") _,
                options(nostack, preserves_flags),
            );

            // Disable TTBR1 again (EPD1=1) and flush TLBs.
            asm!(
                "msr tcr_el1, {orig_tcr}",
                "msr ttbr1_el1, xzr",
                "isb",
                "tlbi vmalle1is",
                "dsb ish",
                "isb",
                orig_tcr = in(reg) orig_tcr,
                options(nostack, preserves_flags),
            );

            asm!(
                "msr daif, {daif}",
                "isb",
                daif = in(reg) orig_daif,
                options(nomem, nostack, preserves_flags),
            );
        }

        BBM_LOCK.store(false, Ordering::Release);
    }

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
                    // Already mapped as a 1 GiB block: reject attribute mismatch
                    // (e.g. Device MMIO requested inside Normal WB DRAM).
                    if (l1e & ATTR_IDX_MASK) != (leaf_attr & ATTR_IDX_MASK) {
                        ok = false;
                        break;
                    }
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
                } else if (l2e & DESC_TABLE) == 0 {
                    if (l2e & ATTR_IDX_MASK) != (leaf_attr & ATTR_IDX_MASK) {
                        ok = false;
                        break;
                    }
                } else {
                    // Existing L3 4 KiB page table: populate any unmapped 4 KiB PTEs and
                    // reject any existing PTE with a mismatched MAIR attribute index.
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
                        } else if (pte & ATTR_IDX_MASK) != (leaf_attr & ATTR_IDX_MASK) {
                            ok = false;
                            break;
                        }
                        p4k = p4k.saturating_add(PAGE_4K);
                    }
                    if !ok {
                        break;
                    }
                }
            }

            addr = addr.saturating_add(PAGE_2M);
        }

        if modified {
            tlbi_vmalle1is();
        }

        ok
    }

    #[inline(always)]
    fn tlbi_vmalle1is() {
        unsafe {
            asm!(
                "dsb ishst",
                "tlbi vmalle1is",
                "dsb ish",
                "isb",
                options(nostack, preserves_flags),
            );
        }
    }

    #[inline(always)]
    fn dcache_line_size() -> usize {
        let ctr: u64;
        unsafe {
            asm!(
                "mrs {ctr}, ctr_el0",
                ctr = out(reg) ctr,
                options(nomem, nostack, preserves_flags),
            );
        }
        let shift = ((ctr >> 16) & 0xF) as u32;
        (4usize << shift).max(16)
    }

    unsafe fn dcache_civac_range(start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let line = dcache_line_size() as u64;
        let end = start.saturating_add(len);
        let mut addr = start & !(line - 1);
        unsafe {
            asm!("dsb sy", options(nostack, preserves_flags));
        }
        while addr < end {
            unsafe {
                asm!(
                    "dc civac, {addr}",
                    addr = in(reg) addr,
                    options(nostack, preserves_flags),
                );
            }
            addr = match addr.checked_add(line) {
                Some(next) => next,
                None => break,
            };
        }
        unsafe {
            asm!("dsb sy", options(nostack, preserves_flags));
        }
    }

    /// Return `true` when `[range_start, range_end)` overlaps active kernel code/data/boot
    /// stacks, current PC, current SP, `PT_POOL`, or active `TTBR0_EL1` page tables.
    ///
    /// Live block splits covering any of these ranges are refused cleanly so strict
    /// ARMv8.0 `BBM=0` invalidation can never unmap the executing core's code, stack,
    /// or page tables.
    fn overlaps_active_execution_or_pt(range_start: u64, range_end: u64) -> bool {
        let overlaps = |a_start: u64, a_end: u64| a_start < range_end && a_end > range_start;

        // 1. Linked kernel image [_start, __chaos_kernel_end) (covers .text, .rodata,
        //    .data, .aarch64_boot stacks + boot page tables, and .bss incl. PT_POOL).
        #[cfg(target_os = "none")]
        {
            unsafe extern "C" {
                static _start: u8;
                static __chaos_kernel_end: u8;
            }
            let k_start = core::ptr::addr_of!(_start) as u64 & !(PAGE_4K - 1);
            let k_end = (core::ptr::addr_of!(__chaos_kernel_end) as u64)
                .saturating_add(PAGE_4K - 1)
                & !(PAGE_4K - 1);
            if overlaps(k_start, k_end) {
                return true;
            }
        }

        // 2. Current PC page and current SP +/- 64 KiB guard window.
        let (pc, sp): (u64, u64);
        unsafe {
            asm!(
                "adr {pc}, .",
                "mov {sp}, sp",
                pc = out(reg) pc,
                sp = out(reg) sp,
                options(nomem, nostack, preserves_flags),
            );
        }
        let pc_page = pc & !(PAGE_4K - 1);
        if overlaps(pc_page, pc_page.saturating_add(PAGE_4K)) {
            return true;
        }
        let sp_lo = sp.saturating_sub(64 * 1024) & !(PAGE_4K - 1);
        let sp_hi = sp.saturating_add(64 * 1024 + PAGE_4K - 1) & !(PAGE_4K - 1);
        if overlaps(sp_lo, sp_hi) {
            return true;
        }

        // 3. Active TTBR0_EL1 L0 page and PT_POOL allocation pages.
        let ttbr0_page = crate::arch::ttbr0_el1() & ADDR_MASK;
        if ttbr0_page != 0 && overlaps(ttbr0_page, ttbr0_page.saturating_add(PAGE_4K)) {
            return true;
        }
        let pool_start = unsafe { core::ptr::addr_of!(PT_POOL.0) } as u64;
        let pool_end = pool_start.saturating_add((PT_POOL_PAGES * PAGE_SIZE) as u64);
        overlaps(pool_start, pool_end)
    }

    /// Split a live 1 GiB L1 block descriptor into 512 identical 2 MiB L2 block descriptors
    /// via strict ARMv8.0 `BBM=0` Break-Before-Make. Refuses if the 1 GiB block covers
    /// active kernel PC, SP, or page tables.
    unsafe fn split_1g_block_to_l2(l1_entry_ptr: *mut u64, l1e: u64, block_base: u64) -> Option<u64> {
        if overlaps_active_execution_or_pt(block_base, block_base.saturating_add(PAGE_1G)) {
            return None;
        }
        let new_l2 = unsafe { alloc_pt_page() }?;
        let l2 = new_l2 as *mut u64;
        let orig_attr = l1e & !ADDR_MASK & !DESC_TABLE;
        for i in 0..512usize {
            let pa = block_base + (i as u64) * PAGE_2M;
            unsafe {
                core::ptr::write_volatile(l2.add(i), pa | orig_attr);
            }
        }
        unsafe {
            asm!("dsb ishst", options(nostack, preserves_flags));
            bbm_replace_ttbr0_entry(l1_entry_ptr, new_l2 | DESC_VALID | DESC_TABLE);
        }
        Some(new_l2)
    }

    /// Split a live 2 MiB L2 block descriptor into 512 identical 4 KiB L3 page descriptors
    /// via strict ARMv8.0 `BBM=0` Break-Before-Make. Refuses if the 2 MiB block covers
    /// active kernel PC, SP, or page tables.
    unsafe fn split_2m_block_to_l3(l2_entry_ptr: *mut u64, l2e: u64, block_base: u64) -> Option<u64> {
        if overlaps_active_execution_or_pt(block_base, block_base.saturating_add(PAGE_2M)) {
            return None;
        }
        let new_l3 = unsafe { alloc_pt_page() }?;
        let l3 = new_l3 as *mut u64;
        let orig_attr = (l2e & !ADDR_MASK & !DESC_TABLE) | DESC_TABLE;
        for i in 0..512usize {
            let pa = block_base + (i as u64) * PAGE_4K;
            unsafe {
                core::ptr::write_volatile(l3.add(i), pa | orig_attr);
            }
        }
        unsafe {
            asm!("dsb ishst", options(nostack, preserves_flags));
            bbm_replace_ttbr0_entry(l2_entry_ptr, new_l3 | DESC_VALID | DESC_TABLE);
        }
        Some(new_l3)
    }

    /// Update a leaf (2 MiB block or 4 KiB page) to `new_desc` (`ATTR_NORMAL_NC`) using
    /// Break-Before-Make (`dsb ishst; tlbi vmalle1is; dsb ish; isb`) and PoC D-cache
    /// clean+invalidate so no stale WB-WA cache lines remain aliased.
    unsafe fn write_nc_leaf_bbm(
        entry_ptr: *mut u64,
        new_desc: u64,
        phys_base: u64,
        span_bytes: u64,
    ) -> bool {
        if overlaps_active_execution_or_pt(phys_base, phys_base.saturating_add(span_bytes)) {
            return false;
        }
        let cur = unsafe { core::ptr::read_volatile(entry_ptr) };
        if cur == new_desc {
            return true;
        }
        if (cur & DESC_VALID) != 0 {
            unsafe {
                dcache_civac_range(phys_base, span_bytes);
                core::ptr::write_volatile(entry_ptr, 0);
            }
            tlbi_vmalle1is();
        }
        unsafe {
            core::ptr::write_volatile(entry_ptr, new_desc);
        }
        tlbi_vmalle1is();
        unsafe {
            dcache_civac_range(phys_base, span_bytes);
        }
        true
    }

    /// Map or remap `[phys_base, phys_base + len)` as Normal Non-Cacheable (`MAIR` Attr2 = `0x44`),
    /// splitting existing 1 GiB (`L1`) and 2 MiB (`L2`) block descriptors into 2 MiB / 4 KiB
    /// leaves and updating leaf attributes via Break-Before-Make.
    unsafe fn remap_range_nc(phys_base: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let start = phys_base & !(PAGE_4K - 1);
        let Some(end_raw) = phys_base.checked_add(len) else {
            return false;
        };
        let Some(end_aligned) = end_raw.checked_add(PAGE_4K - 1) else {
            return false;
        };
        let end = end_aligned & !(PAGE_4K - 1);
        if end > MAX_VA_48BIT || end <= start {
            return false;
        }

        let ttbr0 = crate::arch::ttbr0_el1();
        let l0 = (ttbr0 & ADDR_MASK) as *mut u64;
        if l0.is_null() {
            return false;
        }

        let mut addr = start;
        while addr < end {
            let l0_idx = ((addr >> 39) & 0x1FF) as usize;
            let l1_idx = ((addr >> 30) & 0x1FF) as usize;
            let l2_idx = ((addr >> 21) & 0x1FF) as usize;

            let l1_phys = unsafe {
                let l0e = core::ptr::read_volatile(l0.add(l0_idx));
                if (l0e & DESC_VALID) == 0 {
                    let Some(new_l1) = alloc_pt_page() else {
                        return false;
                    };
                    core::ptr::write_volatile(l0.add(l0_idx), new_l1 | DESC_VALID | DESC_TABLE);
                    tlbi_vmalle1is();
                    new_l1
                } else {
                    l0e & ADDR_MASK
                }
            };

            let l1 = l1_phys as *mut u64;
            let l2_phys = unsafe {
                let l1e = core::ptr::read_volatile(l1.add(l1_idx));
                if (l1e & DESC_VALID) == 0 {
                    let Some(new_l2) = alloc_pt_page() else {
                        return false;
                    };
                    core::ptr::write_volatile(l1.add(l1_idx), new_l2 | DESC_VALID | DESC_TABLE);
                    tlbi_vmalle1is();
                    new_l2
                } else if (l1e & DESC_TABLE) == 0 {
                    let block_base = addr & !(PAGE_1G - 1);
                    let Some(new_l2) = split_1g_block_to_l2(l1.add(l1_idx), l1e, block_base) else {
                        return false;
                    };
                    new_l2
                } else {
                    l1e & ADDR_MASK
                }
            };

            let l2 = l2_phys as *mut u64;
            let l2e = unsafe { core::ptr::read_volatile(l2.add(l2_idx)) };
            let aligned_2m = (addr & (PAGE_2M - 1)) == 0 && end.saturating_sub(addr) >= PAGE_2M;

            if aligned_2m && ((l2e & DESC_VALID) == 0 || (l2e & DESC_TABLE) == 0) {
                if !unsafe {
                    write_nc_leaf_bbm(
                        l2.add(l2_idx),
                        addr | ATTR_NORMAL_NC | DESC_VALID,
                        addr,
                        PAGE_2M,
                    )
                } {
                    return false;
                }
                addr = addr.saturating_add(PAGE_2M);
                continue;
            }

            let l3_phys = unsafe {
                if (l2e & DESC_VALID) == 0 {
                    let Some(new_l3) = alloc_pt_page() else {
                        return false;
                    };
                    core::ptr::write_volatile(l2.add(l2_idx), new_l3 | DESC_VALID | DESC_TABLE);
                    tlbi_vmalle1is();
                    new_l3
                } else if (l2e & DESC_TABLE) == 0 {
                    let block_base = addr & !(PAGE_2M - 1);
                    let Some(new_l3) = split_2m_block_to_l3(l2.add(l2_idx), l2e, block_base) else {
                        return false;
                    };
                    new_l3
                } else {
                    l2e & ADDR_MASK
                }
            };

            let l3 = l3_phys as *mut u64;
            let block_2m_end = (addr & !(PAGE_2M - 1)).saturating_add(PAGE_2M);
            let l3_end = end.min(block_2m_end);
            let mut p4k = addr;
            while p4k < l3_end {
                let l3_idx = ((p4k >> 12) & 0x1FF) as usize;
                if !unsafe {
                    write_nc_leaf_bbm(
                        l3.add(l3_idx),
                        p4k | ATTR_NORMAL_NC | DESC_VALID | DESC_TABLE,
                        p4k,
                        PAGE_4K,
                    )
                } {
                    return false;
                }
                p4k = p4k.saturating_add(PAGE_4K);
            }
            addr = l3_end;
        }

        true
    }

    pub unsafe fn ensure_identity_mapped(base: u64, len: u64) -> bool {
        unsafe { ensure_mapped_with_attr(base, len, ATTR_NORMAL_WB) }
    }

    pub unsafe fn ensure_identity_mapped_mmio(phys_base: u64, len: u64) -> bool {
        unsafe { ensure_mapped_with_attr(phys_base, len, ATTR_DEVICE_NGNRNE) }
    }

    #[allow(dead_code)]
    pub unsafe fn ensure_identity_mapped_nc(phys_base: u64, len: u64) -> bool {
        unsafe { remap_range_nc(phys_base, len) }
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
