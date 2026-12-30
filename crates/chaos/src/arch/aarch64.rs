//! Low-level AArch64 EL1/EL2 boot trampoline, system register accessors,
//! Generic Timer control, and PSCI (`SYSTEM_OFF`, `CPU_ON`).

use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

/// PSCI 0.2 `CPU_OFF` function ID (SMC32/HVC32).
pub const PSCI_0_2_FN_CPU_OFF: u32 = 0x8400_0002;
/// PSCI 0.2 `SYSTEM_OFF` function ID (SMC32/HVC32).
pub const PSCI_0_2_FN_SYSTEM_OFF: u32 = 0x8400_0008;
/// PSCI 0.2 `CPU_ON` function ID (SMC64/HVC64).
pub const PSCI_0_2_FN64_CPU_ON: u64 = 0xC400_0003;
/// PSCI 0.2 `AFFINITY_INFO` function ID (SMC64/HVC64).
pub const PSCI_0_2_FN64_AFFINITY_INFO: u64 = 0xC400_0004;

/// PSCI `AFFINITY_INFO` return: target core is powered ON.
pub const PSCI_AFFINITY_ON: i64 = 0;
/// PSCI `AFFINITY_INFO` return: target core is powered OFF.
pub const PSCI_AFFINITY_OFF: i64 = 1;
/// PSCI `AFFINITY_INFO` return: target core is transitioning ON.
pub const PSCI_AFFINITY_ON_PENDING: i64 = 2;
/// PSCI error: request denied (e.g. shared secondary boot stack still owned by an online core).
pub const PSCI_DENIED: i64 = -3;

/// Rust callback invoked on a secondary AArch64 CPU after EL1/MMU/stack/`VBAR_EL1` setup.
///
/// Arguments: `(context_id, mpidr_affinity)` where `mpidr_affinity` is
/// `MPIDR_EL1 & 0x0000_00FF_00FF_FFFF` (matching [`mpidr_affinity`] and PSCI `target_mpidr`).
/// Returning from the callback automatically powers down the secondary CPU via PSCI `CPU_OFF`.
pub type SecondaryEntryFn = fn(u64, u64);

/// Maximum number of per-CPU secondary boot stacks in `.aarch64_boot` (covering RK3588's 8 cores).
const MAX_SECONDARY_SLOTS: usize = 8;

static SECONDARY_CALLBACK: AtomicUsize = AtomicUsize::new(0);
/// Bitmask of secondary stack slots (`1 << slot`) currently owned by an online core.
static SECONDARY_SLOT_BUSY: AtomicU8 = AtomicU8::new(0);
static SECONDARY_GIC_FAILED: AtomicBool = AtomicBool::new(false);

/// Map an `MPIDR_EL1` affinity (`Aff3[39:32] | Aff2..Aff0[23:0]`) to a compact
/// secondary stack slot `0..MAX_SECONDARY_SLOTS` handling both `MT=0` (QEMU `virt`
/// `Aff0 = 0..7`) and `MT=1` (RK3588 `Aff0 = 0, Aff1 = 0..7`).
#[inline]
const fn target_mpidr_to_slot(target_mpidr: u64) -> Option<usize> {
    let aff0 = (target_mpidr & 0xFF) as usize;
    let aff1 = ((target_mpidr >> 8) & 0xFF) as usize;
    let aff2 = ((target_mpidr >> 16) & 0xFF) as usize;
    let aff3 = ((target_mpidr >> 32) & 0xFF) as usize;
    if aff2 != 0 || aff3 != 0 {
        return None;
    }
    let slot = if aff0 == 0 && aff1 != 0 {
        // MT=1 RK3588 topology: cores numbered in Aff1 (0x000, 0x100, ..., 0x700).
        aff1
    } else {
        aff0 + (aff1 << 2)
    };
    if slot < MAX_SECONDARY_SLOTS {
        Some(slot)
    } else {
        None
    }
}

/// Return `true` if the most recent secondary core failed `gicv3::init_secondary()`.
pub fn secondary_gic_failed() -> bool {
    SECONDARY_GIC_FAILED.load(Ordering::Acquire)
}

/// Register the Rust callback executed by [`secondary_entry_paddr`] on secondary CPUs.
///
/// The built-in `.aarch64_boot` secondary stack (64 KiB) is sized for one active
/// secondary bringup at a time; callers bringing up multiple cores must serialize
/// until each core switches off the boot stack or finishes via PSCI `CPU_OFF`.
pub fn set_secondary_entry(cb: SecondaryEntryFn) {
    SECONDARY_CALLBACK.store(cb as usize, Ordering::Release);
}

/// Return the physical entry address of the AArch64 secondary-core boot trampoline
/// for passing directly to [`psci_cpu_on`].
#[cfg(target_os = "none")]
pub fn secondary_entry_paddr() -> u64 {
    unsafe extern "C" {
        static _aarch64_secondary_start: u8;
    }
    core::ptr::addr_of!(_aarch64_secondary_start) as u64
}

#[cfg(not(target_os = "none"))]
pub fn secondary_entry_paddr() -> u64 {
    0
}

/// `true` => `smc #0` (e.g. QEMU `virt,virtualization=on` or TF-A BL31);
/// `false` => `hvc #0` (e.g. QEMU `virt` default EL1 boot).
static PSCI_USE_SMC: AtomicBool = AtomicBool::new(true);

/// Configure the PSCI conduit used by [`psci_system_off`] and [`psci_cpu_on`].
pub fn set_psci_conduit(use_smc: bool) {
    PSCI_USE_SMC.store(use_smc, Ordering::Release);
}

/// Return `true` when PSCI calls use `smc #0`, `false` for `hvc #0`.
pub fn psci_uses_smc() -> bool {
    PSCI_USE_SMC.load(Ordering::Acquire)
}

/// Clean `[start, start + len)` to the Point of Coherency (`dc cvac` + `dsb sy`).
#[inline]
fn dcache_clean_poc(start: usize, len: usize) {
    if len == 0 {
        return;
    }
    let ctr: u64;
    unsafe {
        asm!(
            "mrs {ctr}, ctr_el0",
            ctr = out(reg) ctr,
            options(nomem, nostack, preserves_flags),
        );
    }
    let line = (4usize << (((ctr >> 16) & 0xF) as u32)).max(16);
    let end = start.saturating_add(len);
    let mut addr = start & !(line - 1);
    unsafe {
        asm!("dsb sy", options(nostack, preserves_flags));
    }
    while addr < end {
        unsafe {
            asm!(
                "dc cvac, {addr}",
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

/// Invoke PSCI via SMCCC (`smc #0` or `hvc #0`), clobbering `x1..x3` (return values)
/// and `x4..x17` per Arm SMCCC §§2.6–2.7.
#[inline]
fn psci_call(fn_id: u64, arg0: u64, arg1: u64, arg2: u64) -> i64 {
    let ret: i64;
    if PSCI_USE_SMC.load(Ordering::Acquire) {
        unsafe {
            asm!(
                "smc #0",
                inout("x0") fn_id => ret,
                inout("x1") arg0 => _,
                inout("x2") arg1 => _,
                inout("x3") arg2 => _,
                lateout("x4") _,
                lateout("x5") _,
                lateout("x6") _,
                lateout("x7") _,
                lateout("x8") _,
                lateout("x9") _,
                lateout("x10") _,
                lateout("x11") _,
                lateout("x12") _,
                lateout("x13") _,
                lateout("x14") _,
                lateout("x15") _,
                lateout("x16") _,
                lateout("x17") _,
                options(nostack),
            );
        }
    } else {
        unsafe {
            asm!(
                "hvc #0",
                inout("x0") fn_id => ret,
                inout("x1") arg0 => _,
                inout("x2") arg1 => _,
                inout("x3") arg2 => _,
                lateout("x4") _,
                lateout("x5") _,
                lateout("x6") _,
                lateout("x7") _,
                lateout("x8") _,
                lateout("x9") _,
                lateout("x10") _,
                lateout("x11") _,
                lateout("x12") _,
                lateout("x13") _,
                lateout("x14") _,
                lateout("x15") _,
                lateout("x16") _,
                lateout("x17") _,
                options(nostack),
            );
        }
    }
    ret
}

/// Query the power state of `target_mpidr` via PSCI `AFFINITY_INFO` (`0xC400_0004`).
///
/// Returns `0` (`ON`), `1` (`OFF`), `2` (`ON_PENDING`), or a negative PSCI error code.
/// When `lowest_affinity_level == 0` returns `OFF` (`1`), releases the target CPU's
/// per-CPU secondary stack slot bit in `SECONDARY_SLOT_BUSY`.
pub fn psci_affinity_info(target_mpidr: u64, lowest_affinity_level: u64) -> i64 {
    let rc = psci_call(
        PSCI_0_2_FN64_AFFINITY_INFO,
        target_mpidr,
        lowest_affinity_level,
        0,
    );
    if lowest_affinity_level == 0
        && rc == PSCI_AFFINITY_OFF
        && let Some(slot) = target_mpidr_to_slot(target_mpidr)
    {
        SECONDARY_SLOT_BUSY.fetch_and(!(1u8 << slot), Ordering::Release);
    }
    rc
}

/// Power on a secondary CPU core via PSCI `CPU_ON` (`0xC400_0003`).
///
/// When `entry_paddr == secondary_entry_paddr()`, reserves the target core's dedicated
/// 64 KiB (+ 4 KiB guard) per-CPU stack slot in `.aarch64_boot` via `SECONDARY_SLOT_BUSY`
/// (released only after `psci_affinity_info(target_mpidr, 0) == 1` confirms `PSCI_CPU_OFF`)
/// and cleans secondary launch statics + boot page tables to PoC before issuing `CPU_ON`.
///
/// Returns `0` (`PSCI_SUCCESS`) on success or a negative PSCI error code (`PSCI_DENIED = -3`
/// if the target core's slot is out of range or still owned by an online core).
pub fn psci_cpu_on(target_mpidr: u64, entry_paddr: u64, context_id: u64) -> i64 {
    let uses_shared_trampoline = entry_paddr != 0 && entry_paddr == secondary_entry_paddr();
    let slot_bit = if uses_shared_trampoline {
        let Some(slot) = target_mpidr_to_slot(target_mpidr) else {
            return PSCI_DENIED;
        };
        let bit = 1u8 << slot;
        if (SECONDARY_SLOT_BUSY.fetch_or(bit, Ordering::AcqRel) & bit) != 0
            && psci_call(PSCI_0_2_FN64_AFFINITY_INFO, target_mpidr, 0, 0) != PSCI_AFFINITY_OFF
        {
            return PSCI_DENIED;
        }
        SECONDARY_GIC_FAILED.store(false, Ordering::Release);
        bit
    } else {
        0
    };

    // Clean secondary launch statics (and boot page tables / VBAR pointer) to PoC so
    // a newly powered core starting with MMU/D-cache off observes consistent state.
    dcache_clean_poc(
        core::ptr::addr_of!(PSCI_USE_SMC) as usize,
        core::mem::size_of::<AtomicBool>(),
    );
    dcache_clean_poc(
        core::ptr::addr_of!(SECONDARY_CALLBACK) as usize,
        core::mem::size_of::<AtomicUsize>(),
    );
    dcache_clean_poc(
        core::ptr::addr_of!(SECONDARY_SLOT_BUSY) as usize,
        core::mem::size_of::<AtomicU8>(),
    );
    dcache_clean_poc(
        core::ptr::addr_of!(SECONDARY_GIC_FAILED) as usize,
        core::mem::size_of::<AtomicBool>(),
    );
    #[cfg(target_os = "none")]
    {
        unsafe extern "C" {
            static __chaos_secondary_vbar_ptr: u64;
            static __chaos_boot_l0: u8;
        }
        dcache_clean_poc(
            core::ptr::addr_of!(__chaos_secondary_vbar_ptr) as usize,
            core::mem::size_of::<u64>(),
        );
        dcache_clean_poc(core::ptr::addr_of!(__chaos_boot_l0) as usize, 24576);
    }

    let rc = psci_call(PSCI_0_2_FN64_CPU_ON, target_mpidr, entry_paddr, context_id);
    if uses_shared_trampoline && rc != 0 {
        SECONDARY_SLOT_BUSY.fetch_and(!slot_bit, Ordering::Release);
    }
    rc
}

/// Power off the calling CPU core cleanly via PSCI `CPU_OFF` (`0x8400_0002`).
pub fn psci_cpu_off() -> ! {
    unsafe {
        asm!("dsb sy", "isb", options(nostack, preserves_flags));
    }
    let _ = psci_call(PSCI_0_2_FN_CPU_OFF as u64, 0, 0, 0);
    loop {
        unsafe {
            asm!("msr daifset, #0xf", "wfi", options(nomem, nostack));
        }
    }
}

/// Rust secondary-CPU dispatcher invoked by `_aarch64_secondary_start` after
/// EL2->EL1 drop, stack setup, FP/NEON unlock, `VBAR_EL1` install, and MMU enable.
#[cfg(target_os = "none")]
#[unsafe(no_mangle)]
extern "C" fn __chaos_aarch64_secondary_entry(context_id: u64) -> ! {
    #[cfg(feature = "idt")]
    if crate::gicv3::is_initialized() && unsafe { crate::gicv3::init_secondary() }.is_none() {
        SECONDARY_GIC_FAILED.store(true, Ordering::Release);
        psci_cpu_off()
    }
    let mpidr = mpidr_affinity();
    let fn_addr = SECONDARY_CALLBACK.load(Ordering::Acquire);
    if fn_addr != 0 {
        let cb: SecondaryEntryFn = unsafe { core::mem::transmute(fn_addr) };
        cb(context_id, mpidr);
    }
    psci_cpu_off()
}

/// Shut down the machine cleanly via PSCI `SYSTEM_OFF`.
pub fn psci_system_off() -> ! {
    let _ = psci_call(PSCI_0_2_FN_SYSTEM_OFF as u64, 0, 0, 0);
    loop {
        unsafe {
            asm!("msr daifset, #0xf", "wfi", options(nomem, nostack));
        }
    }
}

/// Read the serialized 64-bit virtual counter (`ISB; MRS CNTVCT_EL0`).
#[inline]
pub(super) fn rdtsc_impl() -> u64 {
    let val: u64;
    unsafe {
        asm!(
            "isb",
            "mrs {val}, cntvct_el0",
            val = out(reg) val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val
}

/// Read the architectural generic timer frequency (`CNTFRQ_EL0`) in Hz.
#[inline]
pub fn cntfrq_el0() -> u64 {
    let val: u64;
    unsafe {
        asm!(
            "mrs {val}, cntfrq_el0",
            val = out(reg) val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val
}

/// Arm the EL1 Virtual Timer (`CNTV_CVAL_EL0` + `CNTV_CTL_EL0 = ENABLE | !IMASK`).
#[inline]
pub fn arm_vtimer_cval(cval: u64) {
    unsafe {
        asm!(
            "msr cntv_cval_el0, {cval}",
            "mov x9, #1",
            "msr cntv_ctl_el0, x9",
            "isb",
            cval = in(reg) cval,
            out("x9") _,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Mask and disable the EL1 Virtual Timer (`CNTV_CTL_EL0 = IMASK`).
#[inline]
pub fn disarm_vtimer() {
    unsafe {
        asm!(
            "mov x9, #2",
            "msr cntv_ctl_el0, x9",
            "isb",
            out("x9") _,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Enter race-free low-power `WFI` with IRQs masked, then open a single IRQ
/// window (`daifclr #2; isb; daifset #2; isb`) so the pending GICv3 IRQ runs
/// cleanly on `VBAR_EL1` without any lost-wakeup window.
#[inline]
pub fn wfi_and_service_irq() {
    unsafe {
        asm!(
            "dsb sy",
            "wfi",
            "msr daifclr, #2",
            "isb",
            "msr daifset, #2",
            "isb",
            options(nostack),
        );
    }
}

/// Return the current CPU's MPIDR affinity value (`Aff3[39:32] | Aff2..Aff0[23:0]`).
#[inline]
pub fn mpidr_affinity() -> u64 {
    let val: u64;
    unsafe {
        asm!(
            "mrs {val}, mpidr_el1",
            val = out(reg) val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val & 0x0000_00FF_00FF_FFFF
}

/// Return current exception level (`0..=3`).
#[inline]
pub fn current_el() -> u64 {
    let val: u64;
    unsafe {
        asm!(
            "mrs {val}, CurrentEL",
            val = out(reg) val,
            options(nomem, nostack, preserves_flags),
        );
    }
    (val >> 2) & 0x3
}

/// Read `CPACR_EL1`.
#[inline]
pub fn cpacr_el1() -> u64 {
    let val: u64;
    unsafe {
        asm!(
            "mrs {val}, cpacr_el1",
            val = out(reg) val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val
}

/// Read `SCTLR_EL1`.
#[inline]
pub fn sctlr_el1() -> u64 {
    let val: u64;
    unsafe {
        asm!(
            "mrs {val}, sctlr_el1",
            val = out(reg) val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val
}

/// Read `TTBR0_EL1`.
#[inline]
pub fn ttbr0_el1() -> u64 {
    let val: u64;
    unsafe {
        asm!(
            "mrs {val}, ttbr0_el1",
            val = out(reg) val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val
}

/// Read `ID_AA64MMFR0_EL1`.
#[inline]
pub fn id_aa64mmfr0_el1() -> u64 {
    let val: u64;
    unsafe {
        asm!(
            "mrs {val}, id_aa64mmfr0_el1",
            val = out(reg) val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val
}

/// Return the board DRAM base address provided by the linker script
/// (`0x4000_0000` on QEMU `virt`, `0x0000_0000` on RK3588).
#[cfg(target_os = "none")]
pub fn ram_base_addr() -> u64 {
    unsafe extern "C" {
        static __chaos_ram_base: u8;
    }
    core::ptr::addr_of!(__chaos_ram_base) as u64
}

#[cfg(not(target_os = "none"))]
pub fn ram_base_addr() -> u64 {
    0x4000_0000
}

/// Return the physical address immediately past the end of the linked kernel image.
#[cfg(target_os = "none")]
pub fn kernel_end_addr() -> u64 {
    unsafe extern "C" {
        static __chaos_kernel_end: u8;
    }
    core::ptr::addr_of!(__chaos_kernel_end) as u64
}

#[cfg(not(target_os = "none"))]
pub fn kernel_end_addr() -> u64 {
    0x4100_0000
}

// Bare-metal AArch64 ARM64 Linux `Image` header + EL2->EL1 drop + early identity MMU trampoline.
// Links cleanly with both `aarch64-virt.ld` (RAM @ 0x4000_0000) and `aarch64-rk3588.ld` (RAM @ 0x0).
#[cfg(target_os = "none")]
core::arch::global_asm!(
    r#"
.section .text.boot, "ax"
.globl _start
_start:
    /* Standard 64-byte ARM64 Linux `Image` header:
       code0       = b _aarch64_start
       code1       = 0
       text_offset = __chaos_text_offset (0x20_0000 on virt, 0x40_0000 on RK3588)
       image_size  = __chaos_kernel_end - _start
       flags       = 0x02 (LE, 4 KiB pages, bit 3 = 0 fixed RAM_BASE + text_offset)
       magic       = 0x644d5241 ("ARM\x64") at +0x38 */
    b       _aarch64_start
    .word   0
    .quad   __chaos_text_offset
    .quad   __chaos_kernel_end - _start
    .quad   0x0000000000000002
    .quad   0
    .quad   0
    .quad   0
    .word   0x644d5241
    .word   0

.globl _aarch64_start
_aarch64_start:
    /* Mask D, A, I, F immediately. */
    msr     daifset, #0xf

    /* Preserve DTB physical address passed in x0. */
    mov     x19, x0

    /* Park any secondary CPU if entered outside PSCI.
       Mask full MPIDR affinity (Aff3[39:32] | Aff2..Aff0[23:0]), NOT just Aff0,
       because MT=1 silicon such as RK3588 places core indices in Aff1 (0x000, 0x100, ...). */
    mrs     x1, mpidr_el1
    movz    x2, #0xffff
    movk    x2, #0x00ff, lsl #16
    movk    x2, #0x00ff, lsl #32
    and     x1, x1, x2
    cbnz    x1, .Lpark

    /* Record initial exception level (2 = EL2, 1 = EL1) in x20. */
    mrs     x20, CurrentEL
    lsr     x20, x20, #2
    and     x20, x20, #3
    cmp     x20, #2
    b.ne    .Lel1_entry

    /* Configure EL2 -> EL1h drop (AArch64 EL1, timers open, FP/NEON untrapped, TSC=0 for SMC PSCI). */
    mov     x1, #(1 << 31)          /* HCR_EL2.RW = 1, TSC = 0 */
    msr     hcr_el2, x1

    mrs     x1, cnthctl_el2
    orr     x1, x1, #0x3            /* EL1PCTEN | EL1PCEN */
    msr     cnthctl_el2, x1
    msr     cntvoff_el2, xzr

    mov     x1, #0x33ff             /* CPTR_EL2 RES1 bits, TFP = 0 */
    msr     cptr_el2, x1

    /* If GICv3 CPU system-register interface is implemented (ID_AA64PFR0_EL1.GIC != 0),
       enable EL1 access via ICC_SRE_EL2 (Enable | SRE) and clear ICH_HCR_EL2. */
    mrs     x1, id_aa64pfr0_el1
    ubfx    x1, x1, #24, #4
    cbz     x1, .Lskip_icc_el2
    mrs     x1, S3_4_C12_C9_5       /* ICC_SRE_EL2 */
    orr     x1, x1, #0x1            /* SRE (bit 0) */
    orr     x1, x1, #0x8            /* Enable (bit 3) */
    msr     S3_4_C12_C9_5, x1
    isb
    msr     S3_4_C12_C11_0, xzr     /* ICH_HCR_EL2 = 0 */
.Lskip_icc_el2:

    msr     vttbr_el2, xzr

    /* Clean EL1 SCTLR_EL1 RES1 state (MMU/caches off, LE). */
    movz    x1, #0x0800
    movk    x1, #0x30d0, lsl #16
    msr     sctlr_el1, x1

    mov     x1, #0x3c5              /* DAIF masked, M[3:0] = EL1h (SP_EL1) */
    msr     spsr_el2, x1
    adr     x1, .Lel1_entry
    msr     elr_el2, x1
    isb
    eret

.Lel1_entry:
    /* Select SP_EL1 and load 16-byte aligned 256 KiB boot stack (outside .bss). */
    msr     spsel, #1
    adrp    x0, __chaos_boot_stack_top
    add     x0, x0, :lo12:__chaos_boot_stack_top
    mov     sp, x0

    /* Unlock FP/NEON at EL1/EL0 (CPACR_EL1.FPEN = 0b11) before any Rust code runs. */
    mov     x0, #(3 << 20)
    msr     cpacr_el1, x0
    isb

    /* Zero .bss [__chaos_bss_start, __chaos_bss_end) (4 KiB aligned). */
    adrp    x0, __chaos_bss_start
    add     x0, x0, :lo12:__chaos_bss_start
    adrp    x1, __chaos_bss_end
    add     x1, x1, :lo12:__chaos_bss_end
.Lbss_loop:
    cmp     x0, x1
    b.hs    .Lbss_done
    stp     xzr, xzr, [x0], #16
    b       .Lbss_loop
.Lbss_done:

    /* Zero early boot page tables (L0 + L1_lo + L2_ram0..2 + L2_hi = 24 KiB). */
    adrp    x0, __chaos_boot_l0
    add     x0, x0, :lo12:__chaos_boot_l0
    add     x1, x0, #24576
.Lpt_zero:
    cmp     x0, x1
    b.hs    .Lpt_zero_done
    stp     xzr, xzr, [x0], #16
    b       .Lpt_zero
.Lpt_zero_done:

    adrp    x0, __chaos_boot_l0
    add     x0, x0, :lo12:__chaos_boot_l0
    adrp    x1, __chaos_boot_l1_lo
    add     x1, x1, :lo12:__chaos_boot_l1_lo

    /* L0[0] -> __chaos_boot_l1_lo (Table descriptor: | 0x3) */
    orr     x2, x1, #0x3
    str     x2, [x0, #0]

    /* Device-nGnRnE block flags in x3: 0x0060_0000_0000_0405 (UXN|PXN|AF|Attr1|Block) */
    movz    x3, #0x0405
    movk    x3, #0x0060, lsl #48

    /* Normal WB-WA ISH block flags in x4: 0x0040_0000_0000_0701 (UXN|AF|ISH|Attr0|Block) */
    movz    x4, #0x0701
    movk    x4, #0x0040, lsl #48

    /* Branch on linker-provided __chaos_ram_base:
       - 0x0000_0000 => RK3588 map (0..3.75 GiB shattered into 2 MiB Normal blocks,
                        0xF000_0000..0xFFFF_FFFF Device MMIO hole)
       - non-zero    => QEMU virt map (L1[0] Device, L1[1] shattered into 512x 2 MiB Normal blocks
                        prior to MMU enable, L1[256] highmem ECAM Device) */
    ldr     x6, .Lram_base_lit
    cbz     x6, .Lmap_rk3588

    /* QEMU virt early map: shatter 0x4000_0000..0x7FFF_FFFF RAM into 512 x 2 MiB blocks
       before enabling SCTLR_EL1.M so DMA NC splits never touch a 1 GiB block covering kernel. */
    str     x3, [x1, #0]            /* L1_lo[0] = 0x0000_0000 Device */
    adrp    x7, __chaos_boot_l2_ram0
    add     x7, x7, :lo12:__chaos_boot_l2_ram0
    orr     x2, x7, #0x3
    str     x2, [x1, #8]            /* L1_lo[1] -> __chaos_boot_l2_ram0 (512 x 2 MiB RAM) */
    movz    x8, #0x4000, lsl #16
    mov     x9, #0
.Lvirt_l2_ram:
    orr     x5, x8, x4
    str     x5, [x7, x9, lsl #3]
    add     x8, x8, #0x00200000
    add     x9, x9, #1
    cmp     x9, #512
    b.lo    .Lvirt_l2_ram

    mov     x5, x3
    movk    x5, #0x0040, lsl #32
    str     x5, [x1, #2048]         /* L1_lo[256] = 0x40_0000_0000 highmem ECAM Device */
    b       .Lmap_done

.Lmap_rk3588:
    /* Shatter ALL 0..4 GiB into 2 MiB blocks across contiguous L2_ram0..2 + L2_hi before MMU on:
       L1_lo[0..3] -> L2_ram0, L2_ram1, L2_ram2, L2_hi (4 contiguous 4 KiB tables = 2048 entries). */
    adrp    x7, __chaos_boot_l2_ram0
    add     x7, x7, :lo12:__chaos_boot_l2_ram0
    orr     x2, x7, #0x3
    str     x2, [x1, #0]
    add     x2, x7, #4096
    orr     x2, x2, #0x3
    str     x2, [x1, #8]
    add     x2, x7, #8192
    orr     x2, x2, #0x3
    str     x2, [x1, #16]
    add     x2, x7, #12288
    orr     x2, x2, #0x3
    str     x2, [x1, #24]

    /* Populate entries 0..1920 (0x0000_0000..0xEFFF_FFFF) as Normal WB-WA ISH 2 MiB blocks. */
    mov     x8, #0
    mov     x9, #0
.Lrk_l2_ram:
    orr     x5, x8, x4
    str     x5, [x7, x9, lsl #3]
    add     x8, x8, #0x00200000
    add     x9, x9, #1
    cmp     x9, #1920
    b.lo    .Lrk_l2_ram

    /* Populate entries 1920..2048 (0xF000_0000..0xFFFF_FFFF) as Device-nGnRnE (RK3588 MMIO hole). */
.Lrk_l2_mmio:
    orr     x5, x8, x3
    str     x5, [x7, x9, lsl #3]
    add     x8, x8, #0x00200000
    add     x9, x9, #1
    cmp     x9, #2048
    b.lo    .Lrk_l2_mmio

.Lmap_done:
    /* Invalidate any stale D-cache lines covering the freshly written early boot page tables
       (__chaos_boot_l0..+24 KiB) before enabling cacheable page-table walks (SCTLR_EL1 C/M). */
    dsb     sy
    mrs     x2, ctr_el0
    ubfx    x2, x2, #16, #4
    mov     x3, #4
    lsl     x3, x3, x2              /* x3 = DminLine bytes */
    mov     x4, x0                  /* x0 = __chaos_boot_l0 */
    add     x5, x0, #24576
.Lpt_ivac:
    dc      ivac, x4
    add     x4, x4, x3
    cmp     x4, x5
    b.lo    .Lpt_ivac
    dsb     sy
    isb

    /* MAIR_EL1: Attr0 = 0xFF (Normal WB-WA), Attr1 = 0x00 (Device-nGnRnE), Attr2 = 0x44 (Normal NC). */
    movz    x2, #0x00ff
    movk    x2, #0x0044, lsl #16
    msr     mair_el1, x2

    /* TCR_EL1: T0SZ=16 (48-bit VA), IRGN0=01, ORGN0=01, SH0=11, TG0=00 (4K), EPD1=1 (bit 23),
       IPS = min(ID_AA64MMFR0_EL1.PARange, 5). */
    mrs     x2, id_aa64mmfr0_el1
    and     x2, x2, #0xf
    cmp     x2, #5
    b.ls    1f
    mov     x2, #5
1:
    lsl     x2, x2, #32
    movz    x3, #0x3510
    movk    x3, #0x0080, lsl #16    /* EPD1 = 1, SH0 = ISH, ORGN0/IRGN0 = WB-WA, T0SZ = 16 */
    orr     x2, x2, x3
    msr     tcr_el1, x2

    /* Load TTBR0_EL1 = __chaos_boot_l0, invalidate TLBs (ISH) and I-cache before MMU/caches on. */
    msr     ttbr0_el1, x0
    dsb     ish
    isb
    tlbi    vmalle1is
    dsb     ish
    isb
    ic      iallu
    dsb     nsh
    isb

    /* Enable MMU (M=bit 0), D-cache (C=bit 2), I-cache (I=bit 12); clear A (bit 1), WXN (bit 19), EE/E0E. */
    mrs     x2, sctlr_el1
    movz    x3, #0x1005
    orr     x2, x2, x3
    bic     x2, x2, #(1 << 1)
    bic     x2, x2, #(1 << 19)
    bic     x2, x2, #(3 << 24)
    msr     sctlr_el1, x2
    isb

    /* Enter Rust: __chaos_aarch64_main(dtb_paddr: u64, boot_el: u64) -> ! */
    mov     x0, x19
    mov     x1, x20
    bl      __chaos_aarch64_main

.globl _aarch64_secondary_start
_aarch64_secondary_start:
    /* Mask D, A, I, F immediately. */
    msr     daifset, #0xf

    /* Preserve PSCI context_id passed in x0. */
    mov     x19, x0

    /* Drop EL2 -> EL1h if entered at EL2 (identical to primary boot). */
    mrs     x20, CurrentEL
    lsr     x20, x20, #2
    and     x20, x20, #3
    cmp     x20, #2
    b.ne    .Lsec_el1_entry

    mov     x1, #(1 << 31)          /* HCR_EL2.RW = 1, TSC = 0 */
    msr     hcr_el2, x1

    mrs     x1, cnthctl_el2
    orr     x1, x1, #0x3            /* EL1PCTEN | EL1PCEN */
    msr     cnthctl_el2, x1
    msr     cntvoff_el2, xzr

    mov     x1, #0x33ff             /* CPTR_EL2 RES1 bits, TFP = 0 */
    msr     cptr_el2, x1

    mrs     x1, id_aa64pfr0_el1
    ubfx    x1, x1, #24, #4
    cbz     x1, .Lsec_skip_icc_el2
    mrs     x1, S3_4_C12_C9_5       /* ICC_SRE_EL2 */
    orr     x1, x1, #0x1            /* SRE (bit 0) */
    orr     x1, x1, #0x8            /* Enable (bit 3) */
    msr     S3_4_C12_C9_5, x1
    isb
    msr     S3_4_C12_C11_0, xzr     /* ICH_HCR_EL2 = 0 */
.Lsec_skip_icc_el2:

    msr     vttbr_el2, xzr

    movz    x1, #0x0800
    movk    x1, #0x30d0, lsl #16
    msr     sctlr_el1, x1

    mov     x1, #0x3c5              /* DAIF masked, M[3:0] = EL1h (SP_EL1) */
    msr     spsr_el2, x1
    adr     x1, .Lsec_el1_entry
    msr     elr_el2, x1
    isb
    eret

.Lsec_el1_entry:
    /* Select SP_EL1 and compute this CPU's dedicated 64 KiB stack (+ 4 KiB guard)
       indexed by MPIDR: MT=1 (RK3588) uses Aff1; MT=0 (QEMU) uses Aff0 + (Aff1 << 2). */
    msr     spsel, #1
    mrs     x0, mpidr_el1
    ubfx    x1, x0, #8, #8          /* Aff1 */
    tst     x0, #(1 << 24)          /* MPIDR_EL1.MT */
    b.ne    1f
    and     x2, x0, #0xff           /* Aff0 */
    add     x1, x2, x1, lsl #2      /* Aff0 + (Aff1 << 2) */
1:
    cmp     x1, #8
    b.hs    .Lpark
    add     x1, x1, #1
    movz    x2, #0x1000
    movk    x2, #0x0001, lsl #16    /* 0x1_1000 = 4 KiB guard + 64 KiB stack */
    mul     x1, x1, x2
    adrp    x0, __chaos_secondary_stacks_base
    add     x0, x0, :lo12:__chaos_secondary_stacks_base
    add     x0, x0, x1
    mov     sp, x0

    /* Unlock FP/NEON at EL1/EL0 (CPACR_EL1.FPEN = 0b11). */
    mov     x0, #(3 << 20)
    msr     cpacr_el1, x0
    isb

    /* Install VBAR_EL1 when the `idt` vector table is linked into this image. */
    adrp    x1, __chaos_secondary_vbar_ptr
    ldr     x1, [x1, :lo12:__chaos_secondary_vbar_ptr]
    cbz     x1, .Lsec_skip_vbar
    msr     vbar_el1, x1
    isb
.Lsec_skip_vbar:

    /* Configure MAIR_EL1 and TCR_EL1 identically to primary boot. */
    movz    x2, #0x00ff
    movk    x2, #0x0044, lsl #16
    msr     mair_el1, x2

    mrs     x2, id_aa64mmfr0_el1
    and     x2, x2, #0xf
    cmp     x2, #5
    b.ls    1f
    mov     x2, #5
1:
    lsl     x2, x2, #32
    movz    x3, #0x3510
    movk    x3, #0x0080, lsl #16    /* EPD1 = 1, SH0 = ISH, ORGN0/IRGN0 = WB-WA, T0SZ = 16 */
    orr     x2, x2, x3
    msr     tcr_el1, x2

    /* Point TTBR0_EL1 at the shared primary identity page tables, flush TLBs (ISH) and I-cache. */
    adrp    x0, __chaos_boot_l0
    add     x0, x0, :lo12:__chaos_boot_l0
    msr     ttbr0_el1, x0
    dsb     ish
    isb
    tlbi    vmalle1is
    dsb     ish
    isb
    ic      iallu
    dsb     nsh
    isb

    /* Enable MMU (M=bit 0), D-cache (C=bit 2), I-cache (I=bit 12); clear A, WXN, EE/E0E. */
    mrs     x2, sctlr_el1
    movz    x3, #0x1005
    orr     x2, x2, x3
    bic     x2, x2, #(1 << 1)
    bic     x2, x2, #(1 << 19)
    bic     x2, x2, #(3 << 24)
    msr     sctlr_el1, x2
    isb

    /* Enter Rust secondary dispatcher: __chaos_aarch64_secondary_entry(context_id: u64) -> ! */
    mov     x0, x19
    bl      __chaos_aarch64_secondary_entry

.Lpark:
    msr     daifset, #0xf
    wfi
    b       .Lpark

.balign 8
.Lram_base_lit:
    .quad   __chaos_ram_base
"#
);

#[cfg(all(target_os = "none", feature = "idt"))]
core::arch::global_asm!(
    r#"
.section .rodata, "a"
.balign 8
.globl __chaos_secondary_vbar_ptr
__chaos_secondary_vbar_ptr:
    .quad   __chaos_aarch64_vectors
"#
);

#[cfg(all(target_os = "none", not(feature = "idt")))]
core::arch::global_asm!(
    r#"
.section .rodata, "a"
.balign 8
.globl __chaos_secondary_vbar_ptr
__chaos_secondary_vbar_ptr:
    .quad   0
"#
);
