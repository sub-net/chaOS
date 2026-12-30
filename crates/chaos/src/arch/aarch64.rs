//! Low-level AArch64 EL1/EL2 boot trampoline, system register accessors,
//! Generic Timer control, and PSCI (`SYSTEM_OFF`, `CPU_ON`).

use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

/// PSCI 0.2 `SYSTEM_OFF` function ID (SMC32/HVC32).
pub const PSCI_0_2_FN_SYSTEM_OFF: u32 = 0x8400_0008;
/// PSCI 0.2 `CPU_ON` function ID (SMC64/HVC64).
pub const PSCI_0_2_FN64_CPU_ON: u64 = 0xC400_0003;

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

#[inline]
fn psci_call(fn_id: u64, arg0: u64, arg1: u64, arg2: u64) -> i64 {
    let ret: i64;
    if PSCI_USE_SMC.load(Ordering::Acquire) {
        unsafe {
            asm!(
                "smc #0",
                inout("x0") fn_id => ret,
                in("x1") arg0,
                in("x2") arg1,
                in("x3") arg2,
                options(nostack),
            );
        }
    } else {
        unsafe {
            asm!(
                "hvc #0",
                inout("x0") fn_id => ret,
                in("x1") arg0,
                in("x2") arg1,
                in("x3") arg2,
                options(nostack),
            );
        }
    }
    ret
}

/// Power on a secondary CPU core via PSCI `CPU_ON` (`0xC400_0003`).
///
/// Returns `0` (`PSCI_SUCCESS`) on success or a negative PSCI error code.
pub fn psci_cpu_on(target_mpidr: u64, entry_paddr: u64, context_id: u64) -> i64 {
    psci_call(PSCI_0_2_FN64_CPU_ON, target_mpidr, entry_paddr, context_id)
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

    /* Park any secondary CPU if entered outside PSCI. */
    mrs     x1, mpidr_el1
    and     x1, x1, #0xff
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

    /* Zero early boot page tables (L0 + L1_lo + L2_hi = 12 KiB). */
    adrp    x0, __chaos_boot_l0
    add     x0, x0, :lo12:__chaos_boot_l0
    add     x1, x0, #12288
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
       - 0x0000_0000 => RK3588 map (0..3 GiB Normal, 3..3.75 GiB Normal, 0xF000_0000..0xFFFF_FFFF Device MMIO hole)
       - non-zero    => QEMU virt map (L1[0] Device, L1[1] Normal RAM, L1[256] highmem ECAM Device) */
    ldr     x6, .Lram_base_lit
    cbz     x6, .Lmap_rk3588

    /* QEMU virt early map */
    str     x3, [x1, #0]            /* L1_lo[0] = 0x0000_0000 Device */
    mov     x5, x4
    movk    x5, #0x4000, lsl #16
    str     x5, [x1, #8]            /* L1_lo[1] = 0x4000_0000 Normal RAM */
    mov     x5, x3
    movk    x5, #0x0040, lsl #32
    str     x5, [x1, #2048]         /* L1_lo[256] = 0x40_0000_0000 highmem ECAM Device */
    b       .Lmap_done

.Lmap_rk3588:
    /* L1_lo[0..2] = 0..3 GiB Normal WB-WA ISH */
    str     x4, [x1, #0]            /* 0x0000_0000 */
    mov     x5, x4
    movk    x5, #0x4000, lsl #16
    str     x5, [x1, #8]            /* 0x4000_0000 */
    mov     x5, x4
    movk    x5, #0x8000, lsl #16
    str     x5, [x1, #16]           /* 0x8000_0000 */

    /* L1_lo[3] (0xC000_0000..0xFFFF_FFFF) -> __chaos_boot_l2_hi (512 x 2 MiB blocks) */
    adrp    x7, __chaos_boot_l2_hi
    add     x7, x7, :lo12:__chaos_boot_l2_hi
    orr     x2, x7, #0x3
    str     x2, [x1, #24]

    /* Populate L2_hi[0..384] = 0xC000_0000..0xEFFF_FFFF Normal WB-WA ISH */
    movz    x8, #0xC000, lsl #16
    mov     x9, #0
.Lrk_l2_ram:
    orr     x5, x8, x4
    str     x5, [x7, x9, lsl #3]
    add     x8, x8, #0x00200000
    add     x9, x9, #1
    cmp     x9, #384
    b.lo    .Lrk_l2_ram

    /* Populate L2_hi[384..512] = 0xF000_0000..0xFFFF_FFFF Device-nGnRnE (RK3588 MMIO hole) */
.Lrk_l2_mmio:
    orr     x5, x8, x3
    str     x5, [x7, x9, lsl #3]
    add     x8, x8, #0x00200000
    add     x9, x9, #1
    cmp     x9, #512
    b.lo    .Lrk_l2_mmio

.Lmap_done:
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

    /* Load TTBR0_EL1 = __chaos_boot_l0 and flush TLBs. */
    msr     ttbr0_el1, x0
    dsb     ish
    isb
    tlbi    vmalle1
    dsb     ish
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

.Lpark:
    msr     daifset, #0xf
    wfi
    b       .Lpark

.balign 8
.Lram_base_lit:
    .quad   __chaos_ram_base
"#
);
