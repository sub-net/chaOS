//! Ring-0 x86_64 GDT, TSS (IST1 double-fault stack), and IDT fault handler (`feature = "idt"`).
//!
//! Installs a self-contained 64-bit GDT/TSS/IDT immediately after `ExitBootServices()`
//! (or on PVH boot) so CPU exceptions — specifically `#UD` (6), `#DF` (8, on dedicated
//! IST1 stack), `#GP` (13), and `#PF` (14, with `CR2` and error-flag decoding) — dump
//! full architectural state over COM1 and halt cleanly instead of triple-faulting.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use core::arch::{asm, global_asm};
#[cfg(any(target_arch = "x86_64", test))]
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::{arch, kprintln};

#[cfg(any(target_arch = "x86_64", test))]
const KERNEL_CS: u16 = 0x08;
#[cfg(target_arch = "x86_64")]
const KERNEL_DS: u16 = 0x10;
#[cfg(target_arch = "x86_64")]
const TSS_SELECTOR: u16 = 0x18;
#[cfg(target_arch = "x86_64")]
const IDT_ENTRIES: usize = 256;
#[cfg(target_arch = "x86_64")]
const EXCEPTION_VECTORS: usize = 32;
/// IDT vector reserved for PCI MSI-X device wakeups (e.g. `virtio-net` RX IRQ).
pub const VECTOR_DEVICE_IRQ: u8 = 0xEE;
#[cfg(target_arch = "x86_64")]
const VECTOR_LAPIC_TIMER: u8 = 0xEF;
#[cfg(target_arch = "x86_64")]
const VECTOR_SPURIOUS: u8 = 0xFF;
#[cfg(any(target_arch = "x86_64", test))]
const DF_IST_INDEX: u8 = 1;
#[cfg(target_arch = "x86_64")]
const DF_STACK_SIZE: usize = 16 * 1024;

#[cfg(target_arch = "x86_64")]
const IA32_APIC_BASE_MSR: u32 = 0x1B;
#[cfg(target_arch = "x86_64")]
const LAPIC_GLOBAL_ENABLE: u64 = 1 << 11;
#[cfg(target_arch = "x86_64")]
const LAPIC_X2APIC_ENABLE: u64 = 1 << 10;
#[cfg(target_arch = "x86_64")]
const LAPIC_REG_ID: u32 = 0x020;
#[cfg(target_arch = "x86_64")]
const LAPIC_REG_SVR: u32 = 0x0F0;
#[cfg(target_arch = "x86_64")]
const LAPIC_REG_LVT_TIMER: u32 = 0x320;
#[cfg(target_arch = "x86_64")]
const LAPIC_REG_TIMER_INIT: u32 = 0x380;
#[cfg(target_arch = "x86_64")]
const LAPIC_REG_TIMER_CUR: u32 = 0x390;
#[cfg(target_arch = "x86_64")]
const LAPIC_REG_TIMER_DIV: u32 = 0x3E0;
#[cfg(target_arch = "x86_64")]
const LAPIC_LVT_MASKED: u32 = 1 << 16;
#[cfg(target_arch = "x86_64")]
const LAPIC_DIV_BY_16: u32 = 0x03;
#[cfg(target_arch = "x86_64")]
const LAPIC_CAL_MAX_SPINS: u32 = 50_000_000;

static INSTALLED: AtomicBool = AtomicBool::new(false);
static FAULT_SHUTDOWN_PSCI: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static LAPIC_X2APIC: AtomicBool = AtomicBool::new(false);
#[cfg(target_arch = "x86_64")]
static LAPIC_BASE: AtomicU64 = AtomicU64::new(0);
static LAPIC_ID: AtomicU32 = AtomicU32::new(u32::MAX);
#[cfg(target_arch = "x86_64")]
static LAPIC_TICKS_PER_US: AtomicU64 = AtomicU64::new(0);
static LAPIC_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static IRQ_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static LAST_MASKED_IRQ: AtomicU32 = AtomicU32::new(u32::MAX);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
struct AlignedStack([u8; DF_STACK_SIZE]);

#[cfg(target_arch = "x86_64")]
static mut DF_STACK: AlignedStack = AlignedStack([0; DF_STACK_SIZE]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
struct GdtTable([u64; 5]);

#[cfg(target_arch = "x86_64")]
static mut GDT: GdtTable = GdtTable([
    0x0000_0000_0000_0000, // 0x00: null
    0x00AF_9A00_0000_FFFF, // 0x08: 64-bit Ring-0 code (L=1, G=1, P=1, DPL=0, RX)
    0x00CF_9200_0000_FFFF, // 0x10: 64-bit Ring-0 data (G=1, P=1, DPL=0, RW)
    0x0000_0000_0000_0000, // 0x18: 64-bit TSS low (populated at init)
    0x0000_0000_0000_0000, // 0x20: 64-bit TSS high (populated at init)
]);

#[cfg(any(target_arch = "x86_64", test))]
#[repr(C, packed)]
struct Tss {
    reserved0: u32,
    rsp: [u64; 3],
    reserved1: u64,
    ist: [u64; 7],
    reserved2: u64,
    reserved3: u16,
    iomap_base: u16,
}

#[cfg(target_arch = "x86_64")]
static mut TSS: Tss = Tss {
    reserved0: 0,
    rsp: [0; 3],
    reserved1: 0,
    ist: [0; 7],
    reserved2: 0,
    reserved3: 0,
    iomap_base: size_of::<Tss>() as u16,
};

#[cfg(any(target_arch = "x86_64", test))]
#[repr(C)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_low: u16,
    selector: u16,
    ist: u8,
    type_attr: u8,
    offset_mid: u16,
    offset_high: u32,
    reserved: u32,
}

#[cfg(any(target_arch = "x86_64", test))]
impl IdtEntry {
    #[cfg(target_arch = "x86_64")]
    const MISSING: Self = Self {
        offset_low: 0,
        selector: 0,
        ist: 0,
        type_attr: 0,
        offset_mid: 0,
        offset_high: 0,
        reserved: 0,
    };

    fn interrupt_gate(handler_addr: u64, selector: u16, ist: u8) -> Self {
        Self {
            offset_low: handler_addr as u16,
            selector,
            ist: ist & 0x7,
            type_attr: 0x8E, // Present | DPL 0 | 64-bit Interrupt Gate
            offset_mid: (handler_addr >> 16) as u16,
            offset_high: (handler_addr >> 32) as u32,
            reserved: 0,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
struct IdtTable([IdtEntry; IDT_ENTRIES]);

#[cfg(target_arch = "x86_64")]
static mut IDT: IdtTable = IdtTable([IdtEntry::MISSING; IDT_ENTRIES]);

#[cfg(any(target_arch = "x86_64", test))]
#[repr(C, packed)]
struct DescriptorTablePointer {
    limit: u16,
    base: u64,
}

/// Architectural register and interrupt frame saved on Ring-0 exception entry.
#[cfg(not(target_arch = "aarch64"))]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExceptionFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub vector: u64,
    pub error_code: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

/// Architectural register and exception syndrome frame saved on EL1 exception entry.
#[cfg(target_arch = "aarch64")]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExceptionFrame {
    pub x: [u64; 31],
    pub sp: u64,
    pub elr_el1: u64,
    pub spsr_el1: u64,
    pub esr_el1: u64,
    pub far_el1: u64,
    pub vector: u64,
    pub _pad: u64,
}

/// Summary of the installed Ring-0 IDT/TSS configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdtInfo {
    pub idt_base: u64,
    pub gdt_base: u64,
    pub df_ist1_top: u64,
    pub vectors_installed: usize,
}

/// Basic Local APIC configuration established by [`init_lapic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LapicInfo {
    pub base_addr: u64,
    pub x2apic: bool,
    pub apic_id: u32,
}

/// Calibrated Local APIC timer metadata used for low-CPU `hlt` idle waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LapicTimerInfo {
    pub base_addr: u64,
    pub x2apic: bool,
    pub ticks_per_us: u64,
}

pub fn is_installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

/// Return the most recent non-timer AArch64 GICv3 INTID masked before EOI (`u32::MAX` if none).
pub fn last_masked_irq() -> u32 {
    LAST_MASKED_IRQ.load(Ordering::Acquire)
}

/// Enable or disable clean PSCI `SYSTEM_OFF` after printing a fatal AArch64 fault dump
/// (used by automated QEMU fault-injection selftests).
pub fn set_fault_shutdown_psci(enable: bool) {
    FAULT_SHUTDOWN_PSCI.store(enable, Ordering::Release);
}

#[cfg(any(target_arch = "x86_64", test))]
fn tss_descriptor(base: u64, limit: u32) -> (u64, u64) {
    let low = (limit as u64 & 0xFFFF)
        | ((base & 0x00FF_FFFF) << 16)
        | (0x89u64 << 40)
        | (((limit as u64 >> 16) & 0xF) << 48)
        | (((base >> 24) & 0xFF) << 56);
    let high = base >> 32;
    (low, high)
}

pub fn exception_name(vector: u64) -> &'static str {
    match vector {
        0 => "#DE Divide Error",
        1 => "#DB Debug",
        2 => "NMI Interrupt",
        3 => "#BP Breakpoint",
        4 => "#OF Overflow",
        5 => "#BR BOUND Range Exceeded",
        6 => "#UD Invalid Opcode",
        7 => "#NM Device Not Available",
        8 => "#DF Double Fault",
        9 => "Coprocessor Segment Overrun",
        10 => "#TS Invalid TSS",
        11 => "#NP Segment Not Present",
        12 => "#SS Stack-Segment Fault",
        13 => "#GP General Protection Fault",
        14 => "#PF Page Fault",
        16 => "#MF x87 Floating-Point Exception",
        17 => "#AC Alignment Check",
        18 => "#MC Machine Check",
        19 => "#XM SIMD Floating-Point Exception",
        20 => "#VE Virtualization Exception",
        21 => "#CP Control Protection Exception",
        28 => "#HV Hypervisor Injection Exception",
        29 => "#VC VMM Communication Exception",
        30 => "#SX Security Exception",
        _ => "Unknown Exception",
    }
}

/// Install the Ring-0 GDT, TSS (with IST1 `#DF` stack), and 256-vector IDT.
///
/// # Safety
/// Must be called once in Ring 0 with interrupts disabled (`cli`), after `ExitBootServices()`.
#[cfg(target_arch = "x86_64")]
pub unsafe fn init() -> IdtInfo {
    let df_stack_base = unsafe { core::ptr::addr_of!(DF_STACK.0) } as u64;
    let df_ist1_top = (df_stack_base + DF_STACK_SIZE as u64) & !0xF;

    unsafe {
        let tss_ptr = core::ptr::addr_of_mut!(TSS);
        (*tss_ptr).ist[0] = df_ist1_top;
        (*tss_ptr).iomap_base = size_of::<Tss>() as u16;

        let (tss_low, tss_high) = tss_descriptor(tss_ptr as u64, (size_of::<Tss>() - 1) as u32);
        let gdt_ptr = core::ptr::addr_of_mut!(GDT.0);
        (*gdt_ptr)[3] = tss_low;
        (*gdt_ptr)[4] = tss_high;

        let idt_ptr = core::ptr::addr_of_mut!(IDT.0);
        for (vec, stub) in ISR_STUBS.iter().enumerate() {
            let ist = if vec == 8 { DF_IST_INDEX } else { 0 };
            (*idt_ptr)[vec] = IdtEntry::interrupt_gate(*stub as usize as u64, KERNEL_CS, ist);
        }
        let spurious_addr = __chaos_irq_spurious as *const () as usize as u64;
        for vec in EXCEPTION_VECTORS..IDT_ENTRIES {
            (*idt_ptr)[vec] = IdtEntry::interrupt_gate(spurious_addr, KERNEL_CS, 0);
        }
        (*idt_ptr)[VECTOR_DEVICE_IRQ as usize] = IdtEntry::interrupt_gate(
            __chaos_irq_device as *const () as usize as u64,
            KERNEL_CS,
            0,
        );
        (*idt_ptr)[VECTOR_LAPIC_TIMER as usize] = IdtEntry::interrupt_gate(
            __chaos_irq_lapic_timer as *const () as usize as u64,
            KERNEL_CS,
            0,
        );

        // Remap legacy 8259 PIC out of exception vectors 0..31 and mask all IRQ lines
        // so enabling interrupts during `hlt` idle can only wake on LAPIC vectors.
        remap_and_mask_legacy_pic();

        let gdtr = DescriptorTablePointer {
            limit: (size_of::<GdtTable>() - 1) as u16,
            base: gdt_ptr as u64,
        };
        let idtr = DescriptorTablePointer {
            limit: (size_of::<IdtTable>() - 1) as u16,
            base: idt_ptr as u64,
        };

        asm!(
            "lgdt [{gdtr}]",
            "push {cs}",
            "lea rax, [rip + 2f]",
            "push rax",
            "retfq",
            "2:",
            "mov ax, {ds}",
            "mov ds, ax",
            "mov es, ax",
            "mov ss, ax",
            "mov eax, 0",
            "mov fs, ax",
            "mov gs, ax",
            "mov ax, {tss}",
            "ltr ax",
            "lidt [{idtr}]",
            gdtr = in(reg) &gdtr,
            idtr = in(reg) &idtr,
            cs = const KERNEL_CS as u64,
            ds = const KERNEL_DS,
            tss = const TSS_SELECTOR,
            out("rax") _,
        );

        INSTALLED.store(true, Ordering::Release);

        IdtInfo {
            idt_base: idt_ptr as u64,
            gdt_base: gdt_ptr as u64,
            df_ist1_top,
            vectors_installed: IDT_ENTRIES,
        }
    }
}

/// Install the 16-slot EL1 `VBAR_EL1` exception vector table.
///
/// # Safety
/// Must be called once at EL1 with interrupts masked after early boot MMU setup.
#[cfg(target_arch = "aarch64")]
pub unsafe fn init() -> IdtInfo {
    unsafe extern "C" {
        static __chaos_aarch64_vectors: u8;
    }
    let vbar = core::ptr::addr_of!(__chaos_aarch64_vectors) as u64;
    unsafe {
        asm!(
            "msr vbar_el1, {vbar}",
            "isb",
            vbar = in(reg) vbar,
            options(nomem, nostack, preserves_flags),
        );
    }
    INSTALLED.store(true, Ordering::Release);
    IdtInfo {
        idt_base: vbar,
        gdt_base: 0,
        df_ist1_top: 0,
        vectors_installed: 16,
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub unsafe fn init() -> IdtInfo {
    IdtInfo {
        idt_base: 0,
        gdt_base: 0,
        df_ist1_top: 0,
        vectors_installed: 0,
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn remap_and_mask_legacy_pic() {
    unsafe {
        // Mask first, then remap Master -> 0x20 and Slave -> 0x28, then leave fully masked.
        arch::outb(0x21, 0xFF);
        arch::io_wait();
        arch::outb(0xA1, 0xFF);
        arch::io_wait();
        arch::outb(0x20, 0x11);
        arch::io_wait();
        arch::outb(0xA0, 0x11);
        arch::io_wait();
        arch::outb(0x21, 0x20);
        arch::io_wait();
        arch::outb(0xA1, 0x28);
        arch::io_wait();
        arch::outb(0x21, 0x04);
        arch::io_wait();
        arch::outb(0xA1, 0x02);
        arch::io_wait();
        arch::outb(0x21, 0x01);
        arch::io_wait();
        arch::outb(0xA1, 0x01);
        arch::io_wait();
        arch::outb(0x21, 0xFF);
        arch::io_wait();
        arch::outb(0xA1, 0xFF);
        arch::io_wait();
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn lapic_read(reg: u32) -> u32 {
    if LAPIC_X2APIC.load(Ordering::Acquire) {
        unsafe { arch::rdmsr(0x800 + (reg >> 4)) as u32 }
    } else {
        let base = LAPIC_BASE.load(Ordering::Acquire);
        unsafe { core::ptr::read_volatile((base + reg as u64) as *const u32) }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn lapic_write(reg: u32, val: u32) {
    if LAPIC_X2APIC.load(Ordering::Acquire) {
        unsafe { arch::wrmsr(0x800 + (reg >> 4), val as u64) };
    } else {
        let base = LAPIC_BASE.load(Ordering::Acquire);
        unsafe { core::ptr::write_volatile((base + reg as u64) as *mut u32, val) };
    }
}

/// Software-enable the Local APIC (xAPIC or x2APIC), map its MMIO page when needed,
/// and publish the BSP APIC ID so MSI-X device interrupts can target this CPU even
/// when the `time` feature is disabled.
///
/// # Safety
/// Must run in Ring 0 after [`init`] with `IA32_APIC_BASE` accessible.
#[cfg(target_arch = "x86_64")]
pub unsafe fn init_lapic() -> Option<LapicInfo> {
    if !INSTALLED.load(Ordering::Acquire) {
        return None;
    }

    let msr = unsafe { arch::rdmsr(IA32_APIC_BASE_MSR) };
    if (msr & LAPIC_GLOBAL_ENABLE) == 0 {
        return None;
    }
    let x2apic = (msr & LAPIC_X2APIC_ENABLE) != 0;
    let base_addr = msr & 0xFFFF_FFFF_FFFF_F000;
    if !x2apic {
        if base_addr == 0 {
            return None;
        }
        if !unsafe { crate::paging::ensure_identity_mapped_mmio(base_addr, 4096) } {
            return None;
        }
    }

    LAPIC_X2APIC.store(x2apic, Ordering::Release);
    LAPIC_BASE.store(base_addr, Ordering::Release);

    unsafe {
        // Software-enable LAPIC with spurious vector 0xFF and keep timer masked until calibrated.
        lapic_write(LAPIC_REG_SVR, 0x100 | (VECTOR_SPURIOUS as u32));
        let raw_id = lapic_read(LAPIC_REG_ID);
        let apic_id = if x2apic { raw_id } else { raw_id >> 24 };
        LAPIC_ID.store(apic_id, Ordering::Release);
        lapic_write(LAPIC_REG_TIMER_DIV, LAPIC_DIV_BY_16);
        lapic_write(
            LAPIC_REG_LVT_TIMER,
            LAPIC_LVT_MASKED | (VECTOR_LAPIC_TIMER as u32),
        );

        Some(LapicInfo {
            base_addr,
            x2apic,
            apic_id,
        })
    }
}

/// No-op on non-x86_64 targets (no Local APIC).
///
/// # Safety
/// Always safe on non-x86_64 targets; signature matches x86_64 [`init_lapic`].
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn init_lapic() -> Option<LapicInfo> {
    None
}

/// Calibrate the Local APIC one-shot timer against `now_ns_fn`.
///
/// Calls [`init_lapic`] automatically if the LAPIC has not been initialized yet.
///
/// # Safety
/// Must run in Ring 0 after [`init`] and after the monotonic clock is calibrated.
#[cfg(target_arch = "x86_64")]
pub unsafe fn init_lapic_timer(now_ns_fn: fn() -> u64) -> Option<LapicTimerInfo> {
    if !INSTALLED.load(Ordering::Acquire) {
        return None;
    }
    if lapic_id().is_none() {
        unsafe { init_lapic()? };
    }

    let x2apic = LAPIC_X2APIC.load(Ordering::Acquire);
    let base_addr = LAPIC_BASE.load(Ordering::Acquire);

    unsafe {
        lapic_write(LAPIC_REG_TIMER_DIV, LAPIC_DIV_BY_16);
        lapic_write(
            LAPIC_REG_LVT_TIMER,
            LAPIC_LVT_MASKED | (VECTOR_LAPIC_TIMER as u32),
        );

        // Measure LAPIC timer ticks over a 5 ms monotonic-clock window with a bounded spin.
        let t0 = now_ns_fn();
        lapic_write(LAPIC_REG_TIMER_INIT, u32::MAX);
        let target_ns = t0.saturating_add(5_000_000);
        let mut timed_out = true;
        for _ in 0..LAPIC_CAL_MAX_SPINS {
            if now_ns_fn() >= target_ns {
                timed_out = false;
                break;
            }
            core::hint::spin_loop();
        }
        let cur = lapic_read(LAPIC_REG_TIMER_CUR);
        let elapsed_ns = now_ns_fn().saturating_sub(t0);
        lapic_write(LAPIC_REG_TIMER_INIT, 0);

        if timed_out || elapsed_ns == 0 {
            return None;
        }
        let elapsed_ticks = u32::MAX.saturating_sub(cur) as u64;
        if elapsed_ticks == 0 {
            return None;
        }
        let ticks_per_us = ((elapsed_ticks as u128 * 1_000) / (elapsed_ns as u128)).max(1) as u64;
        LAPIC_TICKS_PER_US.store(ticks_per_us, Ordering::Release);

        Some(LapicTimerInfo {
            base_addr,
            x2apic,
            ticks_per_us,
        })
    }
}

/// No-op on non-x86_64 targets (no Local APIC timer).
///
/// # Safety
/// Always safe on non-x86_64 targets; signature matches x86_64 [`init_lapic_timer`].
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn init_lapic_timer(_now_ns_fn: fn() -> u64) -> Option<LapicTimerInfo> {
    None
}

/// Sleep the current CPU with `hlt` for up to `us` microseconds via a LAPIC one-shot IRQ.
///
/// Returns `true` if `hlt` was entered, or `false` (falling back to `spin_loop`) if the
/// LAPIC timer is not calibrated.
#[cfg(target_arch = "x86_64")]
pub fn idle_wait_us(us: u64) -> bool {
    let ticks_per_us = LAPIC_TICKS_PER_US.load(Ordering::Acquire);
    if ticks_per_us == 0 || us == 0 || !INSTALLED.load(Ordering::Acquire) {
        core::hint::spin_loop();
        return false;
    }

    let ticks = us.saturating_mul(ticks_per_us).clamp(1, u32::MAX as u64) as u32;
    unsafe {
        lapic_write(LAPIC_REG_TIMER_DIV, LAPIC_DIV_BY_16);
        lapic_write(LAPIC_REG_LVT_TIMER, VECTOR_LAPIC_TIMER as u32);
        lapic_write(LAPIC_REG_TIMER_INIT, ticks);
        // `sti` interrupt shadow guarantees `hlt` starts before any pending IRQ fires.
        // Intentionally omits `nomem`/`nostack` because the wakeup ISR runs here.
        asm!("sti", "hlt", "cli");
        lapic_write(
            LAPIC_REG_LVT_TIMER,
            LAPIC_LVT_MASKED | (VECTOR_LAPIC_TIMER as u32),
        );
        lapic_write(LAPIC_REG_TIMER_INIT, 0);
    }
    true
}

#[cfg(target_arch = "aarch64")]
pub fn idle_wait_us(us: u64) -> bool {
    #[cfg(feature = "time")]
    {
        if us == 0
            || !INSTALLED.load(Ordering::Acquire)
            || !crate::gicv3::is_ready_on_current_core()
        {
            core::hint::spin_loop();
            return false;
        }
        let hz = crate::time::tsc_hz();
        if hz == 0 {
            core::hint::spin_loop();
            return false;
        }
        let ticks = (((us as u128) * (hz as u128)) / 1_000_000u128).max(1) as u64;
        crate::time::wait_until_ticks(crate::arch::rdtsc().saturating_add(ticks))
    }
    #[cfg(not(feature = "time"))]
    {
        let _ = us;
        core::hint::spin_loop();
        false
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn idle_wait_us(_us: u64) -> bool {
    core::hint::spin_loop();
    false
}

/// BSP Local APIC ID once the LAPIC has been initialized, or `None` if unavailable.
pub fn lapic_id() -> Option<u32> {
    let id = LAPIC_ID.load(Ordering::Acquire);
    (id != u32::MAX).then_some(id)
}

/// Total LAPIC timer idle wakeups served since boot.
pub fn lapic_wakeups() -> u64 {
    LAPIC_WAKEUPS.load(Ordering::Relaxed)
}

/// Total PCI MSI-X device wakeups (`VECTOR_DEVICE_IRQ`) served since boot.
pub fn irq_wakeups() -> u64 {
    IRQ_WAKEUPS.load(Ordering::Relaxed)
}

#[cfg(target_arch = "x86_64")]
extern "sysv64" fn chaos_exception_dispatch(frame: &ExceptionFrame) -> ! {
    let cr2: u64;
    let cr3: u64;
    unsafe {
        asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
    }

    kprintln!();
    kprintln!("==================== [chaOS RING-0 FAULT] ====================");
    kprintln!(
        "  EXCEPTION : {} (vector {})",
        exception_name(frame.vector),
        frame.vector
    );
    kprintln!(
        "  RIP={:#018x}  CS={:#06x}  RFLAGS={:#018x}",
        frame.rip,
        frame.cs,
        frame.rflags
    );
    kprintln!(
        "  RSP={:#018x}  SS={:#06x}  ERR={:#018x}",
        frame.rsp,
        frame.ss,
        frame.error_code
    );
    kprintln!("  CR2={:#018x}  CR3={:#018x}", cr2, cr3);

    match frame.vector {
        14 => {
            let e = frame.error_code;
            kprintln!(
                "  #PF FLAGS : {} {} {} {} {}",
                if (e & 1) != 0 {
                    "PRESENT"
                } else {
                    "NOT_PRESENT"
                },
                if (e & 2) != 0 { "WRITE" } else { "READ" },
                if (e & 4) != 0 { "USER" } else { "SUPERVISOR" },
                if (e & 8) != 0 { "RSVD" } else { "" },
                if (e & 16) != 0 { "IFETCH" } else { "DATA" },
            );
        }
        13 if frame.error_code != 0 => {
            let e = frame.error_code;
            let tbl = match (e >> 1) & 0x3 {
                0 => "GDT",
                1 => "IDT",
                2 => "LDT",
                _ => "IDT",
            };
            kprintln!(
                "  #GP SEL   : ext={} table={} index={:#x}",
                e & 1,
                tbl,
                (e >> 3) & 0x1FFF
            );
        }
        8 => {
            kprintln!("  #DF NOTE  : delivered on dedicated TSS IST1 stack");
        }
        _ => {}
    }

    kprintln!(
        "  RAX={:#018x}  RBX={:#018x}  RCX={:#018x}",
        frame.rax,
        frame.rbx,
        frame.rcx
    );
    kprintln!(
        "  RDX={:#018x}  RSI={:#018x}  RDI={:#018x}",
        frame.rdx,
        frame.rsi,
        frame.rdi
    );
    kprintln!(
        "  RBP={:#018x}  R8 ={:#018x}  R9 ={:#018x}",
        frame.rbp,
        frame.r8,
        frame.r9
    );
    kprintln!(
        "  R10={:#018x}  R11={:#018x}  R12={:#018x}",
        frame.r10,
        frame.r11,
        frame.r12
    );
    kprintln!(
        "  R13={:#018x}  R14={:#018x}  R15={:#018x}",
        frame.r13,
        frame.r14,
        frame.r15
    );
    kprintln!("==============================================================");
    kprintln!("[idt]  halting CPU cleanly after Ring-0 fault");
    crate::boot::halt_forever()
}

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn __chaos_isr_0();
    fn __chaos_isr_1();
    fn __chaos_isr_2();
    fn __chaos_isr_3();
    fn __chaos_isr_4();
    fn __chaos_isr_5();
    fn __chaos_isr_6();
    fn __chaos_isr_7();
    fn __chaos_isr_8();
    fn __chaos_isr_9();
    fn __chaos_isr_10();
    fn __chaos_isr_11();
    fn __chaos_isr_12();
    fn __chaos_isr_13();
    fn __chaos_isr_14();
    fn __chaos_isr_15();
    fn __chaos_isr_16();
    fn __chaos_isr_17();
    fn __chaos_isr_18();
    fn __chaos_isr_19();
    fn __chaos_isr_20();
    fn __chaos_isr_21();
    fn __chaos_isr_22();
    fn __chaos_isr_23();
    fn __chaos_isr_24();
    fn __chaos_isr_25();
    fn __chaos_isr_26();
    fn __chaos_isr_27();
    fn __chaos_isr_28();
    fn __chaos_isr_29();
    fn __chaos_isr_30();
    fn __chaos_isr_31();
    fn __chaos_irq_device();
    fn __chaos_irq_lapic_timer();
    fn __chaos_irq_spurious();
}

#[cfg(target_arch = "x86_64")]
const ISR_STUBS: [unsafe extern "C" fn(); EXCEPTION_VECTORS] = [
    __chaos_isr_0,
    __chaos_isr_1,
    __chaos_isr_2,
    __chaos_isr_3,
    __chaos_isr_4,
    __chaos_isr_5,
    __chaos_isr_6,
    __chaos_isr_7,
    __chaos_isr_8,
    __chaos_isr_9,
    __chaos_isr_10,
    __chaos_isr_11,
    __chaos_isr_12,
    __chaos_isr_13,
    __chaos_isr_14,
    __chaos_isr_15,
    __chaos_isr_16,
    __chaos_isr_17,
    __chaos_isr_18,
    __chaos_isr_19,
    __chaos_isr_20,
    __chaos_isr_21,
    __chaos_isr_22,
    __chaos_isr_23,
    __chaos_isr_24,
    __chaos_isr_25,
    __chaos_isr_26,
    __chaos_isr_27,
    __chaos_isr_28,
    __chaos_isr_29,
    __chaos_isr_30,
    __chaos_isr_31,
];

#[cfg(target_arch = "x86_64")]
global_asm!(
    ".macro CHAOS_ISR_NOERR vec",
    ".globl __chaos_isr_\\vec",
    "__chaos_isr_\\vec:",
    "    push 0",
    "    push \\vec",
    "    jmp __chaos_isr_common",
    ".endm",
    ".macro CHAOS_ISR_ERR vec",
    ".globl __chaos_isr_\\vec",
    "__chaos_isr_\\vec:",
    "    push \\vec",
    "    jmp __chaos_isr_common",
    ".endm",
    "CHAOS_ISR_NOERR 0",
    "CHAOS_ISR_NOERR 1",
    "CHAOS_ISR_NOERR 2",
    "CHAOS_ISR_NOERR 3",
    "CHAOS_ISR_NOERR 4",
    "CHAOS_ISR_NOERR 5",
    "CHAOS_ISR_NOERR 6",
    "CHAOS_ISR_NOERR 7",
    "CHAOS_ISR_ERR   8",
    "CHAOS_ISR_NOERR 9",
    "CHAOS_ISR_ERR   10",
    "CHAOS_ISR_ERR   11",
    "CHAOS_ISR_ERR   12",
    "CHAOS_ISR_ERR   13",
    "CHAOS_ISR_ERR   14",
    "CHAOS_ISR_NOERR 15",
    "CHAOS_ISR_NOERR 16",
    "CHAOS_ISR_ERR   17",
    "CHAOS_ISR_NOERR 18",
    "CHAOS_ISR_NOERR 19",
    "CHAOS_ISR_NOERR 20",
    "CHAOS_ISR_ERR   21",
    "CHAOS_ISR_NOERR 22",
    "CHAOS_ISR_NOERR 23",
    "CHAOS_ISR_NOERR 24",
    "CHAOS_ISR_NOERR 25",
    "CHAOS_ISR_NOERR 26",
    "CHAOS_ISR_NOERR 27",
    "CHAOS_ISR_NOERR 28",
    "CHAOS_ISR_ERR   29",
    "CHAOS_ISR_ERR   30",
    "CHAOS_ISR_NOERR 31",
    "__chaos_isr_common:",
    "    push rax",
    "    push rbx",
    "    push rcx",
    "    push rdx",
    "    push rsi",
    "    push rdi",
    "    push rbp",
    "    push r8",
    "    push r9",
    "    push r10",
    "    push r11",
    "    push r12",
    "    push r13",
    "    push r14",
    "    push r15",
    "    mov rdi, rsp",
    "    cld",
    "    and rsp, -16",
    "    call {dispatch}",
    "1:",
    "    cli",
    "    hlt",
    "    jmp 1b",
    // Pure-assembly IRQ wake stubs: never call Rust/sysv64 functions so XMM/YMM/ZMM
    // registers of interrupted code are never clobbered.
    ".globl __chaos_irq_device",
    "__chaos_irq_device:",
    "    lock inc qword ptr [rip + {irq_wakeups}]",
    "    jmp __chaos_lapic_eoi_iret",
    ".globl __chaos_irq_lapic_timer",
    "__chaos_irq_lapic_timer:",
    "    lock inc qword ptr [rip + {lapic_wakeups}]",
    "__chaos_lapic_eoi_iret:",
    "    push rax",
    "    push rcx",
    "    push rdx",
    "    cmp byte ptr [rip + {x2apic}], 0",
    "    je 2f",
    "    mov ecx, 0x80B",
    "    xor eax, eax",
    "    xor edx, edx",
    "    wrmsr",
    "    jmp 3f",
    "2:",
    "    mov rax, qword ptr [rip + {lapic_base}]",
    "    test rax, rax",
    "    jz 3f",
    "    mov dword ptr [rax + 0xB0], 0",
    "3:",
    "    pop rdx",
    "    pop rcx",
    "    pop rax",
    "    iretq",
    ".globl __chaos_irq_spurious",
    "__chaos_irq_spurious:",
    "    iretq",
    dispatch = sym chaos_exception_dispatch,
    irq_wakeups = sym IRQ_WAKEUPS,
    lapic_wakeups = sym LAPIC_WAKEUPS,
    x2apic = sym LAPIC_X2APIC,
    lapic_base = sym LAPIC_BASE,
);

#[cfg(target_arch = "aarch64")]
fn aarch64_ec_name(ec: u64) -> &'static str {
    match ec {
        0x00 => "Unknown / UDF",
        0x07 => "FP/ASIMD/SVE Trap",
        0x15 => "SVC (AArch64)",
        0x16 => "HVC (AArch64)",
        0x17 => "SMC (AArch64)",
        0x20 => "Instruction Abort (lower EL)",
        0x21 => "Instruction Abort (same EL)",
        0x22 => "PC Alignment Fault",
        0x24 => "Data Abort (lower EL)",
        0x25 => "Data Abort (same EL)",
        0x26 => "SP Alignment Fault",
        0x2F => "SError Interrupt",
        0x3C => "BRK Instruction",
        _ => "Other Exception",
    }
}

#[cfg(target_arch = "aarch64")]
fn aarch64_slot_name(slot: u64) -> &'static str {
    match slot {
        0 => "EL1t Sync",
        1 => "EL1t IRQ",
        2 => "EL1t FIQ",
        3 => "EL1t SError",
        4 => "EL1h Sync",
        5 => "EL1h IRQ",
        6 => "EL1h FIQ",
        7 => "EL1h SError",
        8 => "Lower64 Sync",
        9 => "Lower64 IRQ",
        10 => "Lower64 FIQ",
        11 => "Lower64 SError",
        12 => "Lower32 Sync",
        13 => "Lower32 IRQ",
        14 => "Lower32 FIQ",
        15 => "Lower32 SError",
        _ => "Unknown Slot",
    }
}

#[cfg(target_arch = "aarch64")]
extern "C" fn chaos_aarch64_exception_dispatch(frame: &ExceptionFrame) -> ! {
    let ec = (frame.esr_el1 >> 26) & 0x3F;
    let iss = frame.esr_el1 & 0x01FF_FFFF;

    kprintln!();
    kprintln!("==================== [chaOS EL1 FAULT] ====================");
    kprintln!(
        "SLOT      : {} (vector {})",
        aarch64_slot_name(frame.vector),
        frame.vector,
    );
    kprintln!(
        "EXCEPTION : {} (EC={:#04x}, ISS={:#09x})",
        aarch64_ec_name(ec),
        ec,
        iss,
    );
    kprintln!(
        "ESR_EL1={:#018x} FAR_EL1={:#018x} ELR_EL1={:#018x}",
        frame.esr_el1,
        frame.far_el1,
        frame.elr_el1,
    );
    kprintln!(
        "SPSR_EL1={:#018x} SP={:#018x} LR={:#018x}",
        frame.spsr_el1,
        frame.sp,
        frame.x[30],
    );
    kprintln!(
        "X0={:#018x} X1={:#018x} X2={:#018x} X3={:#018x}",
        frame.x[0],
        frame.x[1],
        frame.x[2],
        frame.x[3],
    );
    kprintln!("===========================================================");

    if FAULT_SHUTDOWN_PSCI.load(Ordering::Acquire) {
        arch::psci_system_off();
    }
    crate::boot::halt_forever()
}

#[cfg(target_arch = "aarch64")]
global_asm!(
    r#"
.macro CHAOS_AARCH64_VEC slot
    .balign 128
    sub     sp, sp, #304
    stp     x0, x1, [sp, #0]
    mov     x0, #\slot
    b       __chaos_aarch64_exc_common
.endm

.section .text.vectors, "ax"
.balign 2048
.globl __chaos_aarch64_vectors
__chaos_aarch64_vectors:
    CHAOS_AARCH64_VEC 0
    CHAOS_AARCH64_VEC 1
    CHAOS_AARCH64_VEC 2
    CHAOS_AARCH64_VEC 3
    CHAOS_AARCH64_VEC 4
    /* Vector 5 (VBAR_EL1 + 0x280): EL1h IRQ -> pure-assembly GICv3 IRQ handler
       (never touches FP/NEON registers of interrupted Rust code). */
    .balign 128
    b       __chaos_aarch64_irq_el1h
    CHAOS_AARCH64_VEC 6
    CHAOS_AARCH64_VEC 7
    CHAOS_AARCH64_VEC 8
    CHAOS_AARCH64_VEC 9
    CHAOS_AARCH64_VEC 10
    CHAOS_AARCH64_VEC 11
    CHAOS_AARCH64_VEC 12
    CHAOS_AARCH64_VEC 13
    CHAOS_AARCH64_VEC 14
    CHAOS_AARCH64_VEC 15

.section .text, "ax"
__chaos_aarch64_irq_el1h:
    sub     sp, sp, #64
    stp     x0, x1, [sp, #0]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x6, x7, [sp, #48]

    /* Acknowledge highest-priority pending Group 1 IRQ via ICC_IAR1_EL1.
       Architectural spurious INTIDs are strictly 1020..=1023. */
    mrs     x0, S3_0_C12_C12_0
    and     x1, x0, #0xffffff
    sub     x2, x1, #1020
    cmp     x2, #4
    b.lo    .Lirq_spurious

    cmp     x1, #27                 /* PPI 27: EL1 Virtual Timer */
    b.eq    .Lirq_vtimer
    cmp     x1, #30                 /* PPI 30: EL1 NS Physical Timer */
    b.eq    .Lirq_ptimer

    /* Non-timer SPI/PPI: mask in GICD_ICENABLER (SPI 32..1020) or this core's
       GICR_ICENABLER0 (SGI/PPI < 32), then poll GICD_CTLR.RWP / GICR_CTLR.RWP
       to 0 BEFORE writing ICC_EOIR1_EL1 so a level-triggered IRQ cannot wedge. */
    cmp     x1, #32
    b.lo    .Lmask_local_ppi
    cmp     x1, #1020
    b.hs    .Lirq_unmaskable

    /* SPI (32..1020): GICD_BASE + 0x0180 + (intid / 32) * 4 */
    adrp    x4, {gicd_base}
    ldr     x4, [x4, :lo12:{gicd_base}]
    cbz     x4, .Lirq_unmaskable
    lsr     x2, x1, #5
    add     x6, x4, #0x0180         /* GICD_ICENABLER0 */
    and     w3, w1, #31
    mov     w5, #1
    lsl     w5, w5, w3
    str     w5, [x6, x2, lsl #2]
    dsb     sy
    /* Poll GICD_CTLR.RWP (bit 31) == 0 before EOI (bounded spin). */
    mov     w5, #0x100000
.Lwait_gicd_rwp:
    ldr     w2, [x4, #0x0000]       /* GICD_CTLR */
    tbz     w2, #31, .Lirq_record_masked
    subs    w5, w5, #1
    b.ne    .Lwait_gicd_rwp
    b       .Lirq_unmaskable

.Lmask_local_ppi:
    /* SGI/PPI (< 32): locate this core's GICR via MPIDR_EL1 vs GICR_TYPER. */
    mrs     x2, mpidr_el1
    and     x3, x2, #0x00ffffff
    ubfx    x4, x2, #32, #8
    orr     x3, x3, x4, lsl #24
    adrp    x4, {gicr_base}
    ldr     x4, [x4, :lo12:{gicr_base}]
    cbz     x4, .Lirq_unmaskable
    adrp    x5, {gicr_size}
    ldr     x5, [x5, :lo12:{gicr_size}]
    add     x5, x4, x5
.Lfind_gicr:
    add     x2, x4, #0x20000
    cmp     x2, x5
    b.hi    .Lirq_unmaskable
    ldr     x2, [x4, #0x0008]       /* GICR_TYPER */
    lsr     x6, x2, #32
    cmp     w6, w3
    b.eq    .Lfound_gicr
    tst     x2, #(1 << 4)           /* GICR_TYPER.Last */
    b.ne    .Lirq_unmaskable
    tst     x2, #(1 << 1)           /* GICR_TYPER.VLPIS */
    mov     x6, #0x20000
    mov     x7, #0x40000
    csel    x6, x7, x6, ne
    add     x4, x4, x6
    b       .Lfind_gicr
.Lfound_gicr:
    mov     w2, #1
    lsl     w2, w2, w1
    add     x6, x4, #0x10000        /* GICR_SGI_BASE */
    str     w2, [x6, #0x0180]       /* GICR_ICENABLER0 */
    dsb     sy
    /* Poll GICR_CTLR.RWP (bit 3, at RD_base + 0x0000) == 0 before EOI. */
    mov     w5, #0x100000
.Lwait_gicr_rwp:
    ldr     w2, [x4, #0x0000]       /* GICR_CTLR */
    tbz     w2, #3, .Lirq_record_masked
    subs    w5, w5, #1
    b.ne    .Lwait_gicr_rwp

.Lirq_unmaskable:
    /* Failed to mask source (lookup failed, out-of-range INTID, or RWP timeout):
       mask IRQ in saved SPSR_EL1 (I = bit 7) and skip EOI to prevent an IRQ storm. */
    mrs     x2, spsr_el1
    orr     x2, x2, #(1 << 7)
    msr     spsr_el1, x2
    isb
    b       .Lirq_spurious

.Lirq_record_masked:
    adrp    x2, {last_masked}
    add     x2, x2, :lo12:{last_masked}
    stlr    w1, [x2]

    adrp    x2, {irq_wakeups}
    add     x2, x2, :lo12:{irq_wakeups}
.Linc_dev:
    ldxr    x3, [x2]
    add     x3, x3, #1
    stlxr   w4, x3, [x2]
    cbnz    w4, .Linc_dev
    b       .Lirq_eoi

.Lirq_vtimer:
    /* Mask Virtual Timer (CNTV_CTL_EL0 = IMASK) to de-assert level PPI 27. */
    mov     x2, #2
    msr     cntv_ctl_el0, x2
    b       .Linc_timer

.Lirq_ptimer:
    mov     x2, #2
    msr     cntp_ctl_el0, x2

.Linc_timer:
    adrp    x2, {timer_wakeups}
    add     x2, x2, :lo12:{timer_wakeups}
.Linc_tmr_loop:
    ldxr    x3, [x2]
    add     x3, x3, #1
    stlxr   w4, x3, [x2]
    cbnz    w4, .Linc_tmr_loop

.Lirq_eoi:
    /* Signal EOI via ICC_EOIR1_EL1 (EOImode = 0 drops priority and deactivates). */
    msr     S3_0_C12_C12_1, x0
    isb

.Lirq_spurious:
    ldp     x6, x7, [sp, #48]
    ldp     x4, x5, [sp, #32]
    ldp     x2, x3, [sp, #16]
    ldp     x0, x1, [sp, #0]
    add     sp, sp, #64
    eret

__chaos_aarch64_exc_common:
    stp     x2,  x3,  [sp, #16]
    stp     x4,  x5,  [sp, #32]
    stp     x6,  x7,  [sp, #48]
    stp     x8,  x9,  [sp, #64]
    stp     x10, x11, [sp, #80]
    stp     x12, x13, [sp, #96]
    stp     x14, x15, [sp, #112]
    stp     x16, x17, [sp, #128]
    stp     x18, x19, [sp, #144]
    stp     x20, x21, [sp, #160]
    stp     x22, x23, [sp, #176]
    stp     x24, x25, [sp, #192]
    stp     x26, x27, [sp, #208]
    stp     x28, x29, [sp, #224]
    add     x1, sp, #304
    stp     x30, x1,  [sp, #240]
    mrs     x1, elr_el1
    mrs     x2, spsr_el1
    stp     x1, x2,   [sp, #256]
    mrs     x1, esr_el1
    mrs     x2, far_el1
    stp     x1, x2,   [sp, #272]
    stp     x0, xzr,  [sp, #288]
    mov     x0, sp
    bl      {dispatch}
1:
    msr     daifset, #0xf
    wfi
    b       1b
"#,
    dispatch = sym chaos_aarch64_exception_dispatch,
    timer_wakeups = sym LAPIC_WAKEUPS,
    irq_wakeups = sym IRQ_WAKEUPS,
    last_masked = sym LAST_MASKED_IRQ,
    gicd_base = sym crate::gicv3::GICD_BASE,
    gicr_base = sym crate::gicv3::GICR_REGION_BASE,
    gicr_size = sym crate::gicv3::GICR_REGION_SIZE,
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_64_descriptor_layouts_match_hardware_spec() {
        assert_eq!(size_of::<Tss>(), 104);
        assert_eq!(size_of::<IdtEntry>(), 16);
        assert_eq!(size_of::<DescriptorTablePointer>(), 10);
        assert_eq!(size_of::<ExceptionFrame>(), 22 * 8);

        let gate = IdtEntry::interrupt_gate(0xFFFF_8000_1234_5678, KERNEL_CS, DF_IST_INDEX);
        assert_eq!(gate.offset_low, 0x5678);
        assert_eq!(gate.offset_mid, 0x1234);
        assert_eq!(gate.offset_high, 0xFFFF_8000);
        assert_eq!(gate.selector, KERNEL_CS);
        assert_eq!(gate.ist, 1);
        assert_eq!(gate.type_attr, 0x8E);

        let (low, high) = tss_descriptor(0x0000_0012_3456_789A, 103);
        assert_eq!(low & 0xFFFF, 103);
        assert_eq!((low >> 16) & 0x00FF_FFFF, 0x56_789A);
        assert_eq!((low >> 40) & 0xFF, 0x89);
        assert_eq!((low >> 56) & 0xFF, 0x34);
        assert_eq!(high, 0x0000_0012);
    }
}
