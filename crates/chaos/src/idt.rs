//! Ring-0 x86_64 GDT, TSS (IST1 double-fault stack), and IDT fault handler (`feature = "idt"`).
//!
//! Installs a self-contained 64-bit GDT/TSS/IDT immediately after `ExitBootServices()`
//! so CPU exceptions — specifically `#UD` (6), `#DF` (8, on dedicated IST1 stack),
//! `#GP` (13), and `#PF` (14, with `CR2` and error-flag decoding) — dump full
//! architectural state over COM1 and halt cleanly instead of triple-faulting.

use core::arch::{asm, global_asm};
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::kprintln;

const KERNEL_CS: u16 = 0x08;
const KERNEL_DS: u16 = 0x10;
const TSS_SELECTOR: u16 = 0x18;
const IDT_ENTRIES: usize = 256;
const EXCEPTION_VECTORS: usize = 32;
/// IDT vector reserved for PCI MSI-X device wakeups (e.g. `virtio-net` RX IRQ).
pub const VECTOR_DEVICE_IRQ: u8 = 0xEE;
const VECTOR_LAPIC_TIMER: u8 = 0xEF;
const VECTOR_SPURIOUS: u8 = 0xFF;
const DF_IST_INDEX: u8 = 1;
const DF_STACK_SIZE: usize = 16 * 1024;

const IA32_APIC_BASE_MSR: u32 = 0x1B;
const LAPIC_GLOBAL_ENABLE: u64 = 1 << 11;
const LAPIC_X2APIC_ENABLE: u64 = 1 << 10;
const LAPIC_REG_ID: u32 = 0x020;
const LAPIC_REG_EOI: u32 = 0x0B0;
const LAPIC_REG_SVR: u32 = 0x0F0;
const LAPIC_REG_LVT_TIMER: u32 = 0x320;
const LAPIC_REG_TIMER_INIT: u32 = 0x380;
const LAPIC_REG_TIMER_CUR: u32 = 0x390;
const LAPIC_REG_TIMER_DIV: u32 = 0x3E0;
const LAPIC_LVT_MASKED: u32 = 1 << 16;
const LAPIC_DIV_BY_16: u32 = 0x03;

static INSTALLED: AtomicBool = AtomicBool::new(false);
static LAPIC_X2APIC: AtomicBool = AtomicBool::new(false);
static LAPIC_BASE: AtomicU64 = AtomicU64::new(0);
static LAPIC_ID: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(u32::MAX);
static LAPIC_TICKS_PER_US: AtomicU64 = AtomicU64::new(0);
static LAPIC_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static IRQ_WAKEUPS: AtomicU64 = AtomicU64::new(0);

#[repr(C, align(16))]
struct AlignedStack([u8; DF_STACK_SIZE]);

static mut DF_STACK: AlignedStack = AlignedStack([0; DF_STACK_SIZE]);

#[repr(C, align(16))]
struct GdtTable([u64; 5]);

static mut GDT: GdtTable = GdtTable([
    0x0000_0000_0000_0000, // 0x00: null
    0x00AF_9A00_0000_FFFF, // 0x08: 64-bit Ring-0 code (L=1, G=1, P=1, DPL=0, RX)
    0x00CF_9200_0000_FFFF, // 0x10: 64-bit Ring-0 data (G=1, P=1, DPL=0, RW)
    0x0000_0000_0000_0000, // 0x18: 64-bit TSS low (populated at init)
    0x0000_0000_0000_0000, // 0x20: 64-bit TSS high (populated at init)
]);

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

static mut TSS: Tss = Tss {
    reserved0: 0,
    rsp: [0; 3],
    reserved1: 0,
    ist: [0; 7],
    reserved2: 0,
    reserved3: 0,
    iomap_base: size_of::<Tss>() as u16,
};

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

impl IdtEntry {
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

#[repr(C, align(16))]
struct IdtTable([IdtEntry; IDT_ENTRIES]);

static mut IDT: IdtTable = IdtTable([IdtEntry::MISSING; IDT_ENTRIES]);

#[repr(C, packed)]
struct DescriptorTablePointer {
    limit: u16,
    base: u64,
}

/// Architectural register and interrupt frame saved on Ring-0 exception entry.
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

/// Summary of the installed Ring-0 IDT/TSS configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdtInfo {
    pub idt_base: u64,
    pub gdt_base: u64,
    pub df_ist1_top: u64,
    pub vectors_installed: usize,
}

pub fn is_installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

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

/// Install the Ring-0 GDT, TSS (with IST1 `#DF` stack), and 32-vector exception IDT.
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
            "xor eax, eax",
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
            options(preserves_flags),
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

/// Calibrated Local APIC timer metadata used for low-CPU `hlt` idle waits.
#[derive(Debug, Clone, Copy)]
pub struct LapicTimerInfo {
    pub base_addr: u64,
    pub x2apic: bool,
    pub ticks_per_us: u64,
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn remap_and_mask_legacy_pic() {
    unsafe {
        // Mask first, then remap Master -> 0x20 and Slave -> 0x28, then leave fully masked.
        outb(0x21, 0xFF);
        outb(0xA1, 0xFF);
        outb(0x20, 0x11);
        outb(0xA0, 0x11);
        outb(0x21, 0x20);
        outb(0xA1, 0x28);
        outb(0x21, 0x04);
        outb(0xA1, 0x02);
        outb(0x21, 0x01);
        outb(0xA1, 0x01);
        outb(0x21, 0xFF);
        outb(0xA1, 0xFF);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "rdmsr",
            in("ecx") msr,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn wrmsr(msr: u32, val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") lo,
            in("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn lapic_read(reg: u32) -> u32 {
    if LAPIC_X2APIC.load(Ordering::Relaxed) {
        unsafe { rdmsr(0x800 + (reg >> 4)) as u32 }
    } else {
        let base = LAPIC_BASE.load(Ordering::Relaxed);
        unsafe { core::ptr::read_volatile((base + reg as u64) as *const u32) }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn lapic_write(reg: u32, val: u32) {
    if LAPIC_X2APIC.load(Ordering::Relaxed) {
        unsafe { wrmsr(0x800 + (reg >> 4), val as u64) };
    } else {
        let base = LAPIC_BASE.load(Ordering::Relaxed);
        unsafe { core::ptr::write_volatile((base + reg as u64) as *mut u32, val) };
    }
}

/// Enable the Local APIC and calibrate its one-shot timer against `now_ns_fn`.
///
/// Must be called after [`init`] and after the monotonic clock is calibrated.
///
/// # Safety
/// Must run in Ring 0 after the IDT is installed and `IA32_APIC_BASE` / LAPIC MMIO is accessible.
#[cfg(target_arch = "x86_64")]
pub unsafe fn init_lapic_timer(now_ns_fn: fn() -> u64) -> Option<LapicTimerInfo> {
    if !INSTALLED.load(Ordering::Acquire) {
        return None;
    }

    let msr = unsafe { rdmsr(IA32_APIC_BASE_MSR) };
    if (msr & LAPIC_GLOBAL_ENABLE) == 0 {
        return None;
    }
    let x2apic = (msr & LAPIC_X2APIC_ENABLE) != 0;
    let base_addr = msr & 0xFFFF_FFFF_FFFF_F000;
    if !x2apic && base_addr == 0 {
        return None;
    }

    #[cfg(any(feature = "nvdimm", feature = "virtio-pmem", feature = "pvh"))]
    if !x2apic {
        let _ = unsafe { crate::paging::ensure_identity_mapped(base_addr, 4096) };
    }

    LAPIC_X2APIC.store(x2apic, Ordering::Release);
    LAPIC_BASE.store(base_addr, Ordering::Release);

    unsafe {
        // Software-enable LAPIC with spurious vector 0xFF.
        lapic_write(LAPIC_REG_SVR, 0x100 | (VECTOR_SPURIOUS as u32));
        let raw_id = lapic_read(LAPIC_REG_ID);
        let apic_id = if x2apic { raw_id } else { raw_id >> 24 };
        LAPIC_ID.store(apic_id, Ordering::Release);
        lapic_write(LAPIC_REG_TIMER_DIV, LAPIC_DIV_BY_16);
        lapic_write(
            LAPIC_REG_LVT_TIMER,
            LAPIC_LVT_MASKED | (VECTOR_LAPIC_TIMER as u32),
        );

        // Measure LAPIC timer ticks over a 5 ms monotonic-clock window.
        let t0 = now_ns_fn();
        lapic_write(LAPIC_REG_TIMER_INIT, u32::MAX);
        let target_ns = t0.saturating_add(5_000_000);
        while now_ns_fn() < target_ns {
            core::hint::spin_loop();
        }
        let cur = lapic_read(LAPIC_REG_TIMER_CUR);
        let elapsed_ns = now_ns_fn().saturating_sub(t0).max(1);
        lapic_write(LAPIC_REG_TIMER_INIT, 0);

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

/// Sleep the current CPU with `hlt` for up to `us` microseconds via a LAPIC one-shot IRQ.
///
/// Returns `true` if `hlt` was entered, or `false` (falling back to `spin_loop`) if the
/// LAPIC timer is not calibrated.
#[cfg(target_arch = "x86_64")]
pub fn idle_wait_us(us: u64) -> bool {
    let ticks_per_us = LAPIC_TICKS_PER_US.load(Ordering::Relaxed);
    if ticks_per_us == 0 || us == 0 || !INSTALLED.load(Ordering::Relaxed) {
        core::hint::spin_loop();
        return false;
    }

    let ticks = us.saturating_mul(ticks_per_us).clamp(1, u32::MAX as u64) as u32;
    unsafe {
        lapic_write(LAPIC_REG_TIMER_DIV, LAPIC_DIV_BY_16);
        lapic_write(LAPIC_REG_LVT_TIMER, VECTOR_LAPIC_TIMER as u32);
        lapic_write(LAPIC_REG_TIMER_INIT, ticks);
        // `sti` interrupt shadow guarantees `hlt` starts before any pending IRQ fires.
        asm!("sti", "hlt", "cli", options(nomem, nostack));
        lapic_write(
            LAPIC_REG_LVT_TIMER,
            LAPIC_LVT_MASKED | (VECTOR_LAPIC_TIMER as u32),
        );
        lapic_write(LAPIC_REG_TIMER_INIT, 0);
    }
    true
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
#[inline(never)]
extern "sysv64" fn chaos_lapic_timer_irq() {
    LAPIC_WAKEUPS.fetch_add(1, Ordering::Relaxed);
    unsafe {
        lapic_write(LAPIC_REG_EOI, 0);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
extern "sysv64" fn chaos_device_irq() {
    IRQ_WAKEUPS.fetch_add(1, Ordering::Relaxed);
    unsafe {
        lapic_write(LAPIC_REG_EOI, 0);
    }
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
    ".globl __chaos_irq_device",
    "__chaos_irq_device:",
    "    push rax",
    "    push rcx",
    "    push rdx",
    "    push rsi",
    "    push rdi",
    "    push r8",
    "    push r9",
    "    push r10",
    "    push r11",
    "    push rbp",
    "    mov rbp, rsp",
    "    and rsp, -16",
    "    cld",
    "    call {device_eoi}",
    "    mov rsp, rbp",
    "    pop rbp",
    "    pop r11",
    "    pop r10",
    "    pop r9",
    "    pop r8",
    "    pop rdi",
    "    pop rsi",
    "    pop rdx",
    "    pop rcx",
    "    pop rax",
    "    iretq",
    ".globl __chaos_irq_lapic_timer",
    "__chaos_irq_lapic_timer:",
    "    push rax",
    "    push rcx",
    "    push rdx",
    "    push rsi",
    "    push rdi",
    "    push r8",
    "    push r9",
    "    push r10",
    "    push r11",
    "    push rbp",
    "    mov rbp, rsp",
    "    and rsp, -16",
    "    cld",
    "    call {lapic_eoi}",
    "    mov rsp, rbp",
    "    pop rbp",
    "    pop r11",
    "    pop r10",
    "    pop r9",
    "    pop r8",
    "    pop rdi",
    "    pop rsi",
    "    pop rdx",
    "    pop rcx",
    "    pop rax",
    "    iretq",
    ".globl __chaos_irq_spurious",
    "__chaos_irq_spurious:",
    "    iretq",
    dispatch = sym chaos_exception_dispatch,
    device_eoi = sym chaos_device_irq,
    lapic_eoi = sym chaos_lapic_timer_irq,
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
