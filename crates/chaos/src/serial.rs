//! Serial UART logger with a 16 KiB circular replay buffer and non-blocking
//! keypress console (`feature = "serial"`).
//!
//! - `x86_64`: COM1 (`0x3F8`) 16550 UART via port I/O.
//! - `aarch64`: ARM PL011 MMIO UART (QEMU `virt` default `0x0900_0000`), structured
//!   with backend dispatch so DesignWare 8250 plugs in alongside PL011.

use core::fmt;

#[cfg(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod log_core {
    use core::sync::atomic::{AtomicBool, Ordering};

    use super::uart;

    const LOG_CAP: usize = 16 * 1024;

    static LOG_LOCK: AtomicBool = AtomicBool::new(false);
    static mut LOG_BUF: [u8; LOG_CAP] = [0; LOG_CAP];
    static mut LOG_HEAD: usize = 0;
    static mut LOG_LEN: usize = 0;

    pub fn write_raw_str(s: &str) {
        if !uart::is_present() {
            return;
        }
        for b in s.bytes() {
            if b == b'\n' {
                uart::write_byte(b'\r');
            }
            uart::write_byte(b);
        }
    }

    pub fn record_bytes(bytes: &[u8]) {
        if LOG_LOCK
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        unsafe {
            let buf = core::ptr::addr_of_mut!(LOG_BUF) as *mut u8;
            let mut head = core::ptr::read(core::ptr::addr_of!(LOG_HEAD));
            let mut len = core::ptr::read(core::ptr::addr_of!(LOG_LEN));
            for &b in bytes {
                buf.add(head).write(b);
                head = (head + 1) % LOG_CAP;
                if len < LOG_CAP {
                    len += 1;
                }
            }
            core::ptr::write(core::ptr::addr_of_mut!(LOG_HEAD), head);
            core::ptr::write(core::ptr::addr_of_mut!(LOG_LEN), len);
        }
        LOG_LOCK.store(false, Ordering::Release);
    }

    pub fn replay_log() {
        if !uart::is_present() {
            return;
        }
        if LOG_LOCK
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        write_raw_str("\n--- [chaOS serial log replay] ---\n");
        unsafe {
            let buf = core::ptr::addr_of!(LOG_BUF) as *const u8;
            let head = core::ptr::read(core::ptr::addr_of!(LOG_HEAD));
            let len = core::ptr::read(core::ptr::addr_of!(LOG_LEN));
            let start = (head + LOG_CAP - len) % LOG_CAP;
            for i in 0..len {
                let b = buf.add((start + i) % LOG_CAP).read();
                if b == b'\n' {
                    uart::write_byte(b'\r');
                }
                uart::write_byte(b);
            }
        }
        write_raw_str("--- [end replay; press Enter for live status] ---\n");
        LOG_LOCK.store(false, Ordering::Release);
    }

    pub fn poll_console() -> bool {
        if !uart::is_present() {
            return false;
        }
        let mut trigger = false;
        // Drain up to 64 pending bytes from the RX FIFO without blocking.
        for _ in 0..64 {
            let Some(b) = uart::try_read_byte() else {
                break;
            };
            if matches!(b, b'\r' | b'\n' | b'r' | b'R' | b'?') {
                trigger = true;
            }
        }
        if trigger {
            replay_log();
        }
        trigger
    }
}

#[cfg(all(feature = "serial", target_arch = "x86_64"))]
mod uart {
    use core::sync::atomic::{AtomicBool, Ordering};

    use crate::arch;

    const COM1: u16 = 0x3F8;
    const TX_MAX_SPINS: u32 = 10_000;

    static PRESENT: AtomicBool = AtomicBool::new(true);

    #[inline]
    pub fn is_present() -> bool {
        PRESENT.load(Ordering::Acquire)
    }

    pub fn init() {
        // Probe COM1 presence: a floating ISA bus returns 0xFF on LSR and fails scratch loopback.
        let lsr = unsafe { arch::inb(COM1 + 5) };
        if lsr == 0xFF {
            PRESENT.store(false, Ordering::Release);
            return;
        }
        unsafe {
            arch::outb(COM1 + 7, 0x5A);
            let s1 = arch::inb(COM1 + 7);
            arch::outb(COM1 + 7, 0xA5);
            let s2 = arch::inb(COM1 + 7);
            if s1 != 0x5A || s2 != 0xA5 {
                PRESENT.store(false, Ordering::Release);
                return;
            }

            arch::outb(COM1 + 1, 0x00);
            arch::outb(COM1 + 3, 0x80);
            arch::outb(COM1, 0x01); // 115200 baud
            arch::outb(COM1 + 1, 0x00);
            arch::outb(COM1 + 3, 0x03); // 8N1
            arch::outb(COM1 + 2, 0xC7);
            arch::outb(COM1 + 4, 0x0B);
        }
        PRESENT.store(true, Ordering::Release);
    }

    pub fn write_byte(byte: u8) {
        if !is_present() {
            return;
        }
        for _ in 0..TX_MAX_SPINS {
            let lsr = unsafe { arch::inb(COM1 + 5) };
            if lsr == 0xFF {
                return;
            }
            if (lsr & 0x20) != 0 {
                unsafe { arch::outb(COM1, byte) };
                return;
            }
            core::hint::spin_loop();
        }
    }

    pub fn try_read_byte() -> Option<u8> {
        if !is_present() {
            return None;
        }
        let lsr = unsafe { arch::inb(COM1 + 5) };
        if lsr == 0xFF || (lsr & 0x01) == 0 {
            None
        } else {
            Some(unsafe { arch::inb(COM1) })
        }
    }
}

#[cfg(all(feature = "serial", target_arch = "aarch64"))]
mod uart {
    use core::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

    /// QEMU `virt` default PL011 UART MMIO base.
    pub const QEMU_VIRT_PL011_BASE: usize = 0x0900_0000;

    // ARM PrimeCell PL011 register offsets (32-bit MMIO).
    const PL011_DR: usize = 0x00;
    const PL011_FR: usize = 0x18;
    const PL011_LCR_H: usize = 0x2C;
    const PL011_CR: usize = 0x30;
    const PL011_IMSC: usize = 0x38;
    const PL011_ICR: usize = 0x44;

    const PL011_FR_BUSY: u32 = 1 << 3;
    const PL011_FR_RXFE: u32 = 1 << 4;
    const PL011_FR_TXFF: u32 = 1 << 5;
    const PL011_LCR_H_8N1_FIFO: u32 = 0x70;
    const PL011_CR_ENABLE_TX_RX: u32 = 0x301;

    // Synopsys DesignWare APB 8250 register indices (shifted by `reg_shift`, default 2 => 4 B stride).
    const DW_REG_RBR_THR: usize = 0; // +0x00
    const DW_REG_IER: usize = 1; // +0x04
    const DW_REG_IIR_FCR: usize = 2; // +0x08
    const DW_REG_LSR: usize = 5; // +0x14
    const DW_OFFSET_USR: usize = 0x7C; // DesignWare UART Status Register
    const DW_IIR_BUSY_DETECT: u32 = 0x07;
    const DW_LSR_DR: u32 = 0x01;
    const DW_LSR_THRE: u32 = 0x20;

    const KIND_PL011: u8 = 0;
    const KIND_DW8250: u8 = 1;

    const TX_MAX_SPINS: u32 = 10_000;

    /// AArch64 MMIO UART backend selector (`arm,pl011` on QEMU `virt`, `snps,dw-apb-uart` on RK3588).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Aarch64Uart {
        Pl011 {
            base: usize,
        },
        Dw8250 {
            base: usize,
            reg_shift: u8,
            reg_io_width: u8,
        },
    }

    static PRESENT: AtomicBool = AtomicBool::new(false);
    static KIND: AtomicU8 = AtomicU8::new(KIND_PL011);
    static BASE: AtomicUsize = AtomicUsize::new(0);
    static REG_SHIFT: AtomicU8 = AtomicU8::new(2);

    #[inline]
    unsafe fn mmio_read32(base: usize, off: usize) -> u32 {
        unsafe { core::ptr::read_volatile((base + off) as *const u32) }
    }

    #[inline]
    unsafe fn mmio_write32(base: usize, off: usize, val: u32) {
        unsafe { core::ptr::write_volatile((base + off) as *mut u32, val) }
    }

    pub fn configure(kind: Aarch64Uart) {
        match kind {
            Aarch64Uart::Pl011 { base } => {
                if base != 0 {
                    BASE.store(base, Ordering::Release);
                    KIND.store(KIND_PL011, Ordering::Release);
                }
            }
            Aarch64Uart::Dw8250 {
                base,
                reg_shift,
                reg_io_width: _,
            } => {
                if base != 0 {
                    BASE.store(base, Ordering::Release);
                    REG_SHIFT.store(reg_shift.min(4), Ordering::Release);
                    KIND.store(KIND_DW8250, Ordering::Release);
                }
            }
        }
    }

    #[inline]
    pub fn is_present() -> bool {
        PRESENT.load(Ordering::Acquire)
    }

    pub fn init() {
        let base = BASE.load(Ordering::Acquire);
        if base == 0 {
            PRESENT.store(false, Ordering::Release);
            return;
        }
        match KIND.load(Ordering::Acquire) {
            KIND_DW8250 => {
                // Preserve BL31/U-Boot baud/LCR (never rewrite LCR/DLAB during init to avoid
                // DW-APB USR.BUSY BUSY_DETECT interrupt storms). Mask IRQs, clear any stale
                // BUSY_DETECT by reading USR, and keep FIFO enabled.
                let shift = REG_SHIFT.load(Ordering::Acquire) as usize;
                unsafe {
                    mmio_write32(base, DW_REG_IER << shift, 0);
                    let iir = mmio_read32(base, DW_REG_IIR_FCR << shift);
                    if (iir & 0x0F) == DW_IIR_BUSY_DETECT {
                        let _ = mmio_read32(base, DW_OFFSET_USR);
                    }
                    mmio_write32(base, DW_REG_IIR_FCR << shift, 0x01); // FIFO enable
                }
            }
            _ => unsafe {
                // PL011: wait for in-flight TX before disabling UART.
                for _ in 0..TX_MAX_SPINS {
                    if (mmio_read32(base, PL011_FR) & PL011_FR_BUSY) == 0 {
                        break;
                    }
                    core::hint::spin_loop();
                }
                mmio_write32(base, PL011_CR, 0);
                mmio_write32(base, PL011_IMSC, 0);
                mmio_write32(base, PL011_ICR, 0x7FF);
                mmio_write32(base, PL011_LCR_H, PL011_LCR_H_8N1_FIFO);
                mmio_write32(base, PL011_CR, PL011_CR_ENABLE_TX_RX);
            },
        }
        PRESENT.store(true, Ordering::Release);
    }

    pub fn write_byte(byte: u8) {
        if !is_present() {
            return;
        }
        let base = BASE.load(Ordering::Acquire);
        match KIND.load(Ordering::Acquire) {
            KIND_DW8250 => {
                let shift = REG_SHIFT.load(Ordering::Acquire) as usize;
                for _ in 0..TX_MAX_SPINS {
                    let lsr = unsafe { mmio_read32(base, DW_REG_LSR << shift) };
                    if (lsr & DW_LSR_THRE) != 0 {
                        unsafe { mmio_write32(base, DW_REG_RBR_THR << shift, byte as u32) };
                        return;
                    }
                    core::hint::spin_loop();
                }
            }
            _ => {
                for _ in 0..TX_MAX_SPINS {
                    let fr = unsafe { mmio_read32(base, PL011_FR) };
                    if (fr & PL011_FR_TXFF) == 0 {
                        unsafe { mmio_write32(base, PL011_DR, byte as u32) };
                        return;
                    }
                    core::hint::spin_loop();
                }
            }
        }
    }

    pub fn try_read_byte() -> Option<u8> {
        if !is_present() {
            return None;
        }
        let base = BASE.load(Ordering::Acquire);
        match KIND.load(Ordering::Acquire) {
            KIND_DW8250 => {
                let shift = REG_SHIFT.load(Ordering::Acquire) as usize;
                let lsr = unsafe { mmio_read32(base, DW_REG_LSR << shift) };
                if (lsr & DW_LSR_DR) == 0 {
                    None
                } else {
                    Some((unsafe { mmio_read32(base, DW_REG_RBR_THR << shift) } & 0xFF) as u8)
                }
            }
            _ => {
                let fr = unsafe { mmio_read32(base, PL011_FR) };
                if (fr & PL011_FR_RXFE) != 0 {
                    None
                } else {
                    Some((unsafe { mmio_read32(base, PL011_DR) } & 0xFF) as u8)
                }
            }
        }
    }
}

#[cfg(all(feature = "serial", target_arch = "aarch64"))]
pub use uart::{Aarch64Uart, QEMU_VIRT_PL011_BASE, configure as configure_aarch64_uart};

pub fn init() {
    #[cfg(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64")))]
    uart::init();
}

/// Non-blocking UART RX read; returns `None` when no byte is available or `serial` is disabled.
pub fn try_read_byte() -> Option<u8> {
    #[cfg(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        uart::try_read_byte()
    }
    #[cfg(not(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        None
    }
}

/// Write the buffered boot/runtime log directly to the UART without re-recording it.
pub fn replay_log() {
    #[cfg(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64")))]
    log_core::replay_log();
}

/// Poll UART RX non-blockingly; replays the buffered log on `Enter`/`r`/`?` and returns `true`.
pub fn poll_console() -> bool {
    #[cfg(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        log_core::poll_console()
    }
    #[cfg(not(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        false
    }
}

pub struct LogWriter;

impl fmt::Write for LogWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        #[cfg(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            log_core::record_bytes(s.as_bytes());
            log_core::write_raw_str(s);
        }
        #[cfg(not(all(feature = "serial", any(target_arch = "x86_64", target_arch = "aarch64"))))]
        let _ = s;
        Ok(())
    }
}

#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => {{
        #[allow(unused_imports)]
        use core::fmt::Write as _;
        let _ = core::write!($crate::serial::LogWriter, $($arg)*);
    }};
}

#[macro_export]
macro_rules! kprintln {
    () => {
        $crate::kprint!("\n")
    };
    ($($arg:tt)*) => {{
        #[allow(unused_imports)]
        use core::fmt::Write as _;
        let _ = core::writeln!($crate::serial::LogWriter, $($arg)*);
    }};
}
