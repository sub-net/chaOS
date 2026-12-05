//! COM1 (0x3F8) 16550 UART serial logger with a 16 KiB circular replay buffer
//! and non-blocking keypress console (`feature = "serial"`).

use core::fmt;

#[cfg(all(feature = "serial", target_arch = "x86_64"))]
mod uart {
    use core::sync::atomic::{AtomicBool, Ordering};

    use crate::arch;

    const COM1: u16 = 0x3F8;
    const LOG_CAP: usize = 16 * 1024;
    const TX_MAX_SPINS: u32 = 10_000;

    static PRESENT: AtomicBool = AtomicBool::new(true);
    static LOG_LOCK: AtomicBool = AtomicBool::new(false);
    static mut LOG_BUF: [u8; LOG_CAP] = [0; LOG_CAP];
    static mut LOG_HEAD: usize = 0;
    static mut LOG_LEN: usize = 0;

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
        if !PRESENT.load(Ordering::Acquire) {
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

    pub fn write_raw_str(s: &str) {
        if !PRESENT.load(Ordering::Acquire) {
            return;
        }
        for b in s.bytes() {
            if b == b'\n' {
                write_byte(b'\r');
            }
            write_byte(b);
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

    pub fn try_read_byte() -> Option<u8> {
        if !PRESENT.load(Ordering::Acquire) {
            return None;
        }
        let lsr = unsafe { arch::inb(COM1 + 5) };
        if lsr == 0xFF || (lsr & 0x01) == 0 {
            None
        } else {
            Some(unsafe { arch::inb(COM1) })
        }
    }

    pub fn replay_log() {
        if !PRESENT.load(Ordering::Acquire) {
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
                    write_byte(b'\r');
                }
                write_byte(b);
            }
        }
        write_raw_str("--- [end replay; press Enter for live status] ---\n");
        LOG_LOCK.store(false, Ordering::Release);
    }

    pub fn poll_console() -> bool {
        if !PRESENT.load(Ordering::Acquire) {
            return false;
        }
        let mut trigger = false;
        // Drain up to 64 pending bytes from the 16550 RX FIFO without blocking.
        for _ in 0..64 {
            let Some(b) = try_read_byte() else {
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

pub fn init() {
    #[cfg(all(feature = "serial", target_arch = "x86_64"))]
    uart::init();
}

/// Non-blocking COM1 RX read; returns `None` when no byte is available or `serial` is disabled.
pub fn try_read_byte() -> Option<u8> {
    #[cfg(all(feature = "serial", target_arch = "x86_64"))]
    {
        uart::try_read_byte()
    }
    #[cfg(not(all(feature = "serial", target_arch = "x86_64")))]
    {
        None
    }
}

/// Write the buffered boot/runtime log directly to COM1 without re-recording it.
pub fn replay_log() {
    #[cfg(all(feature = "serial", target_arch = "x86_64"))]
    uart::replay_log();
}

/// Poll COM1 RX non-blockingly; replays the buffered log on `Enter`/`r`/`?` and returns `true`.
pub fn poll_console() -> bool {
    #[cfg(all(feature = "serial", target_arch = "x86_64"))]
    {
        uart::poll_console()
    }
    #[cfg(not(all(feature = "serial", target_arch = "x86_64")))]
    {
        false
    }
}

pub struct LogWriter;

impl fmt::Write for LogWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        #[cfg(all(feature = "serial", target_arch = "x86_64"))]
        {
            uart::record_bytes(s.as_bytes());
            uart::write_raw_str(s);
        }
        #[cfg(not(all(feature = "serial", target_arch = "x86_64")))]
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
