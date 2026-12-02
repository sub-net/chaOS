//! COM1 (0x3F8) 16550 UART serial logger (no-op when `feature = "serial"` is disabled).

use core::fmt;

#[cfg(feature = "serial")]
mod uart {
    use core::arch::asm;

    const COM1: u16 = 0x3F8;

    #[inline]
    unsafe fn outb(port: u16, val: u8) {
        unsafe {
            asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
        }
    }

    #[inline]
    unsafe fn inb(port: u16) -> u8 {
        let val: u8;
        unsafe {
            asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags));
        }
        val
    }

    pub fn init() {
        unsafe {
            outb(COM1 + 1, 0x00);
            outb(COM1 + 3, 0x80);
            outb(COM1, 0x01); // 115200 baud
            outb(COM1 + 1, 0x00);
            outb(COM1 + 3, 0x03); // 8N1
            outb(COM1 + 2, 0xC7);
            outb(COM1 + 4, 0x0B);
        }
    }

    pub fn write_byte(byte: u8) {
        for _ in 0..100_000u32 {
            let lsr = unsafe { inb(COM1 + 5) };
            if (lsr & 0x20) != 0 {
                unsafe { outb(COM1, byte) };
                return;
            }
            core::hint::spin_loop();
        }
    }
}

pub fn init() {
    #[cfg(feature = "serial")]
    uart::init();
}

pub struct LogWriter;

impl fmt::Write for LogWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        #[cfg(feature = "serial")]
        {
            for b in s.bytes() {
                if b == b'\n' {
                    uart::write_byte(b'\r');
                }
                uart::write_byte(b);
            }
        }
        #[cfg(not(feature = "serial"))]
        let _ = s;
        Ok(())
    }
}

#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => {{
        use core::fmt::Write;
        let _ = write!($crate::serial::LogWriter, $($arg)*);
    }};
}

#[macro_export]
macro_rules! kprintln {
    () => {
        $crate::kprint!("\n")
    };
    ($($arg:tt)*) => {{
        $crate::kprint!($($arg)*);
        $crate::kprint!("\n");
    }};
}
