//! Low-level x86_64 architecture primitives shared across `chaOS` kernel modules.
//!
//! Centralizes port I/O (`inb`/`outb`/`inl`/`io_wait`), model-specific register
//! access (`rdmsr`/`wrmsr`), and serialized timestamp reads (`rdtsc`).

#![allow(dead_code)]

#[cfg(target_arch = "x86_64")]
use core::arch::asm;

/// Read a single byte from an x86 I/O port.
///
/// # Safety
/// Caller must ensure `port` is a valid hardware I/O port accessible in Ring 0.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        asm!(
            "in al, dx",
            in("dx") port,
            out("al") val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val
}

/// Write a single byte to an x86 I/O port.
///
/// # Safety
/// Caller must ensure `port` is a valid hardware I/O port accessible in Ring 0
/// and `val` is safe to write.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!(
            "out dx, al",
            in("dx") port,
            in("al") val,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Read a 32-bit value from an x86 I/O port.
///
/// # Safety
/// Caller must ensure `port` is a valid 32-bit hardware I/O port accessible in Ring 0.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe {
        asm!(
            "in eax, dx",
            in("dx") port,
            out("eax") val,
            options(nomem, nostack, preserves_flags),
        );
    }
    val
}

/// Perform a short ISA I/O bus delay by writing to legacy POST port `0x80`.
///
/// # Safety
/// Must be called in Ring 0 on x86_64 where port `0x80` is an unused diagnostic port.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn io_wait() {
    unsafe {
        asm!(
            "out 0x80, al",
            in("al") 0u8,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Read a 64-bit Model-Specific Register (`RDMSR`).
///
/// # Safety
/// Caller must ensure `msr` is implemented on the current CPU and readable in Ring 0.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn rdmsr(msr: u32) -> u64 {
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

/// Write a 64-bit Model-Specific Register (`WRMSR`).
///
/// Intentionally omits `nomem` because MSR writes (e.g. x2APIC EOI, EFER, APIC base)
/// can serialize or act as memory-ordering boundaries.
///
/// # Safety
/// Caller must ensure `msr` is writable in Ring 0 and `val` is valid for that MSR.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn wrmsr(msr: u32, val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") lo,
            in("edx") hi,
            options(nostack, preserves_flags),
        );
    }
}

/// Read the serialized 64-bit Time-Stamp Counter (`LFENCE; RDTSC`).
#[inline]
pub fn rdtsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let lo: u32;
        let hi: u32;
        unsafe {
            asm!(
                "lfence",
                "rdtsc",
                out("eax") lo,
                out("edx") hi,
                options(nomem, nostack, preserves_flags),
            );
        }
        ((hi as u64) << 32) | (lo as u64)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}
