//! Calibrated monotonic nanosecond clock (`feature = "time"`).
//!
//! Calibrates `RDTSC` using the best available hardware reference:
//! 1. `CPUID` leaf `0x15` (TSC / core crystal clock ratio)
//! 2. KVM hypervisor `CPUID` leaf `0x4000_0010` (exact TSC kHz)
//! 3. ACPI `FADT` (`FACP`) 3.579545 MHz PM Timer (~10 ms window, when `acpi` is enabled)
//! 4. `CPUID` leaf `0x16` (processor base frequency MHz)
//! 5. Legacy 8254 PIT Channel 2 (~10 ms fallback)

use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::arch;

#[cfg(target_arch = "x86_64")]
const ACPI_PM_TIMER_HZ: u64 = 3_579_545;
#[cfg(target_arch = "x86_64")]
const PIT_HZ: u64 = 1_193_182;
#[cfg(target_arch = "x86_64")]
const IO_POLL_MAX_SPINS: u32 = 500_000;

/// ACPI FADT `Flags` bit 8: PM timer is 32-bit (otherwise 24-bit).
const FADT_FLAG_TMR_VAL_EXT: u32 = 1 << 8;
/// ACPI FADT `Flags` bit 20: Hardware-Reduced ACPI (no fixed-function PM timer).
const FADT_FLAG_HW_REDUCED_ACPI: u32 = 1 << 20;

static BOOT_TSC: AtomicU64 = AtomicU64::new(0);
static TSC_HZ: AtomicU64 = AtomicU64::new(1_000_000_000);
static SOURCE_TAG: AtomicU8 = AtomicU8::new(0);

/// Calibration source used to determine `TSC_HZ`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ClockSource {
    Uncalibrated = 0,
    Cpuid15 = 1,
    KvmCpuid = 2,
    AcpiPmTimer = 3,
    Cpuid16 = 4,
    Pit8254 = 5,
    ArmGenericTimer = 6,
}

impl ClockSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::Uncalibrated => "uncalibrated",
            Self::Cpuid15 => "cpuid-0x15",
            Self::KvmCpuid => "kvm-cpuid",
            Self::AcpiPmTimer => "acpi-pm-timer",
            Self::Cpuid16 => "cpuid-0x16",
            Self::Pit8254 => "pit-8254",
            Self::ArmGenericTimer => "arm-generic-timer",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Cpuid15,
            2 => Self::KvmCpuid,
            3 => Self::AcpiPmTimer,
            4 => Self::Cpuid16,
            5 => Self::Pit8254,
            6 => Self::ArmGenericTimer,
            _ => Self::Uncalibrated,
        }
    }
}

/// Summary of the calibrated monotonic clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockInfo {
    pub tsc_hz: u64,
    pub source: ClockSource,
}

/// ACPI PM Timer I/O port parameters extracted from FADT (`FACP`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcpiPmTimer {
    pub io_port: u16,
    pub is_32bit: bool,
}

/// Parse ACPI PM Timer port and width from raw `FACP` (FADT) table bytes.
pub fn parse_fadt_pm_timer(table: &[u8]) -> Option<AcpiPmTimer> {
    if table.len() < 116 || &table[..4] != b"FACP" {
        return None;
    }
    let sdt_len = u32::from_le_bytes(table[4..8].try_into().unwrap()) as usize;
    if sdt_len < 116 || sdt_len > table.len() {
        return None;
    }
    let table = &table[..sdt_len];

    let flags = u32::from_le_bytes(table[112..116].try_into().unwrap());
    if (flags & FADT_FLAG_HW_REDUCED_ACPI) != 0 {
        return None;
    }
    let pm_tmr_len = table[91];
    if pm_tmr_len != 4 {
        return None;
    }
    let is_32bit = (flags & FADT_FLAG_TMR_VAL_EXT) != 0;

    // Prefer ACPI 2.0+ X_PM_TMR_BLK Generic Address Structure at offset 208 when valid.
    if table.len() >= 220 {
        let addr_space = table[208];
        let addr = u64::from_le_bytes(table[212..220].try_into().unwrap());
        if addr_space == 1 && addr != 0 && addr <= u16::MAX as u64 {
            return Some(AcpiPmTimer {
                io_port: addr as u16,
                is_32bit,
            });
        }
    }

    let legacy_port = u32::from_le_bytes(table[76..80].try_into().unwrap());
    if legacy_port != 0 && legacy_port <= u16::MAX as u32 {
        return Some(AcpiPmTimer {
            io_port: legacy_port as u16,
            is_32bit,
        });
    }

    None
}

/// Read the raw serialized 64-bit x86_64 Time-Stamp Counter (`LFENCE; RDTSC`).
#[inline]
pub fn rdtsc() -> u64 {
    arch::rdtsc()
}

/// Initialize and calibrate the monotonic clock.
pub fn init(pm_timer: Option<AcpiPmTimer>) -> ClockInfo {
    let (hz, source) = calibrate(pm_timer);
    let hz = hz.max(1);
    TSC_HZ.store(hz, Ordering::Release);
    SOURCE_TAG.store(source as u8, Ordering::Release);
    BOOT_TSC.store(rdtsc(), Ordering::Release);
    ClockInfo { tsc_hz: hz, source }
}

/// Return calibrated TSC frequency in Hz.
#[inline]
pub fn tsc_hz() -> u64 {
    TSC_HZ.load(Ordering::Acquire)
}

/// Return current clock calibration metadata.
pub fn info() -> ClockInfo {
    ClockInfo {
        tsc_hz: tsc_hz(),
        source: ClockSource::from_u8(SOURCE_TAG.load(Ordering::Acquire)),
    }
}

/// Return monotonic nanoseconds elapsed since `chaOS` boot clock initialization.
#[inline]
pub fn now_ns() -> u64 {
    let delta = rdtsc().saturating_sub(BOOT_TSC.load(Ordering::Acquire));
    let hz = TSC_HZ.load(Ordering::Acquire).max(1);
    ((delta as u128 * 1_000_000_000u128) / (hz as u128)) as u64
}

/// Return monotonic microseconds elapsed since boot.
#[inline]
pub fn now_us() -> u64 {
    now_ns() / 1_000
}

/// Return monotonic milliseconds elapsed since boot.
#[inline]
pub fn now_ms() -> u64 {
    now_ns() / 1_000_000
}

/// Busy-wait for at least `ns` nanoseconds.
pub fn delay_ns(ns: u64) {
    let target = now_ns().saturating_add(ns);
    while now_ns() < target {
        core::hint::spin_loop();
    }
}

/// Busy-wait for at least `us` microseconds.
pub fn delay_us(us: u64) {
    delay_ns(us.saturating_mul(1_000));
}

/// Sleep until the hardware counter (`CNTVCT_EL0` on AArch64, `RDTSC` on x86_64)
/// reaches `target_ticks` without cumulative drift.
///
/// On AArch64 with `idt` + GICv3 active, arms `CNTV_CVAL_EL0 = target_ticks` and
/// enters race-free `WFI` (returning `true`). Falls back to spin-waiting (`false`)
/// when timer interrupts are unavailable.
pub fn wait_until_ticks(target_ticks: u64) -> bool {
    #[cfg(all(target_arch = "aarch64", feature = "idt"))]
    if crate::gicv3::is_ready_on_current_core() {
        let mut slept = false;
        while rdtsc() < target_ticks {
            arch::arm_vtimer_cval(target_ticks);
            arch::wfi_and_service_irq();
            slept = true;
        }
        arch::disarm_vtimer();
        return slept;
    }

    while rdtsc() < target_ticks {
        core::hint::spin_loop();
    }
    false
}

#[cfg(target_arch = "x86_64")]
fn calibrate(pm_timer: Option<AcpiPmTimer>) -> (u64, ClockSource) {
    use core::arch::x86_64::__cpuid;

    let leaf0 = __cpuid(0);

    // 1. Architectural CPUID 0x15 (TSC / crystal ratio)
    if leaf0.eax >= 0x15 {
        let l15 = __cpuid(0x15);
        if l15.eax != 0 && l15.ebx != 0 && l15.ecx != 0 {
            let hz = ((l15.ecx as u128) * (l15.ebx as u128) / (l15.eax as u128)) as u64;
            if hz >= 1_000_000 {
                return (hz, ClockSource::Cpuid15);
            }
        }
    }

    // 2. KVM hypervisor CPUID 0x4000_0010 (exact TSC frequency in kHz)
    let leaf1 = __cpuid(1);
    if (leaf1.ecx & (1 << 31)) != 0 {
        let hv = __cpuid(0x4000_0000);
        let mut sig = [0u8; 12];
        sig[0..4].copy_from_slice(&hv.ebx.to_le_bytes());
        sig[4..8].copy_from_slice(&hv.ecx.to_le_bytes());
        sig[8..12].copy_from_slice(&hv.edx.to_le_bytes());
        if &sig == b"KVMKVMKVM\0\0\0" && hv.eax >= 0x4000_0010 {
            let timing = __cpuid(0x4000_0010);
            if timing.eax != 0 {
                return ((timing.eax as u64) * 1_000, ClockSource::KvmCpuid);
            }
        }
    }

    // 3. ACPI PM Timer (3.579545 MHz) over ~10 ms
    if let Some(pm) = pm_timer
        && let Some(hz) = calibrate_via_acpi_pm(pm)
    {
        return (hz, ClockSource::AcpiPmTimer);
    }

    // 4. CPUID 0x16 processor base frequency (MHz)
    if leaf0.eax >= 0x16 {
        let l16 = __cpuid(0x16);
        let mhz = (l16.eax & 0xFFFF) as u64;
        if mhz >= 100 {
            return (mhz * 1_000_000, ClockSource::Cpuid16);
        }
    }

    // 5. PIT Channel 2 fallback (~10 ms)
    if let Some(hz) = calibrate_via_pit() {
        return (hz, ClockSource::Pit8254);
    }

    (1_000_000_000, ClockSource::Uncalibrated)
}

#[cfg(target_arch = "x86_64")]
fn calibrate_via_acpi_pm(pm: AcpiPmTimer) -> Option<u64> {
    let mask: u32 = if pm.is_32bit { 0xFFFF_FFFF } else { 0x00FF_FFFF };
    // ~10 ms of 3.579545 MHz ticks
    let target_ticks: u32 = 35_795;

    let raw0 = unsafe { arch::inl(pm.io_port) };
    if raw0 == 0xFFFF_FFFF && unsafe { arch::inl(pm.io_port) } == 0xFFFF_FFFF {
        return None;
    }
    let t0 = raw0 & mask;
    let c0 = rdtsc();

    for _ in 0..IO_POLL_MAX_SPINS {
        let t1 = unsafe { arch::inl(pm.io_port) } & mask;
        let elapsed = t1.wrapping_sub(t0) & mask;
        if elapsed >= target_ticks {
            let c1 = rdtsc();
            let dtsc = c1.saturating_sub(c0);
            if dtsc > 0 {
                let hz = ((dtsc as u128) * (ACPI_PM_TIMER_HZ as u128) / (elapsed as u128)) as u64;
                if hz >= 10_000_000 {
                    return Some(hz);
                }
            }
            return None;
        }
        core::hint::spin_loop();
    }
    None
}

#[cfg(target_arch = "x86_64")]
fn calibrate_via_pit() -> Option<u64> {
    // 10 ms at 1.193182 MHz = 11,932 ticks
    let ticks: u16 = 11_932;
    unsafe {
        // Mask port 0x61 safely (preserve bits 0,2,3; clear speaker bit 1 & status bits 4..7),
        // then assert PIT Ch2 gate (bit 0).
        let p61 = (arch::inb(0x61) & 0x0D) | 0x01;
        arch::outb(0x61, p61);
        // Channel 2, lobyte/hibyte, mode 0 (interrupt on terminal count)
        arch::outb(0x43, 0xB0);
        arch::outb(0x42, (ticks & 0xFF) as u8);
        arch::outb(0x42, (ticks >> 8) as u8);
    }

    // Immediately after loading Mode 0 count, PIT OUT2 (bit 5) must be 0.
    // A missing PIT / floating ISA bus reads 0xFF (bit 5 == 1) and is rejected here.
    let init_status = unsafe { arch::inb(0x61) };
    if init_status == 0xFF || (init_status & 0x20) != 0 {
        return None;
    }

    let c0 = rdtsc();
    for _ in 0..IO_POLL_MAX_SPINS {
        let status = unsafe { arch::inb(0x61) };
        if status == 0xFF {
            return None;
        }
        if (status & 0x20) != 0 {
            let c1 = rdtsc();
            let dtsc = c1.saturating_sub(c0);
            if dtsc > 0 {
                let hz = ((dtsc as u128) * (PIT_HZ as u128) / (ticks as u128)) as u64;
                if hz >= 10_000_000 {
                    return Some(hz);
                }
            }
            return None;
        }
        core::hint::spin_loop();
    }
    None
}

#[cfg(target_arch = "aarch64")]
fn calibrate(_pm_timer: Option<AcpiPmTimer>) -> (u64, ClockSource) {
    let hz = arch::cntfrq_el0();
    if hz > 0 {
        (hz, ClockSource::ArmGenericTimer)
    } else {
        (1_000_000_000, ClockSource::Uncalibrated)
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn calibrate(_pm_timer: Option<AcpiPmTimer>) -> (u64, ClockSource) {
    (1_000_000_000, ClockSource::Uncalibrated)
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::vec;

    #[test]
    fn parse_fadt_extracts_pm_timer_port_and_width() {
        let mut fadt = vec![0u8; 128];
        fadt[0..4].copy_from_slice(b"FACP");
        fadt[4..8].copy_from_slice(&128u32.to_le_bytes());
        fadt[76..80].copy_from_slice(&0x0608u32.to_le_bytes());
        fadt[91] = 4;
        fadt[112..116].copy_from_slice(&(1u32 << 8).to_le_bytes()); // 32-bit timer

        let pm = parse_fadt_pm_timer(&fadt).expect("valid FADT PM timer");
        assert_eq!(pm.io_port, 0x0608);
        assert!(pm.is_32bit);
    }
}
