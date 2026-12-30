//! Clean-room ARM GICv3 interrupt controller driver (`GICD`, `GICR`, `ICC_*_EL1`).
//!
//! Configures Distributor (`ARE_NS | EnableGrp1NS`), wakes the boot core's
//! Redistributor matched via `MPIDR_EL1` against `GICR_TYPER`, enables Non-Secure
//! Group-1 Generic Timer PPIs (27 Virtual Timer, 30 Non-Secure Physical Timer),
//! and initializes the EL1 CPU system-register interface (`ICC_*_EL1`).

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Architectural PPI INTID for the EL1 Virtual Timer (`CNTV_*_EL0`).
pub const PPI_VTIMER: u32 = 27;
/// Architectural PPI INTID for the EL1 Non-Secure Physical Timer (`CNTP_*_EL0`).
pub const PPI_PTIMER_NS: u32 = 30;
/// QEMU `virt` default GICv3 Distributor physical base.
pub const QEMU_VIRT_GICD_BASE: u64 = 0x0800_0000;
/// QEMU `virt` default GICv3 Redistributor physical base.
pub const QEMU_VIRT_GICR_BASE: u64 = 0x080A_0000;
/// QEMU `virt` default GICv3 Redistributor region length (16 cores × 128 KiB).
pub const QEMU_VIRT_GICR_SIZE: u64 = 0x0020_0000;

// GICD (Distributor) register offsets
#[cfg(target_arch = "aarch64")]
const GICD_CTLR: usize = 0x0000;
#[cfg(target_arch = "aarch64")]
const GICD_IGROUPR: usize = 0x0080;
#[cfg(target_arch = "aarch64")]
const GICD_ISENABLER: usize = 0x0100;
#[cfg(target_arch = "aarch64")]
const GICD_IPRIORITYR: usize = 0x0400;
#[cfg(target_arch = "aarch64")]
const GICD_IROUTER: usize = 0x6000;

#[cfg(target_arch = "aarch64")]
const GICD_CTLR_ENABLE_GRP1_NS: u32 = 1 << 1;
#[cfg(target_arch = "aarch64")]
const GICD_CTLR_ARE_NS: u32 = 1 << 4;
#[cfg(target_arch = "aarch64")]
const GICD_CTLR_RWP: u32 = 1 << 31;

// GICR (Redistributor) register offsets
#[cfg(target_arch = "aarch64")]
const GICR_IIDR: usize = 0x0004;
#[cfg(target_arch = "aarch64")]
const GICR_TYPER: usize = 0x0008;
#[cfg(target_arch = "aarch64")]
const GICR_WAKER: usize = 0x0014;
#[cfg(target_arch = "aarch64")]
const GICR_PWRR: usize = 0x0024;
#[cfg(target_arch = "aarch64")]
const GICR_SGI_OFFSET: usize = 0x1_0000;
#[cfg(target_arch = "aarch64")]
const GICR_IGROUPR0: usize = 0x0080;
#[cfg(target_arch = "aarch64")]
const GICR_ISENABLER0: usize = 0x0100;
#[cfg(target_arch = "aarch64")]
const GICR_IPRIORITYR: usize = 0x0400;
#[cfg(target_arch = "aarch64")]
const GICR_IGRPMODR0: usize = 0x0D00;

#[cfg(any(target_arch = "aarch64", test))]
const GICR_IIDR_IMPLEMENTER_ARM: u32 = 0x43B;
#[cfg(any(target_arch = "aarch64", test))]
const GICR_IIDR_PRODUCT_GIC600: u32 = 0x02;
#[cfg(any(target_arch = "aarch64", test))]
const GICR_IIDR_PRODUCT_GIC600AE: u32 = 0x03;
#[cfg(any(target_arch = "aarch64", test))]
const GICR_IIDR_PRODUCT_GIC700: u32 = 0x04;
#[cfg(target_arch = "aarch64")]
const GICR_PWRR_RDPD: u32 = 1 << 0;
#[cfg(target_arch = "aarch64")]
const GICR_PWRR_RDGPO: u32 = 1 << 3;

#[cfg(target_arch = "aarch64")]
const GICR_WAKER_PROCESSOR_SLEEP: u32 = 1 << 1;
#[cfg(target_arch = "aarch64")]
const GICR_WAKER_CHILDREN_ASLEEP: u32 = 1 << 2;
#[cfg(target_arch = "aarch64")]
const GICR_TYPER_VLPIS: u64 = 1 << 1;
#[cfg(target_arch = "aarch64")]
const GICR_TYPER_LAST: u64 = 1 << 4;

#[cfg(target_arch = "aarch64")]
const GIC_WAIT_MAX_SPINS: u32 = 1_000_000;

static INITIALIZED: AtomicBool = AtomicBool::new(false);
pub(crate) static GICD_BASE: AtomicU64 = AtomicU64::new(0);
pub(crate) static GICR_REGION_BASE: AtomicU64 = AtomicU64::new(0);
pub(crate) static GICR_REGION_SIZE: AtomicU64 = AtomicU64::new(0);
static GICR_CORE_BASE: AtomicU64 = AtomicU64::new(0);
static SECONDARY_INIT_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_SECONDARY_GICR_BASE: AtomicU64 = AtomicU64::new(0);

/// Return `true` when `GICR_IIDR` identifies an ARM GIC-600/600AE/700 redistributor
/// that implements `GICR_PWRR` (`+0x0024`, `RDPD`/`RDAG` power control).
#[cfg(any(target_arch = "aarch64", test))]
#[inline]
const fn is_gic600_family_iidr(iidr: u32) -> bool {
    let implementer = iidr & 0xFFF;
    let product = (iidr >> 24) & 0xFF;
    implementer == GICR_IIDR_IMPLEMENTER_ARM
        && matches!(
            product,
            GICR_IIDR_PRODUCT_GIC600 | GICR_IIDR_PRODUCT_GIC600AE | GICR_IIDR_PRODUCT_GIC700
        )
}

/// Summary of the initialized GICv3 controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gicv3Info {
    pub gicd_base: u64,
    pub gicr_base: u64,
    pub mpidr_affinity: u32,
}

/// Pack `MPIDR_EL1` affinity bits (`Aff3[39:32], Aff2..Aff0[23:0]`) into the
/// 32-bit affinity format stored in `GICR_TYPER[63:32]`.
#[inline]
pub const fn mpidr_to_gicr_affinity(mpidr: u64) -> u32 {
    let aff3 = ((mpidr >> 32) & 0xFF) as u32;
    let aff2_0 = (mpidr & 0x00FF_FFFF) as u32;
    (aff3 << 24) | aff2_0
}

/// Return `true` when GICv3 has been initialized on the boot core.
#[inline]
pub fn is_initialized() -> bool {
    INITIALIZED.load(Ordering::Acquire)
}

/// Return `true` when GICv3 is initialized globally AND enabled on the calling CPU
/// (`ICC_SRE_EL1.SRE == 1` and `ICC_IGRPEN1_EL1.Enable == 1`).
///
/// Must be checked before entering `WFI` on any core so a secondary core whose
/// GICR / CPU interface failed to initialize can never deadlock in `WFI`.
#[inline]
pub fn is_ready_on_current_core() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        if !INITIALIZED.load(Ordering::Acquire) {
            return false;
        }
        let sre: u64;
        unsafe {
            core::arch::asm!(
                "mrs {sre}, S3_0_C12_C12_5",
                sre = out(reg) sre,
                options(nomem, nostack, preserves_flags),
            );
        }
        if (sre & 1) == 0 {
            return false;
        }
        let grp1: u64;
        unsafe {
            core::arch::asm!(
                "mrs {grp1}, S3_0_C12_C12_7",
                grp1 = out(reg) grp1,
                options(nomem, nostack, preserves_flags),
            );
        }
        (grp1 & 1) != 0
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        INITIALIZED.load(Ordering::Acquire)
    }
}

/// Return the boot core's Redistributor physical base address (`0` if uninitialized).
#[inline]
pub fn boot_gicr_base() -> u64 {
    GICR_CORE_BASE.load(Ordering::Acquire)
}

/// Return the number of secondary cores whose GICR + `ICC_*_EL1` were initialized via [`init_secondary`].
#[inline]
pub fn secondary_init_count() -> u64 {
    SECONDARY_INIT_COUNT.load(Ordering::Acquire)
}

/// Return the physical Redistributor base address of the most recently initialized secondary core.
#[inline]
pub fn last_secondary_gicr_base() -> u64 {
    LAST_SECONDARY_GICR_BASE.load(Ordering::Acquire)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mmio_read32(base: u64, off: usize) -> u32 {
    unsafe { core::ptr::read_volatile((base as usize + off) as *const u32) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mmio_write32(base: u64, off: usize, val: u32) {
    unsafe { core::ptr::write_volatile((base as usize + off) as *mut u32, val) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mmio_write8(base: u64, off: usize, val: u8) {
    unsafe { core::ptr::write_volatile((base as usize + off) as *mut u8, val) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mmio_read64(base: u64, off: usize) -> u64 {
    unsafe { core::ptr::read_volatile((base as usize + off) as *const u64) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mmio_write64(base: u64, off: usize, val: u64) {
    unsafe { core::ptr::write_volatile((base as usize + off) as *mut u64, val) }
}

#[cfg(target_arch = "aarch64")]
fn wait_gicd_rwp(gicd: u64) -> bool {
    for _ in 0..GIC_WAIT_MAX_SPINS {
        if (unsafe { mmio_read32(gicd, GICD_CTLR) } & GICD_CTLR_RWP) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

/// ARM GIC-600/600AE/700 Redistributor power-on sequence (TRM §§3.6.1 & 4.4.5):
/// clear `GICR_PWRR.RDPD` (bit 0) and poll `RDPD == 0 && RDGPO (bit 3) == 0`,
/// re-issuing the write if ignored during an active group transition.
///
/// Returns `true` when powered on (or when not a GIC-600 family / Secure-only RAZ),
/// and `false` on timeout so callers fail closed instead of proceeding to `GICR_WAKER`.
#[cfg(target_arch = "aarch64")]
unsafe fn power_up_gic600_redistributor(rd_base: u64) -> bool {
    let iidr = unsafe { mmio_read32(rd_base, GICR_IIDR) };
    if !is_gic600_family_iidr(iidr) {
        return true;
    }
    let pwrr = unsafe { mmio_read32(rd_base, GICR_PWRR) };
    if (pwrr & (GICR_PWRR_RDPD | GICR_PWRR_RDGPO)) == 0 {
        return true;
    }
    for _ in 0..GIC_WAIT_MAX_SPINS {
        unsafe {
            mmio_write32(rd_base, GICR_PWRR, 0);
        }
        let cur = unsafe { mmio_read32(rd_base, GICR_PWRR) };
        if (cur & (GICR_PWRR_RDPD | GICR_PWRR_RDGPO)) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

#[cfg(target_arch = "aarch64")]
unsafe fn init_current_core_gicr(gicr_base: u64, gicr_size: u64) -> Option<(u64, u32)> {
    // Locate this core's Redistributor frame by matching MPIDR affinity against GICR_TYPER.
    let target_aff = mpidr_to_gicr_affinity(crate::arch::mpidr_affinity());
    let gicr_end = gicr_base.checked_add(gicr_size)?;
    let mut rd = gicr_base;
    let mut found_rd = None;

    while rd + 0x2_0000 <= gicr_end {
        let typer = unsafe { mmio_read64(rd, GICR_TYPER) };
        let aff = (typer >> 32) as u32;
        if aff == target_aff {
            found_rd = Some(rd);
            break;
        }
        if (typer & GICR_TYPER_LAST) != 0 {
            break;
        }
        let stride: u64 = if (typer & GICR_TYPER_VLPIS) != 0 {
            0x4_0000
        } else {
            0x2_0000
        };
        rd = rd.saturating_add(stride);
    }

    let rd_base = found_rd?;

    // ARM GIC-600/600AE/700: power on Redistributor (`RDPD == 0 && RDGPO == 0`)
    // before touching `GICR_WAKER`; fail closed on timeout.
    if !unsafe { power_up_gic600_redistributor(rd_base) } {
        return None;
    }

    // Wake Redistributor (`ProcessorSleep = 0`, wait `ChildrenAsleep == 0`); fail closed on timeout.
    let mut awake = false;
    unsafe {
        let waker = mmio_read32(rd_base, GICR_WAKER) & !GICR_WAKER_PROCESSOR_SLEEP;
        mmio_write32(rd_base, GICR_WAKER, waker);
        for _ in 0..GIC_WAIT_MAX_SPINS {
            if (mmio_read32(rd_base, GICR_WAKER) & GICR_WAKER_CHILDREN_ASLEEP) == 0 {
                awake = true;
                break;
            }
            core::hint::spin_loop();
        }
    }
    if !awake {
        return None;
    }

    // Configure SGI/PPI bank: Group 1 Non-Secure, priority 0x80, enable PPI 27 & 30.
    let sgi_base = rd_base + GICR_SGI_OFFSET as u64;
    unsafe {
        mmio_write32(sgi_base, GICR_IGROUPR0, 0xFFFF_FFFF);
        mmio_write32(sgi_base, GICR_IGRPMODR0, 0x0000_0000);
        mmio_write8(sgi_base, GICR_IPRIORITYR + PPI_VTIMER as usize, 0x80);
        mmio_write8(sgi_base, GICR_IPRIORITYR + PPI_PTIMER_NS as usize, 0x80);
        mmio_write32(
            sgi_base,
            GICR_ISENABLER0,
            (1u32 << PPI_VTIMER) | (1u32 << PPI_PTIMER_NS),
        );
    }

    // Enable EL1 GICv3 CPU system-register interface (`ICC_*_EL1`).
    unsafe {
        core::arch::asm!(
            "mrs x9, S3_0_C12_C12_5",       // ICC_SRE_EL1
            "orr x9, x9, #0x1",             // SRE = 1
            "msr S3_0_C12_C12_5, x9",
            "isb",
            "mov x9, #0xff",
            "msr S3_0_C4_C6_0, x9",         // ICC_PMR_EL1 = 0xFF (unmask all)
            "msr S3_0_C12_C12_3, xzr",      // ICC_BPR1_EL1 = 0
            "msr S3_0_C12_C12_4, xzr",      // ICC_CTLR_EL1 = 0 (EOImode = 0)
            "mov x9, #1",
            "msr S3_0_C12_C12_7, x9",       // ICC_IGRPEN1_EL1 = 1
            "isb",
            out("x9") _,
            options(nostack),
        );
    }

    Some((rd_base, target_aff))
}

/// Initialize the GICv3 Distributor, current-core Redistributor, Generic Timer
/// PPIs (27 & 30), and EL1 `ICC_*_EL1` CPU system-register interface.
///
/// # Safety
/// Must be called at EL1 with `gicd_base` and `[gicr_base, gicr_base + gicr_size)`
/// pointing to valid GICv3 MMIO apertures.
#[cfg(target_arch = "aarch64")]
pub unsafe fn init(gicd_base: u64, gicr_base: u64, gicr_size: u64) -> Option<Gicv3Info> {
    if gicd_base == 0 || gicr_base == 0 || gicr_size < 0x2_0000 {
        return None;
    }
    if !unsafe { crate::paging::ensure_identity_mapped_mmio(gicd_base, 0x1_0000) } {
        return None;
    }
    if !unsafe { crate::paging::ensure_identity_mapped_mmio(gicr_base, gicr_size) } {
        return None;
    }

    // 1. Distributor: disable, wait RWP, enable ARE_NS | EnableGrp1NS, wait RWP.
    unsafe {
        mmio_write32(gicd_base, GICD_CTLR, 0);
    }
    if !wait_gicd_rwp(gicd_base) {
        return None;
    }
    unsafe {
        mmio_write32(
            gicd_base,
            GICD_CTLR,
            GICD_CTLR_ARE_NS | GICD_CTLR_ENABLE_GRP1_NS,
        );
    }
    if !wait_gicd_rwp(gicd_base) {
        return None;
    }

    // 2. Wake boot core's Redistributor + PPIs + ICC_*_EL1 interface.
    let (rd_base, target_aff) = unsafe { init_current_core_gicr(gicr_base, gicr_size) }?;

    GICD_BASE.store(gicd_base, Ordering::Release);
    GICR_REGION_BASE.store(gicr_base, Ordering::Release);
    GICR_REGION_SIZE.store(gicr_size, Ordering::Release);
    GICR_CORE_BASE.store(rd_base, Ordering::Release);
    INITIALIZED.store(true, Ordering::Release);

    Some(Gicv3Info {
        gicd_base,
        gicr_base: rd_base,
        mpidr_affinity: target_aff,
    })
}

/// Wake the calling secondary CPU's own GICv3/GIC-600 Redistributor (matched via
/// `MPIDR_EL1` against `GICR_TYPER`), enable timer PPIs 27 & 30, and initialize its
/// EL1 `ICC_*_EL1` CPU system-register interface.
///
/// # Safety
/// Must be called on a secondary AArch64 CPU at EL1 after [`init`] succeeded on the boot core.
#[cfg(target_arch = "aarch64")]
pub unsafe fn init_secondary() -> Option<Gicv3Info> {
    if !is_initialized() {
        return None;
    }
    let gicd_base = GICD_BASE.load(Ordering::Acquire);
    let gicr_base = GICR_REGION_BASE.load(Ordering::Acquire);
    let gicr_size = GICR_REGION_SIZE.load(Ordering::Acquire);
    let (rd_base, target_aff) = unsafe { init_current_core_gicr(gicr_base, gicr_size) }?;
    LAST_SECONDARY_GICR_BASE.store(rd_base, Ordering::Release);
    SECONDARY_INIT_COUNT.fetch_add(1, Ordering::AcqRel);
    Some(Gicv3Info {
        gicd_base,
        gicr_base: rd_base,
        mpidr_affinity: target_aff,
    })
}

/// Enable and route a Shared Peripheral Interrupt (`intid >= 32`) to `mpidr_affinity`.
///
/// # Safety
/// GICv3 must be initialized via [`init`] and `intid` must be a valid SPI (`32..1020`).
#[cfg(target_arch = "aarch64")]
pub unsafe fn enable_spi(intid: u32, priority: u8, mpidr_affinity: u64) -> bool {
    if !(32..1020).contains(&intid) || !is_initialized() {
        return false;
    }
    let gicd = GICD_BASE.load(Ordering::Acquire);
    let reg_idx = (intid / 32) as usize;
    let bit = 1u32 << (intid % 32);
    unsafe {
        let grp = mmio_read32(gicd, GICD_IGROUPR + reg_idx * 4);
        mmio_write32(gicd, GICD_IGROUPR + reg_idx * 4, grp | bit);
        mmio_write8(gicd, GICD_IPRIORITYR + intid as usize, priority);
        // Route directly to target affinity (IRM = 0).
        let route = mpidr_affinity & 0x0000_00FF_00FF_FFFF;
        mmio_write64(gicd, GICD_IROUTER + (intid as usize) * 8, route);
        mmio_write32(gicd, GICD_ISENABLER + reg_idx * 4, bit);
    }
    true
}

/// Acknowledge the highest-priority pending Group 1 interrupt (`ICC_IAR1_EL1`).
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn ack_irq() -> u32 {
    let iar: u64;
    unsafe {
        core::arch::asm!(
            "mrs {iar}, S3_0_C12_C12_0",
            iar = out(reg) iar,
            options(nomem, nostack, preserves_flags),
        );
    }
    (iar & 0x00FF_FFFF) as u32
}

/// Signal end-of-interrupt for `intid` (`ICC_EOIR1_EL1`).
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn eoi_irq(intid: u32) {
    unsafe {
        core::arch::asm!(
            "msr S3_0_C12_C12_1, {id}",
            "isb",
            id = in(reg) intid as u64,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// No-op on non-AArch64 targets.
///
/// # Safety
/// Always safe on non-AArch64 targets; signature matches AArch64 [`init`].
#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
pub unsafe fn init(_gicd_base: u64, _gicr_base: u64, _gicr_size: u64) -> Option<Gicv3Info> {
    let _ = (
        &GICD_BASE,
        &GICR_REGION_BASE,
        &GICR_REGION_SIZE,
        &GICR_CORE_BASE,
        &SECONDARY_INIT_COUNT,
        &LAST_SECONDARY_GICR_BASE,
    );
    None
}

/// No-op on non-AArch64 targets.
///
/// # Safety
/// Always safe on non-AArch64 targets; signature matches AArch64 [`init_secondary`].
#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
pub unsafe fn init_secondary() -> Option<Gicv3Info> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mpidr_affinity_packs_into_gicr_typer_format() {
        assert_eq!(mpidr_to_gicr_affinity(0x8000_0000), 0x0000_0000);
        assert_eq!(mpidr_to_gicr_affinity(0x8000_0102), 0x0000_0102);
        // Aff3=0x12, Aff2=0x34, Aff1=0x56, Aff0=0x78
        assert_eq!(mpidr_to_gicr_affinity(0x0000_0012_8034_5678), 0x1234_5678);
    }

    #[test]
    fn gic600_family_iidr_detection() {
        // ARM GIC-600 (ProductID=0x02, Implementer=0x43B) -> true
        assert!(is_gic600_family_iidr(0x0200_043B));
        // ARM GIC-600AE (ProductID=0x03) and GIC-700 (ProductID=0x04) -> true
        assert!(is_gic600_family_iidr(0x0300_043B));
        assert!(is_gic600_family_iidr(0x0400_043B));
        // QEMU GICv3 default (ProductID=0x00, Implementer=0x43B) -> false
        assert!(!is_gic600_family_iidr(0x0000_043B));
        // Non-ARM implementer -> false
        assert!(!is_gic600_family_iidr(0x0200_0123));
    }
}
