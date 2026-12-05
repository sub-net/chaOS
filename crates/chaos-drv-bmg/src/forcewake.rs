//! Intel Xe2 GT / Render Forcewake handshake.
//!
//! Ensures GT power domains are awake before accessing GT or GuC MMIO registers.
//! Register offsets follow Intel's MIT-licensed Linux `drm/xe` `xe_gt_regs.h`
//! and `xe_force_wake.c` (`graphics_verx100 >= 1270` uses `FORCEWAKE_ACK_GT_MTL`).

use chaos_pci::MmioRegion;

/// GT Forcewake request register (masked bit 0: write `0x0001_0001` to wake, `0x0001_0000` to release).
pub const FORCEWAKE_GT: usize = 0x0000_A188;
/// GT Forcewake acknowledgment register for Meteor Lake / Lunar Lake / Battlemage (Xe2, >= 12.70).
pub const FORCEWAKE_ACK_GT_MTL: usize = 0x0000_0DFC;

/// Render Forcewake request register.
pub const FORCEWAKE_RENDER: usize = 0x0000_A278;
/// Render Forcewake acknowledgment register.
pub const FORCEWAKE_ACK_RENDER: usize = 0x0000_0D84;

const MASKED_ENABLE_BIT0: u32 = (1 << 16) | 1;
const MASKED_DISABLE_BIT0: u32 = 1 << 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForcewakeDomain {
    Gt,
    Render,
}

impl ForcewakeDomain {
    pub const fn regs(self) -> (usize, usize) {
        match self {
            Self::Gt => (FORCEWAKE_GT, FORCEWAKE_ACK_GT_MTL),
            Self::Render => (FORCEWAKE_RENDER, FORCEWAKE_ACK_RENDER),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForcewakeError {
    Timeout { domain: ForcewakeDomain, last_ack: u32 },
}

/// Assert Forcewake on `domain` and spin until bit 0 of the ACK register reads `1`.
///
/// On timeout (including `max_polls == 0`), clears the Forcewake request bit so it is not
/// leaked asserted in hardware.
pub fn acquire(
    bar0: &MmioRegion,
    domain: ForcewakeDomain,
    max_polls: u32,
) -> Result<(), ForcewakeError> {
    let (req_reg, ack_reg) = domain.regs();
    bar0.write32(req_reg, MASKED_ENABLE_BIT0);
    let mut last_ack = 0;
    for _ in 0..max_polls {
        last_ack = bar0.read32(ack_reg);
        if (last_ack & 1) != 0 {
            return Ok(());
        }
        core::hint::spin_loop();
    }
    bar0.write32(req_reg, MASKED_DISABLE_BIT0);
    Err(ForcewakeError::Timeout { domain, last_ack })
}

/// Release Forcewake on `domain` and spin until bit 0 of the ACK register clears.
pub fn release(
    bar0: &MmioRegion,
    domain: ForcewakeDomain,
    max_polls: u32,
) -> Result<(), ForcewakeError> {
    let (req_reg, ack_reg) = domain.regs();
    bar0.write32(req_reg, MASKED_DISABLE_BIT0);
    let mut last_ack = 1;
    for _ in 0..max_polls {
        last_ack = bar0.read32(ack_reg);
        if (last_ack & 1) == 0 {
            return Ok(());
        }
        core::hint::spin_loop();
    }
    Err(ForcewakeError::Timeout { domain, last_ack })
}

/// RAII guard that acquires a Forcewake domain on creation and releases it on drop.
pub struct ForcewakeGuard<'a> {
    bar0: &'a MmioRegion,
    domain: ForcewakeDomain,
    release_polls: u32,
}

impl<'a> ForcewakeGuard<'a> {
    /// Acquire Forcewake on `domain` and return a guard that releases it when dropped.
    pub fn acquire(
        bar0: &'a MmioRegion,
        domain: ForcewakeDomain,
        max_polls: u32,
    ) -> Result<Self, ForcewakeError> {
        acquire(bar0, domain, max_polls)?;
        Ok(Self {
            bar0,
            domain,
            release_polls: max_polls,
        })
    }

    pub const fn domain(&self) -> ForcewakeDomain {
        self.domain
    }
}

impl Drop for ForcewakeGuard<'_> {
    fn drop(&mut self) {
        let _ = release(self.bar0, self.domain, self.release_polls);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::vec;

    #[test]
    fn acquire_timeout_clears_request_and_guard_releases_on_drop() {
        let mut regs = vec![0u32; (FORCEWAKE_RENDER + 4) / 4];
        let bar0 = unsafe { MmioRegion::new(regs.as_mut_ptr() as usize, regs.len() * 4) };

        // Timeout (and max_polls == 0) must write MASKED_DISABLE_BIT0 instead of leaking enable.
        assert_eq!(
            acquire(&bar0, ForcewakeDomain::Gt, 0),
            Err(ForcewakeError::Timeout {
                domain: ForcewakeDomain::Gt,
                last_ack: 0,
            })
        );
        assert_eq!(bar0.read32(FORCEWAKE_GT), MASKED_DISABLE_BIT0);

        assert_eq!(
            acquire(&bar0, ForcewakeDomain::Gt, 4),
            Err(ForcewakeError::Timeout {
                domain: ForcewakeDomain::Gt,
                last_ack: 0,
            })
        );
        assert_eq!(bar0.read32(FORCEWAKE_GT), MASKED_DISABLE_BIT0);

        // Pre-set ACK bit 0 so ForcewakeGuard::acquire succeeds, then verify Drop writes disable.
        bar0.write32(FORCEWAKE_ACK_GT_MTL, 1);
        {
            let guard = ForcewakeGuard::acquire(&bar0, ForcewakeDomain::Gt, 4).unwrap();
            assert_eq!(guard.domain(), ForcewakeDomain::Gt);
            assert_eq!(bar0.read32(FORCEWAKE_GT), MASKED_ENABLE_BIT0);
        }
        assert_eq!(bar0.read32(FORCEWAKE_GT), MASKED_DISABLE_BIT0);
    }
}
