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
/// Legacy Gen9–Gen12 GT Forcewake acknowledgment register (kept for reference).
pub const FORCEWAKE_ACK_GT_GEN9: usize = 0x0013_0044;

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
