//! Blackwell (`GB202`) GSP-RM performance boost, TGP cap, VF offsets, and telemetry.

use core::fmt::Write;

use chaos_pci::MmioRegion;

use crate::gsp::GspSession;

pub use chaos_drv_nvgsp::telemetry::*;

/// Default Total GPU Power (TGP) cap in milliwatts (450 W) enforced after GSP-RM
/// boot to keep dual-GPU servers inside PSU/12VHPWR transient budgets.
pub const DEFAULT_POWER_LIMIT_MW: u32 = 450_000;

/// Enforce the default GB202 Total GPU Power (TGP) cap (`450 W`) via GSP-RM PMGR policy control.
pub(crate) fn set_tgp_power_limit(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    max_polls: u32,
    log_sink: &mut impl Write,
) -> u32 {
    set_tgp_power_limit_mw(
        bar0,
        session,
        client,
        subdev,
        DEFAULT_POWER_LIMIT_MW,
        true,
        max_polls,
        log_sink,
    )
}
