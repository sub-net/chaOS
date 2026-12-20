//! Clean-room pre-GSP SM Speed-Select FP32-accumulate Tensor Core probe & opt-in helper
//! for Ampere (`GA102`).
//!
//! Consumer GeForce `GA102` (RTX 3080 / 3090) caps FP16/BF16/TF32 Tensor Core ops with
//! FP32 accumulate to half rate unless `SS0`/`SS1` are overridden to full rate (either
//! via host pre-boot `gpu-unlock`, which persists across VFIO resets until power-off,
//! or when `FEAT_OVR_PLM` allows Level-0 writes).

use chaos_pci::MmioRegion;

/// Ampere `NV_FUSE` `FEAT_OVR_PLM` BAR0 offset.
pub const NV_FUSE_FEAT_OVR_PLM: usize = 0x0082_3804;
/// Effective speed-select readout (`9 x 3-bit` fields under `0x07FF_FFFF`; `0` = full rate).
pub const NV_FUSE_FEAT_READOUT_1: usize = 0x0082_3818;
/// SM Speed-Select override registers (`SS0`, `SS1`).
pub const NV_FUSE_SM_SPEED_SELECT_0: usize = 0x0082_381C;
pub const NV_FUSE_SM_SPEED_SELECT_1: usize = 0x0082_3820;

pub const FEAT_READOUT_1_MASK: u32 = 0x07FF_FFFF;
pub const PLM_WRITE_LEVEL0_ENABLE: u32 = 1 << 4;
pub const SS0_FULL_RATE: u32 = 0x8888_8888;
pub const SS1_FULL_RATE: u32 = 0x0000_0008;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeedSelectStatus {
    /// Already running at full FP32-accumulate Tensor Core rate (zero writes performed).
    AlreadyFullRate,
    /// Successfully unlocked via Level-0 `FEAT_OVR_PLM` write and verified by readback.
    Unlocked,
    /// Half-rate and `FEAT_OVR_PLM` blocks Level-0 writes (use host pre-boot `gpu-unlock`).
    PlmLockedHalfRate { plm: u32, readout: u32 },
    /// MMIO returned a PRI fault (`0xBADF_xxxx`) or bus-loss (`0xFFFF_FFFF`).
    BusError,
}

#[inline]
const fn is_pri_fault(v: u32) -> bool {
    (v & 0xFFFF_0000) == 0xBADF_0000
}

#[inline]
pub const fn is_full_rate(ss0: u32, ss1: u32, readout: u32) -> bool {
    (readout & FEAT_READOUT_1_MASK) == 0
        || (ss0 == SS0_FULL_RATE && (ss1 & 0xF) == SS1_FULL_RATE)
}

/// Pure register-state evaluator (unit-testable without MMIO).
pub fn evaluate_probe(plm: u32, ss0: u32, ss1: u32, readout: u32) -> SpeedSelectStatus {
    if is_pri_fault(plm)
        || is_pri_fault(ss0)
        || is_pri_fault(ss1)
        || is_pri_fault(readout)
        || ss0 == 0xFFFF_FFFF
        || readout == 0xFFFF_FFFF
    {
        return SpeedSelectStatus::BusError;
    }
    // Check full-rate BEFORE PLM so pre-boot unlocked cards whose PLM was later locked
    // are recognized and left untouched.
    if is_full_rate(ss0, ss1, readout) {
        return SpeedSelectStatus::AlreadyFullRate;
    }
    SpeedSelectStatus::PlmLockedHalfRate { plm, readout }
}

/// Read-only probe of effective FP32-accumulate Tensor Core rate.
pub fn probe(bar0: &MmioRegion) -> SpeedSelectStatus {
    let plm = bar0.read32(NV_FUSE_FEAT_OVR_PLM);
    let ss0 = bar0.read32(NV_FUSE_SM_SPEED_SELECT_0);
    let ss1 = bar0.read32(NV_FUSE_SM_SPEED_SELECT_1);
    let readout = bar0.read32(NV_FUSE_FEAT_READOUT_1);
    evaluate_probe(plm, ss0, ss1, readout)
}

/// Opt-in unlock helper: does zero writes if already full rate or PLM-locked.
pub fn try_unlock(bar0: &MmioRegion) -> SpeedSelectStatus {
    let st = probe(bar0);
    let SpeedSelectStatus::PlmLockedHalfRate { plm, .. } = st else {
        return st;
    };
    if (plm & PLM_WRITE_LEVEL0_ENABLE) == 0 {
        return st;
    }
    bar0.write32(NV_FUSE_SM_SPEED_SELECT_0, SS0_FULL_RATE);
    bar0.write32(NV_FUSE_SM_SPEED_SELECT_1, SS1_FULL_RATE);
    let ss0_after = bar0.read32(NV_FUSE_SM_SPEED_SELECT_0);
    let ss1_after = bar0.read32(NV_FUSE_SM_SPEED_SELECT_1);
    let readout_after = bar0.read32(NV_FUSE_FEAT_READOUT_1);
    if is_full_rate(ss0_after, ss1_after, readout_after) {
        SpeedSelectStatus::Unlocked
    } else {
        SpeedSelectStatus::PlmLockedHalfRate {
            plm,
            readout: readout_after,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_preboot_unlock_even_when_plm_locked() {
        assert_eq!(
            evaluate_probe(0x0000_0001, SS0_FULL_RATE, SS1_FULL_RATE, 0),
            SpeedSelectStatus::AlreadyFullRate
        );
    }

    #[test]
    fn detects_half_rate_and_pri_fault() {
        assert_eq!(
            evaluate_probe(0x0000_0001, 0, 0, 0x0001_0000),
            SpeedSelectStatus::PlmLockedHalfRate {
                plm: 1,
                readout: 0x0001_0000
            }
        );
        assert_eq!(
            evaluate_probe(0xBADF_1234, 0, 0, 0),
            SpeedSelectStatus::BusError
        );
    }
}
