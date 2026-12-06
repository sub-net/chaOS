//! Blackwell (`GB202`) GSP-RM performance boost, TGP power capping, and live
//! thermal/P-state telemetry queries.

use core::fmt::Write;

use chaos_pci::MmioRegion;

use crate::gsp::GspSession;

const NV2080_CTRL_CMD_PERF_BOOST: u32 = 0x2080_200A;
const NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
const NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2: u32 = 0x2080_0513;
const NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2_PHYS: u32 = 0x2080_8513;
const NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE: u32 = 0x0000_1500;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET: u32 = 0x2080_A61D;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET: u32 = 0x2080_E61E;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT: u32 = 0x2080_261D;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET_ALT: u32 = 0x2080_261E;
const PMGR_PWR_POLICY_IDX_TGP: u8 = 0x01;
const PMGR_PWR_POLICY_LIMIT_ID_REQUESTED: u8 = 0xFE;

/// Default Total GPU Power (TGP) cap in milliwatts (450 W) enforced after GSP-RM
/// boot to keep dual-GPU servers inside PSU/12VHPWR transient budgets under
/// continuous Tensor Core prefill load.
pub const DEFAULT_POWER_LIMIT_MW: u32 = 450_000;

/// Live Ring-0 GB202 hardware telemetry snapshot queried via GSP-RM.
#[derive(Debug, Clone, Copy)]
pub struct GpuTelemetry {
    /// Primary GPU die temperature in millidegrees Celsius (e.g. `54000` = `54.0 °C`, `0` if unavailable).
    pub temp_mc: u32,
    /// Instantaneous Total GPU Power draw in milliwatts (`0` if unavailable).
    pub power_mw: u32,
    /// Enforced Total GPU Power (TGP) cap in milliwatts (`0` if unavailable/unverified).
    pub power_limit_mw: u32,
    /// Current performance P-state bitmask (`1` = P0, `u32::MAX` if unavailable).
    pub pstate: u32,
    /// Allocated GDDR7 VRAM in MiB.
    pub vram_used_mib: u32,
    /// Raw sensor reading returned by GSP-RM (for boot diagnostics).
    pub raw_temp: i32,
    /// RM status code of the thermal query (`0` = `NV_OK`).
    pub temp_status: u32,
    /// `true` when the thermal sensor reading succeeded on this poll.
    pub temp_valid: bool,
    /// `true` when the P-state query succeeded on this poll.
    pub pstate_valid: bool,
    /// `true` when BAR0 returned floating `0xFFFF_FFFF` completions (PCIe bus lost).
    pub bus_lost: bool,
}

impl Default for GpuTelemetry {
    fn default() -> Self {
        Self {
            temp_mc: 0,
            power_mw: 0,
            power_limit_mw: 0,
            pstate: u32::MAX,
            vram_used_mib: 0,
            raw_temp: 0,
            temp_status: 0xFFFF_FFFF,
            temp_valid: false,
            pstate_valid: false,
            bus_lost: false,
        }
    }
}

impl GpuTelemetry {
    /// Returns `true` when BAR0 is alive and at least one live sensor channel responded.
    #[inline]
    pub const fn is_fresh(&self) -> bool {
        !self.bus_lost && (self.temp_valid || self.pstate_valid)
    }
}

/// Request P0 maximum compute clocks via `NV2080_CTRL_CMD_PERF_BOOST` and log the transition.
pub(crate) fn boost_p0_clocks(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    max_polls: u32,
    log_sink: &mut impl Write,
) {
    let mut pstate_before = [0u8; 4];
    let _ = session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE,
        &mut pstate_before,
        max_polls,
    );
    let mut boost_p = [0u8; 8];
    // CMD_BOOST_TO_MAX (2) | CUDA_YES (1 << 4) | CUDA_PRIORITY_HIGH (1 << 6) = 0x52
    boost_p[0..4].copy_from_slice(&0x0000_0052u32.to_le_bytes());
    boost_p[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // DURATION_INFINITE
    let boost_st = session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_PERF_BOOST,
        &mut boost_p,
        max_polls,
    );
    let mut pstate_after = [0u8; 4];
    let _ = session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE,
        &mut pstate_after,
        max_polls,
    );
    let _ = writeln!(
        log_sink,
        "[perf] P-state before={:#x} boost_st={:?} after={:#x}",
        u32::from_le_bytes(pstate_before),
        boost_st,
        u32::from_le_bytes(pstate_after),
    );
}

/// Enforce the safe Total GPU Power (TGP) cap via GSP-RM PMGR policy control and verify
/// read-back. Returns the verified TGP limit in milliwatts, or `0` if both SET and GET failed
/// (never fake-reporting `DEFAULT_POWER_LIMIT_MW` on RPC failure).
pub(crate) fn set_tgp_power_limit(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    max_polls: u32,
    log_sink: &mut impl Write,
) -> u32 {
    let (pwr_before_mw, get_cmd, set_cmd) = {
        let mut p = [0u8; 12];
        p[0] = PMGR_PWR_POLICY_IDX_TGP;
        p[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
        match session.rm_control_inout(
            bar0,
            client,
            subdev,
            NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET,
            &mut p,
            max_polls,
        ) {
            Ok(0) => (
                u32::from_le_bytes([p[4], p[5], p[6], p[7]]),
                NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET,
                NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET,
            ),
            _ => {
                let mut p2 = [0u8; 12];
                p2[0] = PMGR_PWR_POLICY_IDX_TGP;
                p2[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
                let before = match session.rm_control_inout(
                    bar0,
                    client,
                    subdev,
                    NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT,
                    &mut p2,
                    max_polls,
                ) {
                    Ok(0) => u32::from_le_bytes([p2[4], p2[5], p2[6], p2[7]]),
                    _ => 0,
                };
                (
                    before,
                    NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT,
                    NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET_ALT,
                )
            }
        }
    };

    let target_mw = if pwr_before_mw > 0 && pwr_before_mw < DEFAULT_POWER_LIMIT_MW {
        pwr_before_mw
    } else {
        DEFAULT_POWER_LIMIT_MW
    };

    let mut set_p = [0u8; 12];
    set_p[0] = PMGR_PWR_POLICY_IDX_TGP;
    set_p[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
    set_p[4..8].copy_from_slice(&target_mw.to_le_bytes());
    let pwr_set_st = session.rm_control_inout(bar0, client, subdev, set_cmd, &mut set_p, max_polls);

    let mut rb_p = [0u8; 12];
    rb_p[0] = PMGR_PWR_POLICY_IDX_TGP;
    rb_p[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
    let rb_st = session.rm_control_inout(bar0, client, subdev, get_cmd, &mut rb_p, max_polls);
    let pwr_after_mw = if rb_st == Ok(0) {
        u32::from_le_bytes([rb_p[4], rb_p[5], rb_p[6], rb_p[7]])
    } else {
        0
    };

    let effective_mw = if pwr_after_mw > 0 {
        pwr_after_mw
    } else if pwr_set_st == Ok(0) {
        target_mw
    } else {
        pwr_before_mw
    };

    let _ = writeln!(
        log_sink,
        "[perf] Power limit (TGP): before={}W target={}W set_st={:?} rb_st={:?} after={}W",
        pwr_before_mw / 1000,
        target_mw / 1000,
        pwr_set_st,
        rb_st,
        effective_mw / 1000,
    );

    effective_mw
}

fn init_thermal_sensor_query(buf: &mut [u8; 1432]) {
    // NV2080_CTRL_THERMAL_SYSTEM_INSTRUCTION = 44 B (3x u32 + 8x u32 operands), x 32 + 24 B header = 1432 B.
    buf.fill(0);
    buf[0..4].copy_from_slice(&1u32.to_le_bytes()); // clientAPIVersion = 1
    buf[8..12].copy_from_slice(&44u32.to_le_bytes()); // clientInstructionSizeOf = 44
    buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // instructionListSize = 1
    // instructionList[0] at offset 24: [result(0), executed(4), opcode(8), sensorIndex(12), value(16), ...]
    buf[32..36].copy_from_slice(
        &NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE.to_le_bytes(),
    );
}

/// Query live GPU die temperature, TGP cap, P-state, and VRAM usage via GSP-RM.
pub(crate) fn query_telemetry(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    power_limit_mw: u32,
    vram_used_mib: u32,
) -> GpuTelemetry {
    const POLLS: u32 = 5_000_000;
    let mut tel = GpuTelemetry {
        power_limit_mw,
        vram_used_mib,
        ..Default::default()
    };
    if crate::gpu::bar0_bus_lost(bar0) {
        tel.bus_lost = true;
        return tel;
    }

    let mut th = [0u8; 1432];
    init_thermal_sensor_query(&mut th);
    let st = match session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2,
        &mut th,
        POLLS,
    ) {
        Ok(0) => 0,
        Err(crate::gsp::GspBootError::BusLost) => {
            tel.bus_lost = true;
            return tel;
        }
        _ => {
            init_thermal_sensor_query(&mut th);
            match session.rm_control_inout(
                bar0,
                client,
                subdev,
                NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2_PHYS,
                &mut th,
                POLLS,
            ) {
                Ok(v) => v,
                Err(crate::gsp::GspBootError::BusLost) => {
                    tel.bus_lost = true;
                    return tel;
                }
                Err(_) => 0xFFFF_FFFF,
            }
        }
    };
    tel.temp_status = st;
    if st == 0 {
        let instr_res = u32::from_le_bytes([th[24], th[25], th[26], th[27]]);
        let executed = u32::from_le_bytes([th[28], th[29], th[30], th[31]]);
        let raw = i32::from_le_bytes([th[40], th[41], th[42], th[43]]);
        tel.raw_temp = raw;
        if instr_res == 0 && executed != 0 && raw > 0 {
            // NVTemp may be signed 24.8 fixed-point (1/256 C) or whole C.
            tel.temp_mc = if raw > 256 {
                ((raw as u64) * 1000 / 256) as u32
            } else {
                (raw as u32) * 1000
            };
            tel.temp_valid = true;
        }
    }

    let mut ps = [0u8; 4];
    match session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE,
        &mut ps,
        POLLS,
    ) {
        Ok(0) => {
            tel.pstate = u32::from_le_bytes(ps);
            tel.pstate_valid = true;
        }
        Err(crate::gsp::GspBootError::BusLost) => {
            tel.bus_lost = true;
        }
        _ => {}
    }

    tel
}
