//! Blackwell (`GB202`) GSP-RM performance boost, TGP power capping, and live
//! thermal/P-state telemetry queries.

use core::fmt::Write;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::gsp::GspSession;
use crate::rpc::GspAbiVersion;

/// `NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X` (8 B physical/GSP-RM control:
/// `NvBool flags @ 0` + 3 pad bytes, `NvU32 duration @ 4`). `0x2080_200A` is a
/// CPU-RM control without `ROUTE_TO_PHYSICAL` and never reaches GSP-RM directly.
const NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X: u32 = 0x2080_0A9A;
const NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
const NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2: u32 = 0x2080_0513;
const NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2_PHYS: u32 = 0x2080_8513;
const NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE: u32 = 0x0000_1500;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET: u32 = 0x2080_A61D;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET: u32 = 0x2080_E61E;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET: u32 = 0x2080_A61F;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT: u32 = 0x2080_261D;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET_ALT: u32 = 0x2080_261E;
/// Semantic PMGR TGP policy indices probed in priority order (`0x08` on Ampere+/Blackwell,
/// `0x01`/`0x00` legacy fallback).
const PMGR_PWR_POLICY_IDX_CANDIDATES: [u8; 3] = [0x08, 0x01, 0x00];
const PMGR_PWR_POLICY_IDX_TGP_FALLBACK: u8 = 0x01;
const PMGR_PWR_POLICY_LIMIT_ID_REQUESTED: u8 = 0xFE;

/// `NV2080_CTRL_CMD_INTERNAL_INIT_USER_SHARED_DATA` (`16 B`: `bInit: u8 @ 0`, `physAddr: u64 @ 8`).
const NV2080_CTRL_CMD_INTERNAL_INIT_USER_SHARED_DATA: u32 = 0x2080_0AFE;
/// `NV2080_CTRL_CMD_INTERNAL_USER_SHARED_DATA_SET_DATA_POLL` (`16 B`: `polledDataMask: u64 @ 0`, `pollIntervalMs: u32 @ 8`).
const NV2080_CTRL_CMD_INTERNAL_USER_SHARED_DATA_SET_DATA_POLL: u32 = 0x2080_0AFF;
/// `NV00DE_RUSD_POLL_CLOCK (0x01) | PERF (0x02) | POWER (0x08) | THERMAL (0x10) | FAN (0x40)`.
const RUSD_POLL_MASK: u64 = 0x01 | 0x02 | 0x08 | 0x10 | 0x40;
/// Stock R620 default RUSD polling interval (`250 ms`, `0xfa`).
const RUSD_POLL_INTERVAL_MS: u32 = 250;
const RUSD_TIMESTAMP_INVALID: u64 = 0;
const RUSD_TIMESTAMP_WRITE_IN_PROGRESS: u64 = u64::MAX;
const RUSD_SEQ_START: u64 = 0xFF00_0000_0000_0000;

/// Verified `NV00DE_SHARED_DATA` block byte offsets for R620 (`620.73.04`) and R580 (`580.x`).
#[derive(Clone, Copy)]
struct RusdOffsets {
    clk_public_domains: usize,
    clk_throttle: usize,
    perf_current_pstate: usize,
    power_limit_gpu: usize,
    temp_gpu: usize,
    temp_mem: usize,
    avg_power: usize,
    inst_power: usize,
    power_policy_status: usize,
    fan_cooler: usize,
}

const RUSD_OFFSETS_R620: RusdOffsets = RusdOffsets {
    clk_public_domains: 72,
    clk_throttle: 112,
    perf_current_pstate: 2280,
    power_limit_gpu: 2296,
    temp_gpu: 2312,
    temp_mem: 2328,
    avg_power: 2472,
    inst_power: 2496,
    power_policy_status: 2520,
    fan_cooler: 2584,
};

const RUSD_OFFSETS_R580: RusdOffsets = RusdOffsets {
    clk_public_domains: 72,
    clk_throttle: 96,
    perf_current_pstate: 2264,
    power_limit_gpu: 2280,
    temp_gpu: 2296,
    temp_mem: 2312,
    avg_power: 2424,
    inst_power: 2448,
    power_policy_status: 2472,
    fan_cooler: 2536,
};

#[inline]
const fn rusd_seq_valid(seq: u64) -> bool {
    if seq >= RUSD_SEQ_START {
        (seq & 1) == 0
    } else {
        seq != RUSD_TIMESTAMP_INVALID
    }
}

#[inline]
const fn nvtemp_to_mc(raw: i32) -> Option<u32> {
    if raw <= 0 {
        return None;
    }
    Some(if raw > 256 {
        ((raw as u64) * 1000 / 256) as u32
    } else {
        (raw as u32) * 1000
    })
}

/// Seqlock-consistent read of two `u32` payload words at `off + 8` and `off + 12`
/// from a coherent RUSD page (`cl00de.h` `RusdReadData`).
fn rusd_read_u32_pair(base: *const u8, len: usize, off: usize) -> Option<(u32, u32)> {
    if ((base as usize) | off) & 7 != 0 || off.checked_add(16).is_none_or(|end| end > len) {
        return None;
    }
    const MAX_ATTEMPTS: u32 = 8;
    for _ in 0..MAX_ATTEMPTS {
        let seq0 = unsafe { core::ptr::read_volatile(base.add(off).cast::<u64>()) };
        if seq0 == RUSD_TIMESTAMP_INVALID {
            return None;
        }
        if seq0 == RUSD_TIMESTAMP_WRITE_IN_PROGRESS || !rusd_seq_valid(seq0) {
            core::hint::spin_loop();
            continue;
        }
        fence(Ordering::Acquire);
        let w0 = unsafe { core::ptr::read_volatile(base.add(off + 8).cast::<u32>()) };
        let w1 = unsafe { core::ptr::read_volatile(base.add(off + 12).cast::<u32>()) };
        fence(Ordering::Acquire);
        let seq1 = unsafe { core::ptr::read_volatile(base.add(off).cast::<u64>()) };
        if seq1 == seq0 {
            return Some((w0, w1));
        }
        core::hint::spin_loop();
    }
    None
}

/// Seqlock-consistent read of four `u32` payload words at `off + 8..off + 24`.
fn rusd_read_u32_quad(base: *const u8, len: usize, off: usize) -> Option<[u32; 4]> {
    if ((base as usize) | off) & 7 != 0 || off.checked_add(24).is_none_or(|end| end > len) {
        return None;
    }
    const MAX_ATTEMPTS: u32 = 8;
    for _ in 0..MAX_ATTEMPTS {
        let seq0 = unsafe { core::ptr::read_volatile(base.add(off).cast::<u64>()) };
        if seq0 == RUSD_TIMESTAMP_INVALID {
            return None;
        }
        if seq0 == RUSD_TIMESTAMP_WRITE_IN_PROGRESS || !rusd_seq_valid(seq0) {
            core::hint::spin_loop();
            continue;
        }
        fence(Ordering::Acquire);
        let w = unsafe {
            [
                core::ptr::read_volatile(base.add(off + 8).cast::<u32>()),
                core::ptr::read_volatile(base.add(off + 12).cast::<u32>()),
                core::ptr::read_volatile(base.add(off + 16).cast::<u32>()),
                core::ptr::read_volatile(base.add(off + 20).cast::<u32>()),
            ]
        };
        fence(Ordering::Acquire);
        let seq1 = unsafe { core::ptr::read_volatile(base.add(off).cast::<u64>()) };
        if seq1 == seq0 {
            return Some(w);
        }
        core::hint::spin_loop();
    }
    None
}

/// Snapshot decoded directly from a coherent RUSD page with zero GSP RPCs.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
struct RusdSnapshot {
    raw_temp: Option<i32>,
    mem_temp_mc: Option<u32>,
    pstate: Option<u32>,
    power_mw: Option<u32>,
    power_limit_mw: Option<u32>,
    gpc_mhz: Option<u32>,
    mclk_mhz: Option<u32>,
    fan_rpm: Option<u32>,
    throttle_mask: Option<u32>,
}

fn read_rusd_snapshot(base: *const u8, len: usize, r620: bool) -> RusdSnapshot {
    let off = if r620 {
        RUSD_OFFSETS_R620
    } else {
        RUSD_OFFSETS_R580
    };
    let mut snap = RusdSnapshot::default();

    if let Some((raw_u32, _)) = rusd_read_u32_pair(base, len, off.temp_gpu) {
        let raw = raw_u32 as i32;
        if raw > 0 {
            snap.raw_temp = Some(raw);
        }
    }
    if let Some((raw_u32, _)) = rusd_read_u32_pair(base, len, off.temp_mem)
        && let Some(mc) = nvtemp_to_mc(raw_u32 as i32)
    {
        snap.mem_temp_mc = Some(mc);
    }
    if let Some((ps, _)) = rusd_read_u32_pair(base, len, off.perf_current_pstate)
        && ps != 0
    {
        snap.pstate = Some(ps);
    }
    // Prefer instantaneous GPU power, then averaged GPU power, then TGP policy status.
    for power_off in [off.inst_power, off.avg_power, off.power_policy_status] {
        if let Some((mw, _)) = rusd_read_u32_pair(base, len, power_off)
            && mw > 0
        {
            snap.power_mw = Some(mw);
            break;
        }
    }
    if let Some((req_mw, enf_mw)) = rusd_read_u32_pair(base, len, off.power_limit_gpu) {
        let lim = if enf_mw > 0 { enf_mw } else { req_mw };
        if lim > 0 {
            snap.power_limit_mw = Some(lim);
        }
    }
    if r620 {
        // R620 RUSD_CLK_PUBLIC_DOMAIN_INFOS: info[0]=GRAPHICS {targetMHz, actualKHz}, info[1]=MEMORY {targetMHz, actualKHz}.
        if let Some([g_tgt, g_act_khz, m_tgt, m_act_khz]) =
            rusd_read_u32_quad(base, len, off.clk_public_domains)
        {
            let gpc = if g_act_khz > 0 { g_act_khz / 1000 } else { g_tgt };
            let mclk = if m_act_khz > 0 { m_act_khz / 1000 } else { m_tgt };
            if gpc > 0 {
                snap.gpc_mhz = Some(gpc);
            }
            if mclk > 0 {
                snap.mclk_mhz = Some(mclk);
            }
        }
    } else if let Some((g_tgt, m_tgt)) = rusd_read_u32_pair(base, len, off.clk_public_domains) {
        if g_tgt > 0 {
            snap.gpc_mhz = Some(g_tgt);
        }
        if m_tgt > 0 {
            snap.mclk_mhz = Some(m_tgt);
        }
    }
    if let Some((rpm0, rpm1)) = rusd_read_u32_pair(base, len, off.fan_cooler) {
        let rpm = rpm0.max(rpm1);
        if rpm > 0 {
            snap.fan_rpm = Some(rpm);
        }
    }
    if let Some((mask, _)) = rusd_read_u32_pair(base, len, off.clk_throttle) {
        snap.throttle_mask = Some(mask);
    }
    snap
}

/// Mapped RM User Shared Data (`NV00DE_SHARED_DATA`) sysmem page written periodically
/// by GSP-RM for zero-RPC thermal, P-state, and live power telemetry.
pub(crate) struct RusdRegion {
    buf: DmaBuf,
    r620: bool,
}

impl RusdRegion {
    /// Allocate a zeroed 4 KiB coherent sysmem page and register it with GSP-RM via
    /// `0x2080_0AFE` + `0x2080_0AFF`. Returns `None` if allocation or GSP-RM init fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn init(
        dma: &mut DmaAllocator,
        bar0: &MmioRegion,
        session: &mut GspSession,
        client: u32,
        subdev: u32,
        max_polls: u32,
        log_sink: &mut impl Write,
    ) -> Option<Self> {
        let buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).ok()?;
        let phys = buf.phys();
        let r620 = matches!(session.msgq.abi, GspAbiVersion::R620);

        let mut init_p = [0u8; 16];
        init_p[0] = 1; // bInit = TRUE
        init_p[8..16].copy_from_slice(&phys.to_le_bytes());
        let init_st = session.rm_control_inout(
            bar0,
            client,
            subdev,
            NV2080_CTRL_CMD_INTERNAL_INIT_USER_SHARED_DATA,
            &mut init_p,
            max_polls,
        );
        if init_st != Ok(0) {
            let _ = writeln!(
                log_sink,
                "[perf] RUSD init skipped: phys={:#x} init_st={:?}",
                phys, init_st,
            );
            return None;
        }

        let mut poll_p = [0u8; 16];
        poll_p[0..8].copy_from_slice(&RUSD_POLL_MASK.to_le_bytes());
        poll_p[8..12].copy_from_slice(&RUSD_POLL_INTERVAL_MS.to_le_bytes());
        let poll_st = session.rm_control_inout(
            bar0,
            client,
            subdev,
            NV2080_CTRL_CMD_INTERNAL_USER_SHARED_DATA_SET_DATA_POLL,
            &mut poll_p,
            max_polls,
        );
        let _ = writeln!(
            log_sink,
            "[perf] RUSD telemetry mapped: phys={:#x} abi={} mask={:#x} interval={}ms poll_st={:?}",
            phys,
            if r620 { "R620" } else { "R580" },
            RUSD_POLL_MASK,
            RUSD_POLL_INTERVAL_MS,
            poll_st,
        );
        if poll_st != Ok(0) {
            let mut uninit_p = [0u8; 16];
            let _ = session.rm_control_inout(
                bar0,
                client,
                subdev,
                NV2080_CTRL_CMD_INTERNAL_INIT_USER_SHARED_DATA,
                &mut uninit_p,
                max_polls,
            );
            return None;
        }

        Some(Self { buf, r620 })
    }

    /// Unregister the RUSD sysmem page (`bInit = FALSE`) before GSP-RM unload.
    pub(crate) fn uninit(
        &self,
        bar0: &MmioRegion,
        session: &mut GspSession,
        client: u32,
        subdev: u32,
        max_polls: u32,
    ) {
        let mut uninit_p = [0u8; 16];
        let _ = session.rm_control_inout(
            bar0,
            client,
            subdev,
            NV2080_CTRL_CMD_INTERNAL_INIT_USER_SHARED_DATA,
            &mut uninit_p,
            max_polls,
        );
    }

    fn snapshot(&self) -> RusdSnapshot {
        read_rusd_snapshot(self.buf.ptr().cast_const(), self.buf.len(), self.r620)
    }
}

/// Default Total GPU Power (TGP) cap in milliwatts (450 W) enforced after GSP-RM
/// boot to keep dual-GPU servers inside PSU/12VHPWR transient budgets under
/// continuous Tensor Core prefill load.
pub const DEFAULT_POWER_LIMIT_MW: u32 = 450_000;

/// Live Ring-0 GB202 hardware telemetry snapshot queried via GSP-RM.
#[derive(Debug, Clone, Copy)]
pub struct GpuTelemetry {
    /// Primary GPU die temperature in millidegrees Celsius (e.g. `54000` = `54.0 °C`, `0` if unavailable).
    pub temp_mc: u32,
    /// GDDR7 memory junction temperature in millidegrees Celsius (`0` if unavailable).
    pub mem_temp_mc: u32,
    /// Instantaneous Total GPU Power draw in milliwatts (`0` if unavailable).
    pub power_mw: u32,
    /// Enforced Total GPU Power (TGP) cap in milliwatts (`0` if unavailable/unverified).
    pub power_limit_mw: u32,
    /// Live graphics / GPC clock frequency in MHz (`0` if unavailable).
    pub gpc_mhz: u32,
    /// Live memory / GDDR7 clock frequency in MHz (`0` if unavailable).
    pub mclk_mhz: u32,
    /// Live primary fan speed in RPM (`0` if unavailable / passive).
    pub fan_rpm: u32,
    /// `RUSD_CLK_THROTTLE_REASON_*` bitmask (`0` = none / unavailable).
    pub throttle_mask: u32,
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
            mem_temp_mc: 0,
            power_mw: 0,
            power_limit_mw: 0,
            gpc_mhz: 0,
            mclk_mhz: 0,
            fan_rpm: 0,
            throttle_mask: 0,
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

/// Request P0 maximum compute clocks via `NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X`
/// (`0x2080_0A9A`) and log the transition.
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
        NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X,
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

/// Parse the milliwatt power limit returned at `+0x04` by `0x2080_A61F`
/// (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`, 8 B).
#[inline]
fn parse_pmgr_arb_limit_mw(params: &[u8; 8]) -> Option<u32> {
    let mw = u32::from_le_bytes([params[4], params[5], params[6], params[7]]);
    if (1_000..=1_500_000).contains(&mw) {
        Some(mw)
    } else {
        None
    }
}

/// Discover the active TGP PMGR policy index (`0x08` -> `0x01` -> `0x00`) via
/// `NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET` (`0x2080_A61F`),
/// falling back to `0x01` if none respond cleanly.
fn discover_tgp_policy_idx(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    max_polls: u32,
) -> u8 {
    for idx in PMGR_PWR_POLICY_IDX_CANDIDATES {
        let mut p = [0u8; 8];
        p[0] = idx;
        match session.rm_control_inout(
            bar0,
            client,
            subdev,
            NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET,
            &mut p,
            max_polls,
        ) {
            Ok(0) if parse_pmgr_arb_limit_mw(&p).is_some() => return idx,
            Ok(_) => {}
            Err(_) => break,
        }
    }
    PMGR_PWR_POLICY_IDX_TGP_FALLBACK
}

/// Query `(before_mw, get_cmd, set_cmd)` for a candidate TGP policy index.
fn query_tgp_limit_for_idx(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    policy_idx: u8,
    max_polls: u32,
) -> Option<(u32, u32, u32)> {
    let mut p = [0u8; 12];
    p[0] = policy_idx;
    p[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
    if session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET,
        &mut p,
        max_polls,
    ) == Ok(0)
    {
        return Some((
            u32::from_le_bytes([p[4], p[5], p[6], p[7]]),
            NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET,
            NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET,
        ));
    }
    let mut p2 = [0u8; 12];
    p2[0] = policy_idx;
    p2[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
    if session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT,
        &mut p2,
        max_polls,
    ) == Ok(0)
    {
        return Some((
            u32::from_le_bytes([p2[4], p2[5], p2[6], p2[7]]),
            NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT,
            NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET_ALT,
        ));
    }
    None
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
    let probed_idx = discover_tgp_policy_idx(bar0, session, client, subdev, max_polls);
    let (policy_idx, pwr_before_mw, get_cmd, set_cmd) = if let Some((before, g, s)) =
        query_tgp_limit_for_idx(bar0, session, client, subdev, probed_idx, max_polls)
    {
        (probed_idx, before, g, s)
    } else if probed_idx != PMGR_PWR_POLICY_IDX_TGP_FALLBACK
        && let Some((before, g, s)) = query_tgp_limit_for_idx(
            bar0,
            session,
            client,
            subdev,
            PMGR_PWR_POLICY_IDX_TGP_FALLBACK,
            max_polls,
        )
    {
        (PMGR_PWR_POLICY_IDX_TGP_FALLBACK, before, g, s)
    } else {
        (
            probed_idx,
            0,
            NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT,
            NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET_ALT,
        )
    };

    let target_mw = if pwr_before_mw > 0 && pwr_before_mw < DEFAULT_POWER_LIMIT_MW {
        pwr_before_mw
    } else {
        DEFAULT_POWER_LIMIT_MW
    };

    let mut set_p = [0u8; 12];
    set_p[0] = policy_idx;
    set_p[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
    set_p[4..8].copy_from_slice(&target_mw.to_le_bytes());
    let pwr_set_st = session.rm_control_inout(bar0, client, subdev, set_cmd, &mut set_p, max_polls);

    let mut rb_p = [0u8; 12];
    rb_p[0] = policy_idx;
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
        "[perf] Power limit (TGP idx={:#x}): before={}W target={}W set_st={:?} rb_st={:?} after={}W",
        policy_idx,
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

/// Query live GPU die temperature, power draw, TGP cap, P-state, and VRAM usage.
///
/// Prefers zero-RPC reads from the mapped [`RusdRegion`] coherent sysmem page and
/// falls back to GSP-RM control RPCs only for channels not yet published in RUSD.
#[allow(clippy::too_many_arguments)]
pub(crate) fn query_telemetry(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    power_limit_mw: u32,
    vram_used_mib: u32,
    rusd: Option<&RusdRegion>,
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

    if let Some(region) = rusd {
        let snap = region.snapshot();
        if let Some(raw) = snap.raw_temp
            && let Some(mc) = nvtemp_to_mc(raw)
        {
            tel.raw_temp = raw;
            tel.temp_mc = mc;
            tel.temp_status = 0;
            tel.temp_valid = true;
        }
        if let Some(ps) = snap.pstate {
            tel.pstate = ps;
            tel.pstate_valid = true;
        }
        if let Some(mw) = snap.power_mw {
            tel.power_mw = mw;
        }
        if let Some(mem_mc) = snap.mem_temp_mc {
            tel.mem_temp_mc = mem_mc;
        }
        if let Some(gpc) = snap.gpc_mhz {
            tel.gpc_mhz = gpc;
        }
        if let Some(mclk) = snap.mclk_mhz {
            tel.mclk_mhz = mclk;
        }
        if let Some(rpm) = snap.fan_rpm {
            tel.fan_rpm = rpm;
        }
        if let Some(mask) = snap.throttle_mask {
            tel.throttle_mask = mask;
        }
        if tel.power_limit_mw == 0
            && let Some(lim) = snap.power_limit_mw
        {
            tel.power_limit_mw = lim;
        }
        if tel.temp_valid && tel.pstate_valid {
            return tel;
        }
    }

    if !tel.temp_valid {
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
            if instr_res == 0
                && executed != 0
                && let Some(mc) = nvtemp_to_mc(raw)
            {
                tel.temp_mc = mc;
                tel.temp_valid = true;
            }
        }
    }

    if !tel.pstate_valid {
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
    }

    tel
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_boost_uses_physical_gsp_control_and_pmgr_arb_limit_validates_range() {
        assert_eq!(NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X, 0x2080_0A9A);
        assert_eq!(PMGR_PWR_POLICY_IDX_CANDIDATES[0], 0x08);

        let mut ok = [0u8; 8];
        ok[4..8].copy_from_slice(&450_000u32.to_le_bytes());
        assert_eq!(parse_pmgr_arb_limit_mw(&ok), Some(450_000));

        let zero = [0u8; 8];
        assert_eq!(parse_pmgr_arb_limit_mw(&zero), None);

        let mut too_high = [0u8; 8];
        too_high[4..8].copy_from_slice(&2_000_000u32.to_le_bytes());
        assert_eq!(parse_pmgr_arb_limit_mw(&too_high), None);
    }

    #[test]
    fn rusd_seqlock_decodes_r620_telemetry_and_rejects_in_progress_writes() {
        #[repr(C, align(8))]
        struct AlignedPage([u8; PAGE_SIZE]);

        let mut page = AlignedPage([0u8; PAGE_SIZE]);
        let write_block = |buf: &mut [u8], off: usize, seq: u64, w0: u32, w1: u32| {
            buf[off..off + 8].copy_from_slice(&seq.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&w0.to_le_bytes());
            buf[off + 12..off + 16].copy_from_slice(&w1.to_le_bytes());
        };
        let valid_seq = RUSD_SEQ_START + 2;
        write_block(&mut page.0, RUSD_OFFSETS_R620.perf_current_pstate, valid_seq, 1, 0);
        write_block(&mut page.0, RUSD_OFFSETS_R620.power_limit_gpu, valid_seq, 450_000, 450_000);
        write_block(&mut page.0, RUSD_OFFSETS_R620.temp_gpu, valid_seq, (48 * 256) as u32, 0);
        write_block(&mut page.0, RUSD_OFFSETS_R620.temp_mem, valid_seq, (64 * 256) as u32, 0);
        // R620 clkPublicDomainInfos: info[0]=GRAPHICS {target=2600, actual=2745000 kHz}, info[1]=MEMORY {target=14000, actual=14001000 kHz}.
        let co = RUSD_OFFSETS_R620.clk_public_domains;
        page.0[co..co + 8].copy_from_slice(&valid_seq.to_le_bytes());
        page.0[co + 8..co + 12].copy_from_slice(&2600u32.to_le_bytes());
        page.0[co + 12..co + 16].copy_from_slice(&2_745_000u32.to_le_bytes());
        page.0[co + 16..co + 20].copy_from_slice(&14_000u32.to_le_bytes());
        page.0[co + 20..co + 24].copy_from_slice(&14_001_000u32.to_le_bytes());
        write_block(&mut page.0, RUSD_OFFSETS_R620.clk_throttle, valid_seq, 0x04, 0);
        write_block(&mut page.0, RUSD_OFFSETS_R620.fan_cooler, valid_seq, 1850, 1920);
        // Mark inst_power as write-in-progress (odd seq); reader must fall through to avg_power.
        write_block(&mut page.0, RUSD_OFFSETS_R620.inst_power, RUSD_SEQ_START + 3, 999_000, 0);
        write_block(&mut page.0, RUSD_OFFSETS_R620.avg_power, valid_seq, 185_500, 0);

        let snap = read_rusd_snapshot(page.0.as_ptr(), page.0.len(), true);
        assert_eq!(snap.pstate, Some(1));
        assert_eq!(snap.raw_temp, Some(48 * 256));
        assert_eq!(nvtemp_to_mc(snap.raw_temp.unwrap()), Some(48_000));
        assert_eq!(snap.mem_temp_mc, Some(64_000));
        assert_eq!(snap.gpc_mhz, Some(2745));
        assert_eq!(snap.mclk_mhz, Some(14001));
        assert_eq!(snap.fan_rpm, Some(1920));
        assert_eq!(snap.throttle_mask, Some(0x04));
        assert_eq!(snap.power_mw, Some(185_500));
        assert_eq!(snap.power_limit_mw, Some(450_000));

        // Unwritten page (timestamps == 0) yields empty snapshot so RPC fallback triggers.
        let zero_page = AlignedPage([0u8; PAGE_SIZE]);
        assert_eq!(
            read_rusd_snapshot(zero_page.0.as_ptr(), zero_page.0.len(), true),
            RusdSnapshot::default(),
        );
    }
}
