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

/// `NV2080_CTRL_CMD_CLK_CLK_DOMAINS_GET_INFO` (`904 B` on R580/R615, `908 B` on R620) —
/// programmable clock domain VBIOS bounds.
const NV2080_CTRL_CMD_CLK_DOMAINS_GET_INFO: u32 = 0x2080_9029;
/// `NV2080_CTRL_CMD_CLK_CLK_DOMAINS_GET_CONTROL` (`1544 B`) — current programmable clock offsets.
const NV2080_CTRL_CMD_CLK_DOMAINS_GET_CONTROL: u32 = 0x2080_9030;
/// `NV2080_CTRL_CMD_CLK_CLK_DOMAINS_SET_CONTROL` (`1544 B`) — apply VBIOS-clamped VF offsets.
const NV2080_CTRL_CMD_CLK_DOMAINS_SET_CONTROL: u32 = 0x2080_D031;
const CLK_DOMAINS_GET_INFO_BYTES: usize = 904;
const CLK_DOMAINS_GET_INFO_BYTES_R620: usize = 908;
const CLK_DOMAINS_CONTROL_BYTES: usize = 1544;
const CLK_DOMAINS_HEADER_BYTES: usize = 8;
const CLK_DOMAINS_HEADER_BYTES_R620_ALT: usize = 12;
const CLK_DOMAINS_MAX: usize = 32;
const CLK_DOMAINS_INFO_STRIDE: usize = 28;
const CLK_DOMAINS_CTRL_STRIDE: usize = 48;
const CLK_DOMAIN_GPCCLK: u32 = 0x0000_0001;
const CLK_DOMAIN_MCLK: u32 = 0x0000_0010;
const NV_ERR_INVALID_ARGUMENT: u32 = 0x0000_001F;
/// `NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2` (`80,904 B`) — live GPCCLK ceiling / undervolt cap.
const NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2: u32 = 0x2080_E0AF;
/// `NV2080_CTRL_CMD_PERF_SET_LOCKED_CLOCKS_MODE` reset companion (`12 B`, `client = 2`).
const NV2080_CTRL_CMD_PERF_LOCKED_CLOCKS_RESET: u32 = 0x2080_206F;
pub const PERF_LIMITS_SET_STATUS_V2_BYTES: usize = 80_904;
/// Scratch buffer length (`0x28` RPC header + `80,904 B` params) for `apply_gpc_clk_max`.
pub const LARGE_RM_CTRL_SCRATCH_BYTES: usize = 0x28 + PERF_LIMITS_SET_STATUS_V2_BYTES;
const PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX: u32 = 0x76;
const PERF_LIMIT_INPUT_TYPE_DISABLED: u32 = 0;
const PERF_LIMIT_INPUT_TYPE_FREQ: u32 = 2;
const PERF_LOCKED_CLOCKS_RESET_CLIENT_NVML: u32 = 2;
const MIN_GPC_CLK_MAX_MHZ: u32 = 210;
const MAX_GPC_CLK_MAX_MHZ: u32 = 5_000;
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
pub const DEFAULT_POWER_LIMIT_MW: u32 = 420_000;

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

/// VBIOS programmable VF offset bounds for one clock domain (`0x2080_9029`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClkDomainBounds {
    pub index: u8,
    pub min_khz: i32,
    pub max_khz: i32,
}

impl ClkDomainBounds {
    /// Clamp `target_khz` strictly inside VBIOS `[min_khz, max_khz]`.
    #[inline]
    pub fn clamp_khz(self, target_khz: i64) -> i32 {
        let lo = i64::from(self.min_khz);
        let hi = i64::from(self.max_khz);
        if lo > hi {
            return 0;
        }
        target_khz.clamp(lo, hi) as i32
    }
}

/// Discovered programmable `GPCCLK` and `MCLK` slots from `0x2080_9029`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClkProgDomains {
    pub prog_mask: u32,
    pub gpc: Option<ClkDomainBounds>,
    pub mclk: Option<ClkDomainBounds>,
}

/// Result of querying or applying VBIOS-bounded VF clock offsets via GSP-RM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClkOffsetResult {
    pub status: u32,
    /// Bit 0 = GPCCLK applied, bit 1 = MCLK applied.
    pub patched_mask: u32,
    pub gpc_applied_khz: i32,
    pub mclk_applied_khz: i32,
    pub gpc_min_khz: i32,
    pub gpc_max_khz: i32,
    pub mclk_min_khz: i32,
    pub mclk_max_khz: i32,
}

fn parse_clk_prog_domains_at(info: &[u8], header_bytes: usize) -> Option<ClkProgDomains> {
    if info.len() < header_bytes + CLK_DOMAINS_MAX * CLK_DOMAINS_INFO_STRIDE {
        return None;
    }
    let obj_mask = u32::from_le_bytes(info[0..4].try_into().ok()?);
    let prog_mask = u32::from_le_bytes(info[4..8].try_into().ok()?) & obj_mask;
    let mut out = ClkProgDomains {
        prog_mask,
        gpc: None,
        mclk: None,
    };
    for i in 0..CLK_DOMAINS_MAX {
        if (prog_mask & (1u32 << i)) == 0 {
            continue;
        }
        let base = header_bytes + i * CLK_DOMAINS_INFO_STRIDE;
        let domain = u32::from_le_bytes(info[base + 0x04..base + 0x08].try_into().ok()?);
        let max_khz = u32::from_le_bytes(info[base + 0x10..base + 0x14].try_into().ok()?) as i32;
        let min_khz = u32::from_le_bytes(info[base + 0x14..base + 0x18].try_into().ok()?) as i32;
        if min_khz <= max_khz && (-5_000_000..=10_000_000).contains(&min_khz) && (-5_000_000..=10_000_000).contains(&max_khz) {
            let bounds = ClkDomainBounds {
                index: i as u8,
                min_khz,
                max_khz,
            };
            if domain == CLK_DOMAIN_GPCCLK && out.gpc.is_none() {
                out.gpc = Some(bounds);
            } else if domain == CLK_DOMAIN_MCLK && out.mclk.is_none() {
                out.mclk = Some(bounds);
            }
        }
    }
    Some(out)
}

/// Parse `0x2080_9029` (`GET_INFO`, `904 B` R580/R615 or `908 B` R620) programmable
/// GPCCLK/MCLK VBIOS offset ranges.
pub fn parse_clk_prog_domains(info: &[u8]) -> Option<ClkProgDomains> {
    let primary = parse_clk_prog_domains_at(info, CLK_DOMAINS_HEADER_BYTES)?;
    if (primary.gpc.is_some() || primary.mclk.is_some())
        || info.len() < CLK_DOMAINS_GET_INFO_BYTES_R620
    {
        return Some(primary);
    }
    if let Some(alt) = parse_clk_prog_domains_at(info, CLK_DOMAINS_HEADER_BYTES_R620_ALT)
        && (alt.gpc.is_some() || alt.mclk.is_some())
    {
        return Some(alt);
    }
    Some(primary)
}

/// Read currently active `(gpc_khz, mclk_khz, active_mask)` offsets from a `0x2080_9030`
/// (`GET_CONTROL`, 1544 B) reply buffer without mutating it.
pub fn read_clk_domain_offsets(domains: &ClkProgDomains, control: &[u8]) -> (i32, i32, u32) {
    if control.len() < CLK_DOMAINS_CONTROL_BYTES {
        return (0, 0, 0);
    }
    let obj_mask = u32::from_le_bytes(control[0..4].try_into().unwrap());
    let prog_mask = u32::from_le_bytes(control[4..8].try_into().unwrap()) & obj_mask;
    let mut gpc_khz = 0i32;
    let mut mclk_khz = 0i32;
    let mut mask = 0u32;
    if let Some(gpc) = domains.gpc {
        let idx = usize::from(gpc.index);
        if idx < CLK_DOMAINS_MAX && (prog_mask & (1u32 << idx)) != 0 {
            let off = CLK_DOMAINS_HEADER_BYTES + idx * CLK_DOMAINS_CTRL_STRIDE + 0x08;
            gpc_khz = i32::from_le_bytes(control[off..off + 4].try_into().unwrap());
            mask |= 1;
        }
    }
    if let Some(mclk) = domains.mclk {
        let idx = usize::from(mclk.index);
        if idx < CLK_DOMAINS_MAX && (prog_mask & (1u32 << idx)) != 0 {
            let off = CLK_DOMAINS_HEADER_BYTES + idx * CLK_DOMAINS_CTRL_STRIDE + 0x08;
            mclk_khz = i32::from_le_bytes(control[off..off + 4].try_into().unwrap());
            mask |= 2;
        }
    }
    (gpc_khz, mclk_khz, mask)
}

/// Patch a `0x2080_9030` (`GET_CONTROL`, 1544 B) buffer in place for `0x2080_D031`.
///
/// - `gpc_offset_mhz`: core offset in MHz (`1 MHz = 1000 kHz`).
/// - `mem_eff_offset_mhz`: effective memory offset in MHz matching NVML
///   `nvmlDeviceSetMemClkVfOffset` (`1 MHz effective = 500 kHz` real MCLK).
///
/// Both domains are always clamped to VBIOS `[min_khz, max_khz]`. Passing `0` resets a domain's
/// delta cleanly back to `0 kHz` stock.
pub fn patch_clk_domain_offsets(
    domains: &ClkProgDomains,
    control: &mut [u8],
    gpc_offset_mhz: i32,
    mem_eff_offset_mhz: i32,
) -> (i32, i32, u32) {
    if control.len() < CLK_DOMAINS_CONTROL_BYTES {
        return (0, 0, 0);
    }
    let obj_mask = u32::from_le_bytes(control[0..4].try_into().unwrap());
    let prog_mask = u32::from_le_bytes(control[4..8].try_into().unwrap()) & obj_mask;
    let mut gpc_khz = 0i32;
    let mut mclk_khz = 0i32;
    let mut mask = 0u32;

    if let Some(gpc) = domains.gpc {
        let idx = usize::from(gpc.index);
        if idx < CLK_DOMAINS_MAX && (prog_mask & (1u32 << idx)) != 0 {
            let clamped = if gpc_offset_mhz == 0 {
                0
            } else {
                gpc.clamp_khz(i64::from(gpc_offset_mhz).saturating_mul(1000))
            };
            let off = CLK_DOMAINS_HEADER_BYTES + idx * CLK_DOMAINS_CTRL_STRIDE + 0x08;
            control[off..off + 4].copy_from_slice(&(clamped as u32).to_le_bytes());
            gpc_khz = clamped;
            mask |= 1;
        }
    }
    if let Some(mclk) = domains.mclk {
        let idx = usize::from(mclk.index);
        if idx < CLK_DOMAINS_MAX && (prog_mask & (1u32 << idx)) != 0 {
            let clamped = if mem_eff_offset_mhz == 0 {
                0
            } else {
                mclk.clamp_khz(i64::from(mem_eff_offset_mhz).saturating_mul(500))
            };
            let off = CLK_DOMAINS_HEADER_BYTES + idx * CLK_DOMAINS_CTRL_STRIDE + 0x08;
            control[off..off + 4].copy_from_slice(&(clamped as u32).to_le_bytes());
            mclk_khz = clamped;
            mask |= 2;
        }
    }
    (gpc_khz, mclk_khz, mask)
}

/// Query VBIOS clock-domain VF offset bounds (`0x2080_9029`) and, unless `probe_only` is true,
/// apply VBIOS-clamped `(gpc_offset_mhz, mem_eff_offset_mhz)` offsets via `0x2080_9030` -> `0x2080_D031`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_clock_offsets(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    gpc_offset_mhz: i32,
    mem_eff_offset_mhz: i32,
    probe_only: bool,
    max_polls: u32,
) -> ClkOffsetResult {
    let mut info = [0u8; CLK_DOMAINS_GET_INFO_BYTES_R620];
    let primary_len = if matches!(session.msgq.abi, GspAbiVersion::R620) {
        CLK_DOMAINS_GET_INFO_BYTES_R620
    } else {
        CLK_DOMAINS_GET_INFO_BYTES
    };
    let fallback_len = if primary_len == CLK_DOMAINS_GET_INFO_BYTES_R620 {
        CLK_DOMAINS_GET_INFO_BYTES
    } else {
        CLK_DOMAINS_GET_INFO_BYTES_R620
    };
    let mut info_len = primary_len;
    let mut info_st = match session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_CLK_DOMAINS_GET_INFO,
        &mut info[..info_len],
        max_polls,
    ) {
        Ok(st) => st,
        Err(_) => {
            return ClkOffsetResult {
                status: 0xFFFF_0001,
                ..ClkOffsetResult::default()
            };
        }
    };
    if info_st == NV_ERR_INVALID_ARGUMENT {
        info.fill(0);
        info_len = fallback_len;
        info_st = match session.rm_control_inout(
            bar0,
            client,
            subdev,
            NV2080_CTRL_CMD_CLK_DOMAINS_GET_INFO,
            &mut info[..info_len],
            max_polls,
        ) {
            Ok(st) => st,
            Err(_) => {
                return ClkOffsetResult {
                    status: 0xFFFF_0001,
                    ..ClkOffsetResult::default()
                };
            }
        };
    }
    if info_st != 0 {
        return ClkOffsetResult {
            status: info_st,
            ..ClkOffsetResult::default()
        };
    }
    let Some(domains) = parse_clk_prog_domains(&info[..info_len]) else {
        return ClkOffsetResult {
            status: 0xFFFF_0002,
            ..ClkOffsetResult::default()
        };
    };
    let mut res = ClkOffsetResult {
        status: 0,
        patched_mask: 0,
        gpc_applied_khz: 0,
        mclk_applied_khz: 0,
        gpc_min_khz: domains.gpc.map_or(0, |d| d.min_khz),
        gpc_max_khz: domains.gpc.map_or(0, |d| d.max_khz),
        mclk_min_khz: domains.mclk.map_or(0, |d| d.min_khz),
        mclk_max_khz: domains.mclk.map_or(0, |d| d.max_khz),
    };

    let mut ctrl = [0u8; CLK_DOMAINS_CONTROL_BYTES];
    ctrl[4..8].copy_from_slice(&domains.prog_mask.to_le_bytes());
    let get_st = match session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_CLK_DOMAINS_GET_CONTROL,
        &mut ctrl,
        max_polls,
    ) {
        Ok(st) => st,
        Err(_) => {
            if probe_only {
                return res;
            }
            res.status = 0xFFFF_0003;
            return res;
        }
    };
    if get_st != 0 {
        if probe_only {
            return res;
        }
        res.status = get_st;
        return res;
    }

    if probe_only {
        let (gpc_khz, mclk_khz, mask) = read_clk_domain_offsets(&domains, &ctrl);
        res.gpc_applied_khz = gpc_khz;
        res.mclk_applied_khz = mclk_khz;
        res.patched_mask = mask;
        return res;
    }

    let (gpc_khz, mclk_khz, mask) =
        patch_clk_domain_offsets(&domains, &mut ctrl, gpc_offset_mhz, mem_eff_offset_mhz);
    res.gpc_applied_khz = gpc_khz;
    res.mclk_applied_khz = mclk_khz;
    res.patched_mask = mask;
    if mask == 0 {
        return res;
    }

    match session.rm_control_inout(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_CLK_DOMAINS_SET_CONTROL,
        &mut ctrl,
        max_polls,
    ) {
        Ok(st) => res.status = st,
        Err(_) => res.status = 0xFFFF_0004,
    }
    res
}

/// Clamp a non-zero GPCCLK ceiling to `[210, 5000]` MHz (`0` = unlocked / clear).
#[inline]
pub const fn clamp_gpc_clk_max_mhz(raw_mhz: u32) -> u32 {
    if raw_mhz == 0 {
        0
    } else if raw_mhz < MIN_GPC_CLK_MAX_MHZ {
        MIN_GPC_CLK_MAX_MHZ
    } else if raw_mhz > MAX_GPC_CLK_MAX_MHZ {
        MAX_GPC_CLK_MAX_MHZ
    } else {
        raw_mhz
    }
}

/// Encode `0x2080_E0AF` (`NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2`, `80,904 B`) to set or clear
/// the `CLIENT_LOCKED_CLOCKS_MAX` (`0x76`) GPCCLK frequency ceiling (`nvidia-smi -lgc` / `-rgc`).
pub fn encode_gpc_clk_max_ceiling(buf: &mut [u8], max_mhz: u32) -> Option<u32> {
    if buf.len() < PERF_LIMITS_SET_STATUS_V2_BYTES {
        return None;
    }
    buf[..PERF_LIMITS_SET_STATUS_V2_BYTES].fill(0);
    buf[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // numLimits = 1
    buf[0x08..0x0C].copy_from_slice(&PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX.to_le_bytes());
    let clamped = clamp_gpc_clk_max_mhz(max_mhz);
    if clamped == 0 {
        buf[0x0C..0x10].copy_from_slice(&PERF_LIMIT_INPUT_TYPE_DISABLED.to_le_bytes());
        return Some(0);
    }
    let freq_khz = clamped.saturating_mul(1_000);
    buf[0x0C..0x10].copy_from_slice(&PERF_LIMIT_INPUT_TYPE_FREQ.to_le_bytes());
    buf[0x14..0x18].copy_from_slice(&freq_khz.to_le_bytes());
    buf[0x18..0x1C].copy_from_slice(&CLK_DOMAIN_GPCCLK.to_le_bytes());
    Some(freq_khz)
}

/// Encode the 12-byte `0x2080_206F` locked-clocks reset companion (`client=2, mode=0, flags=0`).
pub fn encode_gpc_clk_lock_reset(buf: &mut [u8]) -> bool {
    if buf.len() < 12 {
        return false;
    }
    buf[..12].fill(0);
    buf[0..4].copy_from_slice(&PERF_LOCKED_CLOCKS_RESET_CLIENT_NVML.to_le_bytes());
    true
}

/// Apply or clear a live GPCCLK boost ceiling via `0x2080_E0AF` (plus `0x2080_206F` when clearing).
/// Returns `(applied_khz, rm_status)`. Requires `scratch.len() >= LARGE_RM_CTRL_SCRATCH_BYTES`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_gpc_clk_max(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    max_mhz: u32,
    scratch: &mut [u8],
    max_polls: u32,
) -> (u32, u32) {
    if scratch.len() < LARGE_RM_CTRL_SCRATCH_BYTES {
        return (0, 0xFFFF_0001);
    }
    let Some(freq_khz) = encode_gpc_clk_max_ceiling(&mut scratch[0x28..], max_mhz) else {
        return (0, 0xFFFF_0001);
    };
    let st = match session.rm_control_large(
        bar0,
        client,
        subdev,
        NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2,
        scratch,
        PERF_LIMITS_SET_STATUS_V2_BYTES,
        max_polls,
    ) {
        Ok(st) => st,
        Err(_) => return (0, 0xFFFF_0002),
    };
    if st != 0 {
        return (0, st);
    }
    if freq_khz == 0 {
        let mut reset_p = [0u8; 12];
        encode_gpc_clk_lock_reset(&mut reset_p);
        let _ = session.rm_control_inout(
            bar0,
            client,
            subdev,
            NV2080_CTRL_CMD_PERF_LOCKED_CLOCKS_RESET,
            &mut reset_p,
            max_polls,
        );
    }
    (freq_khz, 0)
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

/// Set (or query when `req_mw == 0`) the Total GPU Power (TGP) cap via GSP-RM PMGR policy control
/// and verify read-back. Clamped to `[150 W, 600 W]` and VBIOS hardware limits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn set_tgp_power_limit_mw(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    subdev: u32,
    req_mw: u32,
    clamp_to_before: bool,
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

    if req_mw == 0 {
        return pwr_before_mw;
    }

    let clamped_req = req_mw.clamp(150_000, 600_000);
    let target_mw = if clamp_to_before && pwr_before_mw > 0 && pwr_before_mw < clamped_req {
        pwr_before_mw
    } else {
        clamped_req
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

    #[test]
    fn clk_domains_parse_and_clamp_vbios_bounds_and_reset_zero() {
        let mut info = [0u8; CLK_DOMAINS_GET_INFO_BYTES];
        info[0..4].copy_from_slice(&0xFFu32.to_le_bytes());
        info[4..8].copy_from_slice(&0x03u32.to_le_bytes());
        // Domain 0: GPCCLK [-500 MHz, +450 MHz]
        info[0x0C..0x10].copy_from_slice(&CLK_DOMAIN_GPCCLK.to_le_bytes());
        info[0x18..0x1C].copy_from_slice(&450_000u32.to_le_bytes());
        info[0x1C..0x20].copy_from_slice(&(-500_000i32 as u32).to_le_bytes());
        // Domain 1: MCLK [-1000 MHz real, +2000 MHz real]
        info[0x28..0x2C].copy_from_slice(&CLK_DOMAIN_MCLK.to_le_bytes());
        info[0x34..0x38].copy_from_slice(&2_000_000u32.to_le_bytes());
        info[0x38..0x3C].copy_from_slice(&(-1_000_000i32 as u32).to_le_bytes());

        let domains = parse_clk_prog_domains(&info).expect("valid domains");
        assert_eq!(domains.gpc.unwrap().max_khz, 450_000);
        assert_eq!(domains.mclk.unwrap().max_khz, 2_000_000);

        let mut ctrl = [0u8; CLK_DOMAINS_CONTROL_BYTES];
        ctrl[0..4].copy_from_slice(&0xFFu32.to_le_bytes());
        ctrl[4..8].copy_from_slice(&0x03u32.to_le_bytes());

        // Requesting +999 MHz GPC and +6000 MHz eff MCLK must clamp to VBIOS caps.
        let (gpc, mclk, mask) = patch_clk_domain_offsets(&domains, &mut ctrl, 999, 6000);
        assert_eq!((gpc, mclk, mask), (450_000, 2_000_000, 3));
        assert_eq!(i32::from_le_bytes(ctrl[0x10..0x14].try_into().unwrap()), 450_000);
        assert_eq!(i32::from_le_bytes(ctrl[0x40..0x44].try_into().unwrap()), 2_000_000);

        // Requesting +1000 MHz effective MCLK maps to +500_000 kHz real; 0 resets GPCCLK to stock.
        let (gpc2, mclk2, mask2) = patch_clk_domain_offsets(&domains, &mut ctrl, 0, 1000);
        assert_eq!((gpc2, mclk2, mask2), (0, 500_000, 3));
        assert_eq!(read_clk_domain_offsets(&domains, &ctrl), (0, 500_000, 3));
        assert_eq!(i32::from_le_bytes(ctrl[0x10..0x14].try_into().unwrap()), 0);
        assert_eq!(i32::from_le_bytes(ctrl[0x40..0x44].try_into().unwrap()), 500_000);

        // R620 908 B reply with 4B trailing field (domains at +0x08) and 4B header field (+0x0C).
        let mut info_r620_trail = [0u8; CLK_DOMAINS_GET_INFO_BYTES_R620];
        info_r620_trail[..CLK_DOMAINS_GET_INFO_BYTES].copy_from_slice(&info);
        let d_trail = parse_clk_prog_domains(&info_r620_trail).expect("r620 trailing");
        assert_eq!(d_trail.gpc.unwrap().max_khz, 450_000);
        assert_eq!(d_trail.mclk.unwrap().max_khz, 2_000_000);

        let mut info_r620_hdr = [0u8; CLK_DOMAINS_GET_INFO_BYTES_R620];
        info_r620_hdr[0..4].copy_from_slice(&0xFFu32.to_le_bytes());
        info_r620_hdr[4..8].copy_from_slice(&0x03u32.to_le_bytes());
        // Domain 0 at +0x0C, domain 1 at +0x28
        info_r620_hdr[0x10..0x14].copy_from_slice(&CLK_DOMAIN_GPCCLK.to_le_bytes());
        info_r620_hdr[0x1C..0x20].copy_from_slice(&1_000_000u32.to_le_bytes());
        info_r620_hdr[0x20..0x24].copy_from_slice(&(-1_000_000i32 as u32).to_le_bytes());
        info_r620_hdr[0x2C..0x30].copy_from_slice(&CLK_DOMAIN_MCLK.to_le_bytes());
        info_r620_hdr[0x38..0x3C].copy_from_slice(&3_000_000u32.to_le_bytes());
        info_r620_hdr[0x3C..0x40].copy_from_slice(&(-1_000_000i32 as u32).to_le_bytes());
        let d_hdr = parse_clk_prog_domains(&info_r620_hdr).expect("r620 header+4");
        assert_eq!(d_hdr.gpc.unwrap().max_khz, 1_000_000);
        assert_eq!(d_hdr.mclk.unwrap().max_khz, 3_000_000);
    }

    #[test]
    fn gpc_clk_max_ceiling_and_reset_encode_match_nvdriver() {
        let mut buf = [0xAAu8; PERF_LIMITS_SET_STATUS_V2_BYTES];
        assert_eq!(encode_gpc_clk_max_ceiling(&mut buf, 1800), Some(1_800_000));
        assert_eq!(u32::from_le_bytes(buf[0x00..0x04].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(buf[0x08..0x0C].try_into().unwrap()), 0x76);
        assert_eq!(u32::from_le_bytes(buf[0x0C..0x10].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(buf[0x14..0x18].try_into().unwrap()), 1_800_000);
        assert_eq!(u32::from_le_bytes(buf[0x18..0x1C].try_into().unwrap()), CLK_DOMAIN_GPCCLK);

        // Clamp bounds and clear (0 -> INPUT_TYPE_DISABLED)
        assert_eq!(encode_gpc_clk_max_ceiling(&mut buf, 100), Some(210_000));
        assert_eq!(encode_gpc_clk_max_ceiling(&mut buf, 9999), Some(5_000_000));
        assert_eq!(encode_gpc_clk_max_ceiling(&mut buf, 0), Some(0));
        assert_eq!(u32::from_le_bytes(buf[0x0C..0x10].try_into().unwrap()), 0);

        let mut rst = [0xFFu8; 12];
        assert!(encode_gpc_clk_lock_reset(&mut rst));
        assert_eq!(u32::from_le_bytes(rst[0..4].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(rst[4..8].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(rst[8..12].try_into().unwrap()), 0);
    }
}
