//! Persistent Ring-0 Blackwell (`GB202`) compute + async DMA runtime.
//!
//! Shares a single 57-bit MMU V3 VASpace (`FERMI_VASPACE_A`) across:
//! - One async Copy Engine channel (`0xCAB5`) via [`crate::ce_channel::CeChannel`]
//!   with an 8 MiB 2 MiB-hugepage sysmem DMA bounce buffer for multi-gigabyte weight
//!   uploads and VRAM zeroing.
//! - One `GR0` compute channel (`BLACKWELL_COMPUTE_B` `0xCEC0`) with GDDR7-resident
//!   QMD v5.0 and constant-buffer `c[0x0]` rings supporting up to 16384 SKED-chained
//!   (`DEPENDENT_QMD0`) pre-recorded kernels per session.

use core::fmt::Write;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::ce_channel::{CeChannel, CeChannelConfig};
use crate::channel::{
    COMPUTE_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE, COMPUTE_SEND_PCAS_A,
    COMPUTE_SEND_SIGNALING_PCAS2_B, COMPUTE_WAIT_FOR_IDLE, PushBuffer, SUBCH_COMPUTE,
    encode_gp_entry, method_immd, method_inc, read_gpu_time_ns, ring_doorbell,
    work_submit_token_gb202,
};
use crate::gpu::classes;
use crate::gr_ctx::{
    Gb202VasOps, GrCaptureEnv, GrGlobals, PromoteGrCtxParams, capture_gr_golden_context,
    map_and_promote_gr_ctx,
};
use crate::gsp::GspSession;
use crate::mmu_v3::{self, PAGE_2M, PAGE_512M};
use crate::qmd::QmdV5;
use crate::rm_client::{
    ChannelAllocParams, ClientHandles, ExecError, TsgAllocParams, UserdBacking,
    alloc_client_device_subdev_vas, alloc_gpfifo_channel, alloc_tsg_with_fmb,
    discover_copy_engine_runlist, discover_engine_runlist, query_ce_stub_mask, query_fmb_size, rm,
    schedule_channel_and_get_token, userd_sysmem_reachable,
};
use crate::telemetry::{
    ClkOffsetResult, RusdRegion, apply_clock_offsets, apply_gpc_clk_max, boost_p0_clocks,
    query_telemetry, set_p0_boost, set_tgp_power_limit, set_tgp_power_limit_mw,
};
use crate::vaspace::{
    CLIENT_VA_BASE, SHADER_LMEM_WINDOW_VA, SHADER_SMEM_WINDOW_VA, alloc_split_vas_root,
    map_bar1_doorbell_at_zero, map_range_2m, map_range_4k, map_range_512m,
};
use crate::vram::{Bar0Vram, Bar0Window, VramBumpAlloc, align_up};

pub use crate::ce_channel::CE_BOUNCE_BYTES;
pub use crate::telemetry::{DEFAULT_POWER_LIMIT_MW, GpuTelemetry, LARGE_RM_CTRL_SCRATCH_BYTES};

/// Base physical VRAM offset for persistent runtime allocations (96 MiB into VRAM).
pub const RUNTIME_VRAM_BASE: u64 = 0x0600_0000;
/// Base GPU virtual address for the large VRAM data/weights/KV-cache arena (64 GiB).
pub const VRAM_ARENA_VA_BASE: u64 = 0x0000_0010_0000_0000;

/// Maximum chained kernels across all pre-recorded compute graphs in one session.
pub const MAX_BATCH_QMDS: usize = 16384;
/// Stride per QMD v5.0 slot (384 B descriptor, 256 B hardware alignment -> 512 B stride).
pub const QMD_STRIDE: usize = 512;
/// Stride per constant-buffer `c[0x0]` slot (1 KiB, 64 B hardware alignment).
pub const CB0_STRIDE: usize = 1024;
/// Compute pushbuffer capacity in bytes (64 KiB = 16,384 u32 words; last 64 B reserved for tail WFI sem).
pub const COMPUTE_PB_BYTES: usize = 128 * 1024;
const COMPUTE_PB_USABLE_WORDS: usize = (COMPUTE_PB_BYTES - 64) / 4;
const COMPUTE_PB_SEM_OFF: usize = COMPUTE_PB_BYTES - 64;

/// Handle to one pre-recorded pushbuffer slice inside `BlackwellRuntime`'s command arena.
#[derive(Debug, Clone, Copy, Default)]
pub struct GraphSlice {
    pub pb_offset: usize,
    pub pb_bytes: u32,
}

/// GPFIFO entries per channel (must be power of two; 1024 * 8 B = 8 KiB).
pub const GPFIFO_ENTRIES: u32 = 1024;
/// GPFIFO byte size.
pub const GPFIFO_BYTES: usize = (GPFIFO_ENTRIES as usize) * 8;

/// CUDA 13.5 `sm_120a` `c[0x0]` builtin and parameter offsets.
pub const CB0_OFF_NTID_X: usize = 0x360;
pub const CB0_OFF_NTID_Y: usize = 0x364;
pub const CB0_OFF_NTID_Z: usize = 0x368;
pub const CB0_OFF_NCTAID_X: usize = 0x370;
pub const CB0_OFF_NCTAID_Y: usize = 0x374;
pub const CB0_OFF_NCTAID_Z: usize = 0x378;
pub const CB0_OFF_PARAM_BASE: usize = 0x380;

const HANDLES: ClientHandles = ClientHandles {
    client: 0xC1D3_0001,
    device: 0xC1D3_0002,
    subdev: 0xC1D3_0003,
    vas: 0xC1D3_0004,
};
const H_TSG_GR: u32 = 0xC1D3_0010;
const H_CHAN_GR: u32 = 0xC1D3_0011;
const H_COMP: u32 = 0xC1D3_0012;
const H_TSG_CE: u32 = 0xC1D3_0020;
const H_CHAN_CE: u32 = 0xC1D3_0021;
const H_CE: u32 = 0xC1D3_0022;

const CHID_GR: u16 = 16;
const CHID_CE: u16 = 17;

// Client-owned GPU virtual addresses inside `[CLIENT_VA_BASE, CLIENT_VA_BASE + 64 MiB)`.
const VA_GR_GPFIFO: u64 = CLIENT_VA_BASE;
const VA_GR_PB: u64 = CLIENT_VA_BASE + 0x0001_0000;
const VA_GR_SEM: u64 = CLIENT_VA_BASE + 0x0003_0000;
const VA_CE_GPFIFO: u64 = CLIENT_VA_BASE + 0x0004_0000;
const VA_CE_PB: u64 = CLIENT_VA_BASE + 0x0005_0000;
const VA_CE_SEM: u64 = CLIENT_VA_BASE + 0x0006_0000;
const VA_CE_BOUNCE_0: u64 = CLIENT_VA_BASE + 0x0080_0000; // 8 MiB (2 MiB aligned)
const VA_VRAM_QMD_RING: u64 = CLIENT_VA_BASE + 0x0100_0000; // 8 MiB in GDDR7 VRAM (2 MiB aligned)
const VA_VRAM_CB0_RING: u64 = CLIENT_VA_BASE + 0x0180_0000; // 16 MiB in GDDR7 VRAM (2 MiB aligned)
const VA_CE_BOUNCE_1: u64 = CLIENT_VA_BASE + 0x0280_0000; // 8 MiB (2 MiB aligned)

/// Persistent Ring-0 Blackwell (`GB202`) compute + async Copy Engine runtime.
pub struct BlackwellRuntime {
    pd4: u64,
    valloc: VramBumpAlloc,
    power_limit_mw: u32,
    mapped_512m_pages: u32,
    rusd: Option<RusdRegion>,
    next_vram_va: u64,
    bar1_doorbell_mapped: bool,
    _globals: GrGlobals,

    // Compute channel (0xCEC0)
    gr_runlist: u16,
    gr_token: u32,
    gr_userd: UserdBacking,
    gr_gp_put: u32,
    gr_seq: u64,
    gr_gpfifo: DmaBuf,
    gr_pb: DmaBuf,
    gr_sem: DmaBuf,
    qmd_ring: DmaBuf,
    cb0_ring: DmaBuf,
    _gr_mthd: [DmaBuf; 2],

    // Compute batch / slice recording & sync state
    batch_pb_words: usize,
    batch_qmd_count: usize,
    graphs_synced: bool,
    cb0_dirty: Option<(usize, usize)>,
    slice_entry_pending: bool,
    chain_active: bool,
    chain_prev_slot: Option<usize>,
    wave_open: bool,
    qmd_task_chasing: bool,
    qmd_cbuf0_prefetch: bool,

    // Async Copy Engine channel (0xCAB5)
    ce: CeChannel,
}

impl BlackwellRuntime {
    /// Initialize persistent shared-VASpace Compute (`0xCEC0`) and Copy Engine (`0xCAB5`)
    /// channels on an already-booted `GspSession`.
    pub fn init(
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        session: &mut GspSession,
        dma: &mut DmaAllocator,
        vram_total_bytes: u64,
        log_sink: &mut impl Write,
    ) -> Result<Self, ExecError> {
        const MAX_POLLS: u32 = 50_000_000;
        let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;

        // Leave 512 MiB below top of VRAM for GSP-RM WPR2 carveout.
        let usable_end = vram_total_bytes.saturating_sub(512 * 1024 * 1024);
        if usable_end <= RUNTIME_VRAM_BASE + 256 * 1024 * 1024 {
            return Err(ExecError::DmaOutOfMemory);
        }
        let vram = Bar0Vram::xal_ep(bar0);
        let mut valloc = VramBumpAlloc::new(RUNTIME_VRAM_BASE, usable_end - RUNTIME_VRAM_BASE);

        // 1. Discover GR0 + async Copy Engine runlists and fault method buffer size.
        let gr_runlist = discover_engine_runlist(bar0, session, rm::ENGINE_GR0, MAX_POLLS)?;
        let (ce_stub_mask, _) = query_ce_stub_mask(bar0, session, MAX_POLLS)?;
        let (ce_engine, ce_runlist) =
            discover_copy_engine_runlist(bar0, session, ce_stub_mask, MAX_POLLS)?;
        let fmb_size = query_fmb_size(bar0, session, MAX_POLLS)?;

        let bar1_doorbell_mapped = if bar1.is_some() && info.bar1_pde != 0 {
            map_bar1_doorbell_at_zero(bar0, &vram, &mut valloc, info.bar1_pde)?;
            true
        } else {
            false
        };

        // 2. Capture GR0 golden context (`0xCE97`), reclaiming temporary golden VRAM afterwards.
        let globals = {
            let mut env = GrCaptureEnv {
                bar0,
                vram: &vram,
                valloc: &mut valloc,
                session,
                dma,
                vas_ops: &Gb202VasOps,
                channel_class: classes::BLACKWELL_CHANNEL_GPFIFO_B,
                gr_class_3d: classes::BLACKWELL_B,
                gr_class_label: "BLACKWELL_B",
                pd_label: "pd4",
                fmb_size,
                max_polls: MAX_POLLS,
                log_sink,
            };
            capture_gr_golden_context(&mut env)?
        };

        // 3. Allocate RM client, device, subdevice, and ONE shared split VASpace (`pd4`).
        //    RAII guard frees H_CLIENT if any subsequent init step fails.
        let mut guard = alloc_client_device_subdev_vas(bar0, session, HANDLES, 0, MAX_POLLS)?;

        let mut copy_pdes = [0u8; 0xB8];
        let pd4 = alloc_split_vas_root(&vram, &mut valloc, &mut copy_pdes)?;
        let st = guard.session().rm_control_inout(
            bar0,
            HANDLES.client,
            HANDLES.vas,
            rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            &mut copy_pdes,
            MAX_POLLS,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
                status: st,
            });
        }

        // 4. Allocate all sysmem DMA buffers for both channels and map them into `pd4`.
        let gr_gpfifo = dma
            .alloc_zeroed(GPFIFO_BYTES, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let gr_pb = dma
            .alloc_zeroed(COMPUTE_PB_BYTES, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let gr_sem = dma
            .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let qmd_ring = dma
            .alloc_zeroed(MAX_BATCH_QMDS * QMD_STRIDE, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let cb0_ring = dma
            .alloc_zeroed(MAX_BATCH_QMDS * CB0_STRIDE, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;

        let ce_gpfifo = dma
            .alloc_zeroed(GPFIFO_BYTES, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let ce_pb = dma
            .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let ce_sem = dma
            .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let ce_bounce_0 = dma
            .alloc_zeroed(CE_BOUNCE_BYTES, PAGE_2M as usize)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let ce_bounce_1 = dma
            .alloc_zeroed(CE_BOUNCE_BYTES, PAGE_2M as usize)
            .map_err(|_| ExecError::DmaOutOfMemory)?;

        // Allocate VRAM-resident QMD & CB0 rings so GPU fetches hit GDDR7 L2.
        let qmd_vram_bytes = align_up((MAX_BATCH_QMDS * QMD_STRIDE) as u64, PAGE_2M);
        let cb0_vram_bytes = align_up((MAX_BATCH_QMDS * CB0_STRIDE) as u64, PAGE_2M);
        let qmd_vram_pa = valloc.alloc_aligned(qmd_vram_bytes, PAGE_2M)?;
        let cb0_vram_pa = valloc.alloc_aligned(cb0_vram_bytes, PAGE_2M)?;

        map_range_4k(&vram, &mut valloc, pd4, VA_GR_GPFIFO, gr_gpfifo.phys(), GPFIFO_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_GR_PB, gr_pb.phys(), COMPUTE_PB_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_GR_SEM, gr_sem.phys(), PAGE_SIZE as u64, false, false, false)?;
        map_range_2m(&vram, &mut valloc, pd4, VA_VRAM_QMD_RING, qmd_vram_pa, qmd_vram_bytes, true, false, false)?;
        map_range_2m(&vram, &mut valloc, pd4, VA_VRAM_CB0_RING, cb0_vram_pa, cb0_vram_bytes, true, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_CE_GPFIFO, ce_gpfifo.phys(), GPFIFO_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_CE_PB, ce_pb.phys(), PAGE_SIZE as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_CE_SEM, ce_sem.phys(), PAGE_SIZE as u64, false, false, false)?;
        map_range_2m(&vram, &mut valloc, pd4, VA_CE_BOUNCE_0, ce_bounce_0.phys(), CE_BOUNCE_BYTES as u64, false, false, false)?;
        map_range_2m(&vram, &mut valloc, pd4, VA_CE_BOUNCE_1, ce_bounce_1.phys(), CE_BOUNCE_BYTES as u64, false, false, false)?;

        // 5. Create GR0 TSG + Channel (`0xCA6F`) + Promote Context + Compute (`0xCEC0`).
        let gr_tsg_params = TsgAllocParams {
            client: HANDLES.client,
            device: HANDLES.device,
            vas: HANDLES.vas,
            tsg: H_TSG_GR,
            engine_type: rm::ENGINE_GR0,
            fmb_size,
            max_polls: MAX_POLLS,
        };
        let gr_mthd =
            alloc_tsg_with_fmb(bar0, guard.session(), dma, &gr_tsg_params, Some(log_sink))?;

        let gr_inst_vram = valloc.alloc_zeroed_4k(&vram)?;
        let gr_userd = match dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE) {
            Ok(buf) if userd_sysmem_reachable(buf.phys()) => UserdBacking::Sysmem(buf),
            _ => UserdBacking::Vram {
                pa: valloc.alloc_zeroed_4k(&vram)?,
                window: Bar0Window::XalEp,
            },
        };
        let gr_ch_params = ChannelAllocParams {
            client: HANDLES.client,
            parent: H_TSG_GR,
            chan: H_CHAN_GR,
            channel_class: classes::BLACKWELL_CHANNEL_GPFIFO_B,
            vas_handle: 0,
            phys_channel_group: 0,
            engine_type: rm::ENGINE_GR0,
            chid: CHID_GR,
            gpfifo_va: VA_GR_GPFIFO,
            gpfifo_entries: GPFIFO_ENTRIES,
            inst_vram: gr_inst_vram,
            userd_phys: gr_userd.phys(),
            userd_sysmem: gr_userd.is_sysmem(),
            mthd0_phys: gr_mthd[0].phys(),
            fmb_size,
            max_polls: MAX_POLLS,
        };
        let gr_cid = alloc_gpfifo_channel(bar0, guard.session(), &gr_ch_params, Some(log_sink))?;

        {
            let mut prom_params = PromoteGrCtxParams {
                bar0,
                vram: &vram,
                valloc: &mut valloc,
                session: guard.session(),
                globals: &globals,
                vas_ops: &Gb202VasOps,
                root_pd: pd4,
                client: HANDLES.client,
                subdev: HANDLES.subdev,
                chan: H_CHAN_GR,
                max_polls: MAX_POLLS,
                log_sink,
            };
            map_and_promote_gr_ctx(&mut prom_params)?;
        }

        let mut empty = [];
        let st = guard.session().rm_alloc_inout(
            bar0,
            HANDLES.client,
            H_CHAN_GR,
            H_COMP,
            classes::BLACKWELL_COMPUTE_B,
            &mut empty,
            MAX_POLLS,
        )?;
        if st != 0 {
            guard.session().log_rm.drain_to(log_sink);
            return Err(ExecError::RmAllocFailed {
                class_id: classes::BLACKWELL_COMPUTE_B,
                status: st,
            });
        }
        let gr_token = schedule_channel_and_get_token(
            bar0,
            guard.session(),
            HANDLES.client,
            H_TSG_GR,
            H_CHAN_GR,
            work_submit_token_gb202(gr_runlist, gr_cid),
            MAX_POLLS,
        )?;

        // 6. Create async Copy Engine TSG + Channel (`0xCA6F`) + CE (`0xCAB5`).
        let ce_tsg_params = TsgAllocParams {
            client: HANDLES.client,
            device: HANDLES.device,
            vas: HANDLES.vas,
            tsg: H_TSG_CE,
            engine_type: ce_engine,
            fmb_size,
            max_polls: MAX_POLLS,
        };
        let ce_mthd = alloc_tsg_with_fmb(bar0, guard.session(), dma, &ce_tsg_params, None)?;

        let ce_inst_vram = valloc.alloc_zeroed_4k(&vram)?;
        let ce_userd = match dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE) {
            Ok(buf) if userd_sysmem_reachable(buf.phys()) => UserdBacking::Sysmem(buf),
            _ => UserdBacking::Vram {
                pa: valloc.alloc_zeroed_4k(&vram)?,
                window: Bar0Window::XalEp,
            },
        };
        let ce_ch_params = ChannelAllocParams {
            client: HANDLES.client,
            parent: H_TSG_CE,
            chan: H_CHAN_CE,
            channel_class: classes::BLACKWELL_CHANNEL_GPFIFO_B,
            vas_handle: 0,
            phys_channel_group: 0,
            engine_type: ce_engine,
            chid: CHID_CE,
            gpfifo_va: VA_CE_GPFIFO,
            gpfifo_entries: GPFIFO_ENTRIES,
            inst_vram: ce_inst_vram,
            userd_phys: ce_userd.phys(),
            userd_sysmem: ce_userd.is_sysmem(),
            mthd0_phys: ce_mthd[0].phys(),
            fmb_size,
            max_polls: MAX_POLLS,
        };
        let ce_cid = alloc_gpfifo_channel(bar0, guard.session(), &ce_ch_params, None)?;

        let mut ce_p = [0u8; 8];
        ce_p[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // version = 1
        ce_p[0x04..0x08].copy_from_slice(&ce_engine.to_le_bytes());
        let st = guard.session().rm_alloc_inout(
            bar0,
            HANDLES.client,
            H_CHAN_CE,
            H_CE,
            classes::BLACKWELL_DMA_COPY_B,
            &mut ce_p,
            MAX_POLLS,
        )?;
        if st != 0 {
            return Err(ExecError::RmAllocFailed {
                class_id: classes::BLACKWELL_DMA_COPY_B,
                status: st,
            });
        }
        let ce_token = schedule_channel_and_get_token(
            bar0,
            guard.session(),
            HANDLES.client,
            H_TSG_CE,
            H_CHAN_CE,
            work_submit_token_gb202(ce_runlist, ce_cid),
            MAX_POLLS,
        )?;

        let _ = writeln!(
            log_sink,
            "[rt]   USERD backing: gr={} ce={}",
            if gr_userd.is_sysmem() { "sysmem" } else { "vram" },
            if ce_userd.is_sysmem() { "sysmem" } else { "vram" },
        );

        let ce = CeChannel::new(CeChannelConfig {
            runlist: ce_runlist,
            token: ce_token,
            userd: ce_userd,
            gpfifo_entries: GPFIFO_ENTRIES,
            bar1_doorbell_mapped,
            gpfifo: ce_gpfifo,
            pb: ce_pb,
            sem: ce_sem,
            bounce: [ce_bounce_0, ce_bounce_1],
            mthd: ce_mthd,
            va_pb: VA_CE_PB,
            va_sem: VA_CE_SEM,
            va_bounce: [VA_CE_BOUNCE_0, VA_CE_BOUNCE_1],
        });

        let mut rt = Self {
            pd4,
            valloc,
            power_limit_mw: 0,
            mapped_512m_pages: 0,
            rusd: None,
            next_vram_va: VRAM_ARENA_VA_BASE,
            bar1_doorbell_mapped,
            _globals: globals,
            gr_runlist,
            gr_token,
            gr_userd,
            gr_gp_put: 0,
            gr_seq: 0,
            gr_gpfifo,
            gr_pb,
            gr_sem,
            qmd_ring,
            cb0_ring,
            _gr_mthd: gr_mthd,
            batch_pb_words: 0,
            batch_qmd_count: 0,
            graphs_synced: false,
            cb0_dirty: None,
            slice_entry_pending: true,
            chain_active: false,
            chain_prev_slot: None,
            wave_open: false,
            qmd_task_chasing: false,
            qmd_cbuf0_prefetch: false,
            ce,
        };

        // 7. Request P0 maximum compute clocks, enforce verified TGP cap, and log initial telemetry.
        boost_p0_clocks(bar0, guard.session(), HANDLES.client, HANDLES.subdev, MAX_POLLS, log_sink);
        rt.power_limit_mw = set_tgp_power_limit(
            bar0,
            guard.session(),
            HANDLES.client,
            HANDLES.subdev,
            MAX_POLLS,
            log_sink,
        );
        rt.rusd = RusdRegion::init(
            dma,
            bar0,
            guard.session(),
            HANDLES.client,
            HANDLES.subdev,
            MAX_POLLS,
            log_sink,
        );
        let t0_tel = rt.query_telemetry(bar0, guard.session());
        let _ = writeln!(
            log_sink,
            "[perf] Telemetry: temp={}.{}C (raw={} st=0x{:x}) pwr={}W/{}W pstate=0x{:x}",
            t0_tel.temp_mc / 1000,
            (t0_tel.temp_mc % 1000) / 100,
            t0_tel.raw_temp,
            t0_tel.temp_status,
            t0_tel.power_mw / 1000,
            t0_tel.power_limit_mw / 1000,
            t0_tel.pstate,
        );

        // 8. Bind objects once on each persistent channel (`SET_OBJECT` + SMEM/LMEM windows).
        rt.init_channel_state(bar0, bar1)?;

        // Runtime is live; disarm RAII guard so H_CLIENT persists until `shutdown()`.
        guard.disarm();

        let _ = writeln!(
            log_sink,
            "[rt]   BlackwellRuntime ready: GR0(rl={} tok={:#010x}) CE(eng={:#x} rl={} tok={:#010x}) vram_pool={} MiB",
            rt.gr_runlist,
            rt.gr_token,
            ce_engine,
            rt.ce.runlist,
            rt.ce.token,
            (usable_end - RUNTIME_VRAM_BASE) / (1024 * 1024),
        );

        Ok(rt)
    }

    fn init_channel_state(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        // Bind `BLACKWELL_DMA_COPY_B` on CE channel.
        self.ce.bind_object(bar0, bar1, classes::BLACKWELL_DMA_COPY_B)?;

        // Bind `BLACKWELL_COMPUTE_B` + SMEM/LMEM windows on GR0 compute channel.
        self.begin_compute_batch();
        let mut init_pb = PushBuffer::<16>::new();
        if !init_pb.push_set_object(SUBCH_COMPUTE, classes::BLACKWELL_COMPUTE_B)
            || !init_pb.push_compute_shader_windows(SHADER_SMEM_WINDOW_VA, SHADER_LMEM_WINDOW_VA)
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        for &w in init_pb.as_slice() {
            self.push_gr_word(w)?;
        }
        let _ = self.submit_compute_batch_and_wait(bar0, bar1, 50_000_000)?;
        self.begin_compute_batch();
        Ok(())
    }

    /// Allocate `size_bytes` of GDDR7 VRAM and map it into the shared MMU V3 VASpace.
    /// Uses 2 MiB huge pages whenever aligned; call `flush_mmu` after a batch of allocations,
    /// or use `alloc_vram_mapped` to flush immediately.
    pub fn alloc_vram_mapped_deferred(
        &mut self,
        bar0: &MmioRegion,
        size_bytes: u64,
        align: u64,
    ) -> Result<(u64, u64), ExecError> {
        if size_bytes == 0 || align == 0 || !align.is_power_of_two() {
            return Err(ExecError::InvalidArgument);
        }
        let use_2m = size_bytes >= PAGE_2M;
        let eff_align = if use_2m {
            align.max(PAGE_2M)
        } else {
            align.max(0x1000)
        };
        let aligned_size = if use_2m {
            align_up(size_bytes, PAGE_2M)
        } else {
            align_up(size_bytes, 0x1000)
        };
        let phys = self.valloc.alloc_aligned(aligned_size, eff_align)?;
        let base_va = align_up(self.next_vram_va, eff_align);
        let gpu_va = if use_2m && aligned_size >= PAGE_512M {
            // Phase-align VA with `phys % 512 MiB` (0 B physical VRAM wasted) so the entire
            // interior maps as 512 MiB MMU V3 leaf PTEs (`256x` less TLB pressure).
            let phys_rem = phys & (PAGE_512M - 1);
            let cur_rem = base_va & (PAGE_512M - 1);
            let delta = (phys_rem + PAGE_512M - cur_rem) & (PAGE_512M - 1);
            base_va.checked_add(delta).ok_or(ExecError::DmaOutOfMemory)?
        } else {
            base_va
        };
        let next_va = gpu_va
            .checked_add(aligned_size)
            .ok_or(ExecError::DmaOutOfMemory)?;

        let vram = Bar0Vram::xal_ep(bar0);
        if use_2m {
            if aligned_size >= PAGE_512M {
                let head_end = align_up(gpu_va, PAGE_512M).min(next_va);
                let head_len = head_end - gpu_va;
                if head_len > 0 {
                    map_range_2m(
                        &vram,
                        &mut self.valloc,
                        self.pd4,
                        gpu_va,
                        phys,
                        head_len,
                        true,
                        false,
                        false,
                    )?;
                }
                let rem = aligned_size - head_len;
                let mid_len = rem & !(PAGE_512M - 1);
                if mid_len > 0 {
                    map_range_512m(
                        &vram,
                        &mut self.valloc,
                        self.pd4,
                        gpu_va + head_len,
                        phys + head_len,
                        mid_len,
                        true,
                        false,
                        false,
                    )?;
                    self.mapped_512m_pages =
                        self.mapped_512m_pages.saturating_add((mid_len >> 29) as u32);
                }
                let tail_off = head_len + mid_len;
                let tail_len = aligned_size - tail_off;
                if tail_len > 0 {
                    map_range_2m(
                        &vram,
                        &mut self.valloc,
                        self.pd4,
                        gpu_va + tail_off,
                        phys + tail_off,
                        tail_len,
                        true,
                        false,
                        false,
                    )?;
                }
            } else {
                map_range_2m(
                    &vram,
                    &mut self.valloc,
                    self.pd4,
                    gpu_va,
                    phys,
                    aligned_size,
                    true,
                    false,
                    false,
                )?;
            }
        } else {
            map_range_4k(
                &vram,
                &mut self.valloc,
                self.pd4,
                gpu_va,
                phys,
                aligned_size,
                true,
                false,
                false,
            )?;
        }
        self.next_vram_va = next_va;
        Ok((phys, gpu_va))
    }

    /// Flush BAR0 VRAM page-table writes and invalidate the GPU MMU TLB for `pd4`.
    pub fn flush_mmu(&self, bar0: &MmioRegion) -> Result<(), ExecError> {
        let vram = Bar0Vram::xal_ep(bar0);
        vram.fb_flush()?;
        if !mmu_v3::invalidate_tlb(bar0, self.pd4, false, 200_000) {
            return Err(ExecError::TlbInvalidateTimeout);
        }
        Ok(())
    }

    /// Allocate `size_bytes` of GDDR7 VRAM, map it into `pd4`, and invalidate MMU TLB.
    pub fn alloc_vram_mapped(
        &mut self,
        bar0: &MmioRegion,
        size_bytes: u64,
        align: u64,
    ) -> Result<(u64, u64), ExecError> {
        let res = self.alloc_vram_mapped_deferred(bar0, size_bytes, align)?;
        self.flush_mmu(bar0)?;
        Ok(res)
    }

    /// Upload `src` bytes from host RAM into GDDR7 VRAM at `dst_gpu_va` using async CE DMA.
    pub fn upload_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_gpu_va: u64,
        src: &[u8],
    ) -> Result<(), ExecError> {
        self.ce.upload_vram_dma(bar0, bar1, dst_gpu_va, src)
    }

    /// Coalesce multiple `(dst_gpu_va, src)` host->VRAM uploads into one CE submission & doorbell.
    pub fn upload_vram_dma_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        ops: &[(u64, &[u8])],
    ) -> Result<(), ExecError> {
        self.ce.upload_vram_dma_batch(bar0, bar1, ops)
    }

    /// Submit one `<= CE_BOUNCE_BYTES` upload on ping-pong bounce slot `slot & 1` asynchronously.
    pub fn submit_upload_vram_dma_async(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot: usize,
        dst_gpu_va: u64,
        src: &[u8],
    ) -> Result<u64, ExecError> {
        self.ce.submit_upload_vram_dma_async(bar0, bar1, slot, dst_gpu_va, src)
    }

    /// Wait for all in-flight asynchronous Copy Engine uploads to finish.
    pub fn flush_ce(&mut self) -> Result<(), ExecError> {
        self.ce.flush_ce()
    }

    /// Download `dst.len()` bytes from GDDR7 VRAM at `src_gpu_va` into host RAM using async CE DMA.
    pub fn download_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        src_gpu_va: u64,
        dst: &mut [u8],
    ) -> Result<(), ExecError> {
        self.ce.download_vram_dma(bar0, bar1, src_gpu_va, dst)
    }

    /// Return unallocated GDDR7 VRAM remaining in the runtime bump allocator.
    pub fn free_vram_bytes(&self) -> u64 {
        self.valloc.remaining_bytes()
    }

    /// Return allocated GDDR7 VRAM in MiB from the runtime allocator (excluding fixed
    /// pre-runtime and WPR2 carveout regions).
    pub fn vram_used_mib(&self) -> u32 {
        (self.valloc.used_bytes() / (1024 * 1024)) as u32
    }

    /// Query live GPU die temperature, power draw, TGP cap, P-state, and VRAM usage via GSP-RM.
    pub fn query_telemetry(&self, bar0: &MmioRegion, session: &mut GspSession) -> GpuTelemetry {
        query_telemetry(
            bar0,
            session,
            HANDLES.client,
            HANDLES.subdev,
            self.power_limit_mw,
            self.vram_used_mib(),
            self.rusd.as_ref(),
        )
    }

    /// Request (`enable = true`) or clear (`enable = false`) P0 maximum compute clocks via GSP-RM.
    /// Clearing the CUDA P0 boost lets GSP-RM step down to idle P-states (e.g. P8) when no work runs.
    pub fn set_p0_boost(
        &self,
        bar0: &MmioRegion,
        session: &mut GspSession,
        enable: bool,
        log_sink: &mut impl Write,
    ) -> (u32, u32, u32) {
        set_p0_boost(
            bar0,
            session,
            HANDLES.client,
            HANDLES.subdev,
            enable,
            2_000_000,
            log_sink,
        )
    }

    /// Update the live Total GPU Power (TGP) cap via GSP-RM PMGR policy control and verify
    /// read-back. Clamped to `[150 W, 600 W]` and VBIOS hardware limits.
    pub fn set_power_limit_mw(
        &mut self,
        bar0: &MmioRegion,
        session: &mut GspSession,
        target_mw: u32,
        log_sink: &mut impl Write,
    ) -> u32 {
        let effective = set_tgp_power_limit_mw(
            bar0,
            session,
            HANDLES.client,
            HANDLES.subdev,
            target_mw,
            false,
            2_000_000,
            log_sink,
        );
        if effective > 0 {
            self.power_limit_mw = effective;
        }
        effective
    }

    /// Query VBIOS VF offset bounds (`0x2080_9029`) and optionally apply VBIOS-clamped
    /// `(gpc_offset_mhz, mem_eff_offset_mhz)` offsets via `0x2080_9030` -> `0x2080_D031`.
    pub fn apply_clock_offsets(
        &self,
        bar0: &MmioRegion,
        session: &mut GspSession,
        gpc_offset_mhz: i32,
        mem_eff_offset_mhz: i32,
        probe_only: bool,
    ) -> ClkOffsetResult {
        apply_clock_offsets(
            bar0,
            session,
            HANDLES.client,
            HANDLES.subdev,
            gpc_offset_mhz,
            mem_eff_offset_mhz,
            probe_only,
            2_000_000,
        )
    }

    /// Apply or clear a live GPCCLK boost ceiling via `0x2080_E0AF` (`0` = unlock / clear).
    pub fn apply_gpc_clk_max(
        &self,
        bar0: &MmioRegion,
        session: &mut GspSession,
        max_mhz: u32,
        scratch: &mut [u8],
    ) -> (u32, u32) {
        apply_gpc_clk_max(
            bar0,
            session,
            HANDLES.client,
            HANDLES.subdev,
            max_mhz,
            scratch,
            2_000_000,
        )
    }

    /// Fill `len_bytes` in GDDR7 VRAM with `val` using CE remap memset.
    pub fn memset_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_gpu_va: u64,
        len_bytes: u64,
        val: u32,
    ) -> Result<(), ExecError> {
        self.ce
            .memset_vram_dma(bar0, bar1, dst_gpu_va, len_bytes, val)
    }

    /// Copy `len_bytes` directly between two GDDR7 VRAM virtual addresses via async Copy Engine DMA.
    pub fn copy_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_gpu_va: u64,
        src_gpu_va: u64,
        len_bytes: u64,
    ) -> Result<(), ExecError> {
        self.ce
            .copy_vram_dma(bar0, bar1, dst_gpu_va, src_gpu_va, len_bytes)
    }

    /// Execute a batch of `(dst_gpu_va, src_gpu_va, len_bytes)` GDDR7-to-GDDR7 Copy Engine DMA
    /// transfers with minimal doorbells (up to 96 CE launches per pushbuffer submission).
    pub fn copy_vram_dma_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        ops: &[(u64, u64, u64)],
    ) -> Result<(), ExecError> {
        self.ce.copy_vram_dma_batch(bar0, bar1, ops)
    }

    /// Reset the compute pushbuffer and QMD/CB0 slot cursors for a fresh recording pass.
    pub fn begin_compute_batch(&mut self) {
        self.batch_pb_words = 0;
        self.batch_qmd_count = 0;
        self.graphs_synced = false;
        self.cb0_dirty = None;
        self.slice_entry_pending = true;
        self.chain_active = false;
        self.chain_prev_slot = None;
        self.wave_open = false;
    }

    /// Mark the start of a reusable [`GraphSlice`] inside the current recording arena.
    #[inline]
    pub fn begin_graph_slice(&mut self) -> usize {
        self.chain_active = false;
        self.chain_prev_slot = None;
        self.wave_open = false;
        self.slice_entry_pending = true;
        self.batch_pb_words * 4
    }

    /// Start a hardware-chained [`GraphSlice`] where consecutive `wait_after = true`
    /// `push_kernel` calls link directly via Blackwell SKED `DEPENDENT_QMD0`, while
    /// `wait_after = false` opens a true parallel pushbuffer `SEND_PCAS` wave drained
    /// by a single `WAIT_FOR_IDLE` on the wave's closing `wait_after = true` launch.
    #[inline]
    pub fn begin_chained_graph_slice(&mut self) -> usize {
        self.chain_active = true;
        self.chain_prev_slot = None;
        self.wave_open = false;
        self.slice_entry_pending = true;
        self.batch_pb_words * 4
    }

    /// Returns `true` while a parallel `SEND_PCAS` wave is open inside a chained slice.
    #[inline]
    pub fn is_wave_open(&self) -> bool {
        self.wave_open
    }

    /// Finalize a [`GraphSlice`] started at `start_pb_offset`.
    ///
    /// If called while a chained slice is active, emits the required trailing
    /// `WAIT_FOR_IDLE` just like [`Self::end_chained_graph_slice`].
    #[inline]
    pub fn end_graph_slice(&mut self, start_pb_offset: usize) -> GraphSlice {
        self.end_chained_graph_slice(start_pb_offset)
            .unwrap_or_else(|_| {
                let cur = self.batch_pb_words * 4;
                GraphSlice {
                    pb_offset: start_pb_offset,
                    pb_bytes: cur.saturating_sub(start_pb_offset) as u32,
                }
            })
    }

    /// Finalize a hardware-chained [`GraphSlice`], emitting one trailing `WAIT_FOR_IDLE`
    /// so subsequent slices or host semaphores observe all chained kernels complete.
    #[inline]
    pub fn end_chained_graph_slice(
        &mut self,
        start_pb_offset: usize,
    ) -> Result<GraphSlice, ExecError> {
        let need_wfi = self.chain_active && (self.chain_prev_slot.is_some() || self.wave_open);
        self.chain_active = false;
        self.chain_prev_slot = None;
        self.wave_open = false;
        self.slice_entry_pending = true;
        if need_wfi {
            self.push_gr_word(method_immd(SUBCH_COMPUTE, COMPUTE_WAIT_FOR_IDLE, 0))?;
        }
        let cur = self.batch_pb_words * 4;
        Ok(GraphSlice {
            pb_offset: start_pb_offset,
            pb_bytes: cur.saturating_sub(start_pb_offset) as u32,
        })
    }

    /// Upload all recorded QMD and CB0 descriptors ONCE into GDDR7 VRAM so subsequent
    /// [`Self::submit_slices_and_wait`] replays hit L2 with zero PCIe QMD/CB0 fetches.
    pub fn sync_graphs_to_vram(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        if self.batch_qmd_count > 0 {
            let qmd_bytes = self.batch_qmd_count * QMD_STRIDE;
            let cb0_bytes = self.batch_qmd_count * CB0_STRIDE;
            self.ce.upload_vram_dma(
                bar0,
                bar1,
                VA_VRAM_QMD_RING,
                &self.qmd_ring.as_slice()[..qmd_bytes],
            )?;
            self.ce.upload_vram_dma(
                bar0,
                bar1,
                VA_VRAM_CB0_RING,
                &self.cb0_ring.as_slice()[..cb0_bytes],
            )?;
        }
        self.graphs_synced = true;
        self.cb0_dirty = None;
        Ok(())
    }

    fn flush_dirty_rings(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        if !self.graphs_synced {
            if self.batch_qmd_count > 0 {
                self.sync_graphs_to_vram(bar0, bar1)?;
            } else {
                self.graphs_synced = true;
                self.cb0_dirty = None;
            }
        } else if let Some((lo_slot, hi_slot)) = self.cb0_dirty.take()
            && lo_slot <= hi_slot
            && hi_slot < self.batch_qmd_count
        {
            let byte_lo = lo_slot * CB0_STRIDE;
            let byte_hi = (hi_slot + 1) * CB0_STRIDE;
            self.ce.upload_vram_dma(
                bar0,
                bar1,
                VA_VRAM_CB0_RING + byte_lo as u64,
                &self.cb0_ring.as_slice()[byte_lo..byte_hi],
            )?;
        }
        Ok(())
    }

    /// Submit one or more pre-recorded [`GraphSlice`] segments plus a trailing 64-bit WFI
    /// host semaphore release in a single Blackwell doorbell ring, returning GPU elapsed ns.
    pub fn submit_slices_and_wait(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slices: &[GraphSlice],
        max_polls: u32,
    ) -> Result<u64, ExecError> {
        let non_empty = slices.iter().filter(|s| s.pb_bytes > 0).count();
        if non_empty + 1 >= GPFIFO_ENTRIES as usize {
            return Err(ExecError::GpfifoFull);
        }

        // Validate every non-empty slice BEFORE mutating GPFIFO or sequence state.
        for s in slices {
            if s.pb_bytes == 0 {
                continue;
            }
            if !s.pb_offset.is_multiple_of(4) || !(s.pb_bytes as usize).is_multiple_of(4) {
                return Err(ExecError::InvalidArgument);
            }
            let end = s
                .pb_offset
                .checked_add(s.pb_bytes as usize)
                .ok_or(ExecError::InvalidArgument)?;
            if end > COMPUTE_PB_SEM_OFF {
                return Err(ExecError::InvalidArgument);
            }
            if encode_gp_entry(VA_GR_PB + (s.pb_offset as u64), s.pb_bytes, false, 0).is_none() {
                return Err(ExecError::InvalidArgument);
            }
        }
        let sem_gp = encode_gp_entry(VA_GR_PB + (COMPUTE_PB_SEM_OFF as u64), 24, false, 0)
            .ok_or(ExecError::InvalidArgument)?;

        // Ensure VRAM QMD/CB0 rings reflect any new kernels or `patch_cb0_*` edits.
        self.flush_dirty_rings(bar0, bar1)?;

        self.gr_seq = self.gr_seq.wrapping_add(1);
        let seq = self.gr_seq;

        // Write trailing 64-bit WFI semaphore pushbuffer at the reserved tail of `gr_pb`.
        let mut sem_pb = PushBuffer::<6>::new();
        if !sem_pb.push_host_semaphore_release64(VA_GR_SEM, seq) {
            return Err(ExecError::DmaOutOfMemory);
        }
        {
            let pb = self.gr_pb.as_mut_slice();
            for (i, &w) in sem_pb.as_slice().iter().enumerate() {
                let off = COMPUTE_PB_SEM_OFF + i * 4;
                pb[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
        }

        // Enqueue one GPFIFO entry per non-empty slice + one entry for the trailing WFI semaphore.
        let gp_slice = self.gr_gpfifo.as_mut_slice();
        for s in slices {
            if s.pb_bytes == 0 {
                continue;
            }
            let gp = encode_gp_entry(VA_GR_PB + (s.pb_offset as u64), s.pb_bytes, false, 0)
                .ok_or(ExecError::InvalidArgument)?;
            let slot = (self.gr_gp_put as usize) & ((GPFIFO_ENTRIES as usize) - 1);
            gp_slice[slot * 8..slot * 8 + 4].copy_from_slice(&gp[0].to_le_bytes());
            gp_slice[slot * 8 + 4..slot * 8 + 8].copy_from_slice(&gp[1].to_le_bytes());
            self.gr_gp_put = (self.gr_gp_put + 1) & (GPFIFO_ENTRIES - 1);
        }
        let sem_slot = (self.gr_gp_put as usize) & ((GPFIFO_ENTRIES as usize) - 1);
        gp_slice[sem_slot * 8..sem_slot * 8 + 4].copy_from_slice(&sem_gp[0].to_le_bytes());
        gp_slice[sem_slot * 8 + 4..sem_slot * 8 + 8].copy_from_slice(&sem_gp[1].to_le_bytes());
        self.gr_gp_put = (self.gr_gp_put + 1) & (GPFIFO_ENTRIES - 1);

        self.gr_userd.write_gp_put(bar0, self.gr_gp_put)?;

        let t0 = read_gpu_time_ns(bar0);
        ring_doorbell(bar0, bar1, self.bar1_doorbell_mapped, self.gr_token);

        let sem_ptr = self.gr_sem.ptr() as *const u64;
        for _ in 0..max_polls {
            let got = unsafe { core::ptr::read_volatile(sem_ptr) };
            if got == seq {
                let t1 = read_gpu_time_ns(bar0);
                fence(Ordering::Acquire);
                return Ok(t1.saturating_sub(t0));
            }
            core::hint::spin_loop();
        }
        let got = unsafe { core::ptr::read_volatile(sem_ptr) };
        Err(ExecError::SemaphoreTimeout { got, want: seq })
    }

    #[inline]
    fn push_gr_word(&mut self, w: u32) -> Result<(), ExecError> {
        if self.batch_pb_words >= COMPUTE_PB_USABLE_WORDS {
            return Err(ExecError::DmaOutOfMemory);
        }
        let off = self.batch_pb_words * 4;
        self.gr_pb.as_mut_slice()[off..off + 4].copy_from_slice(&w.to_le_bytes());
        self.batch_pb_words += 1;
        Ok(())
    }

    /// Append one `sm_120a` kernel launch to the active compute batch.
    ///
    /// Returns the CB0/QMD slot index so callers can patch dynamic scalar parameters
    /// in-place via [`Self::patch_cb0_u32`] before replaying the batch.
    #[allow(clippy::too_many_arguments)]
    pub fn push_kernel(
        &mut self,
        program_va: u64,
        grid: [u32; 3],
        block: [u16; 3],
        regs: u16,
        smem_bytes: u32,
        barriers: u8,
        params: &[u8],
        wait_after: bool,
    ) -> Result<usize, ExecError> {
        if (program_va & 0xF) != 0 {
            return Err(ExecError::InvalidArgument);
        }
        // Pre-check all capacities BEFORE mutating `batch_qmd_count` or `gr_pb`.
        let needed_pb_words = if self.chain_active {
            if !self.wave_open && wait_after {
                if self.chain_prev_slot.is_some() { 0 } else { 4 }
            } else if !self.wave_open {
                usize::from(self.chain_prev_slot.is_some()) + 4
            } else {
                3 + usize::from(wait_after)
            }
        } else {
            3 + usize::from(wait_after)
        };
        if self.batch_qmd_count >= MAX_BATCH_QMDS
            || CB0_OFF_PARAM_BASE + params.len() > CB0_STRIDE
            || self.batch_pb_words + needed_pb_words > COMPUTE_PB_USABLE_WORDS
        {
            return Err(ExecError::DmaOutOfMemory);
        }

        let slot = self.batch_qmd_count;
        let cb0_off = slot * CB0_STRIDE;
        let va_cb0 = VA_VRAM_CB0_RING + (cb0_off as u64);
        let qmd_off = slot * QMD_STRIDE;
        let va_qmd = VA_VRAM_QMD_RING + (qmd_off as u64);

        // Populate sysmem `c[0x0]` slot (`0x2F0` SMEM/LMEM windows, `0x360` ntid, `0x370` nctaid,
        // `0x37C` initial stack frame sentinel, `0x380` kernel params).
        let cb0 = &mut self.cb0_ring.as_mut_slice()[cb0_off..cb0_off + CB0_STRIDE];
        cb0[0x2F0..CB0_STRIDE].fill(0);
        cb0[0x2F0..0x2F8].copy_from_slice(&SHADER_SMEM_WINDOW_VA.to_le_bytes());
        cb0[0x2F8..0x300].copy_from_slice(&SHADER_LMEM_WINDOW_VA.to_le_bytes());
        cb0[CB0_OFF_NTID_X..CB0_OFF_NTID_X + 4].copy_from_slice(&(block[0] as u32).to_le_bytes());
        cb0[CB0_OFF_NTID_Y..CB0_OFF_NTID_Y + 4].copy_from_slice(&(block[1] as u32).to_le_bytes());
        cb0[CB0_OFF_NTID_Z..CB0_OFF_NTID_Z + 4].copy_from_slice(&(block[2] as u32).to_le_bytes());
        cb0[CB0_OFF_NCTAID_X..CB0_OFF_NCTAID_X + 4].copy_from_slice(&grid[0].to_le_bytes());
        cb0[CB0_OFF_NCTAID_Y..CB0_OFF_NCTAID_Y + 4].copy_from_slice(&grid[1].to_le_bytes());
        cb0[CB0_OFF_NCTAID_Z..CB0_OFF_NCTAID_Z + 4].copy_from_slice(&grid[2].to_le_bytes());
        cb0[0x37C..0x380].copy_from_slice(&0x00FF_FDC0u32.to_le_bytes());
        cb0[CB0_OFF_PARAM_BASE..CB0_OFF_PARAM_BASE + params.len()].copy_from_slice(params);

        let mut qmd = QmdV5::new_cta(program_va, grid, block, regs, smem_bytes);
        qmd.set_membar_vram_only();
        // Keep `INVALIDATE_SHADER_CONSTANT_CACHE = 1` on the first QMD of every GraphSlice
        // (and batch entry) so replaying a slice after `patch_cb0_*` never hits stale SM constant cache.
        if !self.slice_entry_pending {
            qmd.set_keep_const_cache();
        }
        if barriers > 0 {
            qmd.set_barrier_count(barriers);
        }
        qmd.set_cbuf(0, va_cb0, CB0_STRIDE as u32);
        if self.qmd_task_chasing {
            qmd.set_task_chasing(true);
        }
        if self.qmd_cbuf0_prefetch {
            qmd.set_cbuf_prefetch_pre(0, CB0_STRIDE as u32);
        }
        let qmd_dst = &mut self.qmd_ring.as_mut_slice()[qmd_off..qmd_off + 384];
        for (i, &w) in qmd.as_words().iter().enumerate() {
            qmd_dst[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        if self.chain_active {
            if !self.wave_open && wait_after {
                if let Some(prev_slot) = self.chain_prev_slot {
                    let prev_off = prev_slot * QMD_STRIDE;
                    let prev_qmd = &mut self.qmd_ring.as_mut_slice()[prev_off..prev_off + 384];
                    QmdV5::patch_dependent_qmd0_bytes(prev_qmd, va_qmd, true);
                } else {
                    self.push_gr_word(method_inc(SUBCH_COMPUTE, COMPUTE_SEND_PCAS_A, 1))?;
                    self.push_gr_word((va_qmd >> 8) as u32)?;
                    self.push_gr_word(method_immd(
                        SUBCH_COMPUTE,
                        COMPUTE_SEND_SIGNALING_PCAS2_B,
                        COMPUTE_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE,
                    ))?;
                }
                self.chain_prev_slot = Some(slot);
            } else {
                if !self.wave_open && self.chain_prev_slot.is_some() {
                    self.push_gr_word(method_immd(SUBCH_COMPUTE, COMPUTE_WAIT_FOR_IDLE, 0))?;
                    self.chain_prev_slot = None;
                }
                self.push_gr_word(method_inc(SUBCH_COMPUTE, COMPUTE_SEND_PCAS_A, 1))?;
                self.push_gr_word((va_qmd >> 8) as u32)?;
                self.push_gr_word(method_immd(
                    SUBCH_COMPUTE,
                    COMPUTE_SEND_SIGNALING_PCAS2_B,
                    COMPUTE_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE,
                ))?;
                if wait_after {
                    self.push_gr_word(method_immd(SUBCH_COMPUTE, COMPUTE_WAIT_FOR_IDLE, 0))?;
                    self.wave_open = false;
                } else {
                    self.wave_open = true;
                }
            }
        } else {
            self.push_gr_word(method_inc(SUBCH_COMPUTE, COMPUTE_SEND_PCAS_A, 1))?;
            self.push_gr_word((va_qmd >> 8) as u32)?;
            self.push_gr_word(method_immd(
                SUBCH_COMPUTE,
                COMPUTE_SEND_SIGNALING_PCAS2_B,
                COMPUTE_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE,
            ))?;
            if wait_after {
                self.push_gr_word(method_immd(SUBCH_COMPUTE, COMPUTE_WAIT_FOR_IDLE, 0))?;
            }
        }

        self.batch_qmd_count += 1;
        self.graphs_synced = false;
        self.slice_entry_pending = false;
        Ok(slot)
    }

    /// Configure Blackwell QMD v5.0 hardware scheduling hints applied to subsequent
    /// [`Self::push_kernel`] launches (`CWD_MEMBAR_TASK_CHASING_ENABLE` and `c[0x0]`
    /// `PREFETCH_PRE`).
    #[inline]
    pub fn set_qmd_tuning(&mut self, task_chasing: bool, cbuf0_prefetch: bool) {
        self.qmd_task_chasing = task_chasing;
        self.qmd_cbuf0_prefetch = cbuf0_prefetch;
    }

    /// Enable pre-launch instruction-cache prefetch (`PROGRAM_PREFETCH`) on an already-recorded
    /// QMD slot for a 256-byte-aligned shader entry point of `code_size_bytes` bytes.
    #[inline]
    pub fn set_slot_program_prefetch(
        &mut self,
        slot: usize,
        program_va: u64,
        code_size_bytes: u32,
    ) {
        if slot >= self.batch_qmd_count || code_size_bytes == 0 || (program_va & 0xFF) != 0 {
            return;
        }
        let off = slot * QMD_STRIDE;
        let qmd_bytes = &mut self.qmd_ring.as_mut_slice()[off..off + 384];
        QmdV5::patch_program_prefetch_bytes(qmd_bytes, program_va, code_size_bytes);
        self.graphs_synced = false;
    }

    /// Wire a complete Blackwell PDL producer/consumer hardware latch edge between two
    /// already-recorded QMD slots (`prev_slot` -> `cur_slot`).
    #[inline]
    pub fn set_pdl_edge(
        &mut self,
        prev_slot: usize,
        cur_slot: usize,
        latch_id: u32,
        at_last_cta_launch: bool,
    ) {
        if prev_slot >= self.batch_qmd_count
            || cur_slot >= self.batch_qmd_count
            || prev_slot == cur_slot
        {
            return;
        }
        let ring = self.qmd_ring.as_mut_slice();
        let prev_off = prev_slot * QMD_STRIDE;
        let cur_off = cur_slot * QMD_STRIDE;
        if prev_off < cur_off {
            let (left, right) = ring.split_at_mut(cur_off);
            QmdV5::patch_pdl_edge_bytes(
                &mut left[prev_off..prev_off + 384],
                &mut right[..384],
                latch_id,
                at_last_cta_launch,
            );
        } else {
            let (left, right) = ring.split_at_mut(prev_off);
            QmdV5::patch_pdl_edge_bytes(
                &mut right[..384],
                &mut left[cur_off..cur_off + 384],
                latch_id,
                at_last_cta_launch,
            );
        }
        self.graphs_synced = false;
    }

    /// Enable Hopper/Blackwell Programmatic Dependent Launch (PDL) producer bits on
    /// an already-recorded QMD slot (`ENABLE_PROGRAM_PRE_EXIT` + optional
    /// `PRE_EXIT_AT_LAST_CTA_LAUNCH`).
    #[inline]
    pub fn set_slot_pdl_producer(&mut self, slot: usize, at_last_cta_launch: bool) {
        if slot < self.batch_qmd_count {
            let off = slot * QMD_STRIDE;
            let qmd_bytes = &mut self.qmd_ring.as_mut_slice()[off..off + 384];
            QmdV5::patch_program_pre_exit_bytes(qmd_bytes, true, at_last_cta_launch);
            self.graphs_synced = false;
        }
    }

    /// Enable Hopper/Blackwell PDL consumer bits (`HOLD_MEMBAR_UNTIL_LATCH_ACQUIRE` +
    /// `LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE`) on an already-recorded QMD slot
    /// whose shader executes `griddepcontrol.wait`.
    #[inline]
    pub fn set_slot_pdl_consumer(&mut self, slot: usize) {
        if slot < self.batch_qmd_count {
            let off = slot * QMD_STRIDE;
            let qmd_bytes = &mut self.qmd_ring.as_mut_slice()[off..off + 384];
            QmdV5::patch_pdl_consumer_bytes(qmd_bytes, true);
            self.graphs_synced = false;
        }
    }

    #[inline]
    fn mark_cb0_dirty(&mut self, slot: usize) {
        self.cb0_dirty = Some(match self.cb0_dirty {
            Some((lo, hi)) => (lo.min(slot), hi.max(slot)),
            None => (slot, slot),
        });
    }

    /// Patch a 32-bit parameter inside an already-recorded CB0 slot (`param_offset` relative
    /// to `c[0x0][0x380]`). Marks the slot dirty so the next submit re-syncs CB0 to VRAM.
    #[inline]
    pub fn patch_cb0_u32(&mut self, slot: usize, param_offset: usize, val: u32) {
        if slot >= self.batch_qmd_count {
            return;
        }
        let Some(rel_end) = CB0_OFF_PARAM_BASE
            .checked_add(param_offset)
            .and_then(|o| o.checked_add(4))
        else {
            return;
        };
        if rel_end > CB0_STRIDE {
            return;
        }
        let off = slot * CB0_STRIDE + CB0_OFF_PARAM_BASE + param_offset;
        self.cb0_ring.as_mut_slice()[off..off + 4].copy_from_slice(&val.to_le_bytes());
        self.mark_cb0_dirty(slot);
    }

    /// Patch a 64-bit parameter inside an already-recorded CB0 slot (`param_offset` relative
    /// to `c[0x0][0x380]`). Marks the slot dirty so the next submit re-syncs CB0 to VRAM.
    #[inline]
    pub fn patch_cb0_u64(&mut self, slot: usize, param_offset: usize, val: u64) {
        if slot >= self.batch_qmd_count {
            return;
        }
        let Some(rel_end) = CB0_OFF_PARAM_BASE
            .checked_add(param_offset)
            .and_then(|o| o.checked_add(8))
        else {
            return;
        };
        if rel_end > CB0_STRIDE {
            return;
        }
        let off = slot * CB0_STRIDE + CB0_OFF_PARAM_BASE + param_offset;
        self.cb0_ring.as_mut_slice()[off..off + 8].copy_from_slice(&val.to_le_bytes());
        self.mark_cb0_dirty(slot);
    }

    /// Submit the recorded compute batch, ring the Blackwell doorbell once, wait for
    /// 64-bit WFI semaphore completion, and return GPU execution time in nanoseconds.
    ///
    /// Uses the reserved `COMPUTE_PB_SEM_OFF` semaphore slot consistently with
    /// [`Self::submit_slices_and_wait`], so replaying without [`Self::begin_compute_batch`]
    /// never mutates recorded pushbuffer words.
    pub fn submit_compute_batch_and_wait(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        max_polls: u32,
    ) -> Result<u64, ExecError> {
        let slice = GraphSlice {
            pb_offset: 0,
            pb_bytes: (self.batch_pb_words * 4) as u32,
        };
        self.submit_slices_and_wait(bar0, bar1, &[slice], max_polls)
    }

    /// Diagnostic snapshot of GR0 compute channel `(gp_get, gp_put, pb_bytes, qmds)` for timeout triage.
    pub fn debug_gr_state(&self, bar0: &MmioRegion) -> (u32, u32, usize, usize) {
        let (gp_get, gp_put) = self.gr_userd.read_gp_get_put(bar0);
        (gp_get, gp_put, self.batch_pb_words * 4, self.batch_qmd_count)
    }

    /// Total count of 512 MiB MMU V3 huge pages mapped in the shared VASpace.
    #[inline]
    pub const fn mapped_512m_pages(&self) -> u32 {
        self.mapped_512m_pages
    }

    /// Cleanly stop GR0/CE channels (`STOP_CHANNEL`) and free the RM client before GSP-RM unload.
    pub fn shutdown(self, bar0: &MmioRegion, session: &mut GspSession) {
        let mut stop_params = [1u8; 1]; // bImmediate = 1 (NVA06F_CTRL_STOP_CHANNEL_PARAMS)
        let _ = session.rm_control_inout(
            bar0,
            HANDLES.client,
            H_CHAN_GR,
            rm::NVA06F_CTRL_CMD_STOP_CHANNEL,
            &mut stop_params,
            5_000_000,
        );
        let mut stop_ce = [1u8; 1];
        let _ = session.rm_control_inout(
            bar0,
            HANDLES.client,
            H_CHAN_CE,
            rm::NVA06F_CTRL_CMD_STOP_CHANNEL,
            &mut stop_ce,
            5_000_000,
        );
        if let Some(ref rusd) = self.rusd {
            rusd.uninit(bar0, session, HANDLES.client, HANDLES.subdev, 5_000_000);
        }
        let _ = session.rm_free(bar0, HANDLES.client, HANDLES.client, 5_000_000);
    }
}
