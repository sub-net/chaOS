//! Persistent Ring-0 Ampere (`GA102`) compute + async DMA runtime.
//!
//! Shares a single 49-bit MMU V2 VASpace (`FERMI_VASPACE_A`) across:
//! - One async Copy Engine channel (`AMPERE_DMA_COPY_B` `0xC7B5`) via
//!   [`crate::ce_channel::CeChannel`] with an 8 MiB 2 MiB-hugepage sysmem DMA
//!   bounce buffer for multi-gigabyte weight uploads and VRAM zeroing.
//! - One `GR0` compute channel (`AMPERE_COMPUTE_B` `0xC7C0`) with GDDR6X-resident
//!   QMD v3.0 (`256 B`) and `sm_86` constant-buffer `c[0x0]` rings supporting up to
//!   16384 SKED-chained (`DEPENDENT_QMD0`) pre-recorded kernels per session.

use core::fmt::Write;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::ce_channel::{CeChannel, CeChannelConfig};
use crate::channel::{
    COMPUTE_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE, COMPUTE_SEND_PCAS_A,
    COMPUTE_SEND_SIGNALING_PCAS2_B, COMPUTE_WAIT_FOR_IDLE, PushBuffer, SUBCH_COMPUTE,
    encode_gp_entry, method_immd, method_inc, read_gpu_time_ns, ring_doorbell, work_submit_token,
};
use crate::gpu::classes;
use crate::gr_ctx::{
    Ga102VasOps, GrCaptureEnv, GrGlobals, PromoteGrCtxParams, capture_gr_golden_context,
    map_and_promote_gr_ctx,
};
use crate::gsp::GspSession;
use crate::mmu_v2::{self, PAGE_2M};
use crate::qmd_v3::QmdV3;
use crate::rm_client::{
    ChannelAllocParams, ClientHandles, ExecError, TsgAllocParams, UserdBacking,
    alloc_client_device_subdev_vas, alloc_gpfifo_channel, alloc_tsg_with_fmb,
    discover_copy_engine_runlist, discover_engine_runlist, query_ce_stub_mask, query_fmb_size, rm,
    schedule_channel_and_get_token, userd_sysmem_reachable,
};
use crate::telemetry::{
    ClkOffsetResult, RusdRegion, apply_clock_offsets, apply_gpc_clk_max, boost_p0_clocks,
    query_telemetry, set_tgp_power_limit, set_tgp_power_limit_mw,
};
use crate::vaspace::{
    CLIENT_VA_BASE, SHADER_LMEM_WINDOW_VA, SHADER_SMEM_WINDOW_VA, alloc_split_vas_root,
    map_range_2m, map_range_4k,
};
use crate::vram::{Bar0Vram, Bar0Window, VramBumpAlloc, align_up};

pub use crate::ce_channel::CE_BOUNCE_BYTES;
pub use crate::telemetry::{
    DEFAULT_POWER_LIMIT_MW, GpuTelemetry, LARGE_RM_CTRL_SCRATCH_BYTES,
};

/// Base physical VRAM offset for persistent runtime allocations (96 MiB into VRAM).
pub const RUNTIME_VRAM_BASE: u64 = 0x0600_0000;
/// Base GPU virtual address for the large VRAM data/weights/KV-cache arena (64 GiB).
pub const VRAM_ARENA_VA_BASE: u64 = 0x0000_0010_0000_0000;

/// Maximum chained kernels across all pre-recorded compute graphs in one session.
pub const MAX_BATCH_QMDS: usize = 16384;
/// Stride per QMD v3.0 slot (`256 B` descriptor, `256 B` hardware alignment).
pub const QMD_STRIDE: usize = 256;
/// Stride per constant-buffer `c[0x0]` slot (1 KiB, 64 B hardware alignment).
pub const CB0_STRIDE: usize = 1024;
/// Compute pushbuffer capacity in bytes (128 KiB; last 64 B reserved for tail WFI sem).
pub const COMPUTE_PB_BYTES: usize = 128 * 1024;
const COMPUTE_PB_USABLE_WORDS: usize = (COMPUTE_PB_BYTES - 64) / 4;
const COMPUTE_PB_SEM_OFF: usize = COMPUTE_PB_BYTES - 64;

/// Handle to one pre-recorded pushbuffer slice inside `AmpereRuntime`'s command arena.
#[derive(Debug, Clone, Copy, Default)]
pub struct GraphSlice {
    pub pb_offset: usize,
    pub pb_bytes: u32,
}

/// GPFIFO entries per channel (must be power of two; 1024 * 8 B = 8 KiB).
pub const GPFIFO_ENTRIES: u32 = 1024;
/// GPFIFO byte size.
pub const GPFIFO_BYTES: usize = (GPFIFO_ENTRIES as usize) * 8;

/// Ampere `sm_86` `c[0x0]` builtin and parameter offsets (`nvcc -arch=sm_86` ABI).
pub const CB0_OFF_NTID_X: usize = 0x00;
pub const CB0_OFF_NTID_Y: usize = 0x04;
pub const CB0_OFF_NTID_Z: usize = 0x08;
pub const CB0_OFF_NCTAID_X: usize = 0x0C;
pub const CB0_OFF_NCTAID_Y: usize = 0x10;
pub const CB0_OFF_NCTAID_Z: usize = 0x14;
pub const CB0_OFF_PARAM_BASE: usize = 0x160;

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
const VA_VRAM_QMD_RING: u64 = CLIENT_VA_BASE + 0x0100_0000; // 4 MiB in GDDR6X VRAM (2 MiB aligned)
const VA_VRAM_CB0_RING: u64 = CLIENT_VA_BASE + 0x0180_0000; // 16 MiB in GDDR6X VRAM (2 MiB aligned)
const VA_CE_BOUNCE_1: u64 = CLIENT_VA_BASE + 0x0280_0000; // 8 MiB (2 MiB aligned)

/// Persistent Ring-0 Ampere (`GA102`) compute + async Copy Engine runtime.
pub struct AmpereRuntime {
    pd3: u64,
    valloc: VramBumpAlloc,
    power_limit_mw: u32,
    rusd: Option<RusdRegion>,
    next_vram_va: u64,
    bar1_doorbell_mapped: bool,
    _globals: GrGlobals,

    // Compute channel (AMPERE_COMPUTE_B 0xC7C0)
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
    qmd_cbuf0_prefetch: bool,

    // Async Copy Engine channel (AMPERE_DMA_COPY_B 0xC7B5)
    ce: CeChannel,
}

impl AmpereRuntime {
    /// Initialize persistent shared-VASpace Compute (`0xC7C0`) and Copy Engine (`0xC7B5`)
    /// channels on an already-booted GA102 `GspSession`.
    pub fn init(
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        session: &mut GspSession,
        dma: &mut DmaAllocator,
        vram_total_bytes: u64,
        log_sink: &mut impl Write,
    ) -> Result<Self, ExecError> {
        const MAX_POLLS: u32 = 50_000_000;
        let _info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;

        // Leave 512 MiB below top of VRAM for GSP-RM WPR2 + FRTS + VGA carveout.
        let usable_end = vram_total_bytes.saturating_sub(512 * 1024 * 1024);
        if usable_end <= RUNTIME_VRAM_BASE + 256 * 1024 * 1024 {
            return Err(ExecError::DmaOutOfMemory);
        }
        let vram = Bar0Vram::pbus(bar0);
        let mut valloc = VramBumpAlloc::new(RUNTIME_VRAM_BASE, usable_end - RUNTIME_VRAM_BASE);

        // 1. Discover GR0 + async Copy Engine runlists and fault method buffer size.
        let gr_runlist = discover_engine_runlist(bar0, session, rm::ENGINE_GR0, MAX_POLLS)?;
        let (ce_stub_mask, _) = query_ce_stub_mask(bar0, session, MAX_POLLS)?;
        let (ce_engine, ce_runlist) =
            discover_copy_engine_runlist(bar0, session, ce_stub_mask, MAX_POLLS)?;
        let fmb_size = query_fmb_size(bar0, session, MAX_POLLS)?;

        // Pre-Hopper (GA102 / MMU V2) doorbells live only in BAR0 (`0x00BB_0090`), never BAR1 SMSKED.
        let bar1_doorbell_mapped = false;

        // 2. Capture GR0 golden context (`AMPERE_B` 0xC797), reclaiming temporary golden VRAM.
        let globals = {
            let mut env = GrCaptureEnv {
                bar0,
                vram: &vram,
                valloc: &mut valloc,
                session,
                dma,
                vas_ops: &Ga102VasOps,
                channel_class: classes::AMPERE_CHANNEL_GPFIFO_A,
                gr_class_3d: classes::AMPERE_B,
                gr_class_label: "AMPERE_B",
                pd_label: "pd3",
                fmb_size,
                max_polls: MAX_POLLS,
                log_sink,
            };
            capture_gr_golden_context(&mut env)?
        };

        // 3. Allocate RM client, device, subdevice, and ONE shared MMU V2 split VASpace (`pd3`).
        let mut guard = alloc_client_device_subdev_vas(bar0, session, HANDLES, 0, MAX_POLLS)?;

        let mut copy_pdes = [0u8; 0xB8];
        let pd3 = alloc_split_vas_root(&vram, &mut valloc, &mut copy_pdes)?;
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

        // 4. Allocate all sysmem DMA buffers for both channels and map them into `pd3`.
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

        // Allocate VRAM-resident QMD & CB0 rings so GPU fetches hit GDDR6X L2.
        let qmd_vram_bytes = align_up((MAX_BATCH_QMDS * QMD_STRIDE) as u64, PAGE_2M);
        let cb0_vram_bytes = align_up((MAX_BATCH_QMDS * CB0_STRIDE) as u64, PAGE_2M);
        let qmd_vram_pa = valloc.alloc_aligned(qmd_vram_bytes, PAGE_2M)?;
        let cb0_vram_pa = valloc.alloc_aligned(cb0_vram_bytes, PAGE_2M)?;

        map_range_4k(&vram, &mut valloc, pd3, VA_GR_GPFIFO, gr_gpfifo.phys(), GPFIFO_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd3, VA_GR_PB, gr_pb.phys(), COMPUTE_PB_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd3, VA_GR_SEM, gr_sem.phys(), PAGE_SIZE as u64, false, false, false)?;
        map_range_2m(&vram, &mut valloc, pd3, VA_VRAM_QMD_RING, qmd_vram_pa, qmd_vram_bytes, true, false, false)?;
        map_range_2m(&vram, &mut valloc, pd3, VA_VRAM_CB0_RING, cb0_vram_pa, cb0_vram_bytes, true, false, false)?;
        map_range_4k(&vram, &mut valloc, pd3, VA_CE_GPFIFO, ce_gpfifo.phys(), GPFIFO_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd3, VA_CE_PB, ce_pb.phys(), PAGE_SIZE as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd3, VA_CE_SEM, ce_sem.phys(), PAGE_SIZE as u64, false, false, false)?;
        map_range_2m(&vram, &mut valloc, pd3, VA_CE_BOUNCE_0, ce_bounce_0.phys(), CE_BOUNCE_BYTES as u64, false, false, false)?;
        map_range_2m(&vram, &mut valloc, pd3, VA_CE_BOUNCE_1, ce_bounce_1.phys(), CE_BOUNCE_BYTES as u64, false, false, false)?;
        vram.fb_flush()?;
        if !mmu_v2::invalidate_tlb(bar0, pd3, false, 100_000) {
            return Err(ExecError::TlbInvalidateTimeout);
        }

        // 5. Create GR0 TSG + Channel (`0xC56F`) + Promote Context + Compute (`0xC7C0`).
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
                window: Bar0Window::Pbus,
            },
        };
        let gr_ch_params = ChannelAllocParams {
            client: HANDLES.client,
            parent: H_TSG_GR,
            chan: H_CHAN_GR,
            channel_class: classes::AMPERE_CHANNEL_GPFIFO_A,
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
                vas_ops: &Ga102VasOps,
                root_pd: pd3,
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
            classes::AMPERE_COMPUTE_B,
            &mut empty,
            MAX_POLLS,
        )?;
        if st != 0 {
            guard.session().log_rm.drain_to(log_sink);
            return Err(ExecError::RmAllocFailed {
                class_id: classes::AMPERE_COMPUTE_B,
                status: st,
            });
        }
        let gr_token = schedule_channel_and_get_token(
            bar0,
            guard.session(),
            HANDLES.client,
            H_TSG_GR,
            H_CHAN_GR,
            work_submit_token(gr_runlist, gr_cid),
            MAX_POLLS,
        )?;

        // 6. Create async Copy Engine TSG + Channel (`0xC56F`) + CE (`0xC7B5`).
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
                window: Bar0Window::Pbus,
            },
        };
        let ce_ch_params = ChannelAllocParams {
            client: HANDLES.client,
            parent: H_TSG_CE,
            chan: H_CHAN_CE,
            channel_class: classes::AMPERE_CHANNEL_GPFIFO_A,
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
            classes::AMPERE_DMA_COPY_B,
            &mut ce_p,
            MAX_POLLS,
        )?;
        if st != 0 {
            return Err(ExecError::RmAllocFailed {
                class_id: classes::AMPERE_DMA_COPY_B,
                status: st,
            });
        }
        let ce_token = schedule_channel_and_get_token(
            bar0,
            guard.session(),
            HANDLES.client,
            H_TSG_CE,
            H_CHAN_CE,
            work_submit_token(ce_runlist, ce_cid),
            MAX_POLLS,
        )?;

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
            pd3,
            valloc,
            power_limit_mw: 0,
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
            qmd_cbuf0_prefetch: false,
            ce,
        };

        // 7. Request P0 maximum compute clocks, enforce verified TGP cap, and initialize RUSD.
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

        // 8. Bind objects once on each persistent channel (`SET_OBJECT` + SMEM/LMEM windows).
        rt.init_channel_state(bar0, bar1, guard.session(), log_sink)?;
        guard.disarm();

        let _ = writeln!(
            log_sink,
            "[rt]   AmpereRuntime ready: GR0(rl={} tok={:#010x}) CE(eng={:#x} rl={} tok={:#010x}) vram_pool={} MiB",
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
        session: &mut chaos_drv_nvgsp::gsp_session::GspSession,
        log_sink: &mut impl Write,
    ) -> Result<(), ExecError> {
        if let Err(e) = self.ce.bind_object(bar0, bar1, classes::AMPERE_DMA_COPY_B) {
            let (gp_get, gp_put) = self.ce.read_gp_get_put(bar0);
            let _ = writeln!(
                log_sink,
                "[rt]   init CE bind_object failed: {:?} (rl={} tok={:#010x} gp={}/{} sys={})",
                e,
                self.ce.runlist,
                self.ce.token,
                gp_get,
                gp_put,
                self.ce.userd_is_sysmem()
            );
            session.log_rm.drain_to(log_sink);
            return Err(e);
        }

        self.begin_compute_batch();
        let mut init_pb = PushBuffer::<16>::new();
        if !init_pb.push_set_object(SUBCH_COMPUTE, classes::AMPERE_COMPUTE_B)
            || !init_pb.push_compute_shader_windows(SHADER_SMEM_WINDOW_VA, SHADER_LMEM_WINDOW_VA)
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        for &w in init_pb.as_slice() {
            self.push_gr_word(w)?;
        }
        if let Err(e) = self.submit_compute_batch_and_wait(bar0, bar1, 50_000_000) {
            let (gp_get, gp_put) = self.gr_userd.read_gp_get_put(bar0);
            let _ = writeln!(
                log_sink,
                "[rt]   init GR0 SET_OBJECT failed: {:?} (rl={} tok={:#010x} gp={}/{} sys={})",
                e,
                self.gr_runlist,
                self.gr_token,
                gp_get,
                gp_put,
                self.gr_userd.is_sysmem()
            );
            session.log_rm.drain_to(log_sink);
            return Err(e);
        }
        self.begin_compute_batch();
        Ok(())
    }

    /// Allocate `size_bytes` of GDDR6X VRAM and map it into the shared MMU V2 VASpace (`pd3`).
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
        let gpu_va = align_up(self.next_vram_va, eff_align);
        let next_va = gpu_va
            .checked_add(aligned_size)
            .ok_or(ExecError::DmaOutOfMemory)?;

        let vram = Bar0Vram::pbus(bar0);
        if use_2m {
            map_range_2m(
                &vram,
                &mut self.valloc,
                self.pd3,
                gpu_va,
                phys,
                aligned_size,
                true,
                false,
                false,
            )?;
        } else {
            map_range_4k(
                &vram,
                &mut self.valloc,
                self.pd3,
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

    /// Flush BAR0 VRAM page-table writes and invalidate the GPU MMU TLB for `pd3`.
    pub fn flush_mmu(&self, bar0: &MmioRegion) -> Result<(), ExecError> {
        let vram = Bar0Vram::pbus(bar0);
        vram.fb_flush()?;
        if !mmu_v2::invalidate_tlb(bar0, self.pd3, false, 200_000) {
            return Err(ExecError::TlbInvalidateTimeout);
        }
        Ok(())
    }

    /// Allocate `size_bytes` of GDDR6X VRAM, map it into `pd3`, and invalidate MMU TLB.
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

    pub fn upload_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_gpu_va: u64,
        src: &[u8],
    ) -> Result<(), ExecError> {
        self.ce.upload_vram_dma(bar0, bar1, dst_gpu_va, src)
    }

    pub fn upload_vram_dma_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        ops: &[(u64, &[u8])],
    ) -> Result<(), ExecError> {
        self.ce.upload_vram_dma_batch(bar0, bar1, ops)
    }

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

    pub fn flush_ce(&mut self) -> Result<(), ExecError> {
        self.ce.flush_ce()
    }

    pub fn download_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        src_gpu_va: u64,
        dst: &mut [u8],
    ) -> Result<(), ExecError> {
        self.ce.download_vram_dma(bar0, bar1, src_gpu_va, dst)
    }

    pub fn free_vram_bytes(&self) -> u64 {
        self.valloc.remaining_bytes()
    }

    pub fn vram_used_mib(&self) -> u32 {
        (self.valloc.used_bytes() / (1024 * 1024)) as u32
    }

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

    /// Update (or query when `target_mw == 0`) the live Total GPU Power (TGP) cap via GSP-RM
    /// PMGR policy control and verify read-back. Clamped to `[150 W, 600 W]` and VBIOS limits.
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

    /// Apply or clear a live GPCCLK boost ceiling via `0x2080_E0AF` (`0` = unlocked).
    /// Requires `scratch.len() >= LARGE_RM_CTRL_SCRATCH_BYTES` (`80,944 B`).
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

    pub fn copy_vram_dma_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        ops: &[(u64, u64, u64)],
    ) -> Result<(), ExecError> {
        self.ce.copy_vram_dma_batch(bar0, bar1, ops)
    }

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

    #[inline]
    pub fn begin_graph_slice(&mut self) -> usize {
        self.chain_active = false;
        self.chain_prev_slot = None;
        self.wave_open = false;
        self.slice_entry_pending = true;
        self.batch_pb_words * 4
    }

    #[inline]
    pub fn begin_chained_graph_slice(&mut self) -> usize {
        self.chain_active = true;
        self.chain_prev_slot = None;
        self.wave_open = false;
        self.slice_entry_pending = true;
        self.batch_pb_words * 4
    }

    #[inline]
    pub fn is_wave_open(&self) -> bool {
        self.wave_open
    }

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

        self.flush_dirty_rings(bar0, bar1)?;

        self.gr_seq = self.gr_seq.wrapping_add(1);
        let seq = self.gr_seq;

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

    /// Append one `sm_86` kernel launch to the active compute batch.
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

        // Populate `sm_86` `c[0x0]` slot (`0x00` ntid, `0x0C` nctaid, `0x160` kernel params).
        let cb0 = &mut self.cb0_ring.as_mut_slice()[cb0_off..cb0_off + CB0_STRIDE];
        cb0.fill(0);
        cb0[CB0_OFF_NTID_X..CB0_OFF_NTID_X + 4].copy_from_slice(&(block[0] as u32).to_le_bytes());
        cb0[CB0_OFF_NTID_Y..CB0_OFF_NTID_Y + 4].copy_from_slice(&(block[1] as u32).to_le_bytes());
        cb0[CB0_OFF_NTID_Z..CB0_OFF_NTID_Z + 4].copy_from_slice(&(block[2] as u32).to_le_bytes());
        cb0[CB0_OFF_NCTAID_X..CB0_OFF_NCTAID_X + 4].copy_from_slice(&grid[0].to_le_bytes());
        cb0[CB0_OFF_NCTAID_Y..CB0_OFF_NCTAID_Y + 4].copy_from_slice(&grid[1].to_le_bytes());
        cb0[CB0_OFF_NCTAID_Z..CB0_OFF_NCTAID_Z + 4].copy_from_slice(&grid[2].to_le_bytes());
        cb0[CB0_OFF_PARAM_BASE..CB0_OFF_PARAM_BASE + params.len()].copy_from_slice(params);

        let mut qmd = QmdV3::new_cta(program_va, grid, block, regs, smem_bytes);
        qmd.set_membar_vram_only();
        if !self.slice_entry_pending {
            qmd.set_keep_const_cache();
        }
        if barriers > 0 {
            qmd.set_barrier_count(barriers);
        }
        qmd.set_cbuf(0, va_cb0, CB0_STRIDE as u32);
        if self.qmd_cbuf0_prefetch {
            qmd.set_cbuf_prefetch_post(0, true);
        }

        let qmd_dst = &mut self.qmd_ring.as_mut_slice()[qmd_off..qmd_off + 256];
        for (i, &w) in qmd.as_words().iter().enumerate() {
            qmd_dst[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        if self.chain_active {
            if !self.wave_open && wait_after {
                if let Some(prev_slot) = self.chain_prev_slot {
                    let prev_off = prev_slot * QMD_STRIDE;
                    let prev_qmd = &mut self.qmd_ring.as_mut_slice()[prev_off..prev_off + 256];
                    QmdV3::patch_dependent_qmd0_bytes(prev_qmd, va_qmd, true);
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

    /// Configure Ampere QMD v3.0 scheduling hints (`CONSTANT_BUFFER_PREFETCH_POST(0)`).
    #[inline]
    pub fn set_qmd_tuning(&mut self, _task_chasing: bool, cbuf0_prefetch: bool) {
        self.qmd_cbuf0_prefetch = cbuf0_prefetch;
    }

    /// Enable pre-launch instruction-cache prefetch (`PROGRAM_PREFETCH`) on QMD v3.0.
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
        let qmd_bytes = &mut self.qmd_ring.as_mut_slice()[off..off + 256];
        QmdV3::patch_program_prefetch_bytes(qmd_bytes, program_va, code_size_bytes);
        self.graphs_synced = false;
    }

    /// Programmatic Dependent Launch (PDL) is Hopper/Blackwell-only; no-op on Ampere QMD v3.0.
    #[inline]
    pub fn set_pdl_edge(
        &mut self,
        _prev_slot: usize,
        _cur_slot: usize,
        _latch_id: u32,
        _at_last_cta_launch: bool,
    ) {
    }

    #[inline]
    pub fn set_slot_pdl_producer(&mut self, _slot: usize, _at_last_cta_launch: bool) {}

    #[inline]
    pub fn set_slot_pdl_consumer(&mut self, _slot: usize) {}

    #[inline]
    fn mark_cb0_dirty(&mut self, slot: usize) {
        self.cb0_dirty = Some(match self.cb0_dirty {
            Some((lo, hi)) => (lo.min(slot), hi.max(slot)),
            None => (slot, slot),
        });
    }

    /// Patch a 32-bit parameter inside an already-recorded CB0 slot (`param_offset` relative
    /// to `c[0x0][0x160]`). Marks the slot dirty so the next submit re-syncs CB0 to VRAM.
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
    /// to `c[0x0][0x160]`). Marks the slot dirty so the next submit re-syncs CB0 to VRAM.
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

    pub fn debug_gr_state(&self, bar0: &MmioRegion) -> (u32, u32, usize, usize) {
        let (gp_get, gp_put) = self.gr_userd.read_gp_get_put(bar0);
        (gp_get, gp_put, self.batch_pb_words * 4, self.batch_qmd_count)
    }

    /// Ampere MMU V2 uses 2 MiB huge pages (0 512 MiB pages).
    #[inline]
    pub const fn mapped_512m_pages(&self) -> u32 {
        0
    }

    /// Cleanly stop GR0/CE channels (`STOP_CHANNEL`) and free the RM client before GSP-RM unload.
    pub fn shutdown(self, bar0: &MmioRegion, session: &mut GspSession) {
        let mut stop_params = [1u8; 1];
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
