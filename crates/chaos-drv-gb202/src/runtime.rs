//! Persistent Ring-0 Blackwell (`GB202`) compute + async DMA runtime.
//!
//! Shares a single 57-bit MMU V3 VASpace (`FERMI_VASPACE_A`) across:
//! - One async Copy Engine channel (`0xCAB5`) with an 8 MiB 2 MiB-hugepage sysmem
//!   DMA bounce buffer for multi-gigabyte weight uploads and VRAM zeroing.
//! - One `GR0` compute channel (`BLACKWELL_COMPUTE_B` `0xCEC0`) with GDDR7-resident
//!   QMD v5.0 and constant-buffer `c[0x0]` rings supporting up to 16384 SKED-chained
//!   (`DEPENDENT_QMD0`) pre-recorded kernels per session.

use core::fmt::Write;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::channel::{
    CE_LAUNCH_DMA, CE_LAUNCH_MEMCOPY_PIPELINED, CE_LAUNCH_MEMSET_REMAP, CE_LINE_LENGTH_IN,
    CE_OFFSET_IN_UPPER, CE_OFFSET_OUT_UPPER, CE_SET_REMAP_COMPONENTS, CE_SET_REMAP_CONST_A,
    COMPUTE_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE, COMPUTE_SEND_PCAS_A,
    COMPUTE_SEND_SIGNALING_PCAS2_B, COMPUTE_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
    COMPUTE_SET_SHADER_SHARED_MEMORY_WINDOW_A, COMPUTE_WAIT_FOR_IDLE, HOST_SEM_ADDR_LO,
    HOST_SEM_RELEASE_WFI_64BIT, METHOD_SET_OBJECT, SUBCH_COMPUTE, SUBCH_COPY_ENGINE, SUBCH_HOST,
    encode_gp_entry, method_immd, method_inc, read_gpu_time_ns, ring_channel_doorbell,
    work_submit_token_gb202,
};
use crate::exec::{
    Bar0Vram, CLIENT_VA_BASE, ExecError, GrGlobals, KERNEL_CTX_VA_START, SHADER_LMEM_WINDOW_VA,
    SHADER_SMEM_WINDOW_VA, VramBumpAlloc, align_up, alloc_split_vas_root,
    capture_gr_golden_context, discover_copy_engine_runlist, discover_engine_runlist,
    map_bar1_doorbell_at_zero, map_range_2m, map_range_4k, put_memdesc, rm,
};
use crate::gpu::classes;
use crate::gsp::GspSession;
use crate::mmu_v3::{self, PAGE_2M};
use crate::qmd::QmdV5;

/// Base physical VRAM offset for persistent runtime allocations (96 MiB into VRAM).
pub const RUNTIME_VRAM_BASE: u64 = 0x0600_0000;
/// Base GPU virtual address for the large VRAM data/weights/KV-cache arena (64 GiB).
pub const VRAM_ARENA_VA_BASE: u64 = 0x0000_0010_0000_0000;

/// Sysmem DMA bounce buffer size for Copy Engine host <-> VRAM transfers (8 MiB).
pub const CE_BOUNCE_BYTES: usize = 8 * 1024 * 1024;
/// Maximum chained kernels across all pre-recorded compute graphs in one session.
pub const MAX_BATCH_QMDS: usize = 16384;
/// Stride per QMD v5.0 slot (384 B descriptor, 256 B hardware alignment -> 512 B stride).
pub const QMD_STRIDE: usize = 512;
/// Stride per constant-buffer `c[0x0]` slot (1 KiB, 64 B hardware alignment).
pub const CB0_STRIDE: usize = 1024;
/// Compute pushbuffer capacity in bytes (64 KiB = 16,384 u32 words; last 64 B reserved for tail WFI sem).
pub const COMPUTE_PB_BYTES: usize = 64 * 1024;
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

const H_CLIENT: u32 = 0xC1D3_0001;
const H_DEVICE: u32 = 0xC1D3_0002;
const H_SUBDEV: u32 = 0xC1D3_0003;
const H_VAS: u32 = 0xC1D3_0004;
const H_TSG_GR: u32 = 0xC1D3_0010;
const H_CHAN_GR: u32 = 0xC1D3_0011;
const H_COMP: u32 = 0xC1D3_0012;
const H_TSG_CE: u32 = 0xC1D3_0020;
const H_CHAN_CE: u32 = 0xC1D3_0021;
const H_CE: u32 = 0xC1D3_0022;

const CHID_GR: u16 = 16;
const CHID_CE: u16 = 17;

const NV2080_CTRL_CMD_PERF_BOOST: u32 = 0x2080_200A;
const NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
const NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2: u32 = 0x2080_0513;
const NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2_PHYS: u32 = 0x2080_8513;
const NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE: u32 = 0x0000_1500;
const NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS: u32 = 0x2080_A613;
const NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS_ALT: u32 = 0x2080_2613;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET: u32 = 0x2080_A61D;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET: u32 = 0x2080_E61E;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT: u32 = 0x2080_261D;
const NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET_ALT: u32 = 0x2080_261E;
const PMGR_PWR_POLICY_IDX_TGP: u8 = 0x01;
const PMGR_PWR_POLICY_LIMIT_ID_REQUESTED: u8 = 0xFE;

/// Live Ring-0 GB202 hardware telemetry snapshot queried via GSP-RM.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuTelemetry {
    /// Primary GPU die temperature in millidegrees Celsius (e.g. `54000` = `54.0 °C`, `0` if unavailable).
    pub temp_mc: u32,
    /// Instantaneous Total GPU Power draw in milliwatts (`0` if unavailable).
    pub power_mw: u32,
    /// Enforced Total GPU Power (TGP) cap in milliwatts.
    pub power_limit_mw: u32,
    /// Current performance P-state bitmask (`1` = P0).
    pub pstate: u32,
    /// Allocated GDDR7 VRAM in MiB.
    pub vram_used_mib: u32,
    /// Raw sensor reading returned by GSP-RM (for boot diagnostics).
    pub raw_temp: i32,
    /// RM status code of the thermal query (`0` = `NV_OK`).
    pub temp_status: u32,
}

/// Default Total GPU Power (TGP) cap in milliwatts (450 W) enforced after GSP-RM
/// boot to keep dual-GPU servers inside PSU/12VHPWR transient budgets under
/// continuous Tensor Core prefill load.
pub const DEFAULT_POWER_LIMIT_MW: u32 = 450_000;

// Client-owned GPU virtual addresses inside `[CLIENT_VA_BASE, CLIENT_VA_BASE + 64 MiB)`.
const VA_GR_GPFIFO: u64 = CLIENT_VA_BASE;
const VA_GR_PB: u64 = CLIENT_VA_BASE + 0x0001_0000;
const VA_GR_SEM: u64 = CLIENT_VA_BASE + 0x0003_0000;
const VA_CE_GPFIFO: u64 = CLIENT_VA_BASE + 0x0004_0000;
const VA_CE_PB: u64 = CLIENT_VA_BASE + 0x0005_0000;
const VA_CE_SEM: u64 = CLIENT_VA_BASE + 0x0006_0000;
const VA_CE_BOUNCE: u64 = CLIENT_VA_BASE + 0x0080_0000; // 8 MiB (2 MiB aligned)
const VA_VRAM_QMD_RING: u64 = CLIENT_VA_BASE + 0x0100_0000; // 8 MiB in GDDR7 VRAM (2 MiB aligned)
const VA_VRAM_CB0_RING: u64 = CLIENT_VA_BASE + 0x0180_0000; // 16 MiB in GDDR7 VRAM (2 MiB aligned)

/// Persistent Ring-0 Blackwell (`GB202`) compute + async Copy Engine runtime.
pub struct BlackwellRuntime {
    pd4: u64,
    valloc: VramBumpAlloc,
    vram_total_bytes: u64,
    power_limit_mw: u32,
    next_vram_va: u64,
    _globals: GrGlobals,

    // Compute channel (0xCEC0)
    gr_runlist: u16,
    gr_token: u32,
    gr_userd_vram: u64,
    gr_gp_put: u32,
    gr_seq: u64,
    gr_gpfifo: DmaBuf,
    gr_pb: DmaBuf,
    gr_sem: DmaBuf,
    qmd_ring: DmaBuf,
    cb0_ring: DmaBuf,
    _gr_mthd: [DmaBuf; 2],

    // Compute batch builder state
    batch_pb_words: usize,
    batch_qmd_count: usize,
    batch_sem_word_idx: Option<usize>,
    chain_active: bool,
    chain_prev_slot: Option<usize>,
    qmd_task_chasing: bool,
    qmd_cbuf0_prefetch: bool,

    // Async Copy Engine channel (0xCAB5)
    ce_runlist: u16,
    ce_token: u32,
    ce_userd_vram: u64,
    ce_gp_put: u32,
    ce_seq: u64,
    ce_gpfifo: DmaBuf,
    ce_pb: DmaBuf,
    ce_sem: DmaBuf,
    ce_bounce: DmaBuf,
    _ce_mthd: [DmaBuf; 2],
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
        let vram = Bar0Vram::new(bar0);
        let mut valloc = VramBumpAlloc::new(RUNTIME_VRAM_BASE, usable_end - RUNTIME_VRAM_BASE);

        // 1. Discover GR0 + async Copy Engine runlists and fault method buffer size.
        let gr_runlist = discover_engine_runlist(bar0, session, rm::ENGINE_GR0, MAX_POLLS)?;
        let mut ce_stub = [0u8; 4];
        let ce_stub_mask = match session.rm_control_inout(
            bar0,
            info.internal_client,
            info.internal_subdevice,
            rm::NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB,
            &mut ce_stub,
            MAX_POLLS,
        ) {
            Ok(0) => u32::from_le_bytes(ce_stub),
            _ => 0,
        };
        let (ce_engine, ce_runlist) =
            discover_copy_engine_runlist(bar0, session, ce_stub_mask, MAX_POLLS)?;

        let mut fmb_size_bytes = [0u8; 4];
        let st = session.rm_control_inout(
            bar0,
            info.internal_client,
            info.internal_subdevice,
            rm::NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
            &mut fmb_size_bytes,
            MAX_POLLS,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
                status: st,
            });
        }
        let fmb_size = u32::from_le_bytes(fmb_size_bytes) as usize;

        if info.bar1_pde != 0 {
            map_bar1_doorbell_at_zero(bar0, &vram, &mut valloc, info.bar1_pde)?;
        }

        // 2. Capture GR0 golden context (`0xCE97`).
        let globals = capture_gr_golden_context(
            bar0, &vram, &mut valloc, session, dma, fmb_size, MAX_POLLS, log_sink,
        )?;

        // 3. Allocate RM client, device, subdevice, and ONE shared split VASpace (`pd4`).
        let mut root_p = [0u8; 120];
        root_p[0..4].copy_from_slice(&H_CLIENT.to_le_bytes());
        root_p[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            0,
            H_CLIENT,
            rm::NV01_ROOT,
            &mut root_p,
            MAX_POLLS,
        )?;
        if st != 0 {
            return Err(ExecError::RmAllocFailed {
                class_id: rm::NV01_ROOT,
                status: st,
            });
        }

        let mut dev_p = [0u8; 0x38];
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_CLIENT,
            H_DEVICE,
            rm::NV01_DEVICE_0,
            &mut dev_p,
            MAX_POLLS,
        )?;
        if st != 0 {
            let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
            return Err(ExecError::RmAllocFailed {
                class_id: rm::NV01_DEVICE_0,
                status: st,
            });
        }

        let mut sub_p = [0u8; 4];
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_DEVICE,
            H_SUBDEV,
            rm::NV20_SUBDEVICE_0,
            &mut sub_p,
            MAX_POLLS,
        )?;
        if st != 0 {
            let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
            return Err(ExecError::RmAllocFailed {
                class_id: rm::NV20_SUBDEVICE_0,
                status: st,
            });
        }

        let mut vas_p = [0u8; 0x38];
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_DEVICE,
            H_VAS,
            rm::FERMI_VASPACE_A,
            &mut vas_p,
            MAX_POLLS,
        )?;
        if st != 0 {
            let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
            return Err(ExecError::RmAllocFailed {
                class_id: rm::FERMI_VASPACE_A,
                status: st,
            });
        }

        let mut copy_pdes = [0u8; 0xB8];
        let pd4 = alloc_split_vas_root(&vram, &mut valloc, &mut copy_pdes)?;
        let st = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_VAS,
            rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            &mut copy_pdes,
            MAX_POLLS,
        )?;
        if st != 0 {
            let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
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
        let ce_bounce = dma
            .alloc_zeroed(CE_BOUNCE_BYTES, PAGE_2M as usize)
            .map_err(|_| ExecError::DmaOutOfMemory)?;

        // Allocate VRAM-resident QMD & CB0 rings so GPU fetches hit GDDR7 L2
        // instead of PCIe sysmem on every QMD launch!
        let qmd_vram_bytes = align_up((MAX_BATCH_QMDS * QMD_STRIDE) as u64, PAGE_2M);
        let cb0_vram_bytes = align_up((MAX_BATCH_QMDS * CB0_STRIDE) as u64, PAGE_2M);
        let qmd_vram_pa = valloc.alloc_aligned(qmd_vram_bytes, PAGE_2M)?;
        let cb0_vram_pa = valloc.alloc_aligned(cb0_vram_bytes, PAGE_2M)?;

        map_range_4k(&vram, &mut valloc, pd4, VA_GR_GPFIFO, gr_gpfifo.phys, GPFIFO_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_GR_PB, gr_pb.phys, COMPUTE_PB_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_GR_SEM, gr_sem.phys, PAGE_SIZE as u64, false, false, false)?;
        map_range_2m(&vram, &mut valloc, pd4, VA_VRAM_QMD_RING, qmd_vram_pa, qmd_vram_bytes, true, false, false)?;
        map_range_2m(&vram, &mut valloc, pd4, VA_VRAM_CB0_RING, cb0_vram_pa, cb0_vram_bytes, true, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_CE_GPFIFO, ce_gpfifo.phys, GPFIFO_BYTES as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_CE_PB, ce_pb.phys, PAGE_SIZE as u64, false, false, false)?;
        map_range_4k(&vram, &mut valloc, pd4, VA_CE_SEM, ce_sem.phys, PAGE_SIZE as u64, false, false, false)?;
        map_range_2m(&vram, &mut valloc, pd4, VA_CE_BOUNCE, ce_bounce.phys, CE_BOUNCE_BYTES as u64, false, false, false)?;

        // 5. Allocate & map per-TSG GR context buffers [MAIN, PM, PATCH] + GR globals.
        let tsg_ctx_pa = [
            valloc.alloc_aligned(globals.ctx_sizes[0], 0x1000)?,
            valloc.alloc_aligned(globals.ctx_sizes[1], 0x1000)?,
            valloc.alloc_aligned(globals.ctx_sizes[2], 0x1000)?,
        ];
        for i in 0..3 {
            vram.zero_range(tsg_ctx_pa[i], globals.ctx_sizes[i]);
        }
        const COMP_IDS: [u16; 10] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 11];
        let mut comp_vas = [0u64; 10];
        let mut next_ctx_va = KERNEL_CTX_VA_START;
        for (slot_idx, &id) in COMP_IDS.iter().enumerate() {
            let (buf_pa, buf_sz, is_vram) = match id {
                0 => (tsg_ctx_pa[0], globals.ctx_sizes[0], true),
                1 => (tsg_ctx_pa[1], globals.ctx_sizes[1], true),
                2 => (tsg_ctx_pa[2], globals.ctx_sizes[2], true),
                _ => (globals.pa[id as usize], globals.size[id as usize], id != 9),
            };
            if buf_pa == 0 || buf_sz == 0 {
                continue;
            }
            let pow2 = buf_sz.next_power_of_two();
            let va = align_up(next_ctx_va, pow2);
            next_ctx_va = va + pow2;
            comp_vas[slot_idx] = va;
            let read_only = matches!(id, 9 | 10 | 11);
            map_range_4k(&vram, &mut valloc, pd4, va, buf_pa, buf_sz, is_vram, true, read_only)?;
        }
        vram.fb_flush()?;
        if !mmu_v3::invalidate_tlb(bar0, pd4, false, 100_000) {
            let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
            return Err(ExecError::TlbInvalidateTimeout);
        }

        // 6. Create GR0 TSG + Channel (`0xCA6F`) + Promote Context + Compute (`0xCEC0`).
        let (gr_mthd, gr_userd_vram, gr_token) = Self::setup_gr_channel(
            bar0,
            &vram,
            &mut valloc,
            session,
            dma,
            fmb_size,
            gr_runlist,
            &globals,
            &tsg_ctx_pa,
            &COMP_IDS,
            &comp_vas,
            MAX_POLLS,
            log_sink,
        )?;

        // 7. Create async Copy Engine TSG + Channel (`0xCA6F`) + CE (`0xCAB5`).
        let (ce_mthd, ce_userd_vram, ce_token) = Self::setup_ce_channel(
            bar0,
            &vram,
            &mut valloc,
            session,
            dma,
            fmb_size,
            ce_engine,
            ce_runlist,
            MAX_POLLS,
        )?;

        let mut rt = Self {
            pd4,
            valloc,
            vram_total_bytes,
            power_limit_mw: DEFAULT_POWER_LIMIT_MW,
            next_vram_va: VRAM_ARENA_VA_BASE,
            _globals: globals,
            gr_runlist,
            gr_token,
            gr_userd_vram,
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
            batch_sem_word_idx: None,
            chain_active: false,
            chain_prev_slot: None,
            qmd_task_chasing: false,
            qmd_cbuf0_prefetch: false,
            ce_runlist,
            ce_token,
            ce_userd_vram,
            ce_gp_put: 0,
            ce_seq: 0,
            ce_gpfifo,
            ce_pb,
            ce_sem,
            ce_bounce,
            _ce_mthd: ce_mthd,
        };

        // 8. Request P0 maximum compute clocks via GSP-RM PERF_BOOST and log P-state transition.
        let mut pstate_before = [0u8; 4];
        let _ = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_SUBDEV,
            NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE,
            &mut pstate_before,
            MAX_POLLS,
        );
        let mut boost_p = [0u8; 8];
        // CMD_BOOST_TO_MAX (2) | CUDA_YES (1 << 4) | CUDA_PRIORITY_HIGH (1 << 6) = 0x52
        boost_p[0..4].copy_from_slice(&0x0000_0052u32.to_le_bytes());
        boost_p[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // DURATION_INFINITE
        let boost_st = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_SUBDEV,
            NV2080_CTRL_CMD_PERF_BOOST,
            &mut boost_p,
            MAX_POLLS,
        );
        let mut pstate_after = [0u8; 4];
        let _ = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_SUBDEV,
            NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE,
            &mut pstate_after,
            MAX_POLLS,
        );
        let _ = writeln!(
            log_sink,
            "[perf] P-state before={:#x} boost_st={:?} after={:#x}",
            u32::from_le_bytes(pstate_before),
            boost_st,
            u32::from_le_bytes(pstate_after),
        );

        // 8b. Enforce safe Total GPU Power (TGP) cap via GSP-RM PMGR policy control and verify read-back.
        let (pwr_before_mw, get_cmd, set_cmd) = {
            let mut p = [0u8; 12];
            p[0] = PMGR_PWR_POLICY_IDX_TGP;
            p[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
            match session.rm_control_inout(
                bar0,
                H_CLIENT,
                H_SUBDEV,
                NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET,
                &mut p,
                MAX_POLLS,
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
                    let _ = session.rm_control_inout(
                        bar0,
                        H_CLIENT,
                        H_SUBDEV,
                        NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_GET_ALT,
                        &mut p2,
                        MAX_POLLS,
                    );
                    (
                        u32::from_le_bytes([p2[4], p2[5], p2[6], p2[7]]),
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
        let pwr_set_st = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_SUBDEV,
            set_cmd,
            &mut set_p,
            MAX_POLLS,
        );
        let mut rb_p = [0u8; 12];
        rb_p[0] = PMGR_PWR_POLICY_IDX_TGP;
        rb_p[1] = PMGR_PWR_POLICY_LIMIT_ID_REQUESTED;
        let _ = session.rm_control_inout(bar0, H_CLIENT, H_SUBDEV, get_cmd, &mut rb_p, MAX_POLLS);
        let pwr_after_mw = u32::from_le_bytes([rb_p[4], rb_p[5], rb_p[6], rb_p[7]]);
        rt.power_limit_mw = if pwr_after_mw > 0 { pwr_after_mw } else { target_mw };
        let _ = writeln!(
            log_sink,
            "[perf] Power limit (TGP): before={}W target={}W set_st={:?} after={}W",
            pwr_before_mw / 1000,
            target_mw / 1000,
            pwr_set_st,
            pwr_after_mw / 1000,
        );
        let t0_tel = rt.query_telemetry(bar0, session);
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

        // 9. Bind objects once on each persistent channel (`SET_OBJECT` + SMEM/LMEM windows).
        rt.init_channel_state(bar0, bar1)?;

        let _ = writeln!(
            log_sink,
            "[rt]   BlackwellRuntime ready: GR0(rl={} tok={:#010x}) CE(eng={:#x} rl={} tok={:#010x}) vram_pool={} MiB",
            rt.gr_runlist,
            rt.gr_token,
            ce_engine,
            rt.ce_runlist,
            rt.ce_token,
            (usable_end - RUNTIME_VRAM_BASE) / (1024 * 1024),
        );

        Ok(rt)
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_gr_channel(
        bar0: &MmioRegion,
        vram: &Bar0Vram<'_>,
        valloc: &mut VramBumpAlloc,
        session: &mut GspSession,
        dma: &mut DmaAllocator,
        fmb_size: usize,
        gr_runlist: u16,
        globals: &GrGlobals,
        tsg_ctx_pa: &[u64; 3],
        comp_ids: &[u16; 10],
        comp_vas: &[u64; 10],
        max_polls: u32,
        log_sink: &mut impl Write,
    ) -> Result<([DmaBuf; 2], u64, u32), ExecError> {
        let mut tsg_p = [0u8; 0x20];
        tsg_p[0x08..0x0C].copy_from_slice(&H_VAS.to_le_bytes());
        tsg_p[0x0C..0x10].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_DEVICE,
            H_TSG_GR,
            rm::KEPLER_CHANNEL_GROUP_A,
            &mut tsg_p,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmAllocFailed {
                class_id: rm::KEPLER_CHANNEL_GROUP_A,
                status: st,
            });
        }

        let mthd0 = dma
            .alloc_zeroed(fmb_size, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let mthd1 = dma
            .alloc_zeroed(fmb_size, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let mut promote_fmb = [0u8; 0x58];
        for (i, m) in [&mthd0, &mthd1].iter().enumerate() {
            let o = i * 40;
            promote_fmb[o..o + 8].copy_from_slice(&m.phys.to_le_bytes());
            promote_fmb[o + 8..o + 16].copy_from_slice(&0u64.to_le_bytes());
            promote_fmb[o + 16..o + 24].copy_from_slice(&(fmb_size as u64).to_le_bytes());
            promote_fmb[o + 24..o + 28].copy_from_slice(&1u32.to_le_bytes());
            promote_fmb[o + 28..o + 32].copy_from_slice(&0u32.to_le_bytes());
        }
        promote_fmb[0x50..0x54].copy_from_slice(&2u32.to_le_bytes());
        let st = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_TSG_GR,
            rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            &mut promote_fmb,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                status: st,
            });
        }

        let inst_vram = valloc.alloc_zeroed_4k(vram)?;
        let userd_vram = valloc.alloc_zeroed_4k(vram)?;
        let (ch_len, off_shift): (usize, usize) = match session.msgq.abi {
            crate::rpc::GspAbiVersion::R620 => (0x178, 8),
            crate::rpc::GspAbiVersion::R580 => (0x170, 0),
        };
        let mut ch_buf = [0u8; 0x178];
        let ch_p = &mut ch_buf[..ch_len];
        let chid_u32 = CHID_GR as u32;
        let flags = (1u32 << 21) | ((chid_u32 / 8) << 12) | ((chid_u32 % 8) << 8) | (1u32 << 5);
        ch_p[0x08..0x10].copy_from_slice(&VA_GR_GPFIFO.to_le_bytes());
        ch_p[0x10..0x14].copy_from_slice(&GPFIFO_ENTRIES.to_le_bytes());
        ch_p[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
        ch_p[0x80 + off_shift..0x84 + off_shift].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
        put_memdesc(ch_p, 0x90 + off_shift, inst_vram, 0x1000, 2, 1);
        put_memdesc(ch_p, 0xA8 + off_shift, userd_vram, 0x200, 2, 1);
        put_memdesc(ch_p, 0xC0 + off_shift, inst_vram, 0x200, 2, 1);
        put_memdesc(ch_p, 0xD8 + off_shift, mthd0.phys, fmb_size as u64, 1, 0);
        ch_p[0xF4 + off_shift..0xF8 + off_shift].copy_from_slice(&0x16u32.to_le_bytes());
        ch_p[0x128 + off_shift..0x12C + off_shift].copy_from_slice(&u32::MAX.to_le_bytes());
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_TSG_GR,
            H_CHAN_GR,
            classes::BLACKWELL_CHANNEL_GPFIFO_B,
            ch_p,
            max_polls,
        )?;
        if st != 0 {
            session.log_rm.drain_to(log_sink);
            return Err(ExecError::RmAllocFailed {
                class_id: classes::BLACKWELL_CHANNEL_GPFIFO_B,
                status: st,
            });
        }

        let mut prom = [0u8; 0x230];
        prom[0x00..0x04].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
        prom[0x0C..0x10].copy_from_slice(&H_CLIENT.to_le_bytes());
        prom[0x10..0x14].copy_from_slice(&H_CHAN_GR.to_le_bytes());
        let mut n = 0usize;
        for (slot_idx, &id) in comp_ids.iter().enumerate() {
            let va = comp_vas[slot_idx];
            if va == 0 {
                continue;
            }
            let o = 0x30 + 0x20 * n;
            if id < 3 {
                prom[o..o + 8].copy_from_slice(&tsg_ctx_pa[id as usize].to_le_bytes());
                prom[o + 0x10..o + 0x18]
                    .copy_from_slice(&globals.ctx_sizes[id as usize].to_le_bytes());
                prom[o + 0x18..o + 0x1C].copy_from_slice(&4u32.to_le_bytes());
                prom[o + 0x1E] = 1;
            }
            prom[o + 0x08..o + 0x10].copy_from_slice(&va.to_le_bytes());
            prom[o + 0x1C..o + 0x1E].copy_from_slice(&id.to_le_bytes());
            prom[o + 0x1F] = 0;
            n += 1;
        }
        prom[0x28..0x2C].copy_from_slice(&(n as u32).to_le_bytes());
        let st = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_SUBDEV,
            rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
            &mut prom,
            max_polls,
        )?;
        if st != 0 {
            session.log_rm.drain_to(log_sink);
            return Err(ExecError::RmControlFailed {
                cmd: rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
                status: st,
            });
        }

        let mut empty = [];
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_CHAN_GR,
            H_COMP,
            classes::BLACKWELL_COMPUTE_B,
            &mut empty,
            max_polls,
        )?;
        if st != 0 {
            session.log_rm.drain_to(log_sink);
            return Err(ExecError::RmAllocFailed {
                class_id: classes::BLACKWELL_COMPUTE_B,
                status: st,
            });
        }

        let mut ch_sched_p = [1u8, 0u8, 0u8];
        let _ = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_CHAN_GR,
            rm::NVA06F_CTRL_CMD_GPFIFO_SCHEDULE,
            &mut ch_sched_p,
            max_polls,
        );
        let mut sched_p = [1u8, 0u8, 0u8];
        let st = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_TSG_GR,
            rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
            &mut sched_p,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
                status: st,
            });
        }
        let mut tok_p = [0u8; 4];
        let token = match session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_CHAN_GR,
            rm::NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &mut tok_p,
            max_polls,
        ) {
            Ok(0) => u32::from_le_bytes(tok_p),
            _ => work_submit_token_gb202(gr_runlist, CHID_GR),
        };
        Ok(([mthd0, mthd1], userd_vram, token))
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_ce_channel(
        bar0: &MmioRegion,
        vram: &Bar0Vram<'_>,
        valloc: &mut VramBumpAlloc,
        session: &mut GspSession,
        dma: &mut DmaAllocator,
        fmb_size: usize,
        ce_engine: u32,
        ce_runlist: u16,
        max_polls: u32,
    ) -> Result<([DmaBuf; 2], u64, u32), ExecError> {
        let mut tsg_p = [0u8; 0x20];
        tsg_p[0x08..0x0C].copy_from_slice(&H_VAS.to_le_bytes());
        tsg_p[0x0C..0x10].copy_from_slice(&ce_engine.to_le_bytes());
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_DEVICE,
            H_TSG_CE,
            rm::KEPLER_CHANNEL_GROUP_A,
            &mut tsg_p,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmAllocFailed {
                class_id: rm::KEPLER_CHANNEL_GROUP_A,
                status: st,
            });
        }

        let mthd0 = dma
            .alloc_zeroed(fmb_size, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let mthd1 = dma
            .alloc_zeroed(fmb_size, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        let mut promote_fmb = [0u8; 0x58];
        for (i, m) in [&mthd0, &mthd1].iter().enumerate() {
            let o = i * 40;
            promote_fmb[o..o + 8].copy_from_slice(&m.phys.to_le_bytes());
            promote_fmb[o + 8..o + 16].copy_from_slice(&0u64.to_le_bytes());
            promote_fmb[o + 16..o + 24].copy_from_slice(&(fmb_size as u64).to_le_bytes());
            promote_fmb[o + 24..o + 28].copy_from_slice(&1u32.to_le_bytes());
            promote_fmb[o + 28..o + 32].copy_from_slice(&0u32.to_le_bytes());
        }
        promote_fmb[0x50..0x54].copy_from_slice(&2u32.to_le_bytes());
        let st = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_TSG_CE,
            rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            &mut promote_fmb,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
                status: st,
            });
        }

        let inst_vram = valloc.alloc_zeroed_4k(vram)?;
        let userd_vram = valloc.alloc_zeroed_4k(vram)?;
        let (ch_len, off_shift): (usize, usize) = match session.msgq.abi {
            crate::rpc::GspAbiVersion::R620 => (0x178, 8),
            crate::rpc::GspAbiVersion::R580 => (0x170, 0),
        };
        let mut ch_buf = [0u8; 0x178];
        let ch_p = &mut ch_buf[..ch_len];
        let chid_u32 = CHID_CE as u32;
        let flags = (1u32 << 21) | ((chid_u32 / 8) << 12) | ((chid_u32 % 8) << 8) | (1u32 << 5);
        ch_p[0x08..0x10].copy_from_slice(&VA_CE_GPFIFO.to_le_bytes());
        ch_p[0x10..0x14].copy_from_slice(&GPFIFO_ENTRIES.to_le_bytes());
        ch_p[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
        ch_p[0x80 + off_shift..0x84 + off_shift].copy_from_slice(&ce_engine.to_le_bytes());
        put_memdesc(ch_p, 0x90 + off_shift, inst_vram, 0x1000, 2, 1);
        put_memdesc(ch_p, 0xA8 + off_shift, userd_vram, 0x200, 2, 1);
        put_memdesc(ch_p, 0xC0 + off_shift, inst_vram, 0x200, 2, 1);
        put_memdesc(ch_p, 0xD8 + off_shift, mthd0.phys, fmb_size as u64, 1, 0);
        ch_p[0xF4 + off_shift..0xF8 + off_shift].copy_from_slice(&0x16u32.to_le_bytes());
        ch_p[0x128 + off_shift..0x12C + off_shift].copy_from_slice(&u32::MAX.to_le_bytes());
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_TSG_CE,
            H_CHAN_CE,
            classes::BLACKWELL_CHANNEL_GPFIFO_B,
            ch_p,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmAllocFailed {
                class_id: classes::BLACKWELL_CHANNEL_GPFIFO_B,
                status: st,
            });
        }

        let mut ce_p = [0u8; 8];
        ce_p[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // version = 1
        ce_p[0x04..0x08].copy_from_slice(&ce_engine.to_le_bytes());
        let st = session.rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_CHAN_CE,
            H_CE,
            classes::BLACKWELL_DMA_COPY_B,
            &mut ce_p,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmAllocFailed {
                class_id: classes::BLACKWELL_DMA_COPY_B,
                status: st,
            });
        }

        let mut ch_sched_p = [1u8, 0u8, 0u8];
        let _ = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_CHAN_CE,
            rm::NVA06F_CTRL_CMD_GPFIFO_SCHEDULE,
            &mut ch_sched_p,
            max_polls,
        );
        let mut sched_p = [1u8, 0u8, 0u8];
        let st = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_TSG_CE,
            rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
            &mut sched_p,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
                status: st,
            });
        }
        let mut tok_p = [0u8; 4];
        let token = match session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_CHAN_CE,
            rm::NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &mut tok_p,
            max_polls,
        ) {
            Ok(0) => u32::from_le_bytes(tok_p),
            _ => work_submit_token_gb202(ce_runlist, CHID_CE),
        };
        Ok(([mthd0, mthd1], userd_vram, token))
    }

    fn init_channel_state(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        // Bind `BLACKWELL_DMA_COPY_A` on CE channel.
        let ce_words = [
            method_inc(SUBCH_COPY_ENGINE, METHOD_SET_OBJECT, 1),
            classes::BLACKWELL_DMA_COPY_B,
        ];
        self.submit_ce_words(bar0, bar1, &ce_words)?;

        // Bind `BLACKWELL_COMPUTE_B` + SMEM/LMEM windows on GR0 compute channel.
        self.begin_compute_batch();
        self.push_gr_word(method_inc(SUBCH_COMPUTE, METHOD_SET_OBJECT, 1))?;
        self.push_gr_word(classes::BLACKWELL_COMPUTE_B)?;
        self.push_gr_word(method_inc(
            SUBCH_COMPUTE,
            COMPUTE_SET_SHADER_SHARED_MEMORY_WINDOW_A,
            2,
        ))?;
        self.push_gr_word((SHADER_SMEM_WINDOW_VA >> 32) as u32)?;
        self.push_gr_word(SHADER_SMEM_WINDOW_VA as u32)?;
        self.push_gr_word(method_inc(
            SUBCH_COMPUTE,
            COMPUTE_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
            2,
        ))?;
        self.push_gr_word((SHADER_LMEM_WINDOW_VA >> 32) as u32)?;
        self.push_gr_word(SHADER_LMEM_WINDOW_VA as u32)?;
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
        let use_2m = size_bytes >= PAGE_2M;
        let eff_align = if use_2m { align.max(PAGE_2M) } else { align.max(0x1000) };
        let aligned_size = if use_2m {
            align_up(size_bytes, PAGE_2M)
        } else {
            align_up(size_bytes, 0x1000)
        };
        let phys = self.valloc.alloc_aligned(aligned_size, eff_align)?;
        let gpu_va = align_up(self.next_vram_va, eff_align);
        self.next_vram_va = gpu_va + aligned_size;

        let vram = Bar0Vram::new(bar0);
        if use_2m {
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
        Ok((phys, gpu_va))
    }

    /// Flush BAR0 VRAM page-table writes and invalidate the GPU MMU TLB for `pd4`.
    pub fn flush_mmu(&self, bar0: &MmioRegion) -> Result<(), ExecError> {
        let vram = Bar0Vram::new(bar0);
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
        let mut off = 0usize;
        while off < src.len() {
            let chunk = (src.len() - off).min(CE_BOUNCE_BYTES);
            self.ce_bounce.as_mut_slice()[..chunk].copy_from_slice(&src[off..off + chunk]);
            let dst = dst_gpu_va + off as u64;
            let words = [
                method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_IN_UPPER, 4),
                (VA_CE_BOUNCE >> 32) as u32,
                VA_CE_BOUNCE as u32,
                (dst >> 32) as u32,
                dst as u32,
                method_inc(SUBCH_COPY_ENGINE, CE_LINE_LENGTH_IN, 1),
                chunk as u32,
                method_inc(SUBCH_COPY_ENGINE, CE_LAUNCH_DMA, 1),
                CE_LAUNCH_MEMCOPY_PIPELINED,
            ];
            self.submit_ce_words(bar0, bar1, &words)?;
            off += chunk;
        }
        Ok(())
    }

    /// Download `dst.len()` bytes from GDDR7 VRAM at `src_gpu_va` into host RAM using async CE DMA.
    pub fn download_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        src_gpu_va: u64,
        dst: &mut [u8],
    ) -> Result<(), ExecError> {
        let mut off = 0usize;
        while off < dst.len() {
            let chunk = (dst.len() - off).min(CE_BOUNCE_BYTES);
            let src = src_gpu_va + off as u64;
            let words = [
                method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_IN_UPPER, 4),
                (src >> 32) as u32,
                src as u32,
                (VA_CE_BOUNCE >> 32) as u32,
                VA_CE_BOUNCE as u32,
                method_inc(SUBCH_COPY_ENGINE, CE_LINE_LENGTH_IN, 1),
                chunk as u32,
                method_inc(SUBCH_COPY_ENGINE, CE_LAUNCH_DMA, 1),
                CE_LAUNCH_MEMCOPY_PIPELINED,
            ];
            self.submit_ce_words(bar0, bar1, &words)?;
            dst[off..off + chunk].copy_from_slice(&self.ce_bounce.as_mut_slice()[..chunk]);
            off += chunk;
        }
        Ok(())
    }

    /// Return unallocated GDDR7 VRAM remaining in the runtime bump allocator.
    pub fn free_vram_bytes(&self) -> u64 {
        self.valloc.remaining_bytes()
    }

    /// Return allocated GDDR7 VRAM in MiB (excluding the reserved top 512 MiB WPR2 region).
    pub fn vram_used_mib(&self) -> u32 {
        let used = self.vram_total_bytes.saturating_sub(self.valloc.remaining_bytes());
        (used / (1024 * 1024)) as u32
    }

    /// Query live GPU die temperature, power draw, TGP cap, P-state, and VRAM usage via GSP-RM.
    pub fn query_telemetry(&self, bar0: &MmioRegion, session: &mut GspSession) -> GpuTelemetry {
        const POLLS: u32 = 5_000_000;
        let mut tel = GpuTelemetry {
            power_limit_mw: self.power_limit_mw,
            vram_used_mib: self.vram_used_mib(),
            ..Default::default()
        };

        // 1. Primary GPU die temperature via `NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2` (1432 B).
        //    NV2080_CTRL_THERMAL_SYSTEM_INSTRUCTION = 44 B (3x u32 + 8x u32 operands), x 32 + 24 B header = 1432 B.
        let mut th = [0u8; 1432];
        th[0..4].copy_from_slice(&1u32.to_le_bytes()); // clientAPIVersion = 1
        th[4..8].copy_from_slice(&0u32.to_le_bytes()); // clientAPIRevision = 0
        th[8..12].copy_from_slice(&44u32.to_le_bytes()); // clientInstructionSizeOf = 44
        th[12..16].copy_from_slice(&0u32.to_le_bytes()); // executeFlags = DEFAULT
        th[20..24].copy_from_slice(&1u32.to_le_bytes()); // instructionListSize = 1
        // instructionList[0] at offset 24: [result(0), executed(4), opcode(8), sensorIndex(12), value(16), ...]
        th[32..36].copy_from_slice(
            &NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE.to_le_bytes(),
        );
        th[36..40].copy_from_slice(&0u32.to_le_bytes()); // sensorIndex = 0 (GPU die)

        let st = match session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_SUBDEV,
            NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2,
            &mut th,
            POLLS,
        ) {
            Ok(0) => 0,
            _ => {
                th.fill(0);
                th[0..4].copy_from_slice(&1u32.to_le_bytes());
                th[8..12].copy_from_slice(&44u32.to_le_bytes());
                th[20..24].copy_from_slice(&1u32.to_le_bytes());
                th[32..36].copy_from_slice(
                    &NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE.to_le_bytes(),
                );
                match session.rm_control_inout(
                    bar0,
                    H_CLIENT,
                    H_SUBDEV,
                    NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2_PHYS,
                    &mut th,
                    POLLS,
                ) {
                    Ok(code) => code,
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
            }
        }

        // 2. Best-effort live Total GPU Power draw (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS`).
        let mut pwr = [0u8; 4096];
        let pwr_ok = matches!(
            session.rm_control_inout(
                bar0,
                H_CLIENT,
                H_SUBDEV,
                NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS,
                &mut pwr,
                POLLS,
            ),
            Ok(0)
        ) || matches!(
            session.rm_control_inout(
                bar0,
                H_CLIENT,
                H_SUBDEV,
                NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS_ALT,
                &mut pwr,
                POLLS,
            ),
            Ok(0)
        );
        if pwr_ok {
            let mw = u32::from_le_bytes([pwr[0], pwr[1], pwr[2], pwr[3]]);
            if mw > 0 && mw <= 1_000_000 {
                tel.power_mw = mw;
            }
        }

        // 3. Current P-state.
        let mut ps = [0u8; 4];
        if let Ok(0) = session.rm_control_inout(
            bar0,
            H_CLIENT,
            H_SUBDEV,
            NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE,
            &mut ps,
            POLLS,
        ) {
            tel.pstate = u32::from_le_bytes(ps);
        }

        tel
    }

    /// Fill `len_bytes` (must be a multiple of 4) in GDDR7 VRAM with `val` using CE remap memset.
    pub fn memset_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_gpu_va: u64,
        len_bytes: u64,
        val: u32,
    ) -> Result<(), ExecError> {
        const MAX_CHUNK: u64 = 64 * 1024 * 1024;
        let mut off = 0u64;
        while off < len_bytes {
            let chunk = (len_bytes - off).min(MAX_CHUNK);
            let dst = dst_gpu_va + off;
            let num_u32s = (chunk / 4) as u32;
            let words = [
                method_inc(SUBCH_COPY_ENGINE, CE_SET_REMAP_CONST_A, 1),
                val,
                method_inc(SUBCH_COPY_ENGINE, CE_SET_REMAP_COMPONENTS, 1),
                0x0003_0004,
                method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_OUT_UPPER, 2),
                (dst >> 32) as u32,
                dst as u32,
                method_inc(SUBCH_COPY_ENGINE, CE_LINE_LENGTH_IN, 1),
                num_u32s,
                method_inc(SUBCH_COPY_ENGINE, CE_LAUNCH_DMA, 1),
                CE_LAUNCH_MEMSET_REMAP,
            ];
            self.submit_ce_words(bar0, bar1, &words)?;
            off += chunk;
        }
        Ok(())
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
        if len_bytes == 0 || dst_gpu_va == src_gpu_va {
            return Ok(());
        }
        self.copy_vram_dma_batch(bar0, bar1, &[(dst_gpu_va, src_gpu_va, len_bytes)])
    }

    /// Execute a batch of `(dst_gpu_va, src_gpu_va, len_bytes)` GDDR7-to-GDDR7 Copy Engine DMA
    /// transfers with minimal doorbells (up to 100 CE launches per pushbuffer submission).
    pub fn copy_vram_dma_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        ops: &[(u64, u64, u64)],
    ) -> Result<(), ExecError> {
        const MAX_CHUNK: u64 = 64 * 1024 * 1024;
        // 4 KiB CE pushbuffer holds 1024 u32 words; 6 words for semaphore release -> 1018 words.
        // Each CE copy takes 9 words -> up to 113 copies per doorbell; cap safely at 96.
        const MAX_WORDS: usize = 96 * 9;
        let mut buf = [0u32; MAX_WORDS];
        let mut n_words = 0usize;

        for &(dst_base, src_base, total_len) in ops {
            if total_len == 0 || dst_base == src_base {
                continue;
            }
            let mut off = 0u64;
            while off < total_len {
                if n_words + 9 > MAX_WORDS {
                    self.submit_ce_words(bar0, bar1, &buf[..n_words])?;
                    n_words = 0;
                }
                let chunk = (total_len - off).min(MAX_CHUNK);
                let src = src_base + off;
                let dst = dst_base + off;
                buf[n_words] = method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_IN_UPPER, 4);
                buf[n_words + 1] = (src >> 32) as u32;
                buf[n_words + 2] = src as u32;
                buf[n_words + 3] = (dst >> 32) as u32;
                buf[n_words + 4] = dst as u32;
                buf[n_words + 5] = method_inc(SUBCH_COPY_ENGINE, CE_LINE_LENGTH_IN, 1);
                buf[n_words + 6] = chunk as u32;
                buf[n_words + 7] = method_inc(SUBCH_COPY_ENGINE, CE_LAUNCH_DMA, 1);
                buf[n_words + 8] = CE_LAUNCH_MEMCOPY_PIPELINED;
                n_words += 9;
                off += chunk;
            }
        }
        if n_words > 0 {
            self.submit_ce_words(bar0, bar1, &buf[..n_words])?;
        }
        Ok(())
    }

    fn submit_ce_words(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        words: &[u32],
    ) -> Result<(), ExecError> {
        self.ce_seq = self.ce_seq.wrapping_add(1);
        let seq = self.ce_seq;

        let pb = self.ce_pb.as_mut_slice();
        let mut w_idx = 0usize;
        for &w in words {
            pb[w_idx * 4..w_idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
            w_idx += 1;
        }
        let sem_words = [
            method_inc(SUBCH_HOST, HOST_SEM_ADDR_LO, 5),
            VA_CE_SEM as u32,
            (VA_CE_SEM >> 32) as u32,
            seq as u32,
            (seq >> 32) as u32,
            HOST_SEM_RELEASE_WFI_64BIT,
        ];
        for w in sem_words {
            pb[w_idx * 4..w_idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
            w_idx += 1;
        }

        let pb_bytes = (w_idx * 4) as u32;
        let gp = encode_gp_entry(VA_CE_PB, pb_bytes, false, 0).expect("valid CE GP entry");
        let slot = (self.ce_gp_put as usize) & ((GPFIFO_ENTRIES as usize) - 1);
        let gp_slice = self.ce_gpfifo.as_mut_slice();
        gp_slice[slot * 8..slot * 8 + 4].copy_from_slice(&gp[0].to_le_bytes());
        gp_slice[slot * 8 + 4..slot * 8 + 8].copy_from_slice(&gp[1].to_le_bytes());
        self.ce_gp_put = (self.ce_gp_put + 1) & (GPFIFO_ENTRIES - 1);

        let vram = Bar0Vram::new(bar0);
        fence(Ordering::Release);
        vram.wr32(self.ce_userd_vram + rm::USERD_GP_PUT_OFFSET, self.ce_gp_put);
        vram.fb_flush()?;
        if let Some(b1) = bar1 {
            fence(Ordering::Release);
            b1.write32(0x90, self.ce_token);
        }
        ring_channel_doorbell(bar0, self.ce_token);

        let sem_ptr = self.ce_sem.ptr as *const u64;
        for _ in 0..200_000_000u32 {
            let got = unsafe { core::ptr::read_volatile(sem_ptr) };
            if got == seq {
                fence(Ordering::Acquire);
                return Ok(());
            }
            core::hint::spin_loop();
        }
        let got = unsafe { core::ptr::read_volatile(sem_ptr) };
        Err(ExecError::SemaphoreTimeout { got, want: seq })
    }

    /// Reset the compute pushbuffer and QMD/CB0 slot cursors for a fresh recording pass.
    pub fn begin_compute_batch(&mut self) {
        self.batch_pb_words = 0;
        self.batch_qmd_count = 0;
        self.batch_sem_word_idx = None;
        self.chain_active = false;
        self.chain_prev_slot = None;
    }

    /// Mark the start of a reusable [`GraphSlice`] inside the current recording arena.
    #[inline]
    pub fn begin_graph_slice(&mut self) -> usize {
        self.chain_active = false;
        self.chain_prev_slot = None;
        self.batch_pb_words * 4
    }

    /// Start a hardware-chained [`GraphSlice`] where consecutive `push_kernel` calls link
    /// directly via Blackwell SKED `DEPENDENT_QMD0` (1 pushbuffer launch + 1 trailing WFI).
    #[inline]
    pub fn begin_chained_graph_slice(&mut self) -> usize {
        self.chain_active = true;
        self.chain_prev_slot = None;
        self.batch_pb_words * 4
    }

    /// Finalize a [`GraphSlice`] started at `start_pb_offset`.
    #[inline]
    pub fn end_graph_slice(&mut self, start_pb_offset: usize) -> GraphSlice {
        self.chain_active = false;
        self.chain_prev_slot = None;
        let cur = self.batch_pb_words * 4;
        GraphSlice {
            pb_offset: start_pb_offset,
            pb_bytes: (cur - start_pb_offset) as u32,
        }
    }

    /// Finalize a hardware-chained [`GraphSlice`], emitting one trailing `WAIT_FOR_IDLE`
    /// so subsequent slices or host semaphores observe all chained kernels complete.
    #[inline]
    pub fn end_chained_graph_slice(
        &mut self,
        start_pb_offset: usize,
    ) -> Result<GraphSlice, ExecError> {
        let had_work = self.chain_prev_slot.is_some();
        self.chain_active = false;
        self.chain_prev_slot = None;
        if had_work {
            self.push_gr_word(method_immd(SUBCH_COMPUTE, COMPUTE_WAIT_FOR_IDLE, 0))?;
        }
        let cur = self.batch_pb_words * 4;
        Ok(GraphSlice {
            pb_offset: start_pb_offset,
            pb_bytes: (cur - start_pb_offset) as u32,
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
            let qmd_src = unsafe {
                core::slice::from_raw_parts(self.qmd_ring.ptr as *const u8, qmd_bytes)
            };
            let cb0_src = unsafe {
                core::slice::from_raw_parts(self.cb0_ring.ptr as *const u8, cb0_bytes)
            };
            self.upload_vram_dma(bar0, bar1, VA_VRAM_QMD_RING, qmd_src)?;
            self.upload_vram_dma(bar0, bar1, VA_VRAM_CB0_RING, cb0_src)?;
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
        self.gr_seq = self.gr_seq.wrapping_add(1);
        let seq = self.gr_seq;

        // Write trailing 64-bit WFI semaphore pushbuffer at the reserved tail of `gr_pb`.
        let sem_words = [
            method_inc(SUBCH_HOST, HOST_SEM_ADDR_LO, 5),
            VA_GR_SEM as u32,
            (VA_GR_SEM >> 32) as u32,
            seq as u32,
            (seq >> 32) as u32,
            HOST_SEM_RELEASE_WFI_64BIT,
        ];
        {
            let pb = self.gr_pb.as_mut_slice();
            for (i, w) in sem_words.iter().enumerate() {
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
                .expect("valid GR slice GP entry");
            let slot = (self.gr_gp_put as usize) & ((GPFIFO_ENTRIES as usize) - 1);
            gp_slice[slot * 8..slot * 8 + 4].copy_from_slice(&gp[0].to_le_bytes());
            gp_slice[slot * 8 + 4..slot * 8 + 8].copy_from_slice(&gp[1].to_le_bytes());
            self.gr_gp_put = (self.gr_gp_put + 1) & (GPFIFO_ENTRIES - 1);
        }
        let sem_gp = encode_gp_entry(VA_GR_PB + (COMPUTE_PB_SEM_OFF as u64), 24, false, 0)
            .expect("valid GR sem GP entry");
        let sem_slot = (self.gr_gp_put as usize) & ((GPFIFO_ENTRIES as usize) - 1);
        gp_slice[sem_slot * 8..sem_slot * 8 + 4].copy_from_slice(&sem_gp[0].to_le_bytes());
        gp_slice[sem_slot * 8 + 4..sem_slot * 8 + 8].copy_from_slice(&sem_gp[1].to_le_bytes());
        self.gr_gp_put = (self.gr_gp_put + 1) & (GPFIFO_ENTRIES - 1);

        let vram = Bar0Vram::new(bar0);
        fence(Ordering::Release);
        vram.wr32(self.gr_userd_vram + rm::USERD_GP_PUT_OFFSET, self.gr_gp_put);
        vram.fb_flush()?;

        let t0 = read_gpu_time_ns(bar0);
        if let Some(b1) = bar1 {
            fence(Ordering::Release);
            b1.write32(0x90, self.gr_token);
        }
        ring_channel_doorbell(bar0, self.gr_token);

        let sem_ptr = self.gr_sem.ptr as *const u64;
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
        if self.batch_qmd_count >= MAX_BATCH_QMDS || CB0_OFF_PARAM_BASE + params.len() > CB0_STRIDE
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        let slot = self.batch_qmd_count;
        self.batch_qmd_count += 1;

        // Populate sysmem `c[0x0]` slot (`0x2F0` SMEM/LMEM windows, `0x360` ntid, `0x370` nctaid,
        // `0x37C` initial stack frame sentinel, `0x380` kernel params).
        let cb0_off = slot * CB0_STRIDE;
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

        let va_cb0 = VA_VRAM_CB0_RING + (cb0_off as u64);
        let qmd_off = slot * QMD_STRIDE;
        let va_qmd = VA_VRAM_QMD_RING + (qmd_off as u64);

        let mut qmd = QmdV5::new_cta(program_va, grid, block, regs, smem_bytes);
        qmd.set_membar_vram_only();
        if slot > 0 {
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
        let mut q = QmdV5::zeroed();
        for i in 0..96 {
            let w = u32::from_le_bytes([
                qmd_bytes[i * 4],
                qmd_bytes[i * 4 + 1],
                qmd_bytes[i * 4 + 2],
                qmd_bytes[i * 4 + 3],
            ]);
            q.set_bits(i * 32, i * 32 + 31, w);
        }
        q.set_program_prefetch(program_va, code_size_bytes);
        for (i, &w) in q.as_words().iter().enumerate() {
            qmd_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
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
        if prev_slot >= self.batch_qmd_count || cur_slot >= self.batch_qmd_count || prev_slot == cur_slot {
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
        }
    }

    /// Patch a 32-bit parameter inside an already-recorded CB0 slot (`param_offset` relative
    /// to `c[0x0][0x380]`). Enables zero-rebuild graph replay per token!
    #[inline]
    pub fn patch_cb0_u32(&mut self, slot: usize, param_offset: usize, val: u32) {
        let off = slot * CB0_STRIDE + CB0_OFF_PARAM_BASE + param_offset;
        self.cb0_ring.as_mut_slice()[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    /// Patch a 64-bit parameter inside an already-recorded CB0 slot (`param_offset` relative
    /// to `c[0x0][0x380]`).
    #[inline]
    pub fn patch_cb0_u64(&mut self, slot: usize, param_offset: usize, val: u64) {
        let off = slot * CB0_STRIDE + CB0_OFF_PARAM_BASE + param_offset;
        self.cb0_ring.as_mut_slice()[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    /// Submit the recorded compute batch, ring the Blackwell doorbell once, wait for
    /// 64-bit WFI semaphore completion, and return GPU execution time in nanoseconds.
    ///
    /// Calling this method repeatedly without [`Self::begin_compute_batch`] replays the
    /// exact same pushbuffer with an updated semaphore sequence number (~1 µs CPU overhead).
    pub fn submit_compute_batch_and_wait(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        max_polls: u32,
    ) -> Result<u64, ExecError> {
        self.gr_seq = self.gr_seq.wrapping_add(1);
        let seq = self.gr_seq;

        if let Some(sem_idx) = self.batch_sem_word_idx {
            let pb = self.gr_pb.as_mut_slice();
            let lo_off = (sem_idx + 3) * 4;
            let hi_off = (sem_idx + 4) * 4;
            pb[lo_off..lo_off + 4].copy_from_slice(&(seq as u32).to_le_bytes());
            pb[hi_off..hi_off + 4].copy_from_slice(&((seq >> 32) as u32).to_le_bytes());
        } else {
            // First submission of this batch: DMA staged QMD + CB0 rings once into GDDR7 VRAM!
            if self.batch_qmd_count > 0 {
                let qmd_bytes = self.batch_qmd_count * QMD_STRIDE;
                let cb0_bytes = self.batch_qmd_count * CB0_STRIDE;
                let qmd_src = unsafe {
                    core::slice::from_raw_parts(self.qmd_ring.ptr as *const u8, qmd_bytes)
                };
                let cb0_src = unsafe {
                    core::slice::from_raw_parts(self.cb0_ring.ptr as *const u8, cb0_bytes)
                };
                self.upload_vram_dma(bar0, bar1, VA_VRAM_QMD_RING, qmd_src)?;
                self.upload_vram_dma(bar0, bar1, VA_VRAM_CB0_RING, cb0_src)?;
            }
            let sem_idx = self.batch_pb_words;
            self.push_gr_word(method_inc(SUBCH_HOST, HOST_SEM_ADDR_LO, 5))?;
            self.push_gr_word(VA_GR_SEM as u32)?;
            self.push_gr_word((VA_GR_SEM >> 32) as u32)?;
            self.push_gr_word(seq as u32)?;
            self.push_gr_word((seq >> 32) as u32)?;
            self.push_gr_word(HOST_SEM_RELEASE_WFI_64BIT)?;
            self.batch_sem_word_idx = Some(sem_idx);
        }

        let pb_bytes = (self.batch_pb_words * 4) as u32;
        let gp = encode_gp_entry(VA_GR_PB, pb_bytes, false, 0).expect("valid GR GP entry");
        let slot = (self.gr_gp_put as usize) & ((GPFIFO_ENTRIES as usize) - 1);
        let gp_slice = self.gr_gpfifo.as_mut_slice();
        gp_slice[slot * 8..slot * 8 + 4].copy_from_slice(&gp[0].to_le_bytes());
        gp_slice[slot * 8 + 4..slot * 8 + 8].copy_from_slice(&gp[1].to_le_bytes());
        self.gr_gp_put = (self.gr_gp_put + 1) & (GPFIFO_ENTRIES - 1);

        let vram = Bar0Vram::new(bar0);
        fence(Ordering::Release);
        vram.wr32(self.gr_userd_vram + rm::USERD_GP_PUT_OFFSET, self.gr_gp_put);
        vram.fb_flush()?;

        let t0 = read_gpu_time_ns(bar0);
        if let Some(b1) = bar1 {
            fence(Ordering::Release);
            b1.write32(0x90, self.gr_token);
        }
        ring_channel_doorbell(bar0, self.gr_token);

        let sem_ptr = self.gr_sem.ptr as *const u64;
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

    /// Diagnostic snapshot of GR0 compute channel `(gp_get, gp_put, pb_bytes, qmds)` for timeout triage.
    pub fn debug_gr_state(&self, bar0: &MmioRegion) -> (u32, u32, usize, usize) {
        let vram = Bar0Vram::new(bar0);
        let gp_get = vram.rd32(self.gr_userd_vram + 0x88);
        let gp_put = vram.rd32(self.gr_userd_vram + 0x8C);
        (gp_get, gp_put, self.batch_pb_words * 4, self.batch_qmd_count)
    }

    /// Cleanly free the RM client and channels before GSP-RM unload.
    pub fn shutdown(self, bar0: &MmioRegion, session: &mut GspSession) {
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, 5_000_000);
    }
}
