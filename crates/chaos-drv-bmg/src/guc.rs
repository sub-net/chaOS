//! Clean-room Intel Battlemage (Xe2-HPG) GuC WOPCM, submission-ready ADS, DMA upload,
//! engine fuse discovery, `GET_HWCONFIG` KLV parsing, and MMIO HXG mailbox RPC.
//!
//! Register offsets and ABI constants follow Intel's MIT-licensed Linux `drm/xe` headers
//! (`xe_guc_regs.h`, `xe_gt_regs.h`, `xe_engine_regs.h`, `xe_guc_fwif.h`, `xe_guc_ads.c`).

use core::fmt::Write;

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::ctb::{CtbError, GucCtb};
use crate::firmware::UcCssView;
use crate::forcewake::{ForcewakeDomain, ForcewakeError, ForcewakeGuard};
use crate::ggtt::{
    self, GgttAllocator, GgttError, PAT_IDX_SYSMEM_UC_COH1, PAT_IDX_SYSMEM_WB_COH1, clflush_range,
    init_xe2_pat_and_mocs,
};
use crate::gpu::{GGTT_OFFSET, GmdId, XE2_HPG_G21_RELEASE, XE2_HPG_G31_RELEASE};

// Re-export GGTT/PAT symbols previously defined in `guc.rs` for convenience.
pub use crate::ggtt::{
    GGTT_PTE_PRESENT, XE2_PAT_INDEX_0, XE2_PAT_PTA, XE2_PAT_UC_COH1, XE2_PAT_WB_COH1,
    XE2_PAT_WB_COH2, ggtt_sysmem_pte,
};

/// GuC operational status register (`GUC_STATUS`).
pub const GUC_STATUS: usize = 0x0000_C000;
/// GuC WOPCM size configuration (`GUC_WOPCM_SIZE`).
pub const GUC_WOPCM_SIZE: usize = 0x0000_C050;
/// GuC shim control (`GUC_SHIM_CONTROL`).
pub const GUC_SHIM_CONTROL: usize = 0x0000_C064;
/// GuC software scratch registers (`SOFT_SCRATCH(n) = 0xC180 + n * 4`, 16 dwords).
pub const SOFT_SCRATCH_0: usize = 0x0000_C180;
/// GT power management config (`GT_PM_CONFIG`, enables GuC doorbells).
pub const GT_PM_CONFIG: usize = 0x0013_816C;

/// Xe2 / MTL+ GT frequency & power-limit telemetry registers (`regs/xe_gt_regs.h`, `xe_regs.h`).
/// `MTL_MIRROR_TARGET_WP1`: live actual GT frequency (`[8:0]`) and C-state (`[12:9]`), no forcewake needed.
pub const MTL_MIRROR_TARGET_WP1: usize = 0x0000_0C60;
/// `MTL_RP_STATE_CAP`: fused RP0 (`[8:0]`) and RPn (`[24:16]`) frequency ratios (units of 16.67 MHz).
pub const MTL_RP_STATE_CAP: usize = 0x0013_8000;
/// `GT0_PERF_LIMIT_REASONS`: active thermal/power/voltage/PROCHOT frequency throttling bitmask.
pub const GT0_PERF_LIMIT_REASONS: usize = 0x0013_81A8;
/// `RPNSWREQ`: software GT frequency request ratio in bits `[31:23]`.
pub const RPNSWREQ: usize = 0x0000_A008;
/// `RP_CONTROL`: enables/disables manual pcode frequency requests (`RPSWCTL`).
pub const RP_CONTROL: usize = 0x0000_A024;
pub const RPSWCTL_ENABLE: u32 = 2 << 9;
pub const RPSWCTL_DISABLE: u32 = 0;

/// `GUC_CTL_FEATURE` bit 2: enable GuC Single Loop Power Conservation (SLPC).
pub const GUC_CTL_ENABLE_SLPC: u32 = 1 << 2;
/// `GUC_ACTION_HOST2GUC_PC_SLPC_REQUEST` (`abi/guc_actions_slpc_abi.h`).
pub const GUC_ACTION_HOST2GUC_PC_SLPC_REQUEST: u32 = 0x3003;
pub const SLPC_EVENT_RESET: u32 = 0;
pub const SLPC_EVENT_PARAMETER_SET: u32 = 6;
pub const SLPC_GLOBAL_STATE_RUNNING: u32 = 3;
pub const SLPC_PARAM_GLOBAL_MIN_GT_UNSLICE_FREQ_MHZ: u32 = 6;
pub const SLPC_PARAM_GLOBAL_MAX_GT_UNSLICE_FREQ_MHZ: u32 = 7;
pub const SLPC_PARAM_STRATEGIES: u32 = 26;
pub const SLPC_PARAM_IGNORE_EFFICIENT_FREQUENCY: u32 = 28;
pub const SLPC_OPTIMIZED_STRATEGY_COMPUTE: u32 = 1;
pub const SLPC_SHARED_DATA_BYTES: usize = 2 * PAGE_SIZE;

/// Fuse registers for engine/compute slice discovery (`xe_gt_regs.h`).
pub const XEHP_FUSE4: usize = 0x0000_9114;
pub const MIRROR_FUSE3: usize = 0x0000_9118;
pub const XELP_EU_ENABLE: usize = 0x0000_9134;
pub const XELP_GT_SLICE_ENABLE: usize = 0x0000_9138;
/// `XEHP_FUSE4` bits `[19:16]`: enabled CCS0..CCS3 engines bitmask.
pub const FUSE4_CCS_EN_SHIFT: u32 = 16;
pub const FUSE4_CCS_EN_MASK: u32 = 0xF << FUSE4_CCS_EN_SHIFT;

/// Compute slice routing & RCU enable registers (`xe_gt_regs.h`).
pub const RCU_MODE: usize = 0x0001_4800;
pub const RCU_MODE_CCS_ENABLE: u32 = 1 << 0;
pub const RCU_MODE_FIXED_SLICE_CCS_MODE: u32 = 1 << 1;
pub const CCS_MODE: usize = 0x0001_4804;
pub const CCS_MODE_CSLICE_0_3_MASK: u32 = 0x0FFF;

/// Primary GT engine MMIO bases (`xe_engine_regs.h`).
pub const RENDER_RING_BASE: usize = 0x0000_2000;
pub const COMPUTE0_RING_BASE: usize = 0x0001_A000;
pub const COMPUTE1_RING_BASE: usize = 0x0001_C000;
pub const COMPUTE2_RING_BASE: usize = 0x0001_E000;
pub const COMPUTE3_RING_BASE: usize = 0x0002_6000;
pub const BLT_RING_BASE: usize = 0x0002_2000;

/// Per-engine ring MMIO offsets relative to engine base (`xe_engine_regs.h`).
pub const RING_TAIL_OFF: usize = 0x030;
pub const RING_HEAD_OFF: usize = 0x034;
pub const RING_START_OFF: usize = 0x038;
pub const RING_CTL_OFF: usize = 0x03C;
pub const RING_ACTHD_OFF: usize = 0x074;
pub const RING_HWS_PGA_OFF: usize = 0x080;
pub const RING_HWSTAM_OFF: usize = 0x098;
pub const RING_MI_MODE_OFF: usize = 0x09C;
pub const RING_MODE_OFF: usize = 0x29C;
pub const GFX_DISABLE_LEGACY_MODE: u32 = 1 << 3;
pub const STOP_RING: u32 = 1 << 8;

/// GuC engine class IDs (`xe_guc_fwif.h`).
pub const GUC_RENDER_CLASS: u8 = 0;
pub const GUC_VIDEO_CLASS: u8 = 1;
pub const GUC_VIDEOENHANCE_CLASS: u8 = 2;
pub const GUC_BLITTER_CLASS: u8 = 3;
pub const GUC_COMPUTE_CLASS: u8 = 4;
pub const GUC_GSC_OTHER_CLASS: u8 = 5;

/// `GT_PM_CONFIG` bit 0: enable GuC doorbell interrupts.
pub const GT_DOORBELL_ENABLE: u32 = 1 << 0;

/// `GUC_SHIM_CONTROL`: disable GuC SRAM zero-init (`GUC_DISABLE_SRAM_INIT_TO_ZEROES`).
pub const GUC_DISABLE_SRAM_INIT_TO_ZEROES: u32 = 1 << 1;
/// `GUC_SHIM_CONTROL`: enable GuC read cache logic (`GUC_ENABLE_READ_CACHE_LOGIC`).
pub const GUC_ENABLE_READ_CACHE_LOGIC: u32 = 1 << 9;
/// `GUC_SHIM_CONTROL`: enable GuC read cache for SRAM data (`GUC_ENABLE_READ_CACHE_FOR_SRAM_DATA`).
pub const GUC_ENABLE_READ_CACHE_FOR_SRAM_DATA: u32 = 1 << 10;
/// `GUC_SHIM_CONTROL`: enable MIA clock gating (`GUC_ENABLE_MIA_CLOCK_GATING`).
pub const GUC_ENABLE_MIA_CLOCK_GATING: u32 = 1 << 15;
/// `GUC_SHIM_CONTROL`: bit shift for GuC MOCS index field.
pub const GUC_MOCS_INDEX_SHIFT: u32 = 24;
/// Xe2 uncached MOCS table index used by GuC.
pub const XE2_GUC_MOCS_INDEX_UC: u32 = 3;
/// `GUC_SHIM_CONTROL` flags for Xe2 (Battlemage): read caches + MIA clock gating + UC MOCS index 3.
pub const GUC_SHIM_CONTROL_XE2: u32 = GUC_DISABLE_SRAM_INIT_TO_ZEROES
    | GUC_ENABLE_READ_CACHE_LOGIC
    | GUC_ENABLE_READ_CACHE_FOR_SRAM_DATA
    | GUC_ENABLE_MIA_CLOCK_GATING
    | (XE2_GUC_MOCS_INDEX_UC << GUC_MOCS_INDEX_SHIFT);

/// RSA signature scratch registers (`UOS_RSA_SCRATCH_0`, 64 dwords = 256 bytes, or GGTT addr if RSA > 256B).
pub const UOS_RSA_SCRATCH_0: usize = 0x0000_C200;
/// GuC DMA source GGTT address low/high (`DMA_ADDR_0_LOW` / `DMA_ADDR_0_HIGH`).
pub const DMA_ADDR_0_LOW: usize = 0x0000_C300;
pub const DMA_ADDR_0_HIGH: usize = 0x0000_C304;
/// GuC DMA destination WOPCM offset low/high (`DMA_ADDR_1_LOW` / `DMA_ADDR_1_HIGH`).
pub const DMA_ADDR_1_LOW: usize = 0x0000_C308;
pub const DMA_ADDR_1_HIGH: usize = 0x0000_C30C;
/// GuC DMA transfer byte count (`DMA_COPY_SIZE`).
pub const DMA_COPY_SIZE: usize = 0x0000_C310;
/// GuC DMA control/start register (`DMA_CTRL`).
pub const DMA_CTRL: usize = 0x0000_C314;
/// GuC WOPCM base offset (`DMA_GUC_WOPCM_OFFSET`).
pub const DMA_GUC_WOPCM_OFFSET: usize = 0x0000_C340;

/// `DMA_ADDR_1_HIGH` target address space selector for WOPCM (`7 << 16`).
pub const DMA_ADDRESS_SPACE_WOPCM: u32 = 7 << 16;
/// `DMA_ADDR_1_HIGH` target address space selector for GGTT (`8 << 16`).
pub const DMA_ADDRESS_SPACE_GTT: u32 = 8 << 16;
/// `DMA_CTRL` bit 0: start transfer.
pub const START_DMA: u32 = 1 << 0;
/// `DMA_CTRL` bit 4: copy uOS microcode to WOPCM.
pub const UOS_MOVE: u32 = 1 << 4;
/// Masked register write enabling both `UOS_MOVE` and `START_DMA` (`0x0011_0011`).
pub const DMA_CTRL_UOS_START: u32 = masked_bit_enable(UOS_MOVE | START_DMA);

/// `GUC_STATUS` microkernel status value indicating GuC reached READY (`XE_GUC_LOAD_STATUS_READY`).
pub const GS_UKERNEL_READY: u8 = 0xF0;
/// GuC SG interrupt enable/mask registers (`xe_irq_regs.h`).
pub const GUC_SG_INTR_ENABLE: usize = 0x0019_0038;
pub const GUC_SG_INTR_MASK: usize = 0x0019_00E8;
/// Primary GuC `GUC2HOST` bit inside `ENGINE1_MASK` (`(1 << 15) << 16 = 1 << 31`).
pub const GUC_PRIMARY_G2H_INTR_BIT: u32 = 1 << 31;
/// GuC host-to-GuC MMIO interrupt doorbell (`GUC_HOST_INTERRUPT`, write 0 to notify GuC).
pub const GUC_HOST_INTERRUPT: usize = 0x0019_01F0;
/// GuC MMIO HXG mailbox scratch registers (`VF_SW_FLAG(n) = 0x190240 + n * 4`, 4 dwords).
pub const VF_SW_FLAG_0: usize = 0x0019_0240;
/// HXG header bit 31: origin = GuC (`1`) vs host (`0`).
pub const GUC_HXG_ORIGIN_GUC: u32 = 1 << 31;
/// HXG header bits 30:28: message type (`REQUEST=0`, `EVENT=1`, `FAST_REQ=2`, `BUSY=3`, `RETRY=5`, `FAILURE=6`, `SUCCESS=7`).
pub const GUC_HXG_TYPE_SHIFT: u32 = 28;
pub const GUC_HXG_TYPE_MASK: u32 = 0x7 << GUC_HXG_TYPE_SHIFT;
pub const GUC_HXG_TYPE_BUSY: u32 = 3;
pub const GUC_HXG_TYPE_RETRY: u32 = 5;
pub const GUC_HXG_TYPE_FAILURE: u32 = 6;
pub const GUC_HXG_TYPE_SUCCESS: u32 = 7;
/// `XE_GUC_ACTION_GET_HWCONFIG = 0x4100` (query hwconfig table size or copy into GGTT).
pub const XE_GUC_ACTION_GET_HWCONFIG: u32 = 0x4100;
/// WOPCM destination offset for GuC uCode (8 KiB reserved below for stack).
pub const GUC_WOPCM_UCODE_OFFSET: u32 = 0x2000;

/// Default GGTT virtual offset used for staging GuC firmware (16 MiB, above WOPCM).
const GUC_FW_GGTT_OFFSET: u64 = 0x0100_0000;
/// GGTT virtual offset for minimal GuC log buffer (17 MiB, 16 KiB = 4 pages).
const GUC_LOG_GGTT_OFFSET: u64 = 0x0110_0000;
/// Maximum GuC firmware staging size that fits before `GUC_LOG_GGTT_OFFSET`.
const GUC_FW_MAX_BYTES: usize = (GUC_LOG_GGTT_OFFSET - GUC_FW_GGTT_OFFSET) as usize;
/// GGTT virtual offset for submission-ready GuC ADS buffer (32 MiB, holds ADS + queues + private_data).
const GUC_ADS_GGTT_OFFSET: u64 = 0x0200_0000;
/// Minimal GuC log buffer size (16 KiB = 4 pages).
const GUC_LOG_BUF_LEN: usize = PAGE_SIZE * 4;

/// Default 2 MiB WOPCM partition if unlocked.
const DEFAULT_GUC_WOPCM_SIZE: u32 = 2 * 1024 * 1024;
const DEFAULT_GUC_WOPCM_OFFSET: u32 = 0x0008_0000;
/// Lock/valid bit in `GUC_WOPCM_SIZE` and `DMA_GUC_WOPCM_OFFSET`.
const GUC_WOPCM_LOCKED: u32 = 1 << 0;
/// Mask for 4 KiB-aligned size bits `[31:12]` in `GUC_WOPCM_SIZE`.
const GUC_WOPCM_SIZE_MASK: u32 = !0xFFF;

/// Submission-ready GuC ADS layout offsets (`struct guc_ads` in `xe_guc_fwif.h`):
///   +0x0000..+0x1000: `reg_state_list[16][32]` (512 * 8 = 4096 B)
///   +0x1004: `scheduler_policies`
///   +0x1008: `gt_system_info`
///   +0x1014: `golden_context_lrca[16]`
///   +0x1054: `eng_state_size[16]`
///   +0x1094: `private_data`
///   +0x1098: `um_init_data`
///   +0x109C: `capture_instance[2][16]`
///   +0x111C: `capture_class[2][16]`
///   +0x119C: `capture_global[2]`
const ADS_SCHEDULER_POLICIES_PTR_OFF: usize = 0x1004;
const ADS_GT_SYSTEM_INFO_PTR_OFF: usize = 0x1008;
const ADS_GOLDEN_CTX_LRCA_OFF: usize = 0x1014;
const ADS_ENG_STATE_SIZE_OFF: usize = 0x1054;
const ADS_PRIVATE_DATA_PTR_OFF: usize = 0x1094;
const ADS_UM_INIT_DATA_PTR_OFF: usize = 0x1098;
const ADS_CAPTURE_INSTANCE_OFF: usize = 0x109C;
const ADS_CAPTURE_CLASS_OFF: usize = 0x111C;
const ADS_CAPTURE_GLOBAL_OFF: usize = 0x119C;

const ADS_POLICIES_OFF: usize = 0x2000;
const ADS_POLICIES_DPC_PROMOTE_TIME_OFF: usize = ADS_POLICIES_OFF + 0x40;
const ADS_POLICIES_IS_VALID_OFF: usize = ADS_POLICIES_OFF + 0x44;
const ADS_POLICIES_MAX_NUM_WORK_ITEMS_OFF: usize = ADS_POLICIES_OFF + 0x48;
const ADS_DEFAULT_DPC_PROMOTE_TIME_US: u32 = 500_000;
const ADS_DEFAULT_MAX_NUM_WORK_ITEMS: u32 = 15;

const ADS_SYSINFO_OFF: usize = 0x3000;
const ADS_SYSINFO_MAPPING_TABLE_LEN: usize = 512;
const ADS_SYSINFO_ENGINE_MASKS_OFF: usize = ADS_SYSINFO_OFF + 0x200;
const GUC_MAX_ENGINE_CLASSES: usize = 16;
const GUC_MAX_INSTANCES_PER_CLASS: u8 = 32;

const ADS_CAPTURE_NULL_OFF: usize = 0x4000;
const ADS_GOLDEN_RCS_OFF: usize = 0x5000; // 4 pages (16 KiB)
const ADS_GOLDEN_CCS_OFF: usize = 0x9000; // 3 pages (12 KiB)
const ADS_GOLDEN_BCS_OFF: usize = 0xC000; // 2 pages (8 KiB)
const ADS_UM_INIT_PARAMS_OFF: usize = 0xE000; // 4 KiB
const ADS_UM_QUEUES_OFF: usize = 0xF000; // 3 * 64 KiB = 192 KiB (0x30000)
const ADS_UM_QUEUE_SIZE: usize = 64 * 1024;
const ADS_PRIVATE_OFF: usize = 0x40000; // 256 KiB offset
const ADS_MIN_PRIVATE_DATA_LEN: usize = PAGE_SIZE * 64;

/// Xe2 LRC skip size (`PPHWSP` 4 KiB + 96 register state dwords = `0x1180`).
const XE2_LRC_SKIP_SIZE: u32 = (PAGE_SIZE + 96 * 4) as u32;

/// `GUC_CTL_LOG_PARAMS` / `GUC_CTL_WA` / `GUC_CTL_DEBUG` init flag bits.
const GUC_LOG_VALID: u32 = 1 << 0;
const GUC_LOG_NOTIFY_ON_HALF_FULL: u32 = 1 << 1;
const GUC_LOG_DISABLED: u32 = 1 << 6;
const GUC_WA_DUAL_QUEUE: u32 = 1 << 11;

/// Default Forcewake poll budget for GT register transactions.
const FORCEWAKE_POLLS: u32 = 100_000;
/// Number of 32-bit HXG mailbox registers (`VF_SW_FLAG(0..3)`).
const VF_SW_FLAG_COUNT: usize = 4;
/// Minimum BAR0 length required to cover the GuC MMIO HXG mailbox (`0x19_0240..0x19_0250`).
const HXG_MAILBOX_END: usize = VF_SW_FLAG_0 + VF_SW_FLAG_COUNT * 4;
/// Bounded number of `GUC_HXG_TYPE_RETRY` re-transmissions before failing.
const GUC_HXG_MAX_RETRIES: u32 = 8;

/// Encode a standard Intel masked MMIO register enable (`(bits << 16) | bits`).
pub const fn masked_bit_enable(bits: u32) -> u32 {
    (bits << 16) | bits
}

/// Encode a standard Intel masked MMIO register disable (`bits << 16`).
pub const fn masked_bit_disable(bits: u32) -> u32 {
    bits << 16
}

/// Discovered Xe2-HPG (BMG) engine fuse topology from `XEHP_FUSE4` (`0x9114`) and `MIRROR_FUSE3` (`0x9118`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineTopology {
    pub fuse4: u32,
    pub mirror_fuse3: u32,
    pub eu_enable: u32,
    pub slice_enable: u32,
    /// Bitmask of enabled CCS0..CCS3 engines (`bits [3:0]`).
    pub ccs_mask: u8,
    /// Bitmask of enabled BCS engines (BCS0 always present on Xe2).
    pub bcs_mask: u16,
    /// Render engine RCS0 present on primary GT.
    pub rcs_present: bool,
}

impl EngineTopology {
    /// First physically enabled CCS engine instance (`0..=3`), if any.
    pub fn first_ccs_instance(&self) -> Option<u8> {
        for i in 0..4u8 {
            if (self.ccs_mask & (1 << i)) != 0 {
                return Some(i);
            }
        }
        None
    }

    /// MMIO base address for a physical CCS instance `0..=3`.
    pub const fn ccs_mmio_base(instance: u8) -> usize {
        match instance {
            0 => COMPUTE0_RING_BASE,
            1 => COMPUTE1_RING_BASE,
            2 => COMPUTE2_RING_BASE,
            _ => COMPUTE3_RING_BASE,
        }
    }
}

/// Read Xe2 engine fuse registers (caller holds GT Forcewake).
fn read_engine_topology_raw(bar0: &MmioRegion) -> EngineTopology {
    let fuse4 = bar0.read32(XEHP_FUSE4);
    let mirror_fuse3 = bar0.read32(MIRROR_FUSE3);
    let eu_enable = bar0.read32(XELP_EU_ENABLE);
    let slice_enable = bar0.read32(XELP_GT_SLICE_ENABLE);
    let ccs_mask = ((fuse4 & FUSE4_CCS_EN_MASK) >> FUSE4_CCS_EN_SHIFT) as u8;
    // On Xe2-HPG (BMG), BCS0 (bit 0) is always present; BCS8 (bit 8) is also defined.
    let bcs_mask = 1u16 << 0;
    EngineTopology {
        fuse4,
        mirror_fuse3,
        eu_enable,
        slice_enable,
        ccs_mask,
        bcs_mask,
        rcs_present: true,
    }
}

/// Read Xe2 engine fuses safely under a GT Forcewake guard.
pub fn read_engine_topology(bar0: &MmioRegion) -> Result<EngineTopology, ForcewakeError> {
    let _fw = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, FORCEWAKE_POLLS)?;
    Ok(read_engine_topology_raw(bar0))
}

/// Configure `RCU_MODE` (`RCU_MODE_CCS_ENABLE | RCU_MODE_FIXED_SLICE_CCS_MODE`),
/// `CCS_MODE` (assign all active compute slices to `ccs_instance`), and per-engine ring registers
/// (`RING_HWSTAM`, `RING_HWS_PGA`, `RING_MODE`, `RING_MI_MODE`) for BCS0 and active CCS.
pub fn enable_hw_engines(
    bar0: &MmioRegion,
    topo: &EngineTopology,
    bcs0_hwsp_ggtt: u64,
    ccs_hwsp_ggtt: Option<u64>,
) -> Result<(), ForcewakeError> {
    let _fw_gt = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, FORCEWAKE_POLLS)?;
    let _fw_ren = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Render, FORCEWAKE_POLLS)?;

    // Enable BCS0 ring.
    enable_single_engine_raw(bar0, BLT_RING_BASE, bcs0_hwsp_ggtt as u32);

    // Enable CCS compute mode. Match Linux drm/xe (`xe_hw_engine.c` + `xe_gt_ccs_mode.c`):
    // only enable `RCU_MODE_FIXED_SLICE_CCS_MODE` and program `CCS_MODE` when multiple CCS
    // engines are fused on (`ccs_mask.count_ones() > 1`). On single-CCS BMG-G31 (`ccs_mask=0x1`),
    // enabling fixed-slice mode with `ccs_mask` as the cslice mask disables cslices 1..3
    // (75% of the GPU's 32 Xe2-cores). Explicitly clear fixed-slice mode and route all 4 cslices
    // to `ccs_inst` so CCS0 utilizes 100% of the die.
    if let (Some(ccs_inst), Some(hwsp)) = (topo.first_ccs_instance(), ccs_hwsp_ggtt) {
        if topo.ccs_mask.count_ones() > 1 {
            bar0.write32(
                RCU_MODE,
                masked_bit_enable(RCU_MODE_CCS_ENABLE | RCU_MODE_FIXED_SLICE_CCS_MODE),
            );
            let mut mode: u32 = CCS_MODE_CSLICE_0_3_MASK; // 0x7 per slice = disabled
            for cslice in 0..4u32 {
                if (topo.ccs_mask & (1u8 << cslice)) != 0 {
                    let shift = cslice * 3;
                    mode &= !(0x7 << shift);
                    mode |= ((ccs_inst as u32) & 0x7) << shift;
                }
            }
            mode |= CCS_MODE_CSLICE_0_3_MASK << 16;
            bar0.write32(CCS_MODE, mode);
        } else {
            bar0.write32(
                RCU_MODE,
                masked_bit_enable(RCU_MODE_CCS_ENABLE)
                    | masked_bit_disable(RCU_MODE_FIXED_SLICE_CCS_MODE),
            );
            let inst = (ccs_inst as u32) & 0x7;
            let all_cslices = inst | (inst << 3) | (inst << 6) | (inst << 9);
            bar0.write32(CCS_MODE, (CCS_MODE_CSLICE_0_3_MASK << 16) | all_cslices);
        }
        enable_single_engine_raw(bar0, EngineTopology::ccs_mmio_base(ccs_inst), hwsp as u32);
    }

    // Enable primary GuC G2H interrupt reporting.
    bar0.write32(GUC_SG_INTR_ENABLE, GUC_PRIMARY_G2H_INTR_BIT);
    let mask = bar0.read32(GUC_SG_INTR_MASK);
    bar0.write32(GUC_SG_INTR_MASK, mask & !GUC_PRIMARY_G2H_INTR_BIT);
    let _ = bar0.read32(GUC_STATUS);
    Ok(())
}

fn enable_single_engine_raw(bar0: &MmioRegion, base: usize, hwsp_ggtt: u32) {
    bar0.write32(base + RING_HWSTAM_OFF, 0xFFFF_FFFF);
    bar0.write32(base + RING_HWS_PGA_OFF, hwsp_ggtt);
    bar0.write32(
        base + RING_MODE_OFF,
        masked_bit_enable(GFX_DISABLE_LEGACY_MODE),
    );
    bar0.write32(base + RING_MI_MODE_OFF, masked_bit_disable(STOP_RING));
    let _ = bar0.read32(base + RING_MI_MODE_OFF);
}

/// Decoded snapshot of `GUC_STATUS` (`0xC000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GucDiagnostics {
    pub raw_status: u32,
    pub bootrom_status: u8,
    pub ukernel_status: u8,
    pub mia_core_state: u8,
    pub authenticated: bool,
    pub wopcm_size_reg: u32,
    pub wopcm_offset_reg: u32,
}

impl GucDiagnostics {
    pub fn decode(raw_status: u32, wopcm_size_reg: u32, wopcm_offset_reg: u32) -> Self {
        Self {
            raw_status,
            bootrom_status: ((raw_status >> 1) & 0x7F) as u8,
            ukernel_status: ((raw_status >> 8) & 0xFF) as u8,
            mia_core_state: ((raw_status >> 16) & 0x07) as u8,
            authenticated: ((raw_status >> 30) & 0x03) == 0x02,
            wopcm_size_reg,
            wopcm_offset_reg,
        }
    }

    pub fn is_ready(&self) -> bool {
        self.ukernel_status == GS_UKERNEL_READY
    }

    pub fn is_fatal(&self) -> bool {
        let auth_bad = ((self.raw_status >> 30) & 0x03) == 0x01;
        let bootrom_err = matches!(
            self.bootrom_status,
            0x13 | 0x2B | 0x50 | 0x73 | 0x74 | 0x75 | 0x77 | 0x79 | 0x7A | 0x7E
        );
        let ukernel_err = matches!(
            self.ukernel_status,
            0x02 | 0x03 | 0x04 | 0x07 | 0x08 | 0x60 | 0x70..=0x76
        );
        auth_bad || bootrom_err || ukernel_err
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GucBootError {
    Forcewake(ForcewakeError),
    Dma(DmaError),
    Bar0MissingGgtt,
    InvalidGgttRange,
    FirmwareTooLarge { size: usize, max: usize },
    WopcmTooSmall { required: u32, available: u32 },
    DmaTimeout,
    ReadyTimeout(GucDiagnostics),
}

impl From<GgttError> for GucBootError {
    fn from(err: GgttError) -> Self {
        match err {
            GgttError::Bar0MissingGgtt => Self::Bar0MissingGgtt,
            GgttError::InvalidRange | GgttError::OutOfSpace => Self::InvalidGgttRange,
        }
    }
}

/// Active Battlemage GuC session after firmware upload and authentication.
#[derive(Debug, Clone, Copy)]
pub struct GucSession {
    pub fw_dma_phys: u64,
    pub fw_ggtt_offset: u64,
    pub fw_bytes: usize,
    pub vram_bytes: u64,
    pub status: GucDiagnostics,
    pub topology: EngineTopology,
}

/// Read raw GuC status and WOPCM registers (caller holds GT Forcewake).
fn read_diagnostics_raw(bar0: &MmioRegion) -> GucDiagnostics {
    let raw_status = bar0.read32(GUC_STATUS);
    let wopcm_size = bar0.read32(GUC_WOPCM_SIZE);
    let wopcm_offset = bar0.read32(DMA_GUC_WOPCM_OFFSET);
    GucDiagnostics::decode(raw_status, wopcm_size, wopcm_offset)
}

/// Read non-destructive GuC status and WOPCM diagnostics from BAR0.
pub fn read_diagnostics(bar0: &MmioRegion) -> GucDiagnostics {
    let _fw_guard = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, FORCEWAKE_POLLS).ok();
    read_diagnostics_raw(bar0)
}

/// Map a contiguous physical system-memory buffer into the 8 MiB GGTT aperture in BAR0.
fn ggtt_map_sysmem(
    bar0: &MmioRegion,
    ggtt_offset: u64,
    phys_base: u64,
    byte_len: usize,
) -> Result<(), GucBootError> {
    ggtt::map_sysmem_at(
        bar0,
        ggtt_offset,
        phys_base,
        byte_len,
        PAT_IDX_SYSMEM_WB_COH1,
    )
    .map_err(GucBootError::from)
}

/// Bring up Intel Battlemage GuC using a locally staged CSS firmware image and a
/// submission-ready ADS populated from live Xe2 engine fuses.
pub fn boot_guc(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    fw: &UcCssView<'_>,
    device_id: u16,
    vram_bytes: u64,
    log: &mut impl Write,
    max_polls: u32,
) -> Result<GucSession, GucBootError> {
    if bar0.len() < GGTT_OFFSET {
        return Err(GucBootError::Bar0MissingGgtt);
    }
    if fw.raw.len() > GUC_FW_MAX_BYTES {
        return Err(GucBootError::FirmwareTooLarge {
            size: fw.raw.len(),
            max: GUC_FW_MAX_BYTES,
        });
    }
    let dma_copy_len_usize = fw
        .header_bytes
        .checked_add(fw.ucode_size)
        .ok_or(GucBootError::FirmwareTooLarge {
            size: fw.raw.len(),
            max: GUC_FW_MAX_BYTES,
        })?;
    let dma_copy_len =
        u32::try_from(dma_copy_len_usize).map_err(|_| GucBootError::FirmwareTooLarge {
            size: fw.raw.len(),
            max: GUC_FW_MAX_BYTES,
        })?;

    let _fw_guard = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, FORCEWAKE_POLLS)
        .map_err(GucBootError::Forcewake)?;

    let topology = read_engine_topology_raw(bar0);
    let _ = writeln!(
        log,
        "[guc]  staging bmg GuC v{}.{}.{} ({}B ucode, {}B RSA) fuse4={:#010x} mirror3={:#010x} ccs_mask={:#x} bcs_mask={:#x}",
        fw.sw_major,
        fw.sw_minor,
        fw.sw_patch,
        fw.ucode_size,
        fw.rsa_bytes,
        topology.fuse4,
        topology.mirror_fuse3,
        topology.ccs_mask,
        topology.bcs_mask
    );

    let fw_buf = dma
        .alloc_copy(fw.raw, PAGE_SIZE)
        .map_err(GucBootError::Dma)?;
    let log_buf = dma
        .alloc_zeroed(GUC_LOG_BUF_LEN, PAGE_SIZE)
        .map_err(GucBootError::Dma)?;
    let private_data_len = fw.private_data_size.max(ADS_MIN_PRIVATE_DATA_LEN);
    let ads_total_len = ADS_PRIVATE_OFF
        .checked_add(private_data_len)
        .and_then(|n| n.checked_next_multiple_of(PAGE_SIZE))
        .ok_or(GucBootError::Dma(DmaError::OutOfMemory))?;
    let mut ads_buf = dma
        .alloc_zeroed(ads_total_len, PAGE_SIZE)
        .map_err(GucBootError::Dma)?;

    // Populate submission-ready GuC ADS:
    //   +0x0000: struct guc_ads (pointers to policies, sysinfo, golden LRCAs, capture, USM, private_data)
    //   +0x2000: struct guc_policies
    //   +0x3000: struct guc_gt_system_info (mapping_table + engine_enabled_masks from live fuses)
    //   +0x4000: null capture list header page (4 KiB zeroed)
    //   +0x5000: golden context LRC pages for RCS (16 KiB), CCS (12 KiB), BCS (8 KiB)
    //   +0xE000: struct guc_um_init_params + 3 * 64 KiB USM queues
    //   +0x40000: GuC private_data region
    {
        let ads_phys = ads_buf.phys();
        let ads_slice = ads_buf.as_mut_slice();
        let wr32 = |buf: &mut [u8], off: usize, val: u32| {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        let wr64 = |buf: &mut [u8], off: usize, val: u64| {
            buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
        };
        let base = GUC_ADS_GGTT_OFFSET as u32;

        wr32(
            ads_slice,
            ADS_SCHEDULER_POLICIES_PTR_OFF,
            base + ADS_POLICIES_OFF as u32,
        );
        wr32(
            ads_slice,
            ADS_GT_SYSTEM_INFO_PTR_OFF,
            base + ADS_SYSINFO_OFF as u32,
        );
        wr32(
            ads_slice,
            ADS_PRIVATE_DATA_PTR_OFF,
            base + ADS_PRIVATE_OFF as u32,
        );
        wr32(
            ads_slice,
            ADS_UM_INIT_DATA_PTR_OFF,
            base + ADS_UM_INIT_PARAMS_OFF as u32,
        );

        // Policies
        wr32(
            ads_slice,
            ADS_POLICIES_DPC_PROMOTE_TIME_OFF,
            ADS_DEFAULT_DPC_PROMOTE_TIME_US,
        );
        wr32(ads_slice, ADS_POLICIES_IS_VALID_OFF, 1);
        wr32(
            ads_slice,
            ADS_POLICIES_MAX_NUM_WORK_ITEMS_OFF,
            ADS_DEFAULT_MAX_NUM_WORK_ITEMS,
        );

        // gt_system_info.mapping_table[16][32]: default invalid sentinel = 32
        ads_slice[ADS_SYSINFO_OFF..ADS_SYSINFO_OFF + ADS_SYSINFO_MAPPING_TABLE_LEN]
            .fill(GUC_MAX_INSTANCES_PER_CLASS);

        // RCS0
        if topology.rcs_present {
            let cls = GUC_RENDER_CLASS as usize;
            ads_slice[ADS_SYSINFO_OFF + cls * 32] = 0;
            wr32(ads_slice, ADS_SYSINFO_ENGINE_MASKS_OFF + cls * 4, 1);
            wr32(
                ads_slice,
                ADS_GOLDEN_CTX_LRCA_OFF + cls * 4,
                base + ADS_GOLDEN_RCS_OFF as u32,
            );
            wr32(
                ads_slice,
                ADS_ENG_STATE_SIZE_OFF + cls * 4,
                (4 * PAGE_SIZE as u32) - XE2_LRC_SKIP_SIZE,
            );
        }

        // BCS0
        if (topology.bcs_mask & 1) != 0 {
            let cls = GUC_BLITTER_CLASS as usize;
            ads_slice[ADS_SYSINFO_OFF + cls * 32] = 0;
            wr32(
                ads_slice,
                ADS_SYSINFO_ENGINE_MASKS_OFF + cls * 4,
                topology.bcs_mask as u32,
            );
            wr32(
                ads_slice,
                ADS_GOLDEN_CTX_LRCA_OFF + cls * 4,
                base + ADS_GOLDEN_BCS_OFF as u32,
            );
            wr32(
                ads_slice,
                ADS_ENG_STATE_SIZE_OFF + cls * 4,
                (2 * PAGE_SIZE as u32) - XE2_LRC_SKIP_SIZE,
            );
        }

        // Active CCS instances (logical 0..N -> physical bit index)
        if topology.ccs_mask != 0 {
            let cls = GUC_COMPUTE_CLASS as usize;
            let mut log_idx = 0usize;
            for phys in 0..4u8 {
                if (topology.ccs_mask & (1u8 << phys)) != 0 {
                    ads_slice[ADS_SYSINFO_OFF + cls * 32 + log_idx] = phys;
                    log_idx += 1;
                }
            }
            wr32(
                ads_slice,
                ADS_SYSINFO_ENGINE_MASKS_OFF + cls * 4,
                topology.ccs_mask as u32,
            );
            wr32(
                ads_slice,
                ADS_GOLDEN_CTX_LRCA_OFF + cls * 4,
                base + ADS_GOLDEN_CCS_OFF as u32,
            );
            wr32(
                ads_slice,
                ADS_ENG_STATE_SIZE_OFF + cls * 4,
                (3 * PAGE_SIZE as u32) - XE2_LRC_SKIP_SIZE,
            );
        }

        // Point all capture lists (PF/VF x 16 classes + 2 global) at the null capture header page.
        let null_cap_ggtt = base + ADS_CAPTURE_NULL_OFF as u32;
        for owner in 0..2usize {
            for cls in 0..GUC_MAX_ENGINE_CLASSES {
                let idx = owner * GUC_MAX_ENGINE_CLASSES + cls;
                wr32(ads_slice, ADS_CAPTURE_INSTANCE_OFF + idx * 4, null_cap_ggtt);
                wr32(ads_slice, ADS_CAPTURE_CLASS_OFF + idx * 4, null_cap_ggtt);
            }
            wr32(ads_slice, ADS_CAPTURE_GLOBAL_OFF + owner * 4, null_cap_ggtt);
        }

        // Populate `guc_um_init_params` (timeout=-1, 3 x 64 KiB queues) for Xe2 USM support.
        wr64(ads_slice, ADS_UM_INIT_PARAMS_OFF, u64::MAX);
        for q in 0..3usize {
            let q_off = ADS_UM_INIT_PARAMS_OFF + 32 + q * 32;
            let queue_byte_off = ADS_UM_QUEUES_OFF + q * ADS_UM_QUEUE_SIZE;
            wr64(ads_slice, q_off, ads_phys + queue_byte_off as u64);
            wr32(ads_slice, q_off + 8, base + queue_byte_off as u32);
            wr32(ads_slice, q_off + 12, ADS_UM_QUEUE_SIZE as u32);
        }
    }

    // Flush CPU caches for all DMA buffers and program Xe2 PAT + Global MOCS tables.
    clflush_range(fw_buf.ptr(), fw_buf.len());
    clflush_range(log_buf.ptr(), log_buf.len());
    clflush_range(ads_buf.ptr(), ads_buf.len());
    init_xe2_pat_and_mocs(bar0);

    // Map firmware (CSS header + uCode + RSA-3072), log buffer, and ADS into GGTT.
    ggtt_map_sysmem(bar0, GUC_FW_GGTT_OFFSET, fw_buf.phys(), fw_buf.len())?;
    ggtt_map_sysmem(bar0, GUC_LOG_GGTT_OFFSET, log_buf.phys(), log_buf.len())?;
    ggtt_map_sysmem(bar0, GUC_ADS_GGTT_OFFSET, ads_buf.phys(), ads_buf.len())?;

    // Write GuC init params into SOFT_SCRATCH(0..15) (`xe_guc.c` `guc_init_params`).
    let log_params =
        GUC_LOG_VALID | GUC_LOG_NOTIFY_ON_HALF_FULL | ((GUC_LOG_GGTT_OFFSET as u32) & !0xFFF);
    let wa_params = if topology.ccs_mask != 0 {
        GUC_WA_DUAL_QUEUE
    } else {
        0
    };
    let debug_params = GUC_LOG_DISABLED;
    let ads_params = ((GUC_ADS_GGTT_OFFSET >> 12) as u32) << 1;
    let devid_params = (device_id as u32) << 16;
    let params: [u32; 14] = [
        log_params,   // GUC_CTL_LOG_PARAMS (0)
        wa_params,    // GUC_CTL_WA (1)
        0,            // GUC_CTL_FEATURE (2): keep SLPC off for single-pass boot; boost clocks via RPNSWREQ
        debug_params, // GUC_CTL_DEBUG (3)
        ads_params,   // GUC_CTL_ADS (4)
        devid_params, // GUC_CTL_DEVID (5)
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    bar0.write32(SOFT_SCRATCH_0, 0);
    for (i, val) in params.iter().enumerate() {
        bar0.write32(SOFT_SCRATCH_0 + (1 + i) * 4, *val);
    }

    // Program GUC_SHIM_CONTROL and GT_PM_CONFIG before starting GuC DMA (`guc_prepare_xfer`).
    bar0.write32(GUC_SHIM_CONTROL, GUC_SHIM_CONTROL_XE2);
    bar0.write32(GT_PM_CONFIG, GT_DOORBELL_ENABLE);

    // Transfer RSA signature: RSA-3072 (>256B, Xe2/BMG) uses GGTT address in UOS_RSA_SCRATCH_0.
    if fw.rsa_bytes > 256 {
        let rsa_ggtt_addr = (GUC_FW_GGTT_OFFSET + fw.rsa_sig_offset as u64) as u32;
        bar0.write32(UOS_RSA_SCRATCH_0, rsa_ggtt_addr);
    } else {
        let sig = fw.rsa_signature();
        for (idx, chunk) in sig.as_chunks::<4>().0.iter().take(64).enumerate() {
            let word = u32::from_le_bytes(*chunk);
            bar0.write32(UOS_RSA_SCRATCH_0 + idx * 4, word);
        }
    }

    // Verify WOPCM capacity (respecting BIOS-locked partition if already locked).
    let required_wopcm =
        GUC_WOPCM_UCODE_OFFSET
            .checked_add(dma_copy_len)
            .ok_or(GucBootError::WopcmTooSmall {
                required: u32::MAX,
                available: 0,
            })?;
    let wopcm_size_reg = bar0.read32(GUC_WOPCM_SIZE);
    let effective_wopcm_size = if (wopcm_size_reg & GUC_WOPCM_LOCKED) != 0 {
        wopcm_size_reg & GUC_WOPCM_SIZE_MASK
    } else {
        if required_wopcm > DEFAULT_GUC_WOPCM_SIZE {
            return Err(GucBootError::WopcmTooSmall {
                required: required_wopcm,
                available: DEFAULT_GUC_WOPCM_SIZE,
            });
        }
        bar0.write32(GUC_WOPCM_SIZE, DEFAULT_GUC_WOPCM_SIZE | GUC_WOPCM_LOCKED);
        DEFAULT_GUC_WOPCM_SIZE
    };
    if required_wopcm > effective_wopcm_size {
        return Err(GucBootError::WopcmTooSmall {
            required: required_wopcm,
            available: effective_wopcm_size,
        });
    }
    if (bar0.read32(DMA_GUC_WOPCM_OFFSET) & GUC_WOPCM_LOCKED) == 0 {
        bar0.write32(
            DMA_GUC_WOPCM_OFFSET,
            DEFAULT_GUC_WOPCM_OFFSET | GUC_WOPCM_LOCKED,
        );
    }

    // Program GuC DMA source (GGTT) -> destination (WOPCM @ 0x2000) and copy CSS header + uCode.
    bar0.write32(DMA_ADDR_0_LOW, GUC_FW_GGTT_OFFSET as u32);
    bar0.write32(
        DMA_ADDR_0_HIGH,
        ((GUC_FW_GGTT_OFFSET >> 32) as u32) | DMA_ADDRESS_SPACE_GTT,
    );
    bar0.write32(DMA_ADDR_1_LOW, GUC_WOPCM_UCODE_OFFSET);
    bar0.write32(DMA_ADDR_1_HIGH, DMA_ADDRESS_SPACE_WOPCM);
    bar0.write32(DMA_COPY_SIZE, dma_copy_len);
    bar0.write32(DMA_CTRL, DMA_CTRL_UOS_START);

    let mut dma_done = false;
    for _ in 0..max_polls {
        if (bar0.read32(DMA_CTRL) & START_DMA) == 0 {
            dma_done = true;
            break;
        }
        core::hint::spin_loop();
    }
    bar0.write32(DMA_CTRL, UOS_MOVE << 16);
    if !dma_done {
        return Err(GucBootError::DmaTimeout);
    }

    let mut last_diag = read_diagnostics_raw(bar0);
    for _ in 0..max_polls {
        last_diag = read_diagnostics_raw(bar0);
        if last_diag.is_ready() {
            let _ = writeln!(
                log,
                "[guc]  GuC READY (status={:#010x}, auth={}, fw_phys={:#018x})",
                last_diag.raw_status,
                last_diag.authenticated,
                fw_buf.phys()
            );
            return Ok(GucSession {
                fw_dma_phys: fw_buf.phys(),
                fw_ggtt_offset: GUC_FW_GGTT_OFFSET,
                fw_bytes: fw.raw.len(),
                vram_bytes,
                status: last_diag,
                topology,
            });
        }
        if last_diag.is_fatal() {
            break;
        }
        core::hint::spin_loop();
    }

    Err(GucBootError::ReadyTimeout(last_diag))
}

/// Errors returned by synchronous GuC MMIO HXG mailbox RPC (`mmio_send_recv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GucHxgError {
    Bar0TooSmall,
    Forcewake(ForcewakeError),
    InvalidRequest(u32),
    Timeout(u32),
    RetryExhausted(u32),
    Failure { header: u32, error: u16, hint: u16 },
    UnexpectedHeader(u32),
}

/// Perform a synchronous Host-to-GuC MMIO HXG mailbox RPC (`xe_guc_mmio_send_recv`).
pub fn mmio_send_recv(
    bar0: &MmioRegion,
    req: &[u32; 4],
    max_polls: u32,
) -> Result<[u32; 4], GucHxgError> {
    if bar0.len() < HXG_MAILBOX_END {
        return Err(GucHxgError::Bar0TooSmall);
    }
    if (req[0] & GUC_HXG_ORIGIN_GUC) != 0 {
        return Err(GucHxgError::InvalidRequest(req[0]));
    }

    let _fw_guard = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, FORCEWAKE_POLLS)
        .map_err(GucHxgError::Forcewake)?;

    let mut last_retry_hdr = 0u32;
    for _attempt in 0..=GUC_HXG_MAX_RETRIES {
        for (i, &w) in req.iter().enumerate() {
            bar0.write32(VF_SW_FLAG_0 + i * 4, w);
        }
        let _ = bar0.read32(VF_SW_FLAG_0 + 3 * 4);
        bar0.write32(GUC_HOST_INTERRUPT, 0);

        let mut last = 0u32;
        let mut should_retry = false;
        for _ in 0..max_polls {
            let hdr = bar0.read32(VF_SW_FLAG_0);
            last = hdr;
            if (hdr & GUC_HXG_ORIGIN_GUC) != 0 {
                let ty = (hdr & GUC_HXG_TYPE_MASK) >> GUC_HXG_TYPE_SHIFT;
                match ty {
                    GUC_HXG_TYPE_BUSY => {
                        core::hint::spin_loop();
                        continue;
                    }
                    GUC_HXG_TYPE_RETRY => {
                        last_retry_hdr = hdr;
                        should_retry = true;
                        break;
                    }
                    GUC_HXG_TYPE_SUCCESS => {
                        return Ok([
                            hdr,
                            bar0.read32(VF_SW_FLAG_0 + 4),
                            bar0.read32(VF_SW_FLAG_0 + 8),
                            bar0.read32(VF_SW_FLAG_0 + 12),
                        ]);
                    }
                    GUC_HXG_TYPE_FAILURE => {
                        return Err(GucHxgError::Failure {
                            header: hdr,
                            error: (hdr & 0xFFFF) as u16,
                            hint: ((hdr >> 16) & 0x0FFF) as u16,
                        });
                    }
                    _ => return Err(GucHxgError::UnexpectedHeader(hdr)),
                }
            }
            core::hint::spin_loop();
        }
        if !should_retry {
            return Err(GucHxgError::Timeout(last));
        }
        core::hint::spin_loop();
    }

    Err(GucHxgError::RetryExhausted(last_retry_hdr))
}

/// Query the Battlemage hardware configuration table size in bytes via
/// `XE_GUC_ACTION_GET_HWCONFIG` (`0x4100`) over the GuC MMIO HXG mailbox.
pub fn query_hwconfig_size(bar0: &MmioRegion, max_polls: u32) -> Result<u32, GucHxgError> {
    let req = [XE_GUC_ACTION_GET_HWCONFIG, 0, 0, 0];
    let resp = mmio_send_recv(bar0, &req, max_polls)?;
    Ok(resp[0] & 0x0FFF_FFFF)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwConfigError {
    Hxg(GucHxgError),
    Dma(DmaError),
    Ggtt(GgttError),
    EmptyTable,
}

/// Parsed summary of the Intel GuC `GET_HWCONFIG` KLV table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HwConfigInfo {
    pub raw_bytes: u32,
    pub entry_count: u32,
    pub max_slices: u32,
    pub max_subslices: u32,
    pub max_eu_per_dss: u32,
    pub max_rcs: u32,
    pub max_ccs: u32,
    pub max_bcs: u32,
    pub l3_cache_kb: u32,
    pub threads_per_eu: u32,
}

/// Parse an Intel GuC hwconfig KLV blob (array of little-endian `[key, len_dw, val[0..len_dw]]`).
pub fn parse_hwconfig_blob(raw: &[u8]) -> HwConfigInfo {
    let mut info = HwConfigInfo {
        raw_bytes: raw.len() as u32,
        ..HwConfigInfo::default()
    };
    let num_dw = raw.len() / 4;
    let rd = |idx: usize| -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    };
    let mut i = 0usize;
    while i + 3 <= num_dw {
        let key = rd(i);
        let len_dw = rd(i + 1) as usize;
        i += 2;
        if len_dw == 0 || i + len_dw > num_dw {
            break;
        }
        let val = rd(i);
        info.entry_count = info.entry_count.saturating_add(1);
        if len_dw == 1 {
            // Standard Intel hwconfig attribute keys (`intel_hwconfig_types.h`).
            match key {
                1 => info.max_slices = val,
                2 | 70 => {
                    if info.max_subslices == 0 || key == 70 {
                        info.max_subslices = val;
                    }
                }
                3 | 71 => {
                    if info.max_eu_per_dss == 0 || key == 71 {
                        info.max_eu_per_dss = val;
                    }
                }
                6 => info.l3_cache_kb = val,
                15 => info.threads_per_eu = val,
                23 => info.max_rcs = val,
                24 => info.max_ccs = val,
                27 => info.max_bcs = val,
                _ => {}
            }
        }
        i += len_dw;
    }
    info
}

/// Fetch and parse the full GuC `GET_HWCONFIG` KLV blob into a GGTT-mapped coherent buffer.
pub fn fetch_hwconfig(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    ggtt: &mut GgttAllocator,
    max_polls: u32,
) -> Result<HwConfigInfo, HwConfigError> {
    let size = query_hwconfig_size(bar0, max_polls).map_err(HwConfigError::Hxg)?;
    if size == 0 {
        return Err(HwConfigError::EmptyTable);
    }
    let alloc_len = (size as usize).next_multiple_of(PAGE_SIZE);
    let buf = dma
        .alloc_zeroed(alloc_len, PAGE_SIZE)
        .map_err(HwConfigError::Dma)?;
    clflush_range(buf.ptr(), buf.len());

    let ggtt_addr = ggtt
        .map_sysmem(bar0, buf.phys(), buf.len(), PAT_IDX_SYSMEM_UC_COH1)
        .map_err(HwConfigError::Ggtt)?;

    let req = [
        XE_GUC_ACTION_GET_HWCONFIG,
        ggtt_addr as u32,
        (ggtt_addr >> 32) as u32,
        size,
    ];
    mmio_send_recv(bar0, &req, max_polls).map_err(HwConfigError::Hxg)?;
    clflush_range(buf.ptr(), size as usize);

    Ok(parse_hwconfig_blob(&buf.as_slice()[..size as usize]))
}

/// Compute Xe2-core (DSS/subslice) count from live `GET_HWCONFIG` data, falling back to
/// `GMD_ID` (`BMG-G21` = 20 on Arc Pro B60 / B580, `BMG-G31` = 32 on Arc Pro B70).
pub fn compute_xe_core_count(hwcfg: Option<&HwConfigInfo>, gmd: GmdId) -> u32 {
    if let Some(hc) = hwcfg
        && (1..=64).contains(&hc.max_subslices)
    {
        return hc.max_subslices;
    }
    match gmd.release {
        XE2_HPG_G21_RELEASE => 20,
        XE2_HPG_G31_RELEASE => 32,
        _ => 20,
    }
}

/// Compute Xe2 `CFE_STATE.Maximum Number of Threads` (`total_hw_threads - 1`) from
/// live `GET_HWCONFIG` data, falling back to `GMD_ID` (`BMG-G21` = 1279, `BMG-G31` = 2047).
pub fn compute_max_hw_threads(hwcfg: Option<&HwConfigInfo>, gmd: GmdId) -> u16 {
    if let Some(hc) = hwcfg
        && hc.max_subslices > 0
        && hc.max_eu_per_dss > 0
    {
        let tpe = if hc.threads_per_eu > 0 {
            hc.threads_per_eu
        } else {
            8
        };
        let total = hc
            .max_subslices
            .saturating_mul(hc.max_eu_per_dss)
            .saturating_mul(tpe);
        if (64..=4096).contains(&total) {
            return (total - 1) as u16;
        }
    }
    match gmd.release {
        XE2_HPG_G21_RELEASE => (20 * 8 * 8 - 1) as u16, // 1279 (20 Xe2-cores: Arc Pro B60 / B580)
        XE2_HPG_G31_RELEASE => (32 * 8 * 8 - 1) as u16, // 2047 (32 Xe2-cores: Arc Pro B70)
        _ => (20 * 8 * 8 - 1) as u16,
    }
}

/// Write, fence, read back, and verify `qwords` 64-bit words in GPU BAR2 (`LMEMBAR`) VRAM.
///
/// # Safety
/// Caller must ensure `[bar2_addr + offset, bar2_addr + offset + qwords * 8)` is valid, aligned,
/// identity-mapped writable BAR2 VRAM with no concurrent writers.
pub unsafe fn vram_selftest(
    bar2_addr: u64,
    bar2_size: u64,
    offset: u64,
    qwords: usize,
) -> Result<u64, u64> {
    if bar2_addr == 0 || ((bar2_addr | offset) & 7) != 0 {
        return Err(u64::MAX);
    }
    let Some(bytes_usize) = qwords.checked_mul(core::mem::size_of::<u64>()) else {
        return Err(u64::MAX);
    };
    if bytes_usize > isize::MAX as usize {
        return Err(u64::MAX);
    }
    let bytes = bytes_usize as u64;
    let Some(end_off) = offset.checked_add(bytes) else {
        return Err(u64::MAX);
    };
    if end_off > bar2_size {
        return Err(u64::MAX);
    }
    let Some(start_addr) = bar2_addr.checked_add(offset) else {
        return Err(u64::MAX);
    };
    let Some(end_addr) = start_addr.checked_add(bytes) else {
        return Err(u64::MAX);
    };
    if usize::try_from(start_addr).is_err() || usize::try_from(end_addr).is_err() {
        return Err(u64::MAX);
    }

    let base = start_addr as usize as *mut u64;
    for i in 0..qwords {
        let pat = 0xB700_4E46_4100_0000u64 ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        unsafe { core::ptr::write_volatile(base.add(i), pat) };
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for i in 0..qwords {
        let expected = 0xB700_4E46_4100_0000u64 ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let got = unsafe { core::ptr::read_volatile(base.add(i)) };
        if got != expected {
            return Err(i as u64);
        }
        hash ^= got;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok(hash)
}

/// Decode an Xe2 GT frequency ratio (units of 50/3 ≈ 16.67 MHz) into MHz.
#[inline]
pub const fn decode_gt_freq_mhz(ratio: u32) -> u32 {
    (ratio * 50 + 1) / 3
}

/// Encode a target GT frequency in MHz into an Xe2 ratio (units of 50/3 ≈ 16.67 MHz).
#[inline]
pub const fn encode_gt_freq_ratio(mhz: u32) -> u32 {
    (mhz * 3 + 25) / 50
}

/// Snapshot of live Xe2 GT clock frequencies and throttle reasons.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GtFreqTelemetry {
    /// Actual running GT frequency in MHz (`MTL_MIRROR_TARGET_WP1`; 0 when in RC6).
    pub act_mhz: u32,
    /// Currently requested GT frequency in MHz (`RPNSWREQ`).
    pub req_mhz: u32,
    /// Fused maximum turbo frequency in MHz (`MTL_RP_STATE_CAP` RP0).
    pub rp0_mhz: u32,
    /// Fused minimum frequency in MHz (`MTL_RP_STATE_CAP` RPn).
    pub rpn_mhz: u32,
    /// Active throttle bitmask (`GT0_PERF_LIMIT_REASONS`).
    pub perf_limit_reasons: u32,
    /// Core C-state nibble from `MTL_MIRROR_TARGET_WP1[12:9]`.
    pub cc_state: u8,
}

/// Read live Xe2 GT clock telemetry (`act`, `req`, `rp0`, `rpn`, and throttle reasons).
pub fn read_gt_freq_telemetry(bar0: &MmioRegion) -> GtFreqTelemetry {
    let wp1 = bar0.read32(MTL_MIRROR_TARGET_WP1);
    let act_mhz = decode_gt_freq_mhz(wp1 & 0x1FF);
    let cc_state = ((wp1 >> 9) & 0xF) as u8;

    let _fw = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, 100_000).ok();
    let rp_cap = bar0.read32(MTL_RP_STATE_CAP);
    let rp0_mhz = decode_gt_freq_mhz(rp_cap & 0x1FF);
    let rpn_mhz = decode_gt_freq_mhz((rp_cap >> 16) & 0x1FF);
    let req_raw = (bar0.read32(RPNSWREQ) >> 23) & 0x1FF;
    let req_mhz = decode_gt_freq_mhz(req_raw);
    let perf_limit_reasons = bar0.read32(GT0_PERF_LIMIT_REASONS);

    GtFreqTelemetry {
        act_mhz,
        req_mhz,
        rp0_mhz,
        rpn_mhz,
        perf_limit_reasons,
        cc_state,
    }
}

/// Request a manual GT frequency via `RP_CONTROL` + `RPNSWREQ` (fallback when SLPC is inactive).
pub fn request_manual_gt_freq(bar0: &MmioRegion, target_mhz: u32) {
    let _fw = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, 100_000).ok();
    let ratio = encode_gt_freq_ratio(target_mhz).min(0x1FF);
    bar0.write32(RP_CONTROL, RPSWCTL_ENABLE);
    bar0.write32(RPNSWREQ, ratio << 23);
    for _ in 0..4_000u32 {
        core::hint::spin_loop();
    }
    bar0.write32(RP_CONTROL, RPSWCTL_DISABLE);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlpcError {
    Dma(DmaError),
    Ggtt(GgttError),
    Ctb(CtbError),
    ResetTimeout { observed_state: u32 },
}

/// Active GuC SLPC shared-data allocation (must stay alive while GuC SLPC is running).
pub struct GucSlpc {
    _shared_buf: DmaBuf,
    pub ggtt_addr: u64,
    pub min_mhz: u32,
    pub max_mhz: u32,
}

#[inline]
const fn slpc_event(id: u32, argc: u32) -> u32 {
    ((id & 0xFF) << 8) | (argc & 0xFF)
}

/// Initialize GuC SLPC over CTB, configure compute strategy, ignore low RPe floor, and set
/// `[min_mhz, max_mhz]` unslice GT frequency bounds (0 = use fused `rp0_mhz`).
pub fn init_guc_slpc(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    ggtt: &mut GgttAllocator,
    ctb: &mut GucCtb,
    req_min_mhz: u32,
    req_max_mhz: u32,
    max_polls: u32,
) -> Result<GucSlpc, SlpcError> {
    let mut shared_buf = dma
        .alloc_zeroed(SLPC_SHARED_DATA_BYTES, PAGE_SIZE)
        .map_err(SlpcError::Dma)?;
    // Write `slpc_shared_data.header.size = 8192` at offset 0.
    shared_buf.as_mut_slice()[0..4].copy_from_slice(&(SLPC_SHARED_DATA_BYTES as u32).to_le_bytes());
    clflush_range(shared_buf.ptr(), shared_buf.len());

    let ggtt_addr = ggtt
        .map_sysmem(
            bar0,
            shared_buf.phys(),
            shared_buf.len(),
            PAT_IDX_SYSMEM_UC_COH1,
        )
        .map_err(SlpcError::Ggtt)?;

    // Send SLPC_EVENT_RESET over CTB and wait for `header.global_state == RUNNING (3)`.
    let reset_action = [
        GUC_ACTION_HOST2GUC_PC_SLPC_REQUEST,
        slpc_event(SLPC_EVENT_RESET, 2),
        ggtt_addr as u32,
        0,
    ];
    ctb.send_request(bar0, &reset_action, max_polls)
        .map_err(SlpcError::Ctb)?;

    let state_ptr = unsafe { (shared_buf.ptr() as *const u32).add(1) };
    let mut observed_state = 0u32;
    let mut running = false;
    for poll in 0..max_polls {
        if (poll & 0x3F) == 0 {
            clflush_range(shared_buf.ptr(), 64);
        }
        observed_state = unsafe { core::ptr::read_volatile(state_ptr) };
        if observed_state == SLPC_GLOBAL_STATE_RUNNING {
            running = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !running {
        return Err(SlpcError::ResetTimeout { observed_state });
    }

    let tele = read_gt_freq_telemetry(bar0);
    let rp0 = if tele.rp0_mhz >= 1000 {
        tele.rp0_mhz
    } else {
        2400
    };
    let max_mhz = if req_max_mhz == 0 { rp0 } else { req_max_mhz.min(rp0) };
    let min_mhz = if req_min_mhz == 0 { max_mhz } else { req_min_mhz.min(max_mhz) };

    let set_param = |ctb: &mut GucCtb, id: u32, val: u32| -> Result<(), SlpcError> {
        let action = [
            GUC_ACTION_HOST2GUC_PC_SLPC_REQUEST,
            slpc_event(SLPC_EVENT_PARAMETER_SET, 2),
            id,
            val,
        ];
        ctb.send_request(bar0, &action, max_polls)
            .map(|_| ())
            .map_err(SlpcError::Ctb)
    };

    // Disable RPe frequency pinning, enable compute strategy, and raise GT min/max bounds.
    let _ = set_param(ctb, SLPC_PARAM_IGNORE_EFFICIENT_FREQUENCY, 1);
    let _ = set_param(ctb, SLPC_PARAM_STRATEGIES, SLPC_OPTIMIZED_STRATEGY_COMPUTE);
    set_param(ctb, SLPC_PARAM_GLOBAL_MAX_GT_UNSLICE_FREQ_MHZ, max_mhz)?;
    set_param(ctb, SLPC_PARAM_GLOBAL_MIN_GT_UNSLICE_FREQ_MHZ, min_mhz)?;

    Ok(GucSlpc {
        _shared_buf: shared_buf,
        ggtt_addr,
        min_mhz,
        max_mhz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::vec;

    #[test]
    fn decode_guc_status_ready_dma_ctrl_and_ggtt_pte() {
        assert_eq!(DMA_CTRL_UOS_START, 0x0011_0011);
        assert_eq!(DMA_ADDRESS_SPACE_WOPCM, 0x0007_0000);
        assert_eq!(GUC_SHIM_CONTROL_XE2, 0x0300_8602);
        assert_eq!(ggtt_sysmem_pte(0x0178_1000), 0x0178_1001);

        let raw = (2u32 << 30) | (0xF0u32 << 8) | (0x76u32 << 1);
        let d = GucDiagnostics::decode(
            raw,
            DEFAULT_GUC_WOPCM_SIZE | GUC_WOPCM_LOCKED,
            DEFAULT_GUC_WOPCM_OFFSET | GUC_WOPCM_LOCKED,
        );
        assert!(d.is_ready());
        assert!(d.authenticated);
        assert!(!d.is_fatal());
        assert_eq!(d.bootrom_status, 0x76);
        assert_eq!(d.ukernel_status, GS_UKERNEL_READY);
    }

    #[test]
    fn parse_synthetic_hwconfig_klv_blob() {
        let words: [u32; 15] = [
            1, 1, 8, // max_slices = 8
            2, 1, 32, // max_subslices = 32
            3, 1, 8, // max_eu_per_dss = 8
            24, 1, 4, // max_ccs = 4
            27, 1, 2, // max_bcs = 2
        ];
        let mut bytes = [0u8; 60];
        for (i, w) in words.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let info = parse_hwconfig_blob(&bytes);
        assert_eq!(info.entry_count, 5);
        assert_eq!(info.max_slices, 8);
        assert_eq!(info.max_subslices, 32);
        assert_eq!(info.max_eu_per_dss, 8);
        assert_eq!(info.max_ccs, 4);
        assert_eq!(info.max_bcs, 2);

        let g21 = GmdId::decode((20u32 << 22) | (1u32 << 14));
        let g31 = GmdId::decode((20u32 << 22) | (2u32 << 14));
        assert_eq!(compute_xe_core_count(Some(&info), g31), 32);
        assert_eq!(compute_xe_core_count(None, g21), 20);
        assert_eq!(compute_xe_core_count(None, g31), 32);
        assert_eq!(compute_max_hw_threads(Some(&info), g31), 2047);
        assert_eq!(compute_max_hw_threads(None, g21), 1279);
        assert_eq!(compute_max_hw_threads(None, g31), 2047);
        let b60_hc = HwConfigInfo {
            max_subslices: 20,
            max_eu_per_dss: 8,
            threads_per_eu: 8,
            ..HwConfigInfo::default()
        };
        assert_eq!(compute_xe_core_count(Some(&b60_hc), g21), 20);
        assert_eq!(compute_max_hw_threads(Some(&b60_hc), g21), 1279);
        let b50_hc = HwConfigInfo {
            max_subslices: 16,
            max_eu_per_dss: 8,
            threads_per_eu: 0,
            ..HwConfigInfo::default()
        };
        assert_eq!(compute_xe_core_count(Some(&b50_hc), g21), 16);
        assert_eq!(compute_max_hw_threads(Some(&b50_hc), g21), 1023);
    }

    #[test]
    fn vram_selftest_rejects_invalid_args_and_verifies_aligned_buffer() {
        let mut buf = [0u64; 16];
        let base = buf.as_mut_ptr() as u64;
        let size = core::mem::size_of_val(&buf) as u64;

        assert_eq!(unsafe { vram_selftest(0, size, 0, 4) }, Err(u64::MAX));
        assert_eq!(unsafe { vram_selftest(base + 4, size, 0, 4) }, Err(u64::MAX));
        assert_eq!(unsafe { vram_selftest(base, size, 4, 4) }, Err(u64::MAX));
        assert_eq!(
            unsafe { vram_selftest(base, size, 0, usize::MAX) },
            Err(u64::MAX)
        );
        assert_eq!(
            unsafe { vram_selftest(u64::MAX - 7, 16, 8, 1) },
            Err(u64::MAX)
        );
        assert_eq!(unsafe { vram_selftest(base, size, 16, 15) }, Err(u64::MAX));
        assert!(unsafe { vram_selftest(base, size, 16, 14) }.is_ok());
    }

    #[test]
    fn hxg_mailbox_and_ggtt_bounds_validation() {
        let mut small = vec![0u32; 64];
        let bar0_small = unsafe { MmioRegion::new(small.as_mut_ptr() as usize, small.len() * 4) };

        assert_eq!(
            mmio_send_recv(&bar0_small, &[XE_GUC_ACTION_GET_HWCONFIG, 0, 0, 0], 10),
            Err(GucHxgError::Bar0TooSmall)
        );

        let mut big = vec![0u32; HXG_MAILBOX_END / 4];
        let bar0_hxg = unsafe { MmioRegion::new(big.as_mut_ptr() as usize, big.len() * 4) };
        assert_eq!(
            mmio_send_recv(&bar0_hxg, &[GUC_HXG_ORIGIN_GUC | 1, 0, 0, 0], 10),
            Err(GucHxgError::InvalidRequest(GUC_HXG_ORIGIN_GUC | 1))
        );

        assert_eq!(
            ggtt_map_sysmem(&bar0_small, 0x1004, 0x2000, PAGE_SIZE),
            Err(GucBootError::InvalidGgttRange)
        );
        assert_eq!(
            ggtt_map_sysmem(&bar0_small, 0x1000, 0x2004, PAGE_SIZE),
            Err(GucBootError::InvalidGgttRange)
        );
        assert_eq!(
            ggtt_map_sysmem(&bar0_small, 0x1000, 0x2000, PAGE_SIZE),
            Err(GucBootError::Bar0MissingGgtt)
        );
    }
}
