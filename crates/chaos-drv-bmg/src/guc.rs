//! Clean-room Intel Battlemage (Xe2-HPG) GGTT, GuC WOPCM, DMA upload, and MMIO HXG mailbox.
//!
//! Register offsets and DMA transfer flags follow Intel's MIT-licensed Linux `drm/xe`
//! (`xe_guc_regs.h`, `xe_uc_fw.c`, `xe_ggtt.c`).

use core::fmt::Write;

use chaos_dma::{DmaAllocator, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::firmware::UcCssView;
use crate::forcewake::{ForcewakeDomain, ForcewakeError, ForcewakeGuard};
use crate::gpu::GGTT_OFFSET;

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
/// Xe2 PAT index 0..7 MMIO base (`_PAT_INDEX(0) = 0x4800`, 4 bytes each).
pub const XE2_PAT_INDEX_0: usize = 0x0000_4800;
/// Xe2 Page Table Access PAT register (`_PAT_PTA = 0x4820`).
pub const XE2_PAT_PTA: usize = 0x0000_4820;

/// Xe2 PAT policy: L3 WB, L4 UC, 1-way CPU coherent.
pub const XE2_PAT_WB_COH1: u32 = 0x0E;
/// Xe2 PAT policy: L3 WB, L4 UC, 2-way CPU coherent.
pub const XE2_PAT_WB_COH2: u32 = 0x0F;
/// Xe2 PAT policy: L3 UC, L4 UC, 1-way CPU coherent.
pub const XE2_PAT_UC_COH1: u32 = 0x3E;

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
/// GuC host-to-GuC MMIO interrupt doorbell (`GUC_HOST_INTERRUPT`, write 0 to notify GuC).
pub const GUC_HOST_INTERRUPT: usize = 0x0019_01F0;
/// GuC MMIO HXG mailbox scratch registers (`VF_SW_FLAG(n) = 0x190240 + n * 4`, 4 dwords).
pub const VF_SW_FLAG_0: usize = 0x0019_0240;
/// HXG header bit 31: origin = GuC (`1`) vs host (`0`).
pub const GUC_HXG_ORIGIN_GUC: u32 = 1 << 31;
/// HXG header bits 30:28: message type (`REQUEST=0`, `BUSY=3`, `RETRY=5`, `FAILURE=6`, `SUCCESS=7`).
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
/// GGTT PTE valid/present bit (`XE_PAGE_PRESENT`).
pub const GGTT_PTE_PRESENT: u64 = 1 << 0;

/// Default GGTT virtual offset used for staging GuC firmware (16 MiB, above WOPCM).
const GUC_FW_GGTT_OFFSET: u64 = 0x0100_0000;
/// GGTT virtual offset for minimal GuC log buffer (17 MiB, 16 KiB = 4 pages).
const GUC_LOG_GGTT_OFFSET: u64 = 0x0110_0000;
/// Maximum GuC firmware staging size that fits before `GUC_LOG_GGTT_OFFSET`.
const GUC_FW_MAX_BYTES: usize = (GUC_LOG_GGTT_OFFSET - GUC_FW_GGTT_OFFSET) as usize;
/// GGTT virtual offset for minimal GuC ADS buffer (32 MiB, holds ADS + private_data).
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

/// Minimal GuC ADS layout offsets and default policy values (`xe_guc_ads_populate_minimal`).
const ADS_SCHEDULER_POLICIES_PTR_OFF: usize = 0x1004;
const ADS_GT_SYSTEM_INFO_PTR_OFF: usize = 0x1008;
const ADS_PRIVATE_DATA_PTR_OFF: usize = 0x1094;
const ADS_POLICIES_OFF: usize = 0x2000;
const ADS_POLICIES_DPC_PROMOTE_TIME_OFF: usize = ADS_POLICIES_OFF + 0x40;
const ADS_POLICIES_IS_VALID_OFF: usize = ADS_POLICIES_OFF + 0x44;
const ADS_POLICIES_MAX_NUM_WORK_ITEMS_OFF: usize = ADS_POLICIES_OFF + 0x48;
const ADS_DEFAULT_DPC_PROMOTE_TIME_US: u32 = 500_000;
const ADS_DEFAULT_MAX_NUM_WORK_ITEMS: u32 = 15;
const ADS_SYSINFO_OFF: usize = 0x3000;
const ADS_SYSINFO_MAPPING_TABLE_LEN: usize = 512;
const GUC_MAX_INSTANCES_PER_CLASS: u8 = 32;
const ADS_PRIVATE_OFF: usize = 0x4000;
const ADS_MIN_PRIVATE_DATA_LEN: usize = PAGE_SIZE * 64;

/// `GUC_CTL_LOG_PARAMS` / `GUC_CTL_DEBUG` init flag bits.
const GUC_LOG_VALID: u32 = 1 << 0;
const GUC_LOG_NOTIFY_ON_HALF_FULL: u32 = 1 << 1;
const GUC_LOG_DISABLED: u32 = 1 << 6;

/// Default Forcewake poll budget for GT register transactions.
const FORCEWAKE_POLLS: u32 = 100_000;
/// Number of 32-bit HXG mailbox registers (`VF_SW_FLAG(0..3)`).
const VF_SW_FLAG_COUNT: usize = 4;
/// Minimum BAR0 length required to cover the GuC MMIO HXG mailbox (`0x19_0240..0x19_0250`).
const HXG_MAILBOX_END: usize = VF_SW_FLAG_0 + VF_SW_FLAG_COUNT * 4;
/// Bounded number of `GUC_HXG_TYPE_RETRY` re-transmissions before failing.
const GUC_HXG_MAX_RETRIES: u32 = 8;
/// CPU cache line stride for `clflush` DMA coherency flush.
#[cfg(target_arch = "x86_64")]
const CACHE_LINE_BYTES: usize = 64;

/// Encode a standard Intel masked MMIO register enable (`(bits << 16) | bits`).
pub const fn masked_bit_enable(bits: u32) -> u32 {
    (bits << 16) | bits
}

/// Encode a 64-bit Xe2 GGTT page-table entry mapping a 4 KiB system-memory page.
pub const fn ggtt_sysmem_pte(phys_page: u64) -> u64 {
    (phys_page & !0xFFF) | GGTT_PTE_PRESENT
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

/// Active Battlemage GuC session after firmware upload and authentication.
#[derive(Debug, Clone, Copy)]
pub struct GucSession {
    pub fw_dma_phys: u64,
    pub fw_ggtt_offset: u64,
    pub fw_bytes: usize,
    pub vram_bytes: u64,
    pub status: GucDiagnostics,
}

/// Read raw GuC status and WOPCM registers (caller holds GT Forcewake).
fn read_diagnostics_raw(bar0: &MmioRegion) -> GucDiagnostics {
    let raw_status = bar0.read32(GUC_STATUS);
    let wopcm_size = bar0.read32(GUC_WOPCM_SIZE);
    let wopcm_offset = bar0.read32(DMA_GUC_WOPCM_OFFSET);
    GucDiagnostics::decode(raw_status, wopcm_size, wopcm_offset)
}

/// Read non-destructive GuC status and WOPCM diagnostics from BAR0.
/// Acquires GT Forcewake temporarily via an RAII guard so GT registers do not read back as zero.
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
    let page_mask = (PAGE_SIZE as u64) - 1;
    if (ggtt_offset & page_mask) != 0 || (phys_base & page_mask) != 0 {
        return Err(GucBootError::InvalidGgttRange);
    }
    let pages = byte_len.div_ceil(PAGE_SIZE);
    let span_bytes = (pages as u64)
        .checked_mul(PAGE_SIZE as u64)
        .ok_or(GucBootError::InvalidGgttRange)?;
    phys_base
        .checked_add(span_bytes)
        .ok_or(GucBootError::InvalidGgttRange)?;
    let first_pte_idx =
        usize::try_from(ggtt_offset / PAGE_SIZE as u64).map_err(|_| GucBootError::InvalidGgttRange)?;
    let last_pte_idx = first_pte_idx
        .checked_add(pages)
        .ok_or(GucBootError::InvalidGgttRange)?;
    let pte_bytes = last_pte_idx
        .checked_mul(8)
        .ok_or(GucBootError::InvalidGgttRange)?;
    let last_pte_end = GGTT_OFFSET
        .checked_add(pte_bytes)
        .ok_or(GucBootError::InvalidGgttRange)?;
    if last_pte_end > bar0.len() {
        return Err(GucBootError::Bar0MissingGgtt);
    }

    for i in 0..pages {
        let pte = ggtt_sysmem_pte(phys_base + (i as u64) * (PAGE_SIZE as u64));
        bar0.write64(GGTT_OFFSET + (first_pte_idx + i) * 8, pte);
    }
    // Posting read from MMIO to flush posted PCIe writes to GGTT before starting DMA.
    let _ = bar0.read32(GUC_STATUS);
    Ok(())
}

/// Bring up Intel Battlemage GuC using a locally staged CSS firmware image.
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

    let _ = writeln!(
        log,
        "[guc]  staging bmg GuC v{}.{}.{} ({} bytes ucode, {} bytes RSA sig)",
        fw.sw_major, fw.sw_minor, fw.sw_patch, fw.ucode_size, fw.rsa_bytes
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

    // Populate minimal pre-hwconfig GuC Additional Data Struct (ADS) in `ads_buf`
    // (mirrors Linux drm/xe `xe_guc_ads_populate_minimal`):
    //   +0x0000: struct guc_ads (reg_state_list[16][32] = 0x1000B, then GGTT pointers)
    //   +0x2000: struct guc_policies (dpc_promote_time=500000, is_valid=1, max_num_wi=15)
    //   +0x3000: struct guc_gt_system_info (mapping_table[16][32] = 32 invalid sentinel)
    //   +0x4000: zeroed GuC private_data region (sized from CSS `private_data_size`)
    {
        let ads_slice = ads_buf.as_mut_slice();
        let wr32 = |buf: &mut [u8], off: usize, val: u32| {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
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
            ADS_POLICIES_DPC_PROMOTE_TIME_OFF,
            ADS_DEFAULT_DPC_PROMOTE_TIME_US,
        );
        wr32(ads_slice, ADS_POLICIES_IS_VALID_OFF, 1);
        wr32(
            ads_slice,
            ADS_POLICIES_MAX_NUM_WORK_ITEMS_OFF,
            ADS_DEFAULT_MAX_NUM_WORK_ITEMS,
        );
        ads_slice[ADS_SYSINFO_OFF..ADS_SYSINFO_OFF + ADS_SYSINFO_MAPPING_TABLE_LEN]
            .fill(GUC_MAX_INSTANCES_PER_CLASS);
    }

    // Flush CPU caches for all DMA buffers so non-snooped PCIe reads see fresh bytes,
    // and program Xe2 PAT[0..4] + PAT_PTA with CPU-coherent UC/WB policies.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        for (base, len) in [
            (fw_buf.ptr(), fw_buf.len()),
            (log_buf.ptr(), log_buf.len()),
            (ads_buf.ptr(), ads_buf.len()),
        ] {
            let mut off = 0usize;
            while off < len {
                core::arch::asm!(
                    "clflush [{}]",
                    in(reg) base.add(off),
                    options(nostack, preserves_flags),
                );
                off += CACHE_LINE_BYTES;
            }
        }
        core::arch::asm!("mfence", options(nostack, preserves_flags));
    }
    // Xe2 PAT entries (L3/L4 policy + coherency so GPU snoops CPU caches).
    for (idx, val) in [
        (0usize, XE2_PAT_WB_COH1),
        (1, XE2_PAT_WB_COH1),
        (2, XE2_PAT_WB_COH2),
        (3, XE2_PAT_UC_COH1),
    ] {
        bar0.write32(XE2_PAT_INDEX_0 + idx * 4, val);
    }
    bar0.write32(XE2_PAT_PTA, XE2_PAT_UC_COH1);

    // Map firmware (CSS header + uCode + RSA-3072), log buffer, and minimal ADS into GGTT.
    ggtt_map_sysmem(bar0, GUC_FW_GGTT_OFFSET, fw_buf.phys(), fw_buf.len())?;
    ggtt_map_sysmem(bar0, GUC_LOG_GGTT_OFFSET, log_buf.phys(), log_buf.len())?;
    ggtt_map_sysmem(bar0, GUC_ADS_GGTT_OFFSET, ads_buf.phys(), ads_buf.len())?;

    // Write pre-hwconfig GuC init params into SOFT_SCRATCH(0..15) (xe `guc_init_params`).
    let log_params =
        GUC_LOG_VALID | GUC_LOG_NOTIFY_ON_HALF_FULL | ((GUC_LOG_GGTT_OFFSET as u32) & !0xFFF);
    let debug_params = GUC_LOG_DISABLED;
    let ads_params = ((GUC_ADS_GGTT_OFFSET >> 12) as u32) << 1;
    let devid_params = (device_id as u32) << 16;
    let params: [u32; 14] = [
        log_params,   // GUC_CTL_LOG_PARAMS (0)
        0,            // GUC_CTL_WA (1)
        0,            // GUC_CTL_FEATURE (2)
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

    // Program GUC_SHIM_CONTROL and GT_PM_CONFIG before starting GuC DMA (xe `guc_prepare_xfer`).
    bar0.write32(GUC_SHIM_CONTROL, GUC_SHIM_CONTROL_XE2);
    bar0.write32(GT_PM_CONFIG, GT_DOORBELL_ENABLE);

    // Transfer RSA signature: for RSA-3072 (>256B, Xe2/BMG), write its GGTT address to
    // UOS_RSA_SCRATCH_0; for legacy RSA-2048 (<=256B), copy dwords into UOS_RSA_SCRATCH[0..64].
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
    // Clear UOS_MOVE bit once DMA completes (masked disable).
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
    /// BAR0 is too small to cover the GuC MMIO HXG mailbox registers.
    Bar0TooSmall,
    /// Failed to acquire GT Forcewake before accessing the mailbox.
    Forcewake(ForcewakeError),
    /// Request header had `GUC_HXG_ORIGIN_GUC` set (host requests must have origin = 0).
    InvalidRequest(u32),
    /// GuC did not set `ORIGIN_GUC` before `max_polls` expired.
    Timeout(u32),
    /// GuC returned `RESPONSE_RETRY` more times than the bounded retry limit.
    RetryExhausted(u32),
    /// GuC returned `RESPONSE_FAILURE` (`error` = bits 15:0, `hint` = bits 27:16).
    Failure { header: u32, error: u16, hint: u16 },
    /// GuC returned an unexpected HXG response type.
    UnexpectedHeader(u32),
}

/// Perform a synchronous Host-to-GuC MMIO HXG mailbox RPC (`xe_guc_mmio_send_recv`).
///
/// Acquires GT Forcewake via an RAII guard, writes `req[0..4]` into `VF_SW_FLAG(0..3)`
/// (`0x190240..0x19024C`), issues a posting read of `VF_SW_FLAG(3)`, rings
/// `GUC_HOST_INTERRUPT` (`0x1901F0`), and polls `VF_SW_FLAG(0)` until `ORIGIN_GUC` is set
/// and the message completes (re-sending up to a bounded retry count on `RESPONSE_RETRY`).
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
    // HXG `RESPONSE_SUCCESS` returns `data0` in bits 27:0 (byte size of hwconfig table).
    Ok(resp[0] & 0x0FFF_FFFF)
}

/// Write, fence, read back, and verify `qwords` 64-bit words in GPU BAR2 (`LMEMBAR`) VRAM.
///
/// Returns an FNV-1a 64-bit checksum on success, the failing qword index on data mismatch,
/// or `Err(u64::MAX)` if any address, alignment, or range argument is invalid.
///
/// # Safety
/// - `bar2_addr` and `offset` must be 8-byte aligned and `bar2_addr` must be non-zero.
/// - `[bar2_addr + offset, bar2_addr + offset + qwords * 8)` must be mapped, writable,
///   host-accessible memory (e.g. identity-mapped GPU VRAM inside BAR2 `LMEMBAR`) with no
///   aliasing Rust references or concurrent writers.
/// - Writing test patterns to that range must not corrupt live firmware, display scanout,
///   or other active GPU state.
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

        // ukernel=0xF0 (READY), bootrom=0x76 (JUMP_PASSED), auth=2 (GOOD)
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
    fn vram_selftest_rejects_invalid_args_and_verifies_aligned_buffer() {
        let mut buf = [0u64; 16];
        let base = buf.as_mut_ptr() as u64;
        let size = core::mem::size_of_val(&buf) as u64;

        // Invalid alignment, null base, overflow, out of bounds -> Err(u64::MAX)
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

        // Valid aligned sub-range succeeds.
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

        // GGTT rejects unaligned addresses, arithmetic overflow, and short BAR0.
        assert_eq!(
            ggtt_map_sysmem(&bar0_small, 0x1004, 0x2000, PAGE_SIZE),
            Err(GucBootError::InvalidGgttRange)
        );
        assert_eq!(
            ggtt_map_sysmem(&bar0_small, 0x1000, 0x2004, PAGE_SIZE),
            Err(GucBootError::InvalidGgttRange)
        );
        assert_eq!(
            ggtt_map_sysmem(&bar0_small, 0x1000, !0xFFFu64, PAGE_SIZE),
            Err(GucBootError::InvalidGgttRange)
        );
        assert_eq!(
            ggtt_map_sysmem(&bar0_small, !0xFFFu64, 0x2000, PAGE_SIZE),
            Err(GucBootError::Bar0MissingGgtt)
        );
        assert_eq!(
            ggtt_map_sysmem(&bar0_small, GUC_FW_GGTT_OFFSET, 0x2000, PAGE_SIZE),
            Err(GucBootError::Bar0MissingGgtt)
        );
    }
}
