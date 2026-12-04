//! Clean-room Intel Battlemage (Xe2-HPG) GGTT, GuC WOPCM, DMA upload, and CTB ring scaffold.
//!
//! Register offsets and DMA transfer flags follow Intel's MIT-licensed Linux `drm/xe`
//! (`xe_guc_regs.h`, `xe_uc_fw.c`, `xe_ggtt.c`).

use core::fmt::Write;

use chaos_dma::{DmaAllocator, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::firmware::UcCssView;
use crate::forcewake::{self, ForcewakeDomain, ForcewakeError};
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
/// `GT_PM_CONFIG` bit 0: enable GuC doorbell interrupts.
pub const GT_DOORBELL_ENABLE: u32 = 1 << 0;
/// `GUC_SHIM_CONTROL` flags for Xe2 (Battlemage): read caches + MIA clock gating + UC MOCS index 3.
pub const GUC_SHIM_CONTROL_XE2: u32 =
    (1 << 1) | (1 << 9) | (1 << 10) | (1 << 15) | (3 << 24);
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
/// GGTT virtual offset for minimal GuC ADS buffer (32 MiB, holds ADS + private_data).
const GUC_ADS_GGTT_OFFSET: u64 = 0x0200_0000;
/// Default 2 MiB WOPCM partition if unlocked.
const DEFAULT_GUC_WOPCM_SIZE: u32 = 2 * 1024 * 1024;
const DEFAULT_GUC_WOPCM_OFFSET: u32 = 0x0008_0000;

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

/// GuC Command Transport Buffer (CTB) descriptor header (`guc_ct_buffer_desc`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct CtbDesc {
    pub head: u32,
    pub tail: u32,
    pub status: u32,
    pub _reserved: [u32; 13],
}

impl CtbDesc {
    pub const ZERO: Self = Self {
        head: 0,
        tail: 0,
        status: 0,
        _reserved: [0; 13],
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GucBootError {
    Forcewake(ForcewakeError),
    Dma(DmaError),
    Bar0MissingGgtt,
    DmaTimeout,
    ReadyTimeout(GucDiagnostics),
}

/// Active Battlemage GuC session after firmware upload and authentication.
#[derive(Debug, Clone, Copy)]
pub struct GucSession {
    pub fw_dma_phys: u64,
    pub fw_ggtt_offset: u64,
    pub fw_bytes: usize,
    pub ctb_h2g_phys: u64,
    pub ctb_g2h_phys: u64,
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
/// Acquires GT Forcewake temporarily so GT registers do not read back as zero.
pub fn read_diagnostics(bar0: &MmioRegion) -> GucDiagnostics {
    let fw_ok = forcewake::acquire(bar0, ForcewakeDomain::Gt, 100_000).is_ok();
    let diag = read_diagnostics_raw(bar0);
    if fw_ok {
        let _ = forcewake::release(bar0, ForcewakeDomain::Gt, 100_000);
    }
    diag
}

/// Map a contiguous physical system-memory buffer into the 8 MiB GGTT aperture in BAR0.
fn ggtt_map_sysmem(
    bar0: &MmioRegion,
    ggtt_offset: u64,
    phys_base: u64,
    byte_len: usize,
) -> Result<(), GucBootError> {
    let pages = byte_len.div_ceil(PAGE_SIZE);
    let first_pte_idx = (ggtt_offset as usize) / PAGE_SIZE;
    let last_pte_end = GGTT_OFFSET + (first_pte_idx + pages) * 8;
    if last_pte_end > bar0.len() {
        return Err(GucBootError::Bar0MissingGgtt);
    }
    for i in 0..pages {
        let pte = ggtt_sysmem_pte(phys_base + (i * PAGE_SIZE) as u64);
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
    forcewake::acquire(bar0, ForcewakeDomain::Gt, 100_000).map_err(GucBootError::Forcewake)?;

    let _ = writeln!(
        log,
        "[guc]  staging bmg GuC v{}.{}.{} ({} bytes ucode, {} bytes RSA sig)",
        fw.sw_major,
        fw.sw_minor,
        fw.sw_patch,
        fw.ucode_size,
        fw.rsa_bytes
    );

    let fw_buf = dma
        .alloc_copy(fw.raw, PAGE_SIZE)
        .map_err(GucBootError::Dma)?;
    let ctb_h2g = dma
        .alloc_zeroed(PAGE_SIZE * 2, PAGE_SIZE)
        .map_err(GucBootError::Dma)?;
    let ctb_g2h = dma
        .alloc_zeroed(PAGE_SIZE * 2, PAGE_SIZE)
        .map_err(GucBootError::Dma)?;
    let log_buf = dma
        .alloc_zeroed(PAGE_SIZE * 4, PAGE_SIZE)
        .map_err(GucBootError::Dma)?;
    const ADS_POLICIES_OFF: usize = 0x2000;
    const ADS_SYSINFO_OFF: usize = 0x3000;
    const ADS_PRIVATE_OFF: usize = 0x4000;
    let private_data_len = fw.private_data_size.max(PAGE_SIZE * 64);
    let ads_total_len = (ADS_PRIVATE_OFF + private_data_len).next_multiple_of(PAGE_SIZE);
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
        wr32(ads_slice, 0x1004, base + ADS_POLICIES_OFF as u32); // ads.scheduler_policies
        wr32(ads_slice, 0x1008, base + ADS_SYSINFO_OFF as u32); // ads.gt_system_info
        wr32(ads_slice, 0x1094, base + ADS_PRIVATE_OFF as u32); // ads.private_data
        wr32(ads_slice, ADS_POLICIES_OFF + 0x40, 500_000); // policies.dpc_promote_time
        wr32(ads_slice, ADS_POLICIES_OFF + 0x44, 1); // policies.is_valid
        wr32(ads_slice, ADS_POLICIES_OFF + 0x48, 15); // policies.max_num_work_items
        ads_slice[ADS_SYSINFO_OFF..ADS_SYSINFO_OFF + 512].fill(32); // GUC_MAX_INSTANCES_PER_CLASS
    }

    // Flush CPU caches for all DMA buffers so non-snooped PCIe reads see fresh bytes,
    // and program Xe2 PAT[0..4] + PAT_PTA with 1-way CPU-coherent UC/WB policies.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        for (base, len) in [
            (fw_buf.phys, fw.raw.len()),
            (log_buf.phys, PAGE_SIZE * 4),
            (ads_buf.phys, ads_total_len),
        ] {
            let mut off = 0usize;
            while off < len {
                core::arch::asm!("clflush [{}]", in(reg) (base as usize + off), options(nostack, preserves_flags));
                off += 64;
            }
        }
        core::arch::asm!("mfence", options(nostack, preserves_flags));
    }
    // Xe2 PAT entries (L3/L4 policy + Coh=2 1-way coherent so GPU snoops CPU caches).
    bar0.write32(XE2_PAT_INDEX_0 + 0 * 4, 0x0E); // PAT[0]: L3 WB, L4 UC, 1-way coherent
    bar0.write32(XE2_PAT_INDEX_0 + 1 * 4, 0x0E); // PAT[1]: L3 WB, L4 UC, 1-way coherent
    bar0.write32(XE2_PAT_INDEX_0 + 2 * 4, 0x0F); // PAT[2]: L3 WB, L4 UC, 2-way coherent
    bar0.write32(XE2_PAT_INDEX_0 + 3 * 4, 0x3E); // PAT[3]: L3 UC, L4 UC, 1-way coherent
    bar0.write32(XE2_PAT_PTA, 0x3E); // PTA: L3 UC, L4 UC, 1-way coherent

    // Map firmware (CSS header + uCode + RSA-3072), log buffer, and minimal ADS into GGTT.
    ggtt_map_sysmem(bar0, GUC_FW_GGTT_OFFSET, fw_buf.phys, fw.raw.len())?;
    ggtt_map_sysmem(bar0, GUC_LOG_GGTT_OFFSET, log_buf.phys, PAGE_SIZE * 4)?;
    ggtt_map_sysmem(bar0, GUC_ADS_GGTT_OFFSET, ads_buf.phys, ads_total_len)?;

    // Write pre-hwconfig GuC init params into SOFT_SCRATCH(0..15) (xe `guc_init_params`).
    let log_params = (1u32 << 0) | (1u32 << 1) | ((GUC_LOG_GGTT_OFFSET as u32) & !0xFFF);
    let debug_params = 1u32 << 6; // GUC_LOG_DISABLED
    let ads_params = ((GUC_ADS_GGTT_OFFSET >> 12) as u32) << 1;
    let devid_params = (device_id as u32) << 16;
    let params: [u32; 14] = [
        log_params,   // GUC_CTL_LOG_PARAMS (0)
        0,            // GUC_CTL_WA (1)
        0,            // GUC_CTL_FEATURE (2)
        debug_params, // GUC_CTL_DEBUG (3)
        ads_params,   // GUC_CTL_ADS (4)
        devid_params, // GUC_CTL_DEVID (5)
        0, 0, 0, 0, 0, 0, 0, 0,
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

    // Program WOPCM partition only if not already locked by firmware/BIOS.
    if (bar0.read32(GUC_WOPCM_SIZE) & 1) == 0 {
        bar0.write32(GUC_WOPCM_SIZE, DEFAULT_GUC_WOPCM_SIZE | 1);
    }
    if (bar0.read32(DMA_GUC_WOPCM_OFFSET) & 1) == 0 {
        bar0.write32(DMA_GUC_WOPCM_OFFSET, DEFAULT_GUC_WOPCM_OFFSET | 1);
    }

    // Program GuC DMA source (GGTT) -> destination (WOPCM @ 0x2000) and copy CSS header + uCode.
    let dma_copy_len = fw.header_bytes.saturating_add(fw.ucode_size) as u32;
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
        let _ = forcewake::release(bar0, ForcewakeDomain::Gt, 10_000);
        return Err(GucBootError::DmaTimeout);
    }

    let mut last_diag = read_diagnostics_raw(bar0);
    for _ in 0..max_polls {
        last_diag = read_diagnostics_raw(bar0);
        if last_diag.is_ready() {
            let _ = writeln!(
                log,
                "[guc]  GuC READY (status={:#010x}, auth={}, ctb_h2g={:#018x}, ctb_g2h={:#018x})",
                last_diag.raw_status, last_diag.authenticated, ctb_h2g.phys, ctb_g2h.phys
            );
            return Ok(GucSession {
                fw_dma_phys: fw_buf.phys,
                fw_ggtt_offset: GUC_FW_GGTT_OFFSET,
                fw_bytes: fw.raw.len(),
                ctb_h2g_phys: ctb_h2g.phys,
                ctb_g2h_phys: ctb_g2h.phys,
                vram_bytes,
                status: last_diag,
            });
        }
        if last_diag.is_fatal() {
            break;
        }
        core::hint::spin_loop();
    }

    let _ = forcewake::release(bar0, ForcewakeDomain::Gt, 10_000);
    Err(GucBootError::ReadyTimeout(last_diag))
}

/// Errors returned by synchronous GuC MMIO HXG mailbox RPC (`mmio_send_recv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GucHxgError {
    /// GuC did not set `ORIGIN_GUC` before `max_polls` expired.
    Timeout(u32),
    /// GuC returned `RESPONSE_FAILURE` (`error` = bits 15:0, `hint` = bits 27:16).
    Failure { header: u32, error: u16, hint: u16 },
    /// GuC returned an unexpected HXG response type.
    UnexpectedHeader(u32),
}

/// Perform a synchronous Host-to-GuC MMIO HXG mailbox RPC (`xe_guc_mmio_send_recv`).
///
/// Writes `req[0..4]` into `VF_SW_FLAG(0..3)` (`0x190240..0x19024C`), issues a posting
/// read of `VF_SW_FLAG(3)`, rings `GUC_HOST_INTERRUPT` (`0x1901F0`), and polls
/// `VF_SW_FLAG(0)` until `ORIGIN_GUC` is set and the message is no longer `BUSY`.
pub fn mmio_send_recv(
    bar0: &MmioRegion,
    req: &[u32; 4],
    max_polls: u32,
) -> Result<[u32; 4], GucHxgError> {
    for (i, &w) in req.iter().enumerate() {
        bar0.write32(VF_SW_FLAG_0 + i * 4, w);
    }
    let _ = bar0.read32(VF_SW_FLAG_0 + 3 * 4);
    bar0.write32(GUC_HOST_INTERRUPT, 0);

    let mut last = 0u32;
    for _ in 0..max_polls {
        let hdr = bar0.read32(VF_SW_FLAG_0);
        last = hdr;
        if (hdr & GUC_HXG_ORIGIN_GUC) != 0 {
            let ty = (hdr & GUC_HXG_TYPE_MASK) >> GUC_HXG_TYPE_SHIFT;
            if ty == GUC_HXG_TYPE_BUSY {
                core::hint::spin_loop();
                continue;
            }
            if ty == GUC_HXG_TYPE_SUCCESS {
                return Ok([
                    hdr,
                    bar0.read32(VF_SW_FLAG_0 + 4),
                    bar0.read32(VF_SW_FLAG_0 + 8),
                    bar0.read32(VF_SW_FLAG_0 + 12),
                ]);
            }
            if ty == GUC_HXG_TYPE_FAILURE {
                return Err(GucHxgError::Failure {
                    header: hdr,
                    error: (hdr & 0xFFFF) as u16,
                    hint: ((hdr >> 16) & 0x0FFF) as u16,
                });
            }
            return Err(GucHxgError::UnexpectedHeader(hdr));
        }
        core::hint::spin_loop();
    }
    Err(GucHxgError::Timeout(last))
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
/// Returns an FNV-1a 64-bit checksum on success, or the failing qword index on mismatch.
///
/// # Safety
/// `bar2_addr + offset .. bar2_addr + offset + qwords * 8` must be identity-mapped
/// host-accessible GPU VRAM inside BAR2 (`LMEMBAR`).
pub unsafe fn vram_selftest(
    bar2_addr: u64,
    bar2_size: u64,
    offset: u64,
    qwords: usize,
) -> Result<u64, u64> {
    let bytes = (qwords as u64).saturating_mul(8);
    if bar2_addr == 0 || offset.saturating_add(bytes) > bar2_size {
        return Err(u64::MAX);
    }
    let base = (bar2_addr + offset) as *mut u64;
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

    #[test]
    fn decode_guc_status_ready_dma_ctrl_and_ggtt_pte() {
        assert_eq!(core::mem::size_of::<CtbDesc>(), 64);
        assert_eq!(core::mem::align_of::<CtbDesc>(), 64);
        assert_eq!(DMA_CTRL_UOS_START, 0x0011_0011);
        assert_eq!(DMA_ADDRESS_SPACE_WOPCM, 0x0007_0000);
        assert_eq!(ggtt_sysmem_pte(0x0178_1000), 0x0178_1001);

        // ukernel=0xF0 (READY), bootrom=0x76 (JUMP_PASSED), auth=2 (GOOD)
        let raw = (2u32 << 30) | (0xF0u32 << 8) | (0x76u32 << 1);
        let d = GucDiagnostics::decode(
            raw,
            DEFAULT_GUC_WOPCM_SIZE | 1,
            DEFAULT_GUC_WOPCM_OFFSET | 1,
        );
        assert!(d.is_ready());
        assert!(d.authenticated);
        assert!(!d.is_fatal());
        assert_eq!(d.bootrom_status, 0x76);
        assert_eq!(d.ukernel_status, GS_UKERNEL_READY);
    }
}
