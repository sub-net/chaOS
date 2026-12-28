//! Shared NVIDIA GSP-RM BAR0 register offsets, WPR2 metadata, FMC boot parameters,
//! LIBOS init arguments, MCTP/NVDM message headers, and boot error types.

use core::mem::size_of;

use chaos_dma::DmaError;

use crate::sequencer::SequencerError;

/// GSP BAR0 Falcon, RISC-V, queue, and mailbox registers (`dev_gsp.h`, `dev_falcon_v4.h`).
pub const NV_PGSP_FALCON_MAILBOX0: usize = 0x0011_0040;
pub const NV_PGSP_FALCON_MAILBOX1: usize = 0x0011_0044;
pub const NV_PGSP_FALCON_OS: usize = 0x0011_0080;
pub const NV_PGSP_FALCON_HWCFG2: usize = 0x0011_00F4;
pub const NV_PGSP_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_MASK: u32 = 1 << 13;
pub const NV_PGSP_FALCON_CPUCTL: usize = 0x0011_0100;
pub const NV_PGSP_FALCON_DMACTL: usize = 0x0011_010C;
pub const NV_PGSP_FALCON_CPUCTL_ALIAS: usize = 0x0011_0130;
pub const NV_PGSP_FALCON_ENGINE: usize = 0x0011_03C0;
pub const NV_PGSP_FBIF_CTL: usize = 0x0011_0624;
pub const NV_PGSP_QUEUE_HEAD_0: usize = 0x0011_0C00;
pub const NV_PGSP_QUEUE_TAIL_0: usize = 0x0011_0C04;
pub const NV_PGSP_MSGQ_HEAD_0: usize = 0x0011_0C80;
pub const NV_PGSP_MSGQ_TAIL_0: usize = 0x0011_0C84;

/// GSP RISC-V Boot-from-ROM (BCR) & CPUCTL registers (`0x0011_1000` base).
pub const NV_PRISCV_RISCV_CPUCTL: usize = 0x0011_1388;
pub const NV_PRISCV_RISCV_BR_RETCODE: usize = 0x0011_165C;
pub const NV_PRISCV_RISCV_BCR_CTRL: usize = 0x0011_1668;
pub const NV_PRISCV_RISCV_BCR_DMACFG: usize = 0x0011_166C;

/// `NV_PRISCV_RISCV_BCR_CTRL` value (VALID=1 | CORE_SELECT=RISCV | BRFETCH=1).
pub const RISCV_BCR_CTRL_RISCV_BRFETCH: u32 = 0x0000_0111;

/// GA102 SEC2 Falcon registers (`0x0084_0000` base) used by SEC2 reloader on `CORE_RESUME`.
pub const NV_PSEC_FALCON_MAILBOX0: usize = 0x0084_0040;
pub const NV_PSEC_FALCON_CPUCTL: usize = 0x0084_0100;
pub const NV_PSEC_FALCON_CPUCTL_ALIAS: usize = 0x0084_0130;

/// `NV_PGC6_BSI_SECURE_SCRATCH_14` bit 26 (`_kgspIsReloadCompleted`).
pub const NV_PGC6_BSI_SECURE_SCRATCH_14: usize = 0x0011_80F8;
pub const NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE: u32 = 1 << 26;

/// `NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO/HI` (`dev_fbhub.h`).
pub const NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO: usize = 0x008A_1D58;
pub const NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI: usize = 0x008A_1D5C;

/// MCTP / NVDM protocol constants (`mctp_format.h`, `nvdm_format.h`).
pub const MCTP_VERSION_1_0: u32 = 0x1;
pub const MCTP_MSG_TYPE_VENDOR_PCI: u32 = 0x7E;
pub const MCTP_VENDOR_ID_NVIDIA: u32 = 0x10DE;
pub const NVDM_TYPE_COT: u8 = 0x14;
pub const NVDM_TYPE_FSP_RESPONSE: u8 = 0x15;
pub const NVDM_TYPE_RM_RPC: u8 = 0x25;
pub const NVDM_TYPE_GMCAPI: u8 = 0x26;

/// Construct MCTP transport header (DWORD 0).
#[inline]
pub const fn mctp_transport_header(som: bool, eom: bool, seid: u8, deid: u8, seq: u8) -> u32 {
    (MCTP_VERSION_1_0 & 0xF)
        | ((deid as u32) << 8)
        | ((seid as u32) << 16)
        | (((seq as u32) & 0x3) << 28)
        | ((eom as u32) << 30)
        | ((som as u32) << 31)
}

/// Construct NVDM over MCTP message header (DWORD 1).
#[inline]
pub const fn mctp_nvdm_header(nvdm_type: u8) -> u32 {
    (MCTP_MSG_TYPE_VENDOR_PCI & 0x7F)
        | (MCTP_VENDOR_ID_NVIDIA << 8)
        | ((nvdm_type as u32) << 24)
}

/// Magic constants from NVIDIA headers.
pub const GSP_FMC_BOOT_PARAMS_MAGIC: u32 =
    ((b' ' as u32) << 24) | ((b'C' as u32) << 16) | ((b'M' as u32) << 8) | (b'F' as u32);
pub const GSP_ARGUMENTS_MAGIC: u32 =
    ((b' ' as u32) << 24) | ((b'P' as u32) << 16) | ((b'S' as u32) << 8) | (b'G' as u32);
pub const GSP_FW_WPR_META_MAGIC: u64 = 0xDC3A_AE21_371A_60B3;
pub const GSP_FW_WPR_META_REVISION: u64 = 1;
pub const GSP_FW_WPR_META_VERIFIED: u64 = 0xA0A0_A0A0_A0A0_A0A0;

/// `GSP_DMA_TARGET` aperture enum (`gspifpub.h`).
pub const GSP_DMA_TARGET_LOCAL_FB: u32 = 0;
pub const GSP_DMA_TARGET_COHERENT_SYSTEM: u32 = 1;

/// `LibosMemoryRegionKind` & `LibosMemoryRegionLoc` (`libos_init_args.h`).
pub const LIBOS_MEM_KIND_NONE: u8 = 0;
pub const LIBOS_MEM_KIND_CONTIGUOUS: u8 = 1;
pub const LIBOS_MEM_KIND_RADIX3: u8 = 2;
pub const LIBOS_MEM_LOC_SYSMEM: u8 = 1;

/// `memmgrGetFBEndReserveSizeEstimate_GB100` (2 MiB + 128 KiB).
pub const GB202_FB_END_RESERVE: u64 = 0x0022_0000;
/// R620 `kgspGetNonWprHeapSize` on GB202 (`0x0136_0000`).
pub const GB202_NON_WPR_HEAP_SIZE: u64 = 0x0136_0000;
/// R620 `kpmuReservedMemorySizeGet` on GB202 (`9 MiB`).
pub const GB202_PMU_RESERVED_SIZE: u32 = 0x0090_0000;
pub const GB202_VGA_WORKSPACE_SIZE: u64 = 0x0002_0000;

/// Pack an up-to-8-byte ASCII tag into LIBOS `id8` format (`_kgspGenerateInitArgId`),
/// stopping at NUL so 7-byte `"LOGINIT"` encodes as `0x004C_4F47_494E_4954`.
pub const fn libos_id8(tag: &[u8]) -> u64 {
    let mut out = 0u64;
    let mut i = 0;
    while i < 8 && i < tag.len() {
        let b = tag[i];
        if b == 0 {
            break;
        }
        out = (out << 8) | (b as u64);
        i += 1;
    }
    out
}

/// Compute GB202 WPR2 heap size matching R620 OpenRM (`gsp_fw_heap.h`, `_kgspCalculateFwHeapSize`):
/// yields `179 MiB` (`0x0B30_0000`) for 32 GiB RTX 5090 and `185 MiB` (`0x0B90_0000`) for 96 GiB RTX PRO 6000.
pub const fn calculate_gb202_wpr_heap_size(fb_size: u64) -> u64 {
    const MAX_HEAP: u64 = 280 << 20;
    const OS_CARVEOUT: u64 = 7 << 20;
    const BASE_RM_GH100: u64 = 18 << 20;
    const CLIENT_ALLOC: u64 = 96 << 20;
    const UCODE_RECLAIM_GA10X: u64 = 55 << 20;
    let fb_gb = fb_size.saturating_add(0x3FFF_FFFF) >> 30;
    let fb_scale = (fb_gb.saturating_mul(96 << 10).saturating_add(0xF_FFFF)) & !0xF_FFFF;
    let raw = OS_CARVEOUT
        .saturating_add(BASE_RM_GH100)
        .saturating_add(CLIENT_ALLOC)
        .saturating_add(UCODE_RECLAIM_GA10X)
        .saturating_add(fb_scale);
    if raw > MAX_HEAP { MAX_HEAP } else { raw }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspFmcInitParams {
    pub regkeys: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspAcrBootGspRmParams {
    pub target: u32,
    pub gsp_rm_desc_size: u32,
    pub gsp_rm_desc_offset: u64,
    pub wpr_carveout_offset: u64,
    pub wpr_carveout_size: u32,
    pub is_gsp_rm_boot: u8,
    pub inst_in_sys_mode: u8,
    pub icu_enabled: u8,
    pub scrub_cbc_sr: u8,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspRmParams {
    pub target: u32,
    pub reserved: u32,
    pub boot_args_offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspSpdmParams {
    pub target: u32,
    pub payload_buffer_size: u32,
    pub payload_buffer_offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspRmMemParams {
    pub flush_sysmem_addr_lo: u32,
    pub flush_sysmem_addr_hi: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspTdispParams {
    pub tdisp_enabled: u8,
    pub _pad: [u8; 7],
}

/// Exact 256-byte R620 `GSP_FMC_BOOT_PARAMS` (`gspifpub.h` on GB20x).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspFmcBootParams {
    pub magic: u32,
    pub size: u16,
    pub reserved0: u16,
    pub reserved1: [u64; 3],
    pub init_params: GspFmcInitParams,
    pub reserved2: [u64; 3],
    pub boot_gsp_rm_params: GspAcrBootGspRmParams,
    pub reserved3: [u64; 3],
    pub gsp_rm_params: GspRmParams,
    pub reserved4: [u64; 2],
    pub gsp_spdm_params: GspSpdmParams,
    pub reserved5: [u64; 2],
    pub gsp_rm_mem_params: GspRmMemParams,
    pub reserved6: [u64; 6],
    pub gsp_tdisp_params: GspTdispParams,
}

/// Exact 256-byte `GspFwWprMeta` (`gsp_fw_wpr_meta.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspFwWprMeta {
    pub magic: u64,
    pub revision: u64,
    pub sysmem_addr_of_radix3_elf: u64,
    pub size_of_radix3_elf: u64,
    pub sysmem_addr_of_bootloader: u64,
    pub size_of_bootloader: u64,
    pub bootloader_code_offset: u64,
    pub bootloader_data_offset: u64,
    pub bootloader_manifest_offset: u64,
    pub sysmem_addr_of_signature: u64,
    pub size_of_signature: u64,
    pub gsp_fw_rsvd_start: u64,
    pub non_wpr_heap_offset: u64,
    pub non_wpr_heap_size: u64,
    pub gsp_fw_wpr_start: u64,
    pub gsp_fw_heap_offset: u64,
    pub gsp_fw_heap_size: u64,
    pub gsp_fw_offset: u64,
    pub boot_bin_offset: u64,
    pub frts_offset: u64,
    pub frts_size: u64,
    pub gsp_fw_wpr_end: u64,
    pub fb_size: u64,
    pub vga_workspace_offset: u64,
    pub vga_workspace_size: u64,
    pub boot_count: u64,
    pub partition_rpc_addr: u64,
    pub partition_rpc_request_offset: u16,
    pub partition_rpc_reply_offset: u16,
    pub elf_code_offset: u32,
    pub elf_data_offset: u32,
    pub elf_code_size: u32,
    pub elf_data_size: u32,
    pub ls_ucode_version: u32,
    pub gsp_fw_heap_vf_partition_count: u8,
    pub flags: u8,
    pub paging_config: u16,
    pub pmu_reserved_size: u32,
    pub verified: u64,
}

impl GspFwWprMeta {
    /// Populate the CrashCat sysmem queue fields (`+0xC0` phys, `+0xC8` size) which alias
    /// `elfDataOffset`, `elfCodeSize`, and `elfDataSize` in the GH100+/GB202 union (`gsp_fw_wpr_meta.h`).
    pub fn set_crashcat_queue(&mut self, phys: u64, size: u32) {
        self.elf_data_offset = phys as u32;
        self.elf_code_size = (phys >> 32) as u32;
        self.elf_data_size = size;
    }
}

/// `LibosMemoryRegionInitArgument` (`libos_init_args.h`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LibosMemoryRegionInitArgument {
    pub id8: u64,
    pub pa: u64,
    pub size: u64,
    pub kind: u8,
    pub loc: u8,
    pub _pad: [u8; 6],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MessageQueueInitArguments {
    pub flags: u64,
    pub shared_mem_phys_addr: u64,
    pub cmd_queue_offset: u64,
    pub stat_queue_offset: u64,
    pub queue_element_hdr_size: u32,
    pub queue_element_size_min: u32,
    pub queue_element_size_max: u32,
    pub queue_header_align: u32,
    pub queue_element_align: u32,
    pub page_table_entry_count: u32,
    pub reserved: [u8; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspSrInitArguments {
    pub old_level: u32,
    pub flags: u32,
    pub reserved: [u8; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PaSize {
    pub pa: u64,
    pub size: u64,
}

/// `GSP_ARGUMENTS_CACHED` (`gsp_init_args.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspArgumentsCached {
    pub magic: u32,
    pub size: u16,
    pub reserved: [u8; 2],
    pub flags: u64,
    pub message_queue_init_arguments: MessageQueueInitArguments,
    pub sr_init_arguments: GspSrInitArguments,
    pub reserved2: [u8; 4],
    pub gpu_instance: u32,
    pub profiler_args: PaSize,
    pub sysmem_heap_args: PaSize,
    pub rm_state_monitor_buffer_args: PaSize,
    pub bindata_args: PaSize,
    pub vbios_override_args: PaSize,
    pub ctxsw_dump_args: PaSize,
}

impl GspArgumentsCached {
    /// Wire size of `GSP_ARGUMENTS_CACHED` for a GSP firmware major version.
    ///
    /// `620.x` appends `ctxswDumpArgs` (16 bytes); `615.x` ends at `vbiosOverrideArgs`.
    /// The GSP-RM firmware validates `size`, so a 615 ELF rejects the 620-sized struct.
    pub const fn wire_size(fw_version_major: u16) -> u16 {
        if fw_version_major >= 620 {
            size_of::<Self>() as u16
        } else {
            (size_of::<Self>() - size_of::<PaSize>()) as u16
        }
    }
}

const _: () = {
    assert!(size_of::<GspFmcBootParams>() == 256);
    assert!(size_of::<GspFwWprMeta>() == 256);
    assert!(size_of::<LibosMemoryRegionInitArgument>() == 32);
    assert!(size_of::<GspArgumentsCached>() <= 4096);
};

/// FSP boot diagnostics snapshot read from Blackwell `NV_THERM` / `NV_PFSP` scratch registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FspDiagnostics {
    pub boot_status: u32,
    pub ucode_major: u8,
    pub ucode_minor: u8,
    pub scratch2: [u32; 4],
}

/// FSP MCTP/NVDM transport and Chain-of-Trust error (Hopper/Blackwell).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FspError {
    BootTimeout(FspDiagnostics),
    QueueBusy,
    ResponseTimeout,
    PacketTooLarge,
    BadEmemOffset { expected: u32, got: u32 },
    InvalidResponseLength(usize),
    BadResponseHeader { mctp: u32, nvdm: u32 },
    BadResponseType(u8),
    UnexpectedCommandType { expected: u32, got: u32 },
    CommandFailed { task_id: u32, nvdm_type: u32, error_code: u32 },
    BusLost,
}

/// VBIOS FWSEC / SEC2 BROM Heavy-Secure booter error (Ampere `GA102`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sec2BootError {
    Truncated,
    BadMagic,
    NotFound,
    BadLayout,
    Unsupported,
    Wpr2AlreadyActive,
    DmaOutOfMemory,
    FalconResetTimeout,
    FalconDmaTimeout,
    FalconHaltTimeout,
    FwsecFailed { mbox0: u32, frts_err: u32 },
    FwsecWpr2 { lo: u32, hi: u32, mbox0: u32, frts_err: u32 },
    BooterFailed { mbox0: u32, mbox1: u32 },
    Wpr2NotCleared,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GspBootError {
    Dma(DmaError),
    Fsp(FspError),
    Sec2(Sec2BootError),
    Sequencer(SequencerError),
    InitDoneTimeout,
    RpcTimeout(u32),
    RpcFailed { function: u32, status: u32 },
    QueueFull,
    PayloadTooLarge,
    UnsupportedAbi,
    BusLost,
}

impl From<DmaError> for GspBootError {
    fn from(e: DmaError) -> Self {
        Self::Dma(e)
    }
}

impl From<FspError> for GspBootError {
    fn from(e: FspError) -> Self {
        Self::Fsp(e)
    }
}

impl From<Sec2BootError> for GspBootError {
    fn from(e: Sec2BootError) -> Self {
        Self::Sec2(e)
    }
}

impl From<SequencerError> for GspBootError {
    fn from(e: SequencerError) -> Self {
        Self::Sequencer(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libos_id8_mctp_and_wpr_heap_match_spec() {
        assert_eq!(libos_id8(b"LOGINIT"), 0x004C_4F47_494E_4954);
        assert_eq!(libos_id8(b"LOGRM"), 0x0000_004C_4F47_524D);
        assert_eq!(libos_id8(b"RMARGS"), 0x0000_524D_4152_4753);
        assert_eq!(mctp_transport_header(true, true, 0, 0, 0), 0xC000_0001);
        assert_eq!(mctp_nvdm_header(NVDM_TYPE_RM_RPC), 0x2510_DE7E);

        assert_eq!(calculate_gb202_wpr_heap_size(32 << 30), 0x0B30_0000);
        assert_eq!(calculate_gb202_wpr_heap_size(96 << 30), 0x0B90_0000);
    }

    #[test]
    fn cached_args_size_matches_firmware_headers() {
        assert_eq!(GspArgumentsCached::wire_size(615), 184);
        assert_eq!(
            GspArgumentsCached::wire_size(620),
            size_of::<GspArgumentsCached>() as u16
        );
        assert_eq!(GspArgumentsCached::wire_size(621), 200);
    }
}
