//! NVIDIA Blackwell (`GB202`) GSP-RM boot arguments, WPR2 metadata, and boot/session orchestration.
//!
//! Wire RPC types live in [`crate::rpc`] and MSGQ v2.0 / LIBOS log rings live in [`crate::msgq`];
//! all public items are re-exported here for caller convenience.

use core::fmt::Write;
use core::mem::size_of;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::firmware::FmcAuth;
use crate::fsp::{self, FspError, NvdmPayloadCot};
use crate::gpu;
use crate::sequencer::{self, Bar0SeqBus, SequencerError};

pub use crate::msgq::{GspLogRing, GspMsgq, LOG_BUF_SIZE, MsgqTxHeader};
pub use crate::rpc::{
    GMCAPI_CMD_GSP_INIT, GMCAPI_CMD_GSP_SUSPEND, GSP_SET_SYSTEM_INFO_BYTES, GmcApiHeader,
    GspAbiVersion, GspMsgQueueElementHeader, GspMsgQueueElementHeader580, GspStaticInfo,
    GspSystemInfo, MCTP_MAGIC, MCTP_MAGIC_SEEN, NV_VGPU_MSG_EVENT_GSP_INIT_DONE,
    NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO, NV_VGPU_MSG_HEADER_VERSION_3_0,
    NV_VGPU_MSG_SIGNATURE_VALID, RpcMessageHeaderV3, RxGmcApiHeader, RxMessage, RxRpcHeader,
    encode_packed_registry_dwords, rpc_fn,
};

/// GSP BAR0 queue and mailbox registers (`dev_gsp.h`, `dev_falcon_v4.h`).
pub const NV_PGSP_FALCON_MAILBOX0: usize = 0x0011_0040;
pub const NV_PGSP_FALCON_MAILBOX1: usize = 0x0011_0044;
pub const NV_PGSP_FALCON_OS: usize = 0x0011_0080;
pub const NV_PGSP_FALCON_HWCFG2: usize = 0x0011_00F4;
pub const NV_PGSP_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_MASK: u32 = 1 << 13;
pub const NV_PGSP_QUEUE_HEAD_0: usize = 0x0011_0C00;
pub const NV_PGSP_QUEUE_TAIL_0: usize = 0x0011_0C04;
pub const NV_PGSP_MSGQ_HEAD_0: usize = 0x0011_0C80;
pub const NV_PGSP_MSGQ_TAIL_0: usize = 0x0011_0C84;
pub const NV_PRISCV_RISCV_CPUCTL: usize = 0x0011_1388;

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
/// `OS(7 MiB) + BASE_GH100(18 MiB) + CLIENT_ALLOC(96 MiB) + UCODE_RECLAIM_GA10X(55 MiB) + align_1M(96 KiB * fb_gb)`,
/// yielding `179 MiB` (`0x0B30_0000`) for 32 GiB RTX 5090 and `185 MiB` (`0x0B90_0000`) for 96 GiB RTX PRO 6000.
pub const fn calculate_gb202_wpr_heap_size(fb_size: u64) -> u64 {
    const MIN_HEAP: u64 = 128 << 20;
    const MAX_HEAP: u64 = 280 << 20;
    const OS_CARVEOUT: u64 = 7 << 20;
    const BASE_RM_GH100: u64 = 18 << 20;
    const CLIENT_ALLOC: u64 = 96 << 20;
    const UCODE_RECLAIM_GA10X: u64 = 55 << 20;
    let fb_gb = fb_size.saturating_add(0x3FFF_FFFF) >> 30;
    let fb_scale = (fb_gb.saturating_mul(96 << 10).wrapping_add(0xF_FFFF)) & !0xF_FFFF;
    let raw = OS_CARVEOUT + BASE_RM_GH100 + CLIENT_ALLOC + UCODE_RECLAIM_GA10X + fb_scale;
    if raw < MIN_HEAP {
        MIN_HEAP
    } else if raw > MAX_HEAP {
        MAX_HEAP
    } else {
        raw
    }
}

/// GB202 `NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO/HI` (`dev_fbhub.h`).
pub const NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO: usize = 0x008A_1D58;
pub const NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI: usize = 0x008A_1D5C;

/// `memmgrGetFBEndReserveSizeEstimate_GB100` (2 MiB + 128 KiB).
pub const GB202_FB_END_RESERVE: u64 = 0x0022_0000;
/// R620 `kgspGetNonWprHeapSize` on GB202:
/// `kgspGetNonWprHeapSizePortionForGsp (3 MiB)` + `gpuGetPmuReservedMemorySurfacesSize (0x0104_0000)`
/// + `gpuGetPmuReservedMemoryMiscSize (4 KiB)` = `0x0134_1000`, aligned up to 128 KiB = `0x0136_0000`.
pub const GB202_NON_WPR_HEAP_SIZE: u64 = 0x0136_0000;
/// R620 `kpmuReservedMemorySizeGet` on GB202 (`kpmuReservedMemoryBackingStoreSizeGet_bdab1d` = 9 MiB).
pub const GB202_PMU_RESERVED_SIZE: u32 = 0x0090_0000;
pub const GB202_VGA_WORKSPACE_SIZE: u64 = 0x0002_0000;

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

const _: () = {
    assert!(size_of::<GspFmcBootParams>() == 256);
};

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

const _: () = {
    assert!(size_of::<GspFmcBootParams>() == 256);
    assert!(size_of::<GspFwWprMeta>() == 256);
    assert!(size_of::<LibosMemoryRegionInitArgument>() == 32);
    assert!(size_of::<GspArgumentsCached>() <= 4096);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GspBootError {
    Dma(DmaError),
    Fsp(FspError),
    Sequencer(SequencerError),
    InitDoneTimeout,
    RpcTimeout(u32),
    RpcFailed { function: u32, status: u32 },
    QueueFull,
    PayloadTooLarge,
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

impl From<SequencerError> for GspBootError {
    fn from(e: SequencerError) -> Self {
        Self::Sequencer(e)
    }
}

/// Complete live GSP-RM session returned after boot, sequencer, and static info succeed.
pub struct GspSession {
    pub msgq: GspMsgq,
    pub log_init: GspLogRing,
    pub log_intr: GspLogRing,
    pub log_rm: GspLogRing,
    pub libos_dma: u64,
    pub fb_size_bytes: u64,
    pub static_info: Option<GspStaticInfo>,
    pub fsp_ucode_major: u8,
    pub fsp_ucode_minor: u8,
}

impl GspSession {
    /// Send one synchronous GSP-RM RPC and wait for the matching response function.
    pub fn call_rpc(
        &mut self,
        bar0: &MmioRegion,
        function: u32,
        req_payload: &[u8],
        resp_buf: &mut [u8],
        max_polls: u32,
    ) -> Result<RxRpcHeader, GspBootError> {
        let _seq = self.msgq.send_rpc(bar0, function, req_payload)?;
        for _ in 0..max_polls {
            if let Some(msg) = self.msgq.try_recv_msg(bar0, resp_buf) {
                let RxMessage::Rpc(hdr) = msg else {
                    continue;
                };
                if hdr.function == rpc_fn::EVENT_GSP_RUN_CPU_SEQUENCER {
                    let mut bus = Bar0SeqBus { bar0 };
                    let _ = sequencer::run_cpu_sequencer(
                        &mut bus,
                        &resp_buf[..hdr.payload_len as usize],
                        self.libos_dma,
                    );
                    continue;
                }
                if hdr.function == function {
                    if hdr.result != 0 {
                        return Err(GspBootError::RpcFailed {
                            function,
                            status: hdr.result,
                        });
                    }
                    return Ok(hdr);
                }
            }
            core::hint::spin_loop();
        }
        Err(GspBootError::RpcTimeout(function))
    }

    /// Issue `GSP_RM_ALLOC` (`0x67`) to allocate an RM object.
    #[allow(clippy::too_many_arguments)]
    pub fn rm_alloc(
        &mut self,
        bar0: &MmioRegion,
        client: u32,
        parent: u32,
        object: u32,
        class_id: u32,
        params: &[u8],
        resp_buf: &mut [u8],
        max_polls: u32,
    ) -> Result<RxRpcHeader, GspBootError> {
        let mut req = [0u8; 0x20 + 512];
        if params.len() > 512 {
            return Err(GspBootError::PayloadTooLarge);
        }
        req[0x00..0x04].copy_from_slice(&client.to_le_bytes());
        req[0x04..0x08].copy_from_slice(&parent.to_le_bytes());
        req[0x08..0x0C].copy_from_slice(&object.to_le_bytes());
        req[0x0C..0x10].copy_from_slice(&class_id.to_le_bytes());
        req[0x10..0x14].copy_from_slice(&0u32.to_le_bytes());
        req[0x14..0x18].copy_from_slice(&(params.len() as u32).to_le_bytes());
        req[0x20..0x20 + params.len()].copy_from_slice(params);
        self.call_rpc(
            bar0,
            rpc_fn::GSP_RM_ALLOC,
            &req[..0x20 + params.len()],
            resp_buf,
            max_polls,
        )
    }

    /// Issue `GSP_RM_ALLOC` (`0x67`), copy any returned parameter bytes back into
    /// `params`, and return the inner RM status (`+0x10` in the RPC response).
    #[allow(clippy::too_many_arguments)]
    pub fn rm_alloc_inout(
        &mut self,
        bar0: &MmioRegion,
        client: u32,
        parent: u32,
        object: u32,
        class_id: u32,
        params: &mut [u8],
        max_polls: u32,
    ) -> Result<u32, GspBootError> {
        let mut resp = [0u8; 0x20 + 512];
        let hdr = self.rm_alloc(
            bar0,
            client,
            parent,
            object,
            class_id,
            params,
            &mut resp,
            max_polls,
        )?;
        let plen = hdr.payload_len as usize;
        if plen < 0x18 {
            return Err(GspBootError::RpcFailed {
                function: rpc_fn::GSP_RM_ALLOC,
                status: 0xFFFF_FFFF,
            });
        }
        let status = u32::from_le_bytes(resp[0x10..0x14].try_into().unwrap());
        let out_avail = plen.saturating_sub(0x20).min(params.len());
        if out_avail > 0 {
            params[..out_avail].copy_from_slice(&resp[0x20..0x20 + out_avail]);
        }
        Ok(status)
    }

    /// Issue `GSP_RM_CONTROL` (`0x4C`) against an allocated RM object.
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control(
        &mut self,
        bar0: &MmioRegion,
        client: u32,
        object: u32,
        cmd: u32,
        params: &[u8],
        resp_buf: &mut [u8],
        max_polls: u32,
    ) -> Result<RxRpcHeader, GspBootError> {
        let mut req = [0u8; 0x28 + 4096];
        if params.len() > 4096 {
            return Err(GspBootError::PayloadTooLarge);
        }
        req[0x00..0x04].copy_from_slice(&client.to_le_bytes());
        req[0x04..0x08].copy_from_slice(&object.to_le_bytes());
        req[0x08..0x0C].copy_from_slice(&cmd.to_le_bytes());
        req[0x0C..0x10].copy_from_slice(&0u32.to_le_bytes());
        req[0x10..0x14].copy_from_slice(&(params.len() as u32).to_le_bytes());
        req[0x28..0x28 + params.len()].copy_from_slice(params);
        self.call_rpc(
            bar0,
            rpc_fn::GSP_RM_CONTROL,
            &req[..0x28 + params.len()],
            resp_buf,
            max_polls,
        )
    }

    /// Issue `GSP_RM_CONTROL` (`0x4C`), copy output parameter bytes back into
    /// `params`, and return the inner RM status (`+0x0C` in the RPC response).
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control_inout(
        &mut self,
        bar0: &MmioRegion,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
        max_polls: u32,
    ) -> Result<u32, GspBootError> {
        let mut resp = [0u8; 0x28 + 4096];
        let hdr = self.rm_control(bar0, client, object, cmd, params, &mut resp, max_polls)?;
        let plen = hdr.payload_len as usize;
        if plen < 0x14 {
            return Err(GspBootError::RpcFailed {
                function: rpc_fn::GSP_RM_CONTROL,
                status: 0xFFFF_FFFF,
            });
        }
        let status = u32::from_le_bytes(resp[0x0C..0x10].try_into().unwrap());
        let out_avail = plen.saturating_sub(0x28).min(params.len());
        if out_avail > 0 {
            params[..out_avail].copy_from_slice(&resp[0x28..0x28 + out_avail]);
        }
        Ok(status)
    }

    /// Issue `FREE` (`0x0A`) to destroy an allocated RM object.
    pub fn rm_free(
        &mut self,
        bar0: &MmioRegion,
        client: u32,
        object: u32,
        max_polls: u32,
    ) -> Result<(), GspBootError> {
        let mut req = [0u8; 0x10];
        req[0x00..0x04].copy_from_slice(&client.to_le_bytes());
        req[0x08..0x0C].copy_from_slice(&object.to_le_bytes());
        let mut resp = [0u8; 64];
        let _ = self.call_rpc(bar0, rpc_fn::FREE, &req, &mut resp, max_polls)?;
        Ok(())
    }

    /// Wait for `GMCAPI_CMD_GSP_SUSPEND` (R620) or `UNLOADING_GUEST_DRIVER` (R580) to halt GSP,
    /// then reset the GSP Falcon.
    pub fn unload_driver(&mut self, bar0: &MmioRegion, max_polls: u32) -> Result<(), GspBootError> {
        let req = [0u8; 8];
        match self.msgq.abi {
            GspAbiVersion::R620 => {
                let _ = self.msgq.send_gmcapi(bar0, GMCAPI_CMD_GSP_SUSPEND, &req, 0)?;
            }
            GspAbiVersion::R580 => {
                let _ = self.msgq.send_rpc(bar0, rpc_fn::UNLOADING_GUEST_DRIVER, &req)?;
            }
        }
        for _ in 0..max_polls.min(500_000) {
            let mb0 = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
            let cpuctl = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
            if mb0 == 0x8000_0000 || (cpuctl & 0x10) != 0 || (cpuctl & 0x80) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        let mut bus = Bar0SeqBus { bar0 };
        let _ = sequencer::reset_gsp_falcon_gb202(&mut bus);
        Ok(())
    }
}

/// Inputs supplied from locally staged NVIDIA firmware on ESP or PVH `-initrd`.
/// RISC-V GSP-RM bootloader ucode (`kgspBinArchiveGspRmBoot_GB202`) + `RM_RISCV_UCODE_DESC` offsets.
#[derive(Clone, Copy)]
pub struct StagedBootloader<'a> {
    pub image: &'a [u8],
    pub code_offset: u64,
    pub data_offset: u64,
    pub manifest_offset: u64,
}

pub struct StagedFirmware<'a> {
    pub fmc_image: &'a [u8],
    pub fmc_auth: FmcAuth,
    pub gsp_elf_image: &'a [u8],
    pub gsp_signature: &'a [u8],
    pub bootloader: Option<StagedBootloader<'a>>,
    /// R620 external ucodes container (`ucodes_ga10x.bin`), passed via `GspArgumentsCached.bindataArgs`.
    pub external_bindata: Option<&'a [u8]>,
    pub fb_size_bytes: u64,
    pub sys_info: GspSystemInfo,
    pub abi: GspAbiVersion,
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

fn dump_crashcat_if_present(crashcat_buf: &chaos_dma::DmaBuf, log_sink: &mut impl Write) {
    fence(Ordering::Acquire);
    let words = unsafe {
        core::slice::from_raw_parts(crashcat_buf.ptr as *const u32, (crashcat_buf.len / 4).min(64))
    };
    if words.iter().any(|&w| w != 0) {
        let _ = write!(log_sink, "[gsp]  CrashCat queue non-zero:");
        for &w in words.iter().take(24) {
            let _ = write!(log_sink, " {:#010x}", w);
        }
        let _ = writeln!(log_sink);
    }
}

/// Execute the complete GB202 FSP → FMC → GSP-RM bring-up sequence.
pub fn boot_gsp_rm(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    fw: &StagedFirmware<'_>,
    log_sink: &mut impl Write,
    max_polls: u32,
) -> Result<GspSession, GspBootError> {
    let diag = fsp::wait_fsp_boot_complete(bar0, max_polls)?;
    let _ = writeln!(
        log_sink,
        "[fsp]  boot complete (ucode v{}.{}, scratch2={:#x?})",
        diag.ucode_major, diag.ucode_minor, diag.scratch2
    );

    let flush_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    gpu::program_sysmem_flush_page(bar0, flush_buf.phys);

    let mut log_init = GspLogRing::alloc("LOGINIT", dma)?;
    let mut log_intr = GspLogRing::alloc("LOGINTR", dma)?;
    let mut log_rm = GspLogRing::alloc("LOGRM", dma)?;
    let (mut msgq, msgq_init_args) = GspMsgq::alloc(dma, fw.abi)?;

    let default_reg = [
        ("RMDisableFeatureDisablement", 1u32),
        ("RMDynBar1P2PEnable", 1u32),
    ];

    if fw.abi == GspAbiVersion::R580 {
        let mut sysinfo_wire = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        if let Some(n) = fw.sys_info.encode(&mut sysinfo_wire) {
            msgq.enqueue_rpc(None, rpc_fn::GSP_SET_SYSTEM_INFO, &sysinfo_wire[..n])?;
        }
        let mut reg_wire = [0u8; 512];
        if let Some(n) = encode_packed_registry_dwords(&default_reg, &mut reg_wire) {
            msgq.enqueue_rpc(None, rpc_fn::SET_REGISTRY, &reg_wire[..n])?;
        }
    } else {
        // R620 `msgqTxCreate`: initialize TX doorbell to 0 before FSP boots FMC.
        msgq.init_tx_doorbell(bar0);
    }

    let rm_state_monitor_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let crashcat_buf = dma.alloc_zeroed(64 * 1024, PAGE_SIZE)?;

    let mut gsp_args_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let gsp_args = unsafe { gsp_args_buf.as_mut::<GspArgumentsCached>() }.unwrap();
    gsp_args.magic = GSP_ARGUMENTS_MAGIC;
    gsp_args.size = size_of::<GspArgumentsCached>() as u16;
    gsp_args.flags = 0x02; // GSP_ARGUMENTS_FLAG_STACK_IN_DMEM
    gsp_args.message_queue_init_arguments = msgq_init_args;
    gsp_args.rm_state_monitor_buffer_args = PaSize {
        pa: rm_state_monitor_buf.phys,
        size: rm_state_monitor_buf.len as u64,
    };
    if let Some(ucodes) = fw.external_bindata {
        let ucodes_buf = dma.alloc_copy(ucodes, PAGE_SIZE)?;
        let bindata_radix3 = dma.build_radix3(ucodes_buf.phys, ucodes_buf.len)?;
        gsp_args.bindata_args = PaSize {
            pa: bindata_radix3,
            size: ucodes_buf.len as u64,
        };
        let _ = writeln!(
            log_sink,
            "[fw]   staged external bindata ({} KiB, radix3={:#x})",
            ucodes_buf.len >> 10,
            bindata_radix3
        );
    }

    let libos_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let entries = unsafe {
        core::slice::from_raw_parts_mut(
            libos_buf.ptr as *mut LibosMemoryRegionInitArgument,
            PAGE_SIZE / size_of::<LibosMemoryRegionInitArgument>(),
        )
    };
    entries[0] = LibosMemoryRegionInitArgument {
        id8: libos_id8(b"LOGINIT"),
        pa: log_init.buf.phys,
        size: log_init.buf.len as u64,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };
    entries[1] = LibosMemoryRegionInitArgument {
        id8: libos_id8(b"LOGINTR"),
        pa: log_intr.buf.phys,
        size: log_intr.buf.len as u64,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };
    entries[2] = LibosMemoryRegionInitArgument {
        id8: libos_id8(b"LOGRM"),
        pa: log_rm.buf.phys,
        size: log_rm.buf.len as u64,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };
    entries[3] = LibosMemoryRegionInitArgument {
        id8: libos_id8(b"RMARGS"),
        pa: gsp_args_buf.phys,
        size: gsp_args_buf.len as u64,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };

    let fmc_buf = dma.alloc_copy(fw.fmc_image, PAGE_SIZE)?;
    let elf_buf = dma.alloc_copy(fw.gsp_elf_image, PAGE_SIZE)?;
    let sig_buf = dma.alloc_copy(fw.gsp_signature, PAGE_SIZE)?;
    let radix3_root = dma.build_radix3(elf_buf.phys, elf_buf.len)?;
    let boot_buf = if let Some(bl) = fw.bootloader {
        Some((dma.alloc_copy(bl.image, PAGE_SIZE)?, bl))
    } else {
        None
    };

    let fb_size = gpu::read_usable_vram_bytes(bar0).unwrap_or(fw.fb_size_bytes);
    let frts_size: u64 = 1024 * 1024;
    let vga_workspace_size: u64 = GB202_VGA_WORKSPACE_SIZE;
    let frts_from_fb_end =
        ((GB202_FB_END_RESERVE + GB202_PMU_RESERVED_SIZE as u64) + 0x1F_FFFF) & !0x1F_FFFF;
    let gsp_fw_heap_size: u64 = calculate_gb202_wpr_heap_size(fb_size);
    let non_wpr_heap_size: u64 = GB202_NON_WPR_HEAP_SIZE;

    // GH100/GB20x WPR2 metadata (`kgspPopulateWprMeta_GH100`): leave VRAM offsets zeroed
    // so GSP-FMC computes WPR2 placement itself from sizes + PMU reserve.
    let mut wpr_meta_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let wpr = unsafe { wpr_meta_buf.as_mut::<GspFwWprMeta>() }.unwrap();
    wpr.magic = GSP_FW_WPR_META_MAGIC;
    wpr.revision = GSP_FW_WPR_META_REVISION;
    wpr.sysmem_addr_of_radix3_elf = radix3_root;
    wpr.size_of_radix3_elf = elf_buf.len as u64;
    if let Some((ref bbuf, bl)) = boot_buf {
        wpr.sysmem_addr_of_bootloader = bbuf.phys;
        wpr.size_of_bootloader = bbuf.len as u64;
        wpr.bootloader_code_offset = bl.code_offset;
        wpr.bootloader_data_offset = bl.data_offset;
        wpr.bootloader_manifest_offset = bl.manifest_offset;
    }
    wpr.sysmem_addr_of_signature = sig_buf.phys;
    wpr.size_of_signature = sig_buf.len as u64;
    wpr.non_wpr_heap_size = non_wpr_heap_size;
    wpr.gsp_fw_heap_size = gsp_fw_heap_size;
    wpr.frts_size = frts_size;
    wpr.vga_workspace_size = vga_workspace_size;
    wpr.pmu_reserved_size = GB202_PMU_RESERVED_SIZE;
    wpr.set_crashcat_queue(crashcat_buf.phys, crashcat_buf.len as u32);

    // Program GB202 FBHUB0 sysmem flush buffer before FSP launches GSP-FMC.
    bar0.write32(
        NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI,
        ((flush_buf.phys >> 32) as u32) & 0x000F_FFFF,
    );
    bar0.write32(NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO, flush_buf.phys as u32);

    let mut boot_params_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let bp = unsafe { boot_params_buf.as_mut::<GspFmcBootParams>() }.unwrap();
    bp.magic = GSP_FMC_BOOT_PARAMS_MAGIC;
    bp.size = size_of::<GspFmcBootParams>() as u16;
    bp.boot_gsp_rm_params = GspAcrBootGspRmParams {
        target: GSP_DMA_TARGET_COHERENT_SYSTEM,
        gsp_rm_desc_size: size_of::<GspFwWprMeta>() as u32,
        gsp_rm_desc_offset: wpr_meta_buf.phys,
        wpr_carveout_offset: 0,
        wpr_carveout_size: 0,
        is_gsp_rm_boot: 1,
        inst_in_sys_mode: 0,
        icu_enabled: 0,
        scrub_cbc_sr: 1,
        flags: 0,
        reserved: 0,
    };
    bp.gsp_rm_params = GspRmParams {
        target: GSP_DMA_TARGET_COHERENT_SYSTEM,
        reserved: 0,
        boot_args_offset: libos_buf.phys,
    };
    // Non-CC GB202 leaves `gsp_rm_mem_params` zeroed (`kernel_gsp_gh100.c:504-505`).
    bp.gsp_rm_mem_params = GspRmMemParams::default();
    fence(Ordering::Release);

    let cot = NvdmPayloadCot::new(
        fmc_buf.phys,
        boot_params_buf.phys,
        frts_from_fb_end,
        frts_size as u32,
        fw.fmc_auth.hash384,
        fw.fmc_auth.public_key,
        fw.fmc_auth.signature,
    );
    let _ = writeln!(
        log_sink,
        "[fsp]  sending COT (abi={:?} fmc={:#x} boot_params={:#x} wpr_heap={} MiB)",
        fw.abi,
        fmc_buf.phys,
        boot_params_buf.phys,
        gsp_fw_heap_size >> 20
    );
    let fsp_resp = fsp::send_cot_and_boot_fmc(bar0, &cot, max_polls)?;
    let _ = writeln!(
        log_sink,
        "[fsp]  COT accepted (task={}, err={})",
        { fsp_resp.task_id },
        { fsp_resp.error_code }
    );

    // Wait for FSP target mask release (`0xbadfxxxx` clears) and PRIV lockdown unlock (bit 13 == 0).
    let mut lockdown_unlocked = false;
    for _ in 0..5_000_000 {
        let hwcfg2 = bar0.read32(NV_PGSP_FALCON_HWCFG2);
        if hwcfg2 != u32::MAX
            && (hwcfg2 & 0xFFFF_0000) != 0xBADF_0000
            && (hwcfg2 & NV_PGSP_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_MASK) == 0
        {
            lockdown_unlocked = true;
            break;
        }
        core::hint::spin_loop();
    }
    let mb0_post = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
    let hwcfg2_post = bar0.read32(NV_PGSP_FALCON_HWCFG2);
    let cpuctl_post = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
    let _ = writeln!(
        log_sink,
        "[gsp]  post-FMC unlocked={} HWCFG2={:#010x} MB0={:#010x} CPUCTL={:#010x}",
        lockdown_unlocked, hwcfg2_post, mb0_post, cpuctl_post
    );
    bar0.write32(NV_PGSP_FALCON_OS, 0);

    let mut rpc_resp_buf = dma.alloc_zeroed(48 * 1024, PAGE_SIZE)?;

    if fw.abi == GspAbiVersion::R620 {
        // R620: `GspStatusQueueInit` — wait for GSP-RM to initialize the 512 KiB status queue header.
        let mut linked = false;
        for _ in 0..max_polls {
            if msgq.try_link_status_queue(bar0) {
                linked = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !linked {
            log_init.drain_to(log_sink);
            log_intr.drain_to(log_sink);
            log_rm.drain_to(log_sink);
            dump_crashcat_if_present(&crashcat_buf, log_sink);
            let mb0 = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
            let mb1 = bar0.read32(NV_PGSP_FALCON_MAILBOX1);
            let cpuctl = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
            let ch = bar0.read32(NV_PGSP_QUEUE_HEAD_0);
            let ct = bar0.read32(NV_PGSP_QUEUE_TAIL_0);
            let qh = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
            let qt = bar0.read32(NV_PGSP_MSGQ_TAIL_0);
            let stat_hdr = unsafe {
                core::ptr::read_volatile(
                    msgq.shared_buf.ptr.add(msgq.stat_queue_offset) as *const MsgqTxHeader
                )
            };
            let _ = writeln!(
                log_sink,
                "[gsp]  StatusQueueInit timeout (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} CMDQ={}/{} MSGQ={}/{} stat={:?})",
                mb0, mb1, cpuctl, ch, ct, qh, qt, stat_hdr
            );
            return Err(GspBootError::InitDoneTimeout);
        }
        let _ = writeln!(log_sink, "[gsp]  R620 status queue linked (MSGQ v2.0 512 KiB)");

        // R620: `kgspSendInitRpcs` — send `GMCAPI_CMD_GSP_INIT` with NVKV system info.
        let mut kv_req = [0u8; 4096];
        let kv_len = fw
            .sys_info
            .encode_nvkv(&default_reg, &mut kv_req)
            .ok_or(GspBootError::PayloadTooLarge)?;
        let init_seq = msgq.send_gmcapi(
            bar0,
            GMCAPI_CMD_GSP_INIT,
            &kv_req[..kv_len],
            rpc_resp_buf.len as u32,
        )?;
        let _ = writeln!(
            log_sink,
            "[gsp]  sent GMCAPI_CMD_GSP_INIT (seq={}, {} bytes NVKV)",
            init_seq, kv_len
        );

        let resp_slice = rpc_resp_buf.as_mut_slice();
        for _ in 0..max_polls {
            if let Some(msg) = msgq.try_recv_msg(bar0, resp_slice) {
                match msg {
                    RxMessage::GmcApi(gmc) => {
                        if gmc.is_response
                            && gmc.command == GMCAPI_CMD_GSP_INIT
                            && gmc.sequence == init_seq
                        {
                            if gmc.status != 0 {
                                log_init.drain_to(log_sink);
                                log_rm.drain_to(log_sink);
                                dump_crashcat_if_present(&crashcat_buf, log_sink);
                                return Err(GspBootError::RpcFailed {
                                    function: GMCAPI_CMD_GSP_INIT,
                                    status: gmc.status,
                                });
                            }
                            let static_info =
                                GspStaticInfo::decode_nvkv(&resp_slice[..gmc.payload_len as usize]);
                            let mut actual_fb = fb_size;
                            if let Some(info) = static_info {
                                if info.fb_length > 0 {
                                    actual_fb = info.fb_length;
                                }
                                let _ = writeln!(
                                    log_sink,
                                    "[gsp]  GSP_INIT READY fb={} MiB bar1_pde={:#x} bar2_pde={:#x} client={:#x} ({} B NVKV)",
                                    actual_fb >> 20,
                                    info.bar1_pde,
                                    info.bar2_pde,
                                    info.internal_client,
                                    gmc.payload_len
                                );
                            } else {
                                let _ = writeln!(
                                    log_sink,
                                    "[gsp]  GSP_INIT READY ({} bytes NVKV, fb={} MiB)",
                                    gmc.payload_len,
                                    actual_fb >> 20
                                );
                            }
                            return Ok(GspSession {
                                msgq,
                                log_init,
                                log_intr,
                                log_rm,
                                libos_dma: libos_buf.phys,
                                fb_size_bytes: actual_fb,
                                static_info,
                                fsp_ucode_major: diag.ucode_major,
                                fsp_ucode_minor: diag.ucode_minor,
                            });
                        }
                    }
                    RxMessage::Rpc(hdr) => {
                        if hdr.function == rpc_fn::EVENT_GSP_RUN_CPU_SEQUENCER {
                            let mut bus = Bar0SeqBus { bar0 };
                            let out = sequencer::run_cpu_sequencer(
                                &mut bus,
                                &resp_slice[..hdr.payload_len as usize],
                                libos_buf.phys,
                            )?;
                            let _ = writeln!(
                                log_sink,
                                "[gsp]  sequencer executed {} commands",
                                out.commands_executed
                            );
                        }
                    }
                }
            }
            core::hint::spin_loop();
        }

        log_init.drain_to(log_sink);
        log_intr.drain_to(log_sink);
        log_rm.drain_to(log_sink);
        dump_crashcat_if_present(&crashcat_buf, log_sink);
        let mb0 = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
        let mb1 = bar0.read32(NV_PGSP_FALCON_MAILBOX1);
        let cpuctl = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
        let ch = bar0.read32(NV_PGSP_QUEUE_HEAD_0);
        let ct = bar0.read32(NV_PGSP_QUEUE_TAIL_0);
        let qh = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
        let qt = bar0.read32(NV_PGSP_MSGQ_TAIL_0);
        let _ = writeln!(
            log_sink,
            "[gsp]  GMCAPI_CMD_GSP_INIT timeout (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} CMDQ={}/{} MSGQ={}/{})",
            mb0, mb1, cpuctl, ch, ct, qh, qt
        );
        return Err(GspBootError::InitDoneTimeout);
    }

    // Legacy R580 flow: ring doorbell for pre-enqueued GSP_SET_SYSTEM_INFO + SET_REGISTRY.
    msgq.ring_doorbell(bar0);

    let rpc_payload = rpc_resp_buf.as_mut_slice();
    for step in 0..max_polls {
        if step % 4096 == 0 {
            log_init.drain_to(log_sink);
            log_intr.drain_to(log_sink);
            log_rm.drain_to(log_sink);
        }
        if let Some(hdr) = msgq.try_recv_rpc(bar0, rpc_payload) {
            let _ = writeln!(
                log_sink,
                "[gsp]  rx RPC fn={:#x} seq={} res={:#x} len={}",
                hdr.function, hdr.sequence, hdr.result, hdr.payload_len
            );
            match hdr.function {
                rpc_fn::EVENT_GSP_RUN_CPU_SEQUENCER => {
                    let mut bus = Bar0SeqBus { bar0 };
                    let out = sequencer::run_cpu_sequencer(
                        &mut bus,
                        &rpc_payload[..hdr.payload_len as usize],
                        libos_buf.phys,
                    )?;
                    let _ = writeln!(
                        log_sink,
                        "[gsp]  sequencer executed {} commands",
                        out.commands_executed
                    );
                }
                rpc_fn::EVENT_GSP_INIT_DONE => {
                    log_init.drain_to(log_sink);
                    log_intr.drain_to(log_sink);
                    log_rm.drain_to(log_sink);
                    let mut session = GspSession {
                        msgq,
                        log_init,
                        log_intr,
                        log_rm,
                        libos_dma: libos_buf.phys,
                        fb_size_bytes: fb_size,
                        static_info: None,
                        fsp_ucode_major: diag.ucode_major,
                        fsp_ucode_minor: diag.ucode_minor,
                    };

                    if let Ok(shdr) = session.call_rpc(
                        bar0,
                        rpc_fn::GET_GSP_STATIC_INFO,
                        &[],
                        rpc_payload,
                        max_polls,
                    ) && let Some(info) =
                        GspStaticInfo::decode(&rpc_payload[..shdr.payload_len as usize])
                    {
                        if info.fb_length > 0 {
                            session.fb_size_bytes = info.fb_length;
                        }
                        let _ = writeln!(
                            log_sink,
                            "[gsp]  STATIC_INFO fb={} MiB bar1_pde={:#x} bar2_pde={:#x} client={:#x}",
                            session.fb_size_bytes >> 20,
                            info.bar1_pde,
                            info.bar2_pde,
                            info.internal_client
                        );
                        session.static_info = Some(info);
                    }
                    let _ = session.call_rpc(
                        bar0,
                        rpc_fn::GSP_INIT_POST_OBJGPU,
                        &[],
                        rpc_payload,
                        max_polls,
                    );
                    let _ = writeln!(
                        log_sink,
                        "[gsp]  INIT_DONE + POST_OBJGPU complete (fb={} MiB)",
                        session.fb_size_bytes >> 20
                    );
                    return Ok(session);
                }
                _ => {}
            }
        }
        core::hint::spin_loop();
    }

    log_init.drain_to(log_sink);
    log_intr.drain_to(log_sink);
    log_rm.drain_to(log_sink);
    dump_crashcat_if_present(&crashcat_buf, log_sink);
    let mb0 = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
    let mb1 = bar0.read32(NV_PGSP_FALCON_MAILBOX1);
    let cpuctl = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
    let ch = bar0.read32(NV_PGSP_QUEUE_HEAD_0);
    let ct = bar0.read32(NV_PGSP_QUEUE_TAIL_0);
    let qh = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
    let qt = bar0.read32(NV_PGSP_MSGQ_TAIL_0);
    let _ = writeln!(
        log_sink,
        "[gsp]  INIT_DONE timeout (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} CMDQ={}/{} MSGQ={}/{})",
        mb0, mb1, cpuctl, ch, ct, qh, qt
    );
    Err(GspBootError::InitDoneTimeout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msgq::{MSGQ_ENTRY_OFFSET, MSGQ_TOTAL_PAGES};

    extern crate alloc;
    use alloc::alloc::{Layout, alloc_zeroed, dealloc};
    use alloc::string::String;

    #[test]
    fn libos_id8_wpr_heap_and_sysinfo_match_nvdriver() {
        assert_eq!(libos_id8(b"LOGINIT"), 0x004C_4F47_494E_4954);
        assert_eq!(libos_id8(b"LOGRM"), 0x0000_004C_4F47_524D);
        assert_eq!(libos_id8(b"RMARGS"), 0x0000_524D_4152_4753);

        assert_eq!(calculate_gb202_wpr_heap_size(32 << 30), 0x0B30_0000);
        assert_eq!(calculate_gb202_wpr_heap_size(96 << 30), 0x0B90_0000);

        let info =
            GspSystemInfo::from_pci(0xFB00_0000, 0x10_0000_0000, 1, 0, 0, 0x10DE, 0x2B85, true);
        let mut wire = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        assert_eq!(info.encode(&mut wire), Some(GSP_SET_SYSTEM_INFO_BYTES));
        assert_eq!(u64::from_le_bytes(wire[0..8].try_into().unwrap()), 0xFB00_0000);
        assert_eq!(u32::from_le_bytes(wire[0x58..0x5C].try_into().unwrap()), 0x2B85_10DE);
        assert_eq!(wire[0x68], 1);

        let mut reg = [0u8; 256];
        let n = encode_packed_registry_dwords(&[("RMDynBar1P2PEnable", 1)], &mut reg).unwrap();
        assert_eq!(u32::from_le_bytes(reg[0..4].try_into().unwrap()) as usize, n);
        assert_eq!(u32::from_le_bytes(reg[4..8].try_into().unwrap()), 1);
    }

    #[test]
    fn msgq_init_pre_enqueue_and_libos_log_ring_drain() {
        let total = 2 * 1024 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };

        let (mut msgq, init_args) = GspMsgq::alloc(&mut dma, GspAbiVersion::R620).unwrap();
        assert_eq!(init_args.page_table_entry_count as usize, MSGQ_TOTAL_PAGES);
        let pte0 = unsafe { core::ptr::read_volatile(msgq.shared_buf.ptr as *const u64) };
        assert_eq!(pte0, msgq.shared_buf.phys);

        let mut sysinfo = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        GspSystemInfo::default().encode(&mut sysinfo).unwrap();
        let seq = msgq.enqueue_rpc(None, rpc_fn::GSP_SET_SYSTEM_INFO, &sysinfo).unwrap();
        assert_eq!(seq, 1);

        let slot0 = msgq.cmd_queue_offset + MSGQ_ENTRY_OFFSET;
        let elem = unsafe {
            core::ptr::read_volatile(
                msgq.shared_buf.ptr.add(slot0) as *const GspMsgQueueElementHeader
            )
        };
        let rpc = unsafe {
            core::ptr::read_volatile(
                msgq.shared_buf.ptr.add(slot0 + size_of::<GspMsgQueueElementHeader>())
                    as *const RpcMessageHeaderV3,
            )
        };
        assert_eq!(elem.mctp_magic, MCTP_MAGIC);
        assert_eq!(elem.mctp_payload_size as usize, 24 + 32 + GSP_SET_SYSTEM_INFO_BYTES);
        assert_eq!(rpc.header_version, NV_VGPU_MSG_HEADER_VERSION_3_0);
        assert_eq!(rpc.signature, NV_VGPU_MSG_SIGNATURE_VALID);
        assert_eq!(rpc.function, rpc_fn::GSP_SET_SYSTEM_INFO);
        assert_eq!(rpc.length as usize, 32 + GSP_SET_SYSTEM_INFO_BYTES);

        let mut log = GspLogRing::alloc("LOGINIT", &mut dma).unwrap();
        let sample = b"GSP-RM ready\n";
        unsafe {
            core::ptr::copy_nonoverlapping(sample.as_ptr(), log.buf.ptr.add(8), sample.len());
            core::ptr::write_volatile(log.buf.ptr as *mut u64, sample.len() as u64);
        }
        let mut sink = String::new();
        let drained = log.drain_to(&mut sink);
        assert_eq!(drained, sample.len());
        assert!(sink.contains("GSP-RM ready"));
        assert_eq!(log.drain_to(&mut sink), 0);

        unsafe { dealloc(raw, layout) };
    }
}
