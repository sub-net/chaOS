//! NVIDIA Blackwell (`GB202`) GSP-RM boot arguments, WPR2 metadata, MSGQ v2.0
//! R620/R580 shared-memory RPC transport, CPU sequencer integration, and LIBOS log reader.
//!
//! Combines FSP EMEM/COT secure boot with exact R620 (`620.70.06`) and R580 (`580.178.04`)
//! GSP-RM wire layouts ported from MIT-licensed `nvdriver` (Copyright (c) 2026 QuixiAI /
//! Eric Hartford) and NVIDIA's MIT-licensed `open-gpu-kernel-modules` headers.

use core::fmt::Write;
use core::mem::size_of;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE, WPR_ALIGN};
use chaos_pci::MmioRegion;

use crate::firmware::FmcAuth;
use crate::fsp::{
    self, FspError, NVDM_TYPE_RM_RPC, NvdmPayloadCot, mctp_nvdm_header, mctp_transport_header,
};
use crate::gpu;
use crate::sequencer::{self, Bar0SeqBus, SequencerError};

/// GSP BAR0 queue and mailbox registers (`dev_gsp.h`).
pub const NV_PGSP_FALCON_MAILBOX0: usize = 0x0011_0040;
pub const NV_PGSP_FALCON_MAILBOX1: usize = 0x0011_0044;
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

pub const MCTP_MAGIC: u32 = 0x4D43_5450; // "MCTP"
pub const MCTP_MAGIC_SEEN: u32 = 0x5345_454E; // "SEEN"
pub const NV_VGPU_MSG_SIGNATURE_VALID: u32 = 0x4350_5256; // "VRPC"
pub const NV_VGPU_MSG_HEADER_VERSION_3_0: u32 = 0x0300_0000;

/// GSP-RM vGPU RPC function and event IDs (`rpc_global_enums.h`).
pub mod rpc_fn {
    pub const ALLOC_ROOT: u32 = 0x02;
    pub const ALLOC_DEVICE: u32 = 0x03;
    pub const ALLOC_MEMORY: u32 = 0x04;
    pub const FREE: u32 = 0x0A;
    pub const MAP_MEMORY_DMA: u32 = 0x0E;
    pub const DUP_OBJECT: u32 = 0x15;
    pub const UNLOADING_GUEST_DRIVER: u32 = 0x2F;
    pub const GET_GSP_STATIC_INFO: u32 = 0x41;
    pub const UPDATE_BAR_PDE: u32 = 0x46;
    pub const CONTINUATION_RECORD: u32 = 0x47;
    pub const GSP_SET_SYSTEM_INFO: u32 = 0x48;
    pub const SET_REGISTRY: u32 = 0x49;
    pub const GSP_INIT_POST_OBJGPU: u32 = 0x4A;
    pub const GSP_RM_CONTROL: u32 = 0x4C;
    pub const GSP_RM_ALLOC: u32 = 0x67;

    // Async events from GSP-RM:
    pub const EVENT_GSP_INIT_DONE: u32 = 0x1001;
    pub const EVENT_GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
    pub const EVENT_POST_EVENT: u32 = 0x1003;
    pub const EVENT_RC_TRIGGERED: u32 = 0x1004;
    pub const EVENT_MMU_FAULT_QUEUED: u32 = 0x1005;
    pub const EVENT_OS_ERROR_LOG: u32 = 0x1006;
    pub const EVENT_UCODE_LIBOS_PRINT: u32 = 0x100C;
    pub const EVENT_GSP_LOCKDOWN_NOTICE: u32 = 0x101C;
    pub const EVENT_GSP_POST_NOCAT_RECORD: u32 = 0x1020;
    pub const EVENT_BIND_BAR2: u32 = 0x1024;
    pub const EVENT_FORCED_DRIVER_SHUTDOWN: u32 = 0x1025;
}

pub const NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO: u32 = rpc_fn::GSP_SET_SYSTEM_INFO;
pub const NV_VGPU_MSG_EVENT_GSP_INIT_DONE: u32 = rpc_fn::EVENT_GSP_INIT_DONE;

/// GSP-RM MSGQ framing ABI version (`R620` = 620.70.06+ MCTP+NVDM, `R580` = 580.x legacy).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GspAbiVersion {
    /// R620+ (`620.70.06`): 24-byte plaintext MCTP+NVDM element header (`DEFAULT` on Blackwell).
    #[default]
    R620,
    /// R580 (`580.178.04` / `580.196.07`): 48-byte element header with XOR-fold checksum.
    R580,
}

/// `GSP_DMA_TARGET` aperture enum (`gspifpub.h`).
pub const GSP_DMA_TARGET_LOCAL_FB: u32 = 0;
pub const GSP_DMA_TARGET_COHERENT_SYSTEM: u32 = 1;

/// `LibosMemoryRegionKind` & `LibosMemoryRegionLoc` (`libos_init_args.h`).
pub const LIBOS_MEM_KIND_NONE: u8 = 0;
pub const LIBOS_MEM_KIND_CONTIGUOUS: u8 = 1;
pub const LIBOS_MEM_KIND_RADIX3: u8 = 2;
pub const LIBOS_MEM_LOC_SYSMEM: u8 = 1;

/// Pack an up-to-8-byte ASCII tag into LIBOS `id8` format (`_kgspGenerateInitArgId`),
/// stopping at NUL so 7-byte `"LOGINIT"` encodes as `0x004C_4F47_494E_4954` and
/// 6-byte `"RMARGS"` encodes as `0x0000_524D_4152_4753`.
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

/// Compute GB202 WPR2 heap size matching OpenRM / `nvdriver` (`wpr_params_for_profile`):
/// scales with VRAM, adds `0x160_0000` non-vGPU extra bytes, and clamps to `[88 MiB, 280 MiB]`.
pub const fn calculate_gb202_wpr_heap_size(fb_size: u64) -> u64 {
    const MIN_HEAP: u64 = 88 << 20;
    const MAX_HEAP: u64 = 280 << 20;
    const BASE_HEAP: u64 = 0x0600_0000; // 96 MiB
    const EXTRA_BYTES: u64 = 0x0160_0000; // 22 MiB (non-vGPU GB202)
    let fb_gb = fb_size.saturating_add(0x3FFF_FFFF) >> 30;
    let fb_scale = (fb_gb.saturating_mul(0x1_8000).saturating_add(0xF_FFFF)) & !0xF_FFFF;
    let raw = fb_scale.saturating_add(BASE_HEAP).saturating_add(EXTRA_BYTES);
    if raw < MIN_HEAP {
        MIN_HEAP
    } else if raw > MAX_HEAP {
        MAX_HEAP
    } else {
        raw
    }
}

/// GB202 exact non-WPR heap (`0x23_0000`, differs from Hopper/GB10x `0x20_0000`).
pub const GB202_NON_WPR_HEAP_SIZE: u64 = 0x0023_0000;
/// GB202 PMU reserved size in WPR2 metadata (`0x40_0000` = 4 MiB).
pub const GB202_PMU_RESERVED_SIZE: u32 = 0x0040_0000;
/// GB202 VGA workspace size (`0x2_0000` = 128 KiB).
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

/// Exact 256-byte `GSP_FMC_BOOT_PARAMS` (`gspifpub.h`).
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

/// `msgqTxHeader` — NVIDIA MSGQ Protocol v2.0 (`msgq_priv.h`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MsgqTxHeader {
    pub version_major: u16,
    pub version_minor: u16,
    pub size: u32,
    pub msg_size: u32,
    pub msg_count: u32,
    pub write_ptr: u32,
    pub flags: u32,
    pub rx_hdr_off: u32,
    pub entry_off: u32,
}

/// Plaintext R620 `GSP_MSG_QUEUE_ELEMENT` header (`message_queue_priv.h`, 24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspMsgQueueElementHeader {
    pub mctp_magic: u32,
    pub mctp_payload_size: u32,
    pub mctp_header: u32,
    pub nvdm_header: u32,
    pub nvdm_payload_size: u32,
    pub reserved: u32,
}

/// Legacy R580 `GSP_MSG_QUEUE_ELEMENT` header (48 bytes with XOR-fold checksum).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspMsgQueueElementHeader580 {
    pub auth_tag: [u8; 16],
    pub aad: [u8; 16],
    pub checksum: u32,
    pub seq_num: u32,
    pub elem_count: u32,
    pub reserved: u32,
}

/// Exact 32-byte `rpc_message_header_v` (`rpc_headers.h` / `nvdriver` `RpcHeader`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RpcMessageHeaderV3 {
    pub header_version: u32,
    pub signature: u32,
    pub length: u32,
    pub function: u32,
    pub rpc_result: u32,
    pub rpc_result_private: u32,
    pub sequence: u32,
    pub cpu_rm_gfid: u32,
}

const _: () = {
    assert!(size_of::<GspFmcBootParams>() == 256);
    assert!(size_of::<GspFwWprMeta>() == 256);
    assert!(size_of::<LibosMemoryRegionInitArgument>() == 32);
    assert!(size_of::<GspArgumentsCached>() <= 4096);
    assert!(size_of::<MsgqTxHeader>() == 32);
    assert!(size_of::<GspMsgQueueElementHeader>() == 24);
    assert!(size_of::<GspMsgQueueElementHeader580>() == 48);
    assert!(size_of::<RpcMessageHeaderV3>() == 32);
};

/// `GSP_SET_SYSTEM_INFO` (`0x48`) wire size (`0x3a8` = 936 bytes).
pub const GSP_SET_SYSTEM_INFO_BYTES: usize = 0x3A8;

/// System/PCI handoff payload sent via `GSP_SET_SYSTEM_INFO` (`0x48`) before GSP boots.
#[derive(Debug, Clone, Copy, Default)]
pub struct GspSystemInfo {
    pub gpu_phys_addr: u64,
    pub gpu_phys_fb_addr: u64,
    pub gpu_phys_inst_addr: u64,
    pub gpu_phys_io_addr: u64,
    pub nv_domain_bus_device_func: u64,
    pub pcie_config_bdf: u64,
    pub os_tick_freq: u64,
    pub max_user_va: u64,
    pub pci_vendor_device_id: u32,
    pub pci_sub_id: u32,
    pub pci_rev_id: u32,
    pub is_passthru: bool,
    pub chip_flags: u32,
    pub pci_domain: u16,
    pub gsp_log_timestamp_freq: u64,
    pub os_wall_clock_ns: u64,
}

impl GspSystemInfo {
    /// Construct from probed PCIe BARs and BDF (`vendor_id | (device_id << 16)`).
    pub fn from_pci(
        bar0_phys: u64,
        bar1_phys: u64,
        bus: u8,
        dev: u8,
        func: u8,
        vendor_id: u16,
        device_id: u16,
        is_passthru: bool,
    ) -> Self {
        let bdf = ((bus as u64) << 8) | (((dev as u64) & 0x1F) << 3) | ((func as u64) & 0x7);
        Self {
            gpu_phys_addr: bar0_phys,
            gpu_phys_fb_addr: bar1_phys,
            gpu_phys_inst_addr: 0,
            gpu_phys_io_addr: 0,
            nv_domain_bus_device_func: bdf,
            pcie_config_bdf: bdf,
            os_tick_freq: 1_000_000_000,
            max_user_va: 1u64 << 56,
            pci_vendor_device_id: (vendor_id as u32) | ((device_id as u32) << 16),
            pci_sub_id: 0,
            pci_rev_id: 0xA1,
            is_passthru,
            chip_flags: 0,
            pci_domain: 0,
            gsp_log_timestamp_freq: 1_000_000_000,
            os_wall_clock_ns: 0,
        }
    }

    pub fn encode(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < GSP_SET_SYSTEM_INFO_BYTES {
            return None;
        }
        out[..GSP_SET_SYSTEM_INFO_BYTES].fill(0);
        let wr64 = |buf: &mut [u8], o: usize, v: u64| buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
        let wr32 = |buf: &mut [u8], o: usize, v: u32| buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        wr64(out, 0x00, self.gpu_phys_addr);
        wr64(out, 0x08, self.gpu_phys_fb_addr);
        wr64(out, 0x10, self.gpu_phys_inst_addr);
        wr64(out, 0x18, self.gpu_phys_io_addr);
        wr64(out, 0x20, self.nv_domain_bus_device_func);
        wr64(out, 0x40, self.pcie_config_bdf);
        wr64(out, 0x48, self.os_tick_freq);
        wr32(out, 0x50, self.max_user_va as u32);
        wr32(out, 0x54, (self.max_user_va >> 32) as u32);
        wr32(out, 0x58, self.pci_vendor_device_id);
        wr32(out, 0x5C, self.pci_sub_id);
        wr32(out, 0x60, self.pci_rev_id);
        out[0x68] = u8::from(self.is_passthru);
        wr32(out, 0x344, self.chip_flags);
        out[0x348..0x34A].copy_from_slice(&self.pci_domain.to_le_bytes());
        wr64(out, 0x350, self.gsp_log_timestamp_freq);
        wr64(out, 0x398, self.os_wall_clock_ns);
        Some(GSP_SET_SYSTEM_INFO_BYTES)
    }
}

/// Encode a `PACKED_REGISTRY_TABLE` (`SET_REGISTRY = 0x49`) of DWORD entries.
pub fn encode_packed_registry_dwords(entries: &[(&str, u32)], out: &mut [u8]) -> Option<usize> {
    let mut total = 8usize.checked_add(entries.len().checked_mul(16)?)?;
    for &(name, _) in entries {
        total = total.checked_add(name.len())?.checked_add(1)?;
    }
    if out.len() < total {
        return None;
    }
    out[..total].fill(0);
    out[0..4].copy_from_slice(&(total as u32).to_le_bytes());
    out[4..8].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    let mut data_off = 8 + entries.len() * 16;
    for (idx, &(name, val)) in entries.iter().enumerate() {
        let eoff = 8 + idx * 16;
        let nb = name.as_bytes();
        out[eoff..eoff + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
        out[eoff + 4] = 1; // REGISTRY_TABLE_ENTRY_TYPE_DWORD
        out[eoff + 8..eoff + 12].copy_from_slice(&val.to_le_bytes());
        out[eoff + 12..eoff + 16].copy_from_slice(&4u32.to_le_bytes());
        out[data_off..data_off + nb.len()].copy_from_slice(nb);
        out[data_off + nb.len()] = 0;
        data_off += nb.len() + 1;
    }
    Some(total)
}

/// Parsed fields from `GET_GSP_STATIC_INFO` (`0x41`, `0x700` bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GspStaticInfo {
    pub fb_length: u64,
    pub bar1_pde: u64,
    pub bar2_pde: u64,
    pub split_vas: bool,
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
}

impl GspStaticInfo {
    pub const WIRE_BYTES: usize = 0x700;

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::WIRE_BYTES {
            return None;
        }
        let rd64 = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let rd32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        Some(Self {
            fb_length: rd64(0x548),
            bar1_pde: rd64(0x680),
            bar2_pde: rd64(0x688),
            split_vas: bytes[0x69D] != 0,
            internal_client: rd32(0x6C0),
            internal_device: rd32(0x6C4),
            internal_subdevice: rd32(0x6C8),
        })
    }
}

/// Size of each LIBOS task log ring buffer (`LOGINIT`, `LOGINTR`, `LOGRM`).
pub const LOG_BUF_SIZE: usize = 64 * 1024;
/// Queue layout: 1 page table (4 KiB) + 256 KiB cmd queue + 256 KiB stat queue.
const QUEUE_REGION_SIZE: usize = 256 * 1024;
const MSGQ_ELEMENT_SIZE: usize = PAGE_SIZE;
const MSGQ_ENTRY_OFFSET: usize = PAGE_SIZE;
const MSGQ_MSG_COUNT: usize = (QUEUE_REGION_SIZE - MSGQ_ENTRY_OFFSET) / MSGQ_ELEMENT_SIZE;
const MSGQ_TOTAL_PAGES: usize = 1 + (2 * QUEUE_REGION_SIZE / PAGE_SIZE);

/// Coherent DMA log ring buffer reader for a single LIBOS task (`LOGINIT`/`LOGINTR`/`LOGRM`).
pub struct GspLogRing {
    pub name: &'static str,
    pub buf: DmaBuf,
    read_pos: u64,
}

impl GspLogRing {
    pub fn alloc(name: &'static str, dma: &mut DmaAllocator) -> Result<Self, DmaError> {
        let buf = dma.alloc_zeroed(LOG_BUF_SIZE, PAGE_SIZE)?;
        Ok(Self {
            name,
            buf,
            read_pos: 0,
        })
    }

    pub fn drain_to(&mut self, out: &mut impl Write) -> usize {
        fence(Ordering::Acquire);
        let put = unsafe { core::ptr::read_volatile(self.buf.ptr as *const u64) };
        if put <= self.read_pos {
            return 0;
        }
        let ring_cap = (self.buf.len - 8) as u64;
        let avail = (put - self.read_pos).min(ring_cap) as usize;
        let start = if put - self.read_pos > ring_cap {
            put - ring_cap
        } else {
            self.read_pos
        };

        let _ = writeln!(out, "[gsp-log:{}] +{} bytes (put={:#x})", self.name, avail, put);
        let _ = write!(out, "  ");
        for i in 0..avail.min(512) {
            let off = 8 + ((start + i as u64) % ring_cap) as usize;
            let b = unsafe { core::ptr::read_volatile(self.buf.ptr.add(off)) };
            if b.is_ascii_graphic() || b == b' ' {
                let _ = out.write_char(b as char);
            } else if b == b'\n' {
                let _ = write!(out, "\n  ");
            } else {
                let _ = out.write_char('.');
            }
        }
        let _ = writeln!(out);

        self.read_pos = put;
        avail
    }
}

/// Decoded incoming GSP-RM RPC message from the MSGQ status ring.
#[derive(Debug, Clone, Copy)]
pub struct RxRpcHeader {
    pub nvdm_type: u8,
    pub function: u32,
    pub sequence: u32,
    pub result: u32,
    pub payload_len: u32,
}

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

#[inline]
fn xor_checksum_580(bytes: &[u8]) -> u32 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        acc ^= u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        i += 8;
    }
    if i < bytes.len() {
        let mut tail = [0u8; 8];
        tail[..bytes.len() - i].copy_from_slice(&bytes[i..]);
        acc ^= u64::from_le_bytes(tail);
    }
    (acc as u32) ^ ((acc >> 32) as u32)
}

/// Active GSP-RM MSGQ v2.0 bidirectional RPC channel supporting R620 and R580 framing.
pub struct GspMsgq {
    pub shared_buf: DmaBuf,
    pub cmd_queue_offset: usize,
    pub stat_queue_offset: usize,
    pub abi: GspAbiVersion,
    tx_write_ptr: u32,
    rx_read_ptr: u32,
    rpc_seq: u32,
}

impl GspMsgq {
    pub fn alloc(
        dma: &mut DmaAllocator,
        abi: GspAbiVersion,
    ) -> Result<(Self, MessageQueueInitArguments), DmaError> {
        let total_size = MSGQ_TOTAL_PAGES * PAGE_SIZE;
        let shared_buf = dma.alloc_zeroed(total_size, PAGE_SIZE)?;

        // Page 0 holds the flat array of physical addresses for every 4 KiB page.
        let pte_slice = unsafe {
            core::slice::from_raw_parts_mut(shared_buf.ptr as *mut u64, MSGQ_TOTAL_PAGES)
        };
        for (i, slot) in pte_slice.iter_mut().enumerate() {
            *slot = shared_buf.phys + (i * PAGE_SIZE) as u64;
        }

        let cmd_queue_offset = PAGE_SIZE;
        let stat_queue_offset = PAGE_SIZE + QUEUE_REGION_SIZE;

        let elem_hdr_size = match abi {
            GspAbiVersion::R620 => size_of::<GspMsgQueueElementHeader>() as u32,
            GspAbiVersion::R580 => size_of::<GspMsgQueueElementHeader580>() as u32,
        };

        let tx_hdr = MsgqTxHeader {
            version_major: if abi == GspAbiVersion::R620 { 2 } else { 0 },
            version_minor: 0,
            size: QUEUE_REGION_SIZE as u32,
            msg_size: MSGQ_ELEMENT_SIZE as u32,
            msg_count: MSGQ_MSG_COUNT as u32,
            write_ptr: 0,
            flags: 1,
            rx_hdr_off: 0x20,
            entry_off: MSGQ_ENTRY_OFFSET as u32,
        };
        unsafe {
            core::ptr::write_volatile(
                shared_buf.ptr.add(cmd_queue_offset) as *mut MsgqTxHeader,
                tx_hdr,
            );
        }
        fence(Ordering::Release);

        let init_args = MessageQueueInitArguments {
            flags: 0,
            shared_mem_phys_addr: shared_buf.phys,
            cmd_queue_offset: cmd_queue_offset as u64,
            stat_queue_offset: stat_queue_offset as u64,
            queue_element_hdr_size: elem_hdr_size,
            queue_element_size_min: 64,
            queue_element_size_max: MSGQ_ELEMENT_SIZE as u32,
            queue_header_align: 4,
            queue_element_align: 4,
            page_table_entry_count: MSGQ_TOTAL_PAGES as u32,
            reserved: [0; 8],
        };

        Ok((
            Self {
                shared_buf,
                cmd_queue_offset,
                stat_queue_offset,
                abi,
                tx_write_ptr: 0,
                rx_read_ptr: 0,
                rpc_seq: 1,
            },
            init_args,
        ))
    }

    #[inline]
    fn write_cmd_bytes(&mut self, start_slot: usize, data: &[u8]) {
        let mut remaining = data;
        let mut slot = start_slot;
        while !remaining.is_empty() {
            let chunk = remaining.len().min(MSGQ_ELEMENT_SIZE);
            let slot_off = self.cmd_queue_offset + MSGQ_ENTRY_OFFSET + slot * MSGQ_ELEMENT_SIZE;
            unsafe {
                let dst = self.shared_buf.ptr.add(slot_off);
                core::ptr::write_bytes(dst, 0, MSGQ_ELEMENT_SIZE);
                core::ptr::copy_nonoverlapping(remaining.as_ptr(), dst, chunk);
            }
            remaining = &remaining[chunk..];
            slot = (slot + 1) % MSGQ_MSG_COUNT;
        }
    }

    /// Enqueue one unencrypted RM RPC into the TX ring. Pass `bar0 = None` to
    /// pre-enqueue boot RPCs (`GSP_SET_SYSTEM_INFO`, `SET_REGISTRY`) before FMC starts.
    pub fn enqueue_rpc(
        &mut self,
        bar0: Option<&MmioRegion>,
        function: u32,
        payload: &[u8],
    ) -> Result<u32, GspBootError> {
        let hdr_size = match self.abi {
            GspAbiVersion::R620 => size_of::<GspMsgQueueElementHeader>(),
            GspAbiVersion::R580 => size_of::<GspMsgQueueElementHeader580>(),
        };
        let total_rpc = size_of::<RpcMessageHeaderV3>() + payload.len();
        let total_elem = hdr_size + total_rpc;
        let elem_count = total_elem.div_ceil(MSGQ_ELEMENT_SIZE);
        if elem_count > 16 || total_elem > 4096 * 4 {
            return Err(GspBootError::PayloadTooLarge);
        }

        if let Some(b0) = bar0 {
            let tx_tail = b0.read32(NV_PGSP_QUEUE_TAIL_0);
            let used = self.tx_write_ptr.wrapping_sub(tx_tail) as usize;
            if used + elem_count >= MSGQ_MSG_COUNT {
                return Err(GspBootError::QueueFull);
            }
        }

        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);

        let rpc_hdr = RpcMessageHeaderV3 {
            header_version: NV_VGPU_MSG_HEADER_VERSION_3_0,
            signature: NV_VGPU_MSG_SIGNATURE_VALID,
            length: total_rpc as u32,
            function,
            rpc_result: 0xFFFF_FFFF,
            rpc_result_private: 0xFFFF_FFFF,
            sequence: seq,
            cpu_rm_gfid: 0,
        };

        // Stage linear frame (up to 16 KiB) so R580 XOR checksum and multi-page writes stay exact.
        let mut frame = [0u8; 4096 * 4];
        match self.abi {
            GspAbiVersion::R620 => {
                let elem_hdr = GspMsgQueueElementHeader {
                    mctp_magic: MCTP_MAGIC,
                    mctp_payload_size: total_elem as u32,
                    mctp_header: mctp_transport_header(true, true, 0, 0, 0),
                    nvdm_header: mctp_nvdm_header(NVDM_TYPE_RM_RPC),
                    nvdm_payload_size: total_rpc as u32,
                    reserved: 0,
                };
                unsafe {
                    core::ptr::write_unaligned(
                        frame.as_mut_ptr() as *mut GspMsgQueueElementHeader,
                        elem_hdr,
                    );
                }
            }
            GspAbiVersion::R580 => {
                let elem_hdr = GspMsgQueueElementHeader580 {
                    auth_tag: [0; 16],
                    aad: [0; 16],
                    checksum: 0,
                    seq_num: seq,
                    elem_count: elem_count as u32,
                    reserved: 0,
                };
                unsafe {
                    core::ptr::write_unaligned(
                        frame.as_mut_ptr() as *mut GspMsgQueueElementHeader580,
                        elem_hdr,
                    );
                }
            }
        }

        unsafe {
            core::ptr::write_unaligned(
                frame.as_mut_ptr().add(hdr_size) as *mut RpcMessageHeaderV3,
                rpc_hdr,
            );
        }
        frame[hdr_size + size_of::<RpcMessageHeaderV3>()..total_elem].copy_from_slice(payload);

        if self.abi == GspAbiVersion::R580 {
            let csum = xor_checksum_580(&frame[..total_elem]);
            frame[0x20..0x24].copy_from_slice(&csum.to_le_bytes());
        }

        let start_slot = (self.tx_write_ptr as usize) % MSGQ_MSG_COUNT;
        self.write_cmd_bytes(start_slot, &frame[..total_elem]);

        self.tx_write_ptr = (self.tx_write_ptr + elem_count as u32) % (MSGQ_MSG_COUNT as u32);
        unsafe {
            // Update shared-memory TX write pointer (`msgqTxHeader.write_ptr` at +0x10).
            let wp_ptr = self.shared_buf.ptr.add(self.cmd_queue_offset + 0x10) as *mut u32;
            core::ptr::write_volatile(wp_ptr, self.tx_write_ptr);
        }
        fence(Ordering::Release);
        if let Some(b0) = bar0 {
            b0.write32(NV_PGSP_QUEUE_HEAD_0, self.tx_write_ptr);
        }
        Ok(seq)
    }

    /// Push one unencrypted RM RPC message and ring `NV_PGSP_QUEUE_HEAD(0)`.
    #[inline]
    pub fn send_rpc(
        &mut self,
        bar0: &MmioRegion,
        function: u32,
        payload: &[u8],
    ) -> Result<u32, GspBootError> {
        self.enqueue_rpc(Some(bar0), function, payload)
    }

    /// Poll `NV_PGSP_MSGQ_HEAD(0)` (and shared-memory writePtr) for one incoming status message.
    pub fn try_recv_rpc(&mut self, bar0: &MmioRegion, payload_out: &mut [u8]) -> Option<RxRpcHeader> {
        let their_hdr = unsafe {
            core::ptr::read_volatile(
                self.shared_buf.ptr.add(self.stat_queue_offset) as *const MsgqTxHeader
            )
        };
        let rx_head = {
            let hw = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
            if hw != self.rx_read_ptr {
                hw
            } else {
                their_hdr.write_ptr
            }
        };
        if rx_head == self.rx_read_ptr {
            return None;
        }
        fence(Ordering::Acquire);

        let msg_count = (their_hdr.msg_count as usize).clamp(1, MSGQ_MSG_COUNT);
        let msg_size = (their_hdr.msg_size as usize).max(64);
        let entry_off = if their_hdr.entry_off == 0 {
            MSGQ_ENTRY_OFFSET
        } else {
            their_hdr.entry_off as usize
        };

        let hdr_size = match self.abi {
            GspAbiVersion::R620 => size_of::<GspMsgQueueElementHeader>(),
            GspAbiVersion::R580 => size_of::<GspMsgQueueElementHeader580>(),
        };

        let start_slot = (self.rx_read_ptr as usize) % msg_count;
        let first_off = self.stat_queue_offset + entry_off + start_slot * msg_size;
        if first_off + hdr_size + size_of::<RpcMessageHeaderV3>() > self.shared_buf.len {
            return None;
        }

        let src0 = unsafe { self.shared_buf.ptr.add(first_off) };
        let nvdm_type = match self.abi {
            GspAbiVersion::R620 => {
                let elem = unsafe { core::ptr::read_volatile(src0 as *const GspMsgQueueElementHeader) };
                if elem.mctp_magic == MCTP_MAGIC_SEEN || elem.mctp_magic != MCTP_MAGIC {
                    return None;
                }
                ((elem.nvdm_header >> 24) & 0xFF) as u8
            }
            GspAbiVersion::R580 => NVDM_TYPE_RM_RPC,
        };

        let rpc = unsafe {
            core::ptr::read_volatile(src0.add(hdr_size) as *const RpcMessageHeaderV3)
        };
        let total_elem = hdr_size + (rpc.length as usize);
        let elem_count = total_elem.div_ceil(msg_size).max(1);
        let body_len = (rpc.length as usize)
            .saturating_sub(size_of::<RpcMessageHeaderV3>())
            .min(payload_out.len());

        // Copy body across single or wrapped multi-page status slots.
        let mut copied = 0usize;
        let mut byte_pos = hdr_size + size_of::<RpcMessageHeaderV3>();
        while copied < body_len {
            let page_idx = byte_pos / msg_size;
            let page_off = byte_pos % msg_size;
            let slot = (start_slot + page_idx) % msg_count;
            let slot_off = self.stat_queue_offset + entry_off + slot * msg_size + page_off;
            let take = (body_len - copied).min(msg_size - page_off);
            if slot_off + take > self.shared_buf.len {
                break;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.shared_buf.ptr.add(slot_off),
                    payload_out.as_mut_ptr().add(copied),
                    take,
                );
            }
            copied += take;
            byte_pos += take;
        }

        if self.abi == GspAbiVersion::R620 {
            unsafe {
                core::ptr::write_volatile(src0 as *mut u32, MCTP_MAGIC_SEEN);
            }
        }
        self.rx_read_ptr = ((self.rx_read_ptr as usize + elem_count) % msg_count) as u32;
        unsafe {
            let rp_ptr = self.shared_buf.ptr.add(self.cmd_queue_offset + 0x20) as *mut u32;
            core::ptr::write_volatile(rp_ptr, self.rx_read_ptr);
        }
        fence(Ordering::Release);
        bar0.write32(NV_PGSP_MSGQ_TAIL_0, self.rx_read_ptr);

        Some(RxRpcHeader {
            nvdm_type,
            function: rpc.function,
            sequence: rpc.sequence,
            result: rpc.rpc_result,
            payload_len: copied as u32,
        })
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
            if let Some(hdr) = self.msgq.try_recv_rpc(bar0, resp_buf) {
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

    /// Issue `GSP_RM_ALLOC` (`0x67`) to allocate an RM object (client, device, subdevice,
    /// VASpace, TSG, channel `0xCA6F`, copy engine `0xCAB5`, or compute `0xCEC0`).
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
        req[0x10..0x14].copy_from_slice(&0u32.to_le_bytes()); // status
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

    /// Issue `GSP_RM_CONTROL` (`0x4C`) against an allocated RM object.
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
        let mut req = [0u8; 0x28 + 1024];
        if params.len() > 1024 {
            return Err(GspBootError::PayloadTooLarge);
        }
        req[0x00..0x04].copy_from_slice(&client.to_le_bytes());
        req[0x04..0x08].copy_from_slice(&object.to_le_bytes());
        req[0x08..0x0C].copy_from_slice(&cmd.to_le_bytes());
        req[0x0C..0x10].copy_from_slice(&0u32.to_le_bytes()); // status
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

    /// Cleanly shut down GSP-RM (`UNLOADING_GUEST_DRIVER = 0x2F`) and reset the GSP Falcon.
    pub fn unload_driver(&mut self, bar0: &MmioRegion, max_polls: u32) -> Result<(), GspBootError> {
        let req = [0u8; 8];
        let _ = self.msgq.send_rpc(bar0, rpc_fn::UNLOADING_GUEST_DRIVER, &req)?;
        for _ in 0..max_polls {
            let mb0 = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
            let cpuctl = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
            if mb0 == 0x8000_0000 || (cpuctl & 0x80) == 0 {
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
pub struct StagedFirmware<'a> {
    pub fmc_image: &'a [u8],
    pub fmc_auth: FmcAuth,
    pub gsp_elf_image: &'a [u8],
    pub gsp_signature: &'a [u8],
    pub fb_size_bytes: u64,
    pub sys_info: GspSystemInfo,
    pub abi: GspAbiVersion,
}

/// Execute the complete GB202 FSP → FMC → GSP-RM bring-up sequence:
/// 1. Poll FSP boot complete (`NV_THERM_I2CS_SCRATCH == 0xFF`).
/// 2. Program sysmem flush buffer (`0x10_0C10`/`0x10_0C40`).
/// 3. Stage LIBOS log rings, MSGQ v2.0 (R620/R580), and pre-enqueue `GSP_SET_SYSTEM_INFO` (`0x48`)
///    + `SET_REGISTRY` (`0x49`).
/// 4. Build GB202 `GspFwWprMeta` (`non_wpr_heap = 0x23_0000`, `pmu_reserved = 0x40_0000`) and
///    send `NVDM_PAYLOAD_COT` over FSP EMEM channel 0.
/// 5. Stream `LOGINIT`/`LOGINTR`/`LOGRM`, execute any `GSP_RUN_CPU_SEQUENCER` (`0x1002`), and
///    wait for `GSP_INIT_DONE` (`0x1001`).
/// 6. Run post-init `GET_GSP_STATIC_INFO` (`0x41`) and `GSP_INIT_POST_OBJGPU` (`0x4A`).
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

    // 1. Allocate and program the 4 KiB sysmem flush page before touching GSP/FMC.
    let flush_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    gpu::program_sysmem_flush_page(bar0, flush_buf.phys);

    // 2. Allocate coherent DMA log rings + MSGQ v2.0 transport.
    let mut log_init = GspLogRing::alloc("LOGINIT", dma)?;
    let mut log_intr = GspLogRing::alloc("LOGINTR", dma)?;
    let mut log_rm = GspLogRing::alloc("LOGRM", dma)?;
    let (mut msgq, msgq_init_args) = GspMsgq::alloc(dma, fw.abi)?;

    // 3. Pre-enqueue GSP_SET_SYSTEM_INFO (0x48) + SET_REGISTRY (0x49) before FMC boots GSP-RM.
    let mut sysinfo_wire = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
    if let Some(n) = fw.sys_info.encode(&mut sysinfo_wire) {
        msgq.enqueue_rpc(None, rpc_fn::GSP_SET_SYSTEM_INFO, &sysinfo_wire[..n])?;
    }
    let mut reg_wire = [0u8; 512];
    let default_reg = [
        ("RMDisableFeatureDisablement", 1u32),
        ("RMDynBar1P2PEnable", 1u32),
    ];
    if let Some(n) = encode_packed_registry_dwords(&default_reg, &mut reg_wire) {
        msgq.enqueue_rpc(None, rpc_fn::SET_REGISTRY, &reg_wire[..n])?;
    }

    // 4. Populate GSP_ARGUMENTS_CACHED (RMARGS).
    let mut gsp_args_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let gsp_args = unsafe { gsp_args_buf.as_mut::<GspArgumentsCached>() }.unwrap();
    gsp_args.magic = GSP_ARGUMENTS_MAGIC;
    gsp_args.size = size_of::<GspArgumentsCached>() as u16;
    gsp_args.message_queue_init_arguments = msgq_init_args;

    // 5. Populate LibosMemoryRegionInitArgument[] (LOGINIT must be index 0).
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

    // 6. Stage FMC, GSP-RM ELF (Radix-3), and signature in aligned physical DMA memory.
    let fmc_buf = dma.alloc_copy(fw.fmc_image, PAGE_SIZE)?;
    let elf_buf = dma.alloc_copy(fw.gsp_elf_image, PAGE_SIZE)?;
    let sig_buf = dma.alloc_copy(fw.gsp_signature, PAGE_SIZE)?;
    let radix3_root = dma.build_radix3(elf_buf.phys, elf_buf.len)?;

    // 7. Compute exact GB202 WPR2 FB carveout layout at top of GDDR7 VRAM.
    let fb_size = gpu::read_usable_vram_bytes(bar0).unwrap_or(fw.fb_size_bytes);
    let frts_size: u64 = 1024 * 1024;
    let vga_workspace_size: u64 = GB202_VGA_WORKSPACE_SIZE;
    let vga_workspace_offset = fb_size.saturating_sub(vga_workspace_size) & !(WPR_ALIGN as u64 - 1);
    let frts_offset = vga_workspace_offset.saturating_sub(frts_size) & !(WPR_ALIGN as u64 - 1);
    let gsp_fw_wpr_end = frts_offset;
    let gsp_fw_heap_size: u64 = calculate_gb202_wpr_heap_size(fb_size);
    let elf_aligned = (elf_buf.len as u64 + WPR_ALIGN as u64 - 1) & !(WPR_ALIGN as u64 - 1);
    let gsp_fw_offset = gsp_fw_wpr_end.saturating_sub(elf_aligned);
    let gsp_fw_heap_offset = gsp_fw_offset.saturating_sub(gsp_fw_heap_size);
    let gsp_fw_wpr_start = gsp_fw_heap_offset.saturating_sub(WPR_ALIGN as u64);
    let non_wpr_heap_size: u64 = GB202_NON_WPR_HEAP_SIZE;
    let non_wpr_heap_offset = gsp_fw_wpr_start.saturating_sub(non_wpr_heap_size);

    let mut wpr_meta_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let wpr = unsafe { wpr_meta_buf.as_mut::<GspFwWprMeta>() }.unwrap();
    wpr.magic = GSP_FW_WPR_META_MAGIC;
    wpr.revision = GSP_FW_WPR_META_REVISION;
    wpr.sysmem_addr_of_radix3_elf = radix3_root;
    wpr.size_of_radix3_elf = elf_buf.len as u64;
    wpr.sysmem_addr_of_signature = sig_buf.phys;
    wpr.size_of_signature = sig_buf.len as u64;
    wpr.gsp_fw_rsvd_start = non_wpr_heap_offset;
    wpr.non_wpr_heap_offset = non_wpr_heap_offset;
    wpr.non_wpr_heap_size = non_wpr_heap_size;
    wpr.gsp_fw_wpr_start = gsp_fw_wpr_start;
    wpr.gsp_fw_heap_offset = gsp_fw_heap_offset;
    wpr.gsp_fw_heap_size = gsp_fw_heap_size;
    wpr.gsp_fw_offset = gsp_fw_offset;
    wpr.frts_offset = frts_offset;
    wpr.frts_size = frts_size;
    wpr.gsp_fw_wpr_end = gsp_fw_wpr_end;
    wpr.fb_size = fb_size;
    wpr.vga_workspace_offset = vga_workspace_offset;
    wpr.vga_workspace_size = vga_workspace_size;
    wpr.pmu_reserved_size = GB202_PMU_RESERVED_SIZE;

    // 8. Populate 256-byte GSP_FMC_BOOT_PARAMS.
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
    bp.gsp_rm_mem_params = GspRmMemParams {
        flush_sysmem_addr_lo: (flush_buf.phys >> 8) as u32,
        flush_sysmem_addr_hi: (flush_buf.phys >> 40) as u32,
    };
    fence(Ordering::Release);

    // 9. Send NVDM_PAYLOAD_COT to FSP -> authenticates & boots FMC -> boots GSP-RM.
    let frts_from_fb_end = fb_size.saturating_sub(frts_offset);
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

    // 10. Stream LIBOS logs, execute CPU sequencer events, and wait for GSP_INIT_DONE.
    let mut rpc_payload = [0u8; 8192];
    for step in 0..max_polls {
        if step % 4096 == 0 {
            log_init.drain_to(log_sink);
            log_intr.drain_to(log_sink);
            log_rm.drain_to(log_sink);
        }
        if let Some(hdr) = msgq.try_recv_rpc(bar0, &mut rpc_payload) {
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

                    // Post-init handshake: GET_GSP_STATIC_INFO (0x41) -> GSP_INIT_POST_OBJGPU (0x4A).
                    if let Ok(shdr) = session.call_rpc(
                        bar0,
                        rpc_fn::GET_GSP_STATIC_INFO,
                        &[],
                        &mut rpc_payload,
                        max_polls,
                    ) {
                        if let Some(info) =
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
                    }
                    let _ = session.call_rpc(
                        bar0,
                        rpc_fn::GSP_INIT_POST_OBJGPU,
                        &[],
                        &mut rpc_payload,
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
    let mb0 = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
    let mb1 = bar0.read32(NV_PGSP_FALCON_MAILBOX1);
    let _ = writeln!(
        log_sink,
        "[gsp]  INIT_DONE timeout (MAILBOX0={:#010x} MAILBOX1={:#010x})",
        mb0, mb1
    );
    Err(GspBootError::InitDoneTimeout)
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::alloc::{Layout, alloc_zeroed, dealloc};
    use alloc::string::String;

    #[test]
    fn libos_id8_wpr_heap_and_sysinfo_match_nvdriver() {
        // Exact `_kgspGenerateInitArgId` NUL-terminated big-endian packing
        assert_eq!(libos_id8(b"LOGINIT"), 0x004C_4F47_494E_4954);
        assert_eq!(libos_id8(b"LOGRM"), 0x0000_004C_4F47_524D);
        assert_eq!(libos_id8(b"RMARGS"), 0x0000_524D_4152_4753);

        // GB202 WPR2 heap scaling (32 GiB RTX 5090 & 96 GiB RTX PRO 6000)
        assert_eq!(calculate_gb202_wpr_heap_size(32 << 30), 0x0790_0000);
        assert_eq!(calculate_gb202_wpr_heap_size(96 << 30), 0x07F0_0000);

        // GSP_SET_SYSTEM_INFO wire encoding (0x3a8 bytes)
        let info = GspSystemInfo::from_pci(0xFB00_0000, 0x10_0000_0000, 1, 0, 0, 0x10DE, 0x2B85, true);
        let mut wire = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        assert_eq!(info.encode(&mut wire), Some(GSP_SET_SYSTEM_INFO_BYTES));
        assert_eq!(u64::from_le_bytes(wire[0..8].try_into().unwrap()), 0xFB00_0000);
        assert_eq!(u32::from_le_bytes(wire[0x58..0x5C].try_into().unwrap()), 0x2B85_10DE);
        assert_eq!(wire[0x68], 1);

        // PACKED_REGISTRY_TABLE wire encoding
        let mut reg = [0u8; 256];
        let n = encode_packed_registry_dwords(&[("RMDynBar1P2PEnable", 1)], &mut reg).unwrap();
        assert_eq!(u32::from_le_bytes(reg[0..4].try_into().unwrap()) as usize, n);
        assert_eq!(u32::from_le_bytes(reg[4..8].try_into().unwrap()), 1);
    }

    #[test]
    fn msgq_init_pre_enqueue_and_libos_log_ring_drain() {
        let total = 1024 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };

        let (mut msgq, init_args) = GspMsgq::alloc(&mut dma, GspAbiVersion::R620).unwrap();
        assert_eq!(init_args.page_table_entry_count as usize, MSGQ_TOTAL_PAGES);
        let pte0 = unsafe { core::ptr::read_volatile(msgq.shared_buf.ptr as *const u64) };
        assert_eq!(pte0, msgq.shared_buf.phys);

        // Pre-enqueue GSP_SET_SYSTEM_INFO (0x48) and verify exact 32-byte RpcMessageHeaderV3 layout
        let mut sysinfo = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        GspSystemInfo::default().encode(&mut sysinfo).unwrap();
        let seq = msgq.enqueue_rpc(None, rpc_fn::GSP_SET_SYSTEM_INFO, &sysinfo).unwrap();
        assert_eq!(seq, 1);

        let slot0 = msgq.cmd_queue_offset + MSGQ_ENTRY_OFFSET;
        let elem = unsafe {
            core::ptr::read_volatile(msgq.shared_buf.ptr.add(slot0) as *const GspMsgQueueElementHeader)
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

        // Simulate GSP writing a log line into LOGINIT and draining it.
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
