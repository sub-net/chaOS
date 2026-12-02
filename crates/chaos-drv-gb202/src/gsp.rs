//! NVIDIA Blackwell (GB202) GSP-RM boot arguments, WPR2 metadata, MSGQ v2.0
//! shared-memory RPC transport, and LIBOS log ring reader.
//!
//! All structure layouts match NVIDIA's MIT-licensed `open-gpu-kernel-modules`
//! headers (`gspifpub.h`, `gsp_fw_wpr_meta.h`, `gsp_init_args.h`,
//! `libos_init_args.h`, `msgq_priv.h`, `message_queue_priv.h`).

use core::fmt::Write;
use core::mem::size_of;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE, WPR_ALIGN};
use chaos_pci::MmioRegion;
use crate::firmware::FmcAuth;
use crate::fsp::{
    self, FspError, NVDM_TYPE_RM_RPC, NvdmPayloadCot, mctp_nvdm_header, mctp_transport_header,
};

/// GSP BAR0 queue and mailbox registers (`dev_gsp.h`).
pub const NV_PGSP_FALCON_MAILBOX0: usize = 0x0011_0040;
pub const NV_PGSP_FALCON_MAILBOX1: usize = 0x0011_0044;
pub const NV_PGSP_QUEUE_HEAD_0: usize = 0x0011_0C00;
pub const NV_PGSP_QUEUE_TAIL_0: usize = 0x0011_0C04;
pub const NV_PGSP_MSGQ_HEAD_0: usize = 0x0011_0C80;
pub const NV_PGSP_MSGQ_TAIL_0: usize = 0x0011_0C84;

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

/// Key vGPU / GSP-RM RPC function and event IDs (`rpc_global_enums.h`).
pub const NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO: u32 = 72;
pub const NV_VGPU_MSG_EVENT_GSP_INIT_DONE: u32 = 0x1001;

/// `GSP_DMA_TARGET` aperture enum (`gspifpub.h`).
pub const GSP_DMA_TARGET_LOCAL_FB: u32 = 0;
pub const GSP_DMA_TARGET_COHERENT_SYSTEM: u32 = 1;

/// `LibosMemoryRegionKind` & `LibosMemoryRegionLoc` (`libos_init_args.h`).
pub const LIBOS_MEM_KIND_NONE: u8 = 0;
pub const LIBOS_MEM_KIND_CONTIGUOUS: u8 = 1;
pub const LIBOS_MEM_KIND_RADIX3: u8 = 2;
pub const LIBOS_MEM_LOC_SYSMEM: u8 = 1;

/// Pack an up-to-8-byte ASCII tag into LIBOS big-endian `id8` format.
pub const fn libos_id8(tag: &[u8]) -> u64 {
    let mut out = 0u64;
    let mut i = 0;
    while i < 8 && i < tag.len() {
        out = (out << 8) | (tag[i] as u64);
        i += 1;
    }
    while i < 8 {
        out <<= 8;
        i += 1;
    }
    out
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

/// `LibosMemoryRegionInitArgument` (`libos_init_args.h`).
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

/// `msgqTxHeader` — NVIDIA MSGQ Protocol v2.0 (`msgq_priv.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MsgqTxHeader {
    pub version_major: u16,
    pub version_minor: u16,
    pub size: u32,
    pub msg_size: u32,
    pub msg_count: u32,
    pub entry_off: u32,
    pub reserved: [u32; 3],
}

/// Plaintext `GSP_MSG_QUEUE_ELEMENT` header (`message_queue_priv.h`, 24 bytes).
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

/// vGPU / GSP-RM RPC v3.0 message header (`rpc_headers.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RpcMessageHeaderV3 {
    pub signature: u32,
    pub header_version: u32,
    pub rpc_result: u32,
    pub rpc_result_private: u32,
    pub sequence: u32,
    pub function: u32,
    pub length: u32,
}

const _: () = {
    assert!(size_of::<GspFmcBootParams>() == 256);
    assert!(size_of::<GspFwWprMeta>() == 256);
    assert!(size_of::<LibosMemoryRegionInitArgument>() == 32);
    assert!(size_of::<GspArgumentsCached>() <= 4096);
    assert!(size_of::<MsgqTxHeader>() == 32);
    assert!(size_of::<GspMsgQueueElementHeader>() == 24);
    assert!(size_of::<RpcMessageHeaderV3>() == 28);
};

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

    /// Stream newly written LIBOS log records (64-bit put counter at offset 0,
    /// ring data at `8..LOG_BUF_SIZE`) to `out` (typically COM1 serial).
    /// Returns the number of new bytes drained.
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

        let _ = writeln!(
            out,
            "[gsp-log:{}] +{} bytes (put={:#x})",
            self.name, avail, put
        );
        // Emit readable ASCII runs (falling back to `.` for binary log arguments).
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
    InitDoneTimeout,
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

/// Active GSP-RM MSGQ v2.0 bidirectional RPC channel.
pub struct GspMsgq {
    pub shared_buf: DmaBuf,
    pub cmd_queue_offset: usize,
    pub stat_queue_offset: usize,
    tx_write_ptr: u32,
    rx_read_ptr: u32,
    rpc_seq: u32,
}

impl GspMsgq {
    /// Allocate and initialize the page table, TX command queue header, and RX
    /// status queue backing area in coherent physical DMA RAM.
    pub fn alloc(dma: &mut DmaAllocator) -> Result<(Self, MessageQueueInitArguments), DmaError> {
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

        // Write our TX MsgqTxHeader at the start of the command queue.
        let tx_hdr = MsgqTxHeader {
            version_major: 2,
            version_minor: 0,
            size: QUEUE_REGION_SIZE as u32,
            msg_size: MSGQ_ELEMENT_SIZE as u32,
            msg_count: MSGQ_MSG_COUNT as u32,
            entry_off: MSGQ_ENTRY_OFFSET as u32,
            reserved: [0; 3],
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
            queue_element_hdr_size: size_of::<GspMsgQueueElementHeader>() as u32,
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
                tx_write_ptr: 0,
                rx_read_ptr: 0,
                rpc_seq: 1,
            },
            init_args,
        ))
    }

    /// Push one unencrypted RM RPC message into the TX command queue and ring
    /// `NV_PGSP_QUEUE_HEAD(0)` to interrupt GSP-RM.
    pub fn send_rpc(
        &mut self,
        bar0: &MmioRegion,
        function: u32,
        payload: &[u8],
    ) -> Result<u32, GspBootError> {
        let total_rpc = size_of::<RpcMessageHeaderV3>() + payload.len();
        let total_elem = size_of::<GspMsgQueueElementHeader>() + total_rpc;
        if total_elem > MSGQ_ELEMENT_SIZE {
            return Err(GspBootError::PayloadTooLarge);
        }

        let tx_tail = bar0.read32(NV_PGSP_QUEUE_TAIL_0);
        if self.tx_write_ptr.wrapping_sub(tx_tail) >= MSGQ_MSG_COUNT as u32 {
            return Err(GspBootError::QueueFull);
        }

        let slot = (self.tx_write_ptr as usize) % MSGQ_MSG_COUNT;
        let slot_off = self.cmd_queue_offset + MSGQ_ENTRY_OFFSET + slot * MSGQ_ELEMENT_SIZE;
        let seq = self.rpc_seq;
        self.rpc_seq = self.rpc_seq.wrapping_add(1);

        let elem_hdr = GspMsgQueueElementHeader {
            mctp_magic: MCTP_MAGIC,
            mctp_payload_size: (total_elem - 16) as u32,
            mctp_header: mctp_transport_header(true, true, 0, 0, 0),
            nvdm_header: mctp_nvdm_header(NVDM_TYPE_RM_RPC),
            nvdm_payload_size: total_rpc as u32,
            reserved: 0,
        };
        let rpc_hdr = RpcMessageHeaderV3 {
            signature: NV_VGPU_MSG_SIGNATURE_VALID,
            header_version: NV_VGPU_MSG_HEADER_VERSION_3_0,
            rpc_result: 0,
            rpc_result_private: 0,
            sequence: seq,
            function,
            length: total_rpc as u32,
        };

        unsafe {
            let dst = self.shared_buf.ptr.add(slot_off);
            core::ptr::write_bytes(dst, 0, MSGQ_ELEMENT_SIZE);
            core::ptr::write_volatile(dst as *mut GspMsgQueueElementHeader, elem_hdr);
            core::ptr::write_volatile(
                dst.add(size_of::<GspMsgQueueElementHeader>()) as *mut RpcMessageHeaderV3,
                rpc_hdr,
            );
            let payload_dst =
                dst.add(size_of::<GspMsgQueueElementHeader>() + size_of::<RpcMessageHeaderV3>());
            core::ptr::copy_nonoverlapping(payload.as_ptr(), payload_dst, payload.len());
        }

        fence(Ordering::Release);
        self.tx_write_ptr = self.tx_write_ptr.wrapping_add(1);
        bar0.write32(NV_PGSP_QUEUE_HEAD_0, self.tx_write_ptr);
        Ok(seq)
    }

    /// Poll `NV_PGSP_MSGQ_HEAD(0)` for one incoming status queue message.
    pub fn try_recv_rpc(&mut self, bar0: &MmioRegion, payload_out: &mut [u8]) -> Option<RxRpcHeader> {
        let rx_head = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
        if rx_head == self.rx_read_ptr {
            return None;
        }
        fence(Ordering::Acquire);

        let their_hdr = unsafe {
            core::ptr::read_volatile(
                self.shared_buf.ptr.add(self.stat_queue_offset) as *const MsgqTxHeader
            )
        };
        let msg_count = (their_hdr.msg_count as usize).max(1);
        let msg_size = (their_hdr.msg_size as usize).max(64);
        let entry_off = their_hdr.entry_off as usize;

        let slot = (self.rx_read_ptr as usize) % msg_count;
        let slot_off = self.stat_queue_offset + entry_off + slot * msg_size;
        if slot_off + size_of::<GspMsgQueueElementHeader>() + size_of::<RpcMessageHeaderV3>()
            > self.shared_buf.len
        {
            return None;
        }

        let src = unsafe { self.shared_buf.ptr.add(slot_off) };
        let elem = unsafe { core::ptr::read_volatile(src as *const GspMsgQueueElementHeader) };
        let rpc = unsafe {
            core::ptr::read_volatile(
                src.add(size_of::<GspMsgQueueElementHeader>()) as *const RpcMessageHeaderV3
            )
        };

        let body_len = (rpc.length as usize)
            .saturating_sub(size_of::<RpcMessageHeaderV3>())
            .min(payload_out.len());
        if body_len > 0 {
            let body_src = unsafe {
                src.add(size_of::<GspMsgQueueElementHeader>() + size_of::<RpcMessageHeaderV3>())
            };
            unsafe {
                core::ptr::copy_nonoverlapping(body_src, payload_out.as_mut_ptr(), body_len);
            }
        }

        // Mark slot seen and advance RX tail pointer.
        unsafe {
            core::ptr::write_volatile(src as *mut u32, MCTP_MAGIC_SEEN);
        }
        fence(Ordering::Release);
        self.rx_read_ptr = self.rx_read_ptr.wrapping_add(1);
        bar0.write32(NV_PGSP_MSGQ_TAIL_0, self.rx_read_ptr);

        Some(RxRpcHeader {
            nvdm_type: ((elem.nvdm_header >> 24) & 0xFF) as u8,
            function: rpc.function,
            sequence: rpc.sequence,
            result: rpc.rpc_result,
            payload_len: body_len as u32,
        })
    }
}

/// Complete live GSP-RM session returned after Milestone 2 boot succeeds.
pub struct GspSession {
    pub msgq: GspMsgq,
    pub log_init: GspLogRing,
    pub log_intr: GspLogRing,
    pub log_rm: GspLogRing,
    pub fb_size_bytes: u64,
    pub fsp_ucode_major: u8,
    pub fsp_ucode_minor: u8,
}

/// Inputs supplied from locally staged NVIDIA firmware on the UEFI ESP.
pub struct StagedFirmware<'a> {
    pub fmc_image: &'a [u8],
    pub fmc_auth: FmcAuth,
    pub gsp_elf_image: &'a [u8],
    pub gsp_signature: &'a [u8],
    pub fb_size_bytes: u64,
}

/// Execute the full GB202 Milestone 2 bring-up sequence:
/// 1. Poll FSP boot complete (`NV_THERM_I2CS_SCRATCH == 0xFF`).
/// 2. Stage FMC, GSP-RM ELF (Radix-3), WPR2 metadata, LIBOS init args, log
///    rings, and MSGQ v2.0 in coherent physical DMA memory.
/// 3. Send `NVDM_PAYLOAD_COT` over FSP EMEM channel 0 and verify FSP ack.
/// 4. Stream `LOGINIT`/`LOGINTR`/`LOGRM` over `log_sink` while polling MSGQ
///    for `NV_VGPU_MSG_EVENT_GSP_INIT_DONE` (`0x1001`).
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

    // 1. Allocate coherent DMA log rings + MSGQ v2.0 transport.
    let mut log_init = GspLogRing::alloc("LOGINIT", dma)?;
    let mut log_intr = GspLogRing::alloc("LOGINTR", dma)?;
    let mut log_rm = GspLogRing::alloc("LOGRM", dma)?;
    let (mut msgq, msgq_init_args) = GspMsgq::alloc(dma)?;

    // 2. Populate GSP_ARGUMENTS_CACHED (RMARGS).
    let mut gsp_args_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let gsp_args = unsafe { gsp_args_buf.as_mut::<GspArgumentsCached>() }.unwrap();
    gsp_args.magic = GSP_ARGUMENTS_MAGIC;
    gsp_args.size = size_of::<GspArgumentsCached>() as u16;
    gsp_args.message_queue_init_arguments = msgq_init_args;

    // 3. Populate LibosMemoryRegionInitArgument[] (LOGINIT must be index 0).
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

    // 4. Copy FMC, GSP-RM ELF, and signature into aligned physical DMA buffers
    //    and construct the Radix-3 page table for the GSP-RM ELF.
    let fmc_buf = dma.alloc_copy(fw.fmc_image, PAGE_SIZE)?;
    let elf_buf = dma.alloc_copy(fw.gsp_elf_image, PAGE_SIZE)?;
    let sig_buf = dma.alloc_copy(fw.gsp_signature, PAGE_SIZE)?;
    let radix3_root = dma.build_radix3(elf_buf.phys, elf_buf.len)?;

    // 5. Compute WPR2 FB carveout layout at top of GDDR7 VRAM (128 KiB aligned).
    let fb_size = fw.fb_size_bytes;
    let frts_size: u64 = 1024 * 1024; // 1 MiB FRTS
    let vga_workspace_size: u64 = 128 * 1024;
    let vga_workspace_offset = fb_size.saturating_sub(vga_workspace_size) & !(WPR_ALIGN as u64 - 1);
    let frts_offset = vga_workspace_offset.saturating_sub(frts_size) & !(WPR_ALIGN as u64 - 1);
    let gsp_fw_wpr_end = frts_offset;
    let gsp_fw_heap_size: u64 = 128 * 1024 * 1024; // 128 MiB WPR heap
    let elf_aligned = (elf_buf.len as u64 + WPR_ALIGN as u64 - 1) & !(WPR_ALIGN as u64 - 1);
    let gsp_fw_offset = gsp_fw_wpr_end.saturating_sub(elf_aligned);
    let gsp_fw_heap_offset = gsp_fw_offset.saturating_sub(gsp_fw_heap_size);
    let gsp_fw_wpr_start = gsp_fw_heap_offset.saturating_sub(WPR_ALIGN as u64);
    let non_wpr_heap_size: u64 = 2 * 1024 * 1024;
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

    // 6. Populate 256-byte GSP_FMC_BOOT_PARAMS.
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
    fence(Ordering::Release);

    // 7. Send NVDM_PAYLOAD_COT to FSP -> verifies & boots FMC -> boots GSP-RM.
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
        "[fsp]  sending COT (fmc={:#x}, boot_params={:#x}, radix3={:#x})",
        fmc_buf.phys, boot_params_buf.phys, radix3_root
    );
    let fsp_resp = fsp::send_cot_and_boot_fmc(bar0, &cot, max_polls)?;
    let _ = writeln!(
        log_sink,
        "[fsp]  COT accepted (task={}, err={})",
        { fsp_resp.task_id },
        { fsp_resp.error_code }
    );

    // 8. Stream LIBOS log rings and poll MSGQ until NV_VGPU_MSG_EVENT_GSP_INIT_DONE.
    let mut rpc_payload = [0u8; 256];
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
            if hdr.function == NV_VGPU_MSG_EVENT_GSP_INIT_DONE {
                log_init.drain_to(log_sink);
                log_intr.drain_to(log_sink);
                log_rm.drain_to(log_sink);
                let _ = writeln!(
                    log_sink,
                    "[gsp]  INIT_DONE received (fb={} MiB)",
                    fb_size / (1024 * 1024)
                );
                return Ok(GspSession {
                    msgq,
                    log_init,
                    log_intr,
                    log_rm,
                    fb_size_bytes: fb_size,
                    fsp_ucode_major: diag.ucode_major,
                    fsp_ucode_minor: diag.ucode_minor,
                });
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
    fn msgq_init_and_libos_log_ring_drain() {
        let total = 1024 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };

        // Verify libos_id8 big-endian encoding matches NVIDIA's _kgspGenerateInitArgId.
        assert_eq!(libos_id8(b"LOGINIT"), 0x4C4F_4749_4E49_5400);
        assert_eq!(libos_id8(b"RMARGS"), 0x524D_4152_4753_0000);

        // Verify MSGQ page table and TX header setup.
        let (msgq, init_args) = GspMsgq::alloc(&mut dma).unwrap();
        assert_eq!(init_args.page_table_entry_count as usize, MSGQ_TOTAL_PAGES);
        let pte0 = unsafe { core::ptr::read_volatile(msgq.shared_buf.ptr as *const u64) };
        assert_eq!(pte0, msgq.shared_buf.phys);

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
