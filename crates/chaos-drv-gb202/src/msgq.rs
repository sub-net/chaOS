//! NVIDIA GSP-RM MSGQ v2.0 shared-memory transport (R620 MCTP+NVDM and R580)
//! and LIBOS log ring reader (`LOGINIT`/`LOGINTR`/`LOGRM`).

use core::fmt::Write;
use core::mem::size_of;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::fsp::{NVDM_TYPE_GMCAPI, NVDM_TYPE_RM_RPC, mctp_nvdm_header, mctp_transport_header};
use crate::gsp::{
    GspBootError, MessageQueueInitArguments, NV_PGSP_MSGQ_HEAD_0, NV_PGSP_MSGQ_TAIL_0,
    NV_PGSP_QUEUE_HEAD_0, NV_PGSP_QUEUE_TAIL_0,
};
use crate::rpc::{
    GMCAPI_HEADER_CMD_MASK, GMCAPI_HEADER_FLAG_RESPONSE, GmcApiHeader, GspAbiVersion,
    GspMsgQueueElementHeader, GspMsgQueueElementHeader580, MCTP_MAGIC, MCTP_MAGIC_SEEN,
    NV_VGPU_MSG_HEADER_VERSION_3_0, NV_VGPU_MSG_SIGNATURE_VALID, RpcMessageHeaderV3,
    RxGmcApiHeader, RxMessage, RxRpcHeader, xor_checksum_580,
};

/// `msgqTxHeader` — NVIDIA MSGQ Protocol v2.0 (R620) / v0 (R580) (`msgq_priv.h`, 32 bytes).
///
/// In R620 v2.0: `+0x10` is `entry_off` (`4096`), `+0x14..0x20` are `reserved[3]` (0),
/// and head/tail pointers live strictly in `NV_PGSP_QUEUE_HEAD/TAIL(0)` and `NV_PGSP_MSGQ_HEAD/TAIL(0)`.
/// In R580 v0: `+0x10` is `write_ptr`, `+0x14` is `flags`, `+0x18` is `rx_hdr_off`, `+0x1c` is `entry_off`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MsgqTxHeader {
    pub version_major: u16,
    pub version_minor: u16,
    pub size: u32,
    pub msg_size: u32,
    pub msg_count: u32,
    pub field_10: u32,
    pub field_14: u32,
    pub field_18: u32,
    pub field_1c: u32,
}

const _: () = {
    assert!(size_of::<MsgqTxHeader>() == 32);
};

/// Size of each LIBOS task log ring buffer (`LOGINIT`, `LOGINTR`, `LOGRM`).
pub const LOG_BUF_SIZE: usize = 64 * 1024;
/// Queue layout matching R620 `message_queue_cpu.c`:
/// 1 page table (4 KiB) + 256 KiB cmd queue + 512 KiB stat queue (`193` PTEs <= 512).
pub(crate) const CMD_QUEUE_REGION_SIZE: usize = 256 * 1024;
pub(crate) const STAT_QUEUE_REGION_SIZE: usize = 512 * 1024;
pub(crate) const MSGQ_ELEMENT_SIZE: usize = PAGE_SIZE;
pub(crate) const MSGQ_ENTRY_OFFSET: usize = PAGE_SIZE;
pub(crate) const CMD_MSGQ_MSG_COUNT: usize =
    (CMD_QUEUE_REGION_SIZE - MSGQ_ENTRY_OFFSET) / MSGQ_ELEMENT_SIZE;
pub(crate) const STAT_MSGQ_MSG_COUNT: usize =
    (STAT_QUEUE_REGION_SIZE - MSGQ_ENTRY_OFFSET) / MSGQ_ELEMENT_SIZE;
pub(crate) const MSGQ_TOTAL_PAGES: usize =
    1 + (CMD_QUEUE_REGION_SIZE + STAT_QUEUE_REGION_SIZE) / PAGE_SIZE;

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

        let _ = writeln!(out, "[gsp-log:{}] +{} entries (put={:#x})", self.name, avail, put);
        let qwords = ((self.buf.len - 8) / 8).min(avail.min(16));
        let _ = write!(out, "  qwords:");
        for q in 0..qwords {
            let off = 8 + (((start + q as u64) * 8) % ring_cap) as usize;
            if off + 8 <= self.buf.len {
                let v = unsafe { core::ptr::read_volatile(self.buf.ptr.add(off) as *const u64) };
                let _ = write!(out, " {:#018x}", v);
            }
        }
        let _ = writeln!(out);
        let _ = write!(out, "  ascii: ");
        for i in 0..avail.min(256) {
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

/// Active GSP-RM MSGQ v2.0 bidirectional RPC channel supporting R620 and R580 framing.
pub struct GspMsgq {
    pub shared_buf: DmaBuf,
    pub cmd_queue_offset: usize,
    pub stat_queue_offset: usize,
    pub abi: GspAbiVersion,
    tx_write_ptr: u32,
    rx_read_ptr: u32,
    rpc_seq: u32,
    gmc_seq: u64,
}

impl GspMsgq {
    pub fn alloc(
        dma: &mut DmaAllocator,
        abi: GspAbiVersion,
    ) -> Result<(Self, MessageQueueInitArguments), DmaError> {
        let total_size = MSGQ_TOTAL_PAGES * PAGE_SIZE;
        let shared_buf = dma.alloc_zeroed(total_size, PAGE_SIZE)?;

        let pte_slice = unsafe {
            core::slice::from_raw_parts_mut(shared_buf.ptr as *mut u64, MSGQ_TOTAL_PAGES)
        };
        for (i, slot) in pte_slice.iter_mut().enumerate() {
            *slot = shared_buf.phys + (i * PAGE_SIZE) as u64;
        }

        let cmd_queue_offset = PAGE_SIZE;
        let stat_queue_offset = PAGE_SIZE + CMD_QUEUE_REGION_SIZE;

        let elem_hdr_size = match abi {
            GspAbiVersion::R620 => size_of::<GspMsgQueueElementHeader>() as u32,
            GspAbiVersion::R580 => size_of::<GspMsgQueueElementHeader580>() as u32,
        };

        let tx_hdr = match abi {
            GspAbiVersion::R620 => MsgqTxHeader {
                version_major: 2,
                version_minor: 0,
                size: CMD_QUEUE_REGION_SIZE as u32,
                msg_size: MSGQ_ELEMENT_SIZE as u32,
                msg_count: CMD_MSGQ_MSG_COUNT as u32,
                field_10: MSGQ_ENTRY_OFFSET as u32, // entryOff in MSGQ v2.0
                field_14: 0,
                field_18: 0,
                field_1c: 0,
            },
            GspAbiVersion::R580 => MsgqTxHeader {
                version_major: 0,
                version_minor: 0,
                size: CMD_QUEUE_REGION_SIZE as u32,
                msg_size: MSGQ_ELEMENT_SIZE as u32,
                msg_count: CMD_MSGQ_MSG_COUNT as u32,
                field_10: 0, // writePtr in MSGQ v0
                field_14: 1, // flags
                field_18: 0x20, // rxHdrOff
                field_1c: MSGQ_ENTRY_OFFSET as u32, // entryOff
            },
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
            queue_element_size_min: PAGE_SIZE as u32,
            queue_element_size_max: (PAGE_SIZE * 16) as u32,
            queue_header_align: 4,
            queue_element_align: 12, // RM_PAGE_SHIFT (1 << 12 = 4096)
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
                gmc_seq: 1,
            },
            init_args,
        ))
    }

    /// Initialize `NV_PGSP_QUEUE_HEAD(0)` to 0 before FMC boots GSP-RM (`msgqTxCreate`).
    #[inline]
    pub fn init_tx_doorbell(&self, bar0: &MmioRegion) {
        fence(Ordering::Release);
        bar0.write32(NV_PGSP_QUEUE_HEAD_0, self.tx_write_ptr);
    }

    /// Poll the shared status queue header until GSP-RM initializes it (`GspStatusQueueInit` / `msgqRxLink`),
    /// then write `NV_PGSP_MSGQ_TAIL(0) = 0`.
    pub fn try_link_status_queue(&mut self, bar0: &MmioRegion) -> bool {
        fence(Ordering::Acquire);
        let hdr = unsafe {
            core::ptr::read_volatile(
                self.shared_buf.ptr.add(self.stat_queue_offset) as *const MsgqTxHeader
            )
        };
        let entry_off = match self.abi {
            GspAbiVersion::R620 => hdr.field_10,
            GspAbiVersion::R580 => hdr.field_1c,
        };
        let expected_major = match self.abi {
            GspAbiVersion::R620 => 2,
            GspAbiVersion::R580 => 0,
        };
        if hdr.version_major == expected_major
            && hdr.size == STAT_QUEUE_REGION_SIZE as u32
            && hdr.msg_size == MSGQ_ELEMENT_SIZE as u32
            && entry_off >= size_of::<MsgqTxHeader>() as u32
            && entry_off <= hdr.size - hdr.msg_size
            && hdr.msg_count == (hdr.size - entry_off) / hdr.msg_size
        {
            self.rx_read_ptr = 0;
            fence(Ordering::Release);
            bar0.write32(NV_PGSP_MSGQ_TAIL_0, 0);
            true
        } else {
            false
        }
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
            slot = (slot + 1) % CMD_MSGQ_MSG_COUNT;
        }
    }

    /// Push one R620 GMCAPI command (`NVDM_TYPE_GMCAPI = 0x26`) and ring `NV_PGSP_QUEUE_HEAD(0)`.
    pub fn send_gmcapi(
        &mut self,
        bar0: &MmioRegion,
        command: u32,
        payload: &[u8],
        max_response_size: u32,
    ) -> Result<u64, GspBootError> {
        let hdr_size = size_of::<GspMsgQueueElementHeader>();
        let total_nvdm = size_of::<GmcApiHeader>() + payload.len();
        let total_elem = hdr_size + total_nvdm;
        let elem_count = total_elem.div_ceil(MSGQ_ELEMENT_SIZE);
        if elem_count > 16 || total_elem > 4096 * 4 {
            return Err(GspBootError::PayloadTooLarge);
        }

        let tx_tail = bar0.read32(NV_PGSP_QUEUE_TAIL_0);
        let used = self.tx_write_ptr.wrapping_sub(tx_tail) as usize;
        if used + elem_count >= CMD_MSGQ_MSG_COUNT {
            return Err(GspBootError::QueueFull);
        }

        let seq = self.gmc_seq;
        self.gmc_seq = self.gmc_seq.wrapping_add(1);

        let elem_hdr = GspMsgQueueElementHeader {
            mctp_magic: MCTP_MAGIC,
            mctp_payload_size: total_elem as u32,
            mctp_header: mctp_transport_header(true, true, 0, 0, 0),
            nvdm_header: mctp_nvdm_header(NVDM_TYPE_GMCAPI),
            nvdm_payload_size: total_nvdm as u32,
            reserved: 0,
        };
        let gmc_hdr = GmcApiHeader {
            command,
            size: payload.len() as u32,
            sequence: seq,
            status_or_max_resp: max_response_size,
            reserved: [0; 5],
        };

        let mut frame = [0u8; 4096 * 4];
        unsafe {
            core::ptr::write_unaligned(
                frame.as_mut_ptr() as *mut GspMsgQueueElementHeader,
                elem_hdr,
            );
            core::ptr::write_unaligned(
                frame.as_mut_ptr().add(hdr_size) as *mut GmcApiHeader,
                gmc_hdr,
            );
        }
        frame[hdr_size + size_of::<GmcApiHeader>()..total_elem].copy_from_slice(payload);

        let start_slot = (self.tx_write_ptr as usize) % CMD_MSGQ_MSG_COUNT;
        self.write_cmd_bytes(start_slot, &frame[..total_elem]);

        self.tx_write_ptr = self.tx_write_ptr.wrapping_add(elem_count as u32);
        fence(Ordering::Release);
        bar0.write32(NV_PGSP_QUEUE_HEAD_0, self.tx_write_ptr);
        Ok(seq)
    }

    /// Enqueue one unencrypted RM RPC into the TX ring. Pass `bar0 = None` to
    /// pre-enqueue boot RPCs (`GSP_SET_SYSTEM_INFO`, `SET_REGISTRY`) on R580 before FMC starts.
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
            if used + elem_count >= CMD_MSGQ_MSG_COUNT {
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

        let start_slot = (self.tx_write_ptr as usize) % CMD_MSGQ_MSG_COUNT;
        self.write_cmd_bytes(start_slot, &frame[..total_elem]);

        self.tx_write_ptr = match self.abi {
            GspAbiVersion::R620 => self.tx_write_ptr.wrapping_add(elem_count as u32),
            GspAbiVersion::R580 => {
                (self.tx_write_ptr + elem_count as u32) % (CMD_MSGQ_MSG_COUNT as u32)
            }
        };
        if self.abi == GspAbiVersion::R580 {
            unsafe {
                let wp_ptr = self.shared_buf.ptr.add(self.cmd_queue_offset + 0x10) as *mut u32;
                core::ptr::write_volatile(wp_ptr, self.tx_write_ptr);
            }
        }
        fence(Ordering::Release);
        if let Some(b0) = bar0 {
            b0.write32(NV_PGSP_QUEUE_HEAD_0, self.tx_write_ptr);
        }
        Ok(seq)
    }

    /// Ring `NV_PGSP_QUEUE_HEAD(0)` with the current TX write pointer.
    #[inline]
    pub fn ring_doorbell(&self, bar0: &MmioRegion) {
        fence(Ordering::Release);
        bar0.write32(NV_PGSP_QUEUE_HEAD_0, self.tx_write_ptr);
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

    /// Poll `NV_PGSP_MSGQ_HEAD(0)` for one incoming status message (`RM_RPC` or `GMCAPI`).
    pub fn try_recv_msg(&mut self, bar0: &MmioRegion, payload_out: &mut [u8]) -> Option<RxMessage> {
        let their_hdr = unsafe {
            core::ptr::read_volatile(
                self.shared_buf.ptr.add(self.stat_queue_offset) as *const MsgqTxHeader
            )
        };
        let rx_head = match self.abi {
            GspAbiVersion::R620 => bar0.read32(NV_PGSP_MSGQ_HEAD_0),
            GspAbiVersion::R580 => {
                let hw = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
                if hw != self.rx_read_ptr {
                    hw
                } else {
                    their_hdr.field_10
                }
            }
        };
        if rx_head == self.rx_read_ptr {
            return None;
        }
        fence(Ordering::Acquire);

        let msg_count = (their_hdr.msg_count as usize).clamp(1, STAT_MSGQ_MSG_COUNT);
        let msg_size = (their_hdr.msg_size as usize).max(64);
        let raw_entry_off = match self.abi {
            GspAbiVersion::R620 => their_hdr.field_10,
            GspAbiVersion::R580 => their_hdr.field_1c,
        };
        let entry_off = if raw_entry_off == 0 {
            MSGQ_ENTRY_OFFSET
        } else {
            raw_entry_off as usize
        };

        let hdr_size = match self.abi {
            GspAbiVersion::R620 => size_of::<GspMsgQueueElementHeader>(),
            GspAbiVersion::R580 => size_of::<GspMsgQueueElementHeader580>(),
        };

        let start_slot = (self.rx_read_ptr as usize) % msg_count;
        let first_off = self.stat_queue_offset + entry_off + start_slot * msg_size;
        if first_off + hdr_size + size_of::<GmcApiHeader>() > self.shared_buf.len {
            return None;
        }

        let src0 = unsafe { self.shared_buf.ptr.add(first_off) };
        let (nvdm_type, mctp_payload_size) = match self.abi {
            GspAbiVersion::R620 => {
                let elem =
                    unsafe { core::ptr::read_volatile(src0 as *const GspMsgQueueElementHeader) };
                if elem.mctp_magic == MCTP_MAGIC_SEEN || elem.mctp_magic != MCTP_MAGIC {
                    return None;
                }
                (((elem.nvdm_header >> 24) & 0xFF) as u8, elem.mctp_payload_size as usize)
            }
            GspAbiVersion::R580 => (NVDM_TYPE_RM_RPC, 0),
        };

        let (result_msg, body_offset, body_len, total_elem) = if nvdm_type == NVDM_TYPE_GMCAPI {
            let gmc = unsafe {
                core::ptr::read_volatile(src0.add(hdr_size) as *const GmcApiHeader)
            };
            let payload_len = gmc.size as usize;
            let total = mctp_payload_size.max(hdr_size + size_of::<GmcApiHeader>() + payload_len);
            let rx = RxMessage::GmcApi(RxGmcApiHeader {
                command: gmc.command & GMCAPI_HEADER_CMD_MASK,
                is_response: (gmc.command & GMCAPI_HEADER_FLAG_RESPONSE) != 0,
                sequence: gmc.sequence,
                status: gmc.status_or_max_resp,
                payload_len: payload_len.min(payload_out.len()) as u32,
            });
            (rx, hdr_size + size_of::<GmcApiHeader>(), payload_len.min(payload_out.len()), total)
        } else {
            let rpc = unsafe {
                core::ptr::read_volatile(src0.add(hdr_size) as *const RpcMessageHeaderV3)
            };
            let body_len = (rpc.length as usize)
                .saturating_sub(size_of::<RpcMessageHeaderV3>())
                .min(payload_out.len());
            let total = hdr_size + (rpc.length as usize);
            let rx = RxMessage::Rpc(RxRpcHeader {
                nvdm_type,
                function: rpc.function,
                sequence: rpc.sequence,
                result: rpc.rpc_result,
                payload_len: body_len as u32,
            });
            (rx, hdr_size + size_of::<RpcMessageHeaderV3>(), body_len, total)
        };

        let elem_count = total_elem.div_ceil(msg_size).max(1);
        let mut copied = 0usize;
        let mut byte_pos = body_offset;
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
        self.rx_read_ptr = match self.abi {
            GspAbiVersion::R620 => self.rx_read_ptr.wrapping_add(elem_count as u32),
            GspAbiVersion::R580 => ((self.rx_read_ptr as usize + elem_count) % msg_count) as u32,
        };
        if self.abi == GspAbiVersion::R580 {
            unsafe {
                let rp_ptr = self.shared_buf.ptr.add(self.cmd_queue_offset + 0x20) as *mut u32;
                core::ptr::write_volatile(rp_ptr, self.rx_read_ptr);
            }
        }
        fence(Ordering::Release);
        bar0.write32(NV_PGSP_MSGQ_TAIL_0, self.rx_read_ptr);

        Some(result_msg)
    }

    /// Convenience wrapper returning only `NVDM_TYPE_RM_RPC` status messages.
    pub fn try_recv_rpc(&mut self, bar0: &MmioRegion, payload_out: &mut [u8]) -> Option<RxRpcHeader> {
        match self.try_recv_msg(bar0, payload_out) {
            Some(RxMessage::Rpc(hdr)) => Some(hdr),
            _ => None,
        }
    }
}
