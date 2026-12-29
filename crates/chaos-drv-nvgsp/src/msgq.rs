//! Shared NVIDIA GSP-RM MSGQ v2.0 shared-memory transport (R620 MCTP+NVDM and R580)
//! and LIBOS log ring reader (`LOGINIT`/`LOGINTR`/`LOGRM`).

use core::fmt::Write;
use core::mem::size_of;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::gsp_abi::{
    GspBootError, MessageQueueInitArguments, NVDM_TYPE_GMCAPI, NVDM_TYPE_RM_RPC,
    NV_PGSP_MSGQ_HEAD_0, NV_PGSP_MSGQ_TAIL_0, NV_PGSP_QUEUE_HEAD_0, NV_PGSP_QUEUE_TAIL_0,
    mctp_nvdm_header, mctp_transport_header,
};
use crate::rpc::{
    GMCAPI_HEADER_CMD_MASK, GMCAPI_HEADER_FLAG_RESPONSE, GmcApiHeader, GspAbiVersion,
    GspMsgQueueElementHeader, GspMsgQueueElementHeader580, MCTP_MAGIC, MCTP_MAGIC_SEEN,
    NV_VGPU_MSG_HEADER_VERSION_3_0, NV_VGPU_MSG_SIGNATURE_VALID, RpcMessageHeaderV3,
    RxGmcApiHeader, RxMessage, RxRpcHeader, XorChecksum580,
};

/// `msgqTxHeader` — NVIDIA MSGQ Protocol v2.0 (R620) / v0 (R580) (`msgq_priv.h`, 32 bytes).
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
pub const CMD_QUEUE_REGION_SIZE: usize = 256 * 1024;
pub const STAT_QUEUE_REGION_SIZE: usize = 512 * 1024;
pub const MSGQ_ELEMENT_SIZE: usize = PAGE_SIZE;
pub const MSGQ_ENTRY_OFFSET: usize = PAGE_SIZE;
pub const CMD_MSGQ_MSG_COUNT: usize =
    (CMD_QUEUE_REGION_SIZE - MSGQ_ENTRY_OFFSET) / MSGQ_ELEMENT_SIZE;
pub const STAT_MSGQ_MSG_COUNT: usize =
    (STAT_QUEUE_REGION_SIZE - MSGQ_ENTRY_OFFSET) / MSGQ_ELEMENT_SIZE;
pub const MSGQ_TOTAL_PAGES: usize =
    1 + (CMD_QUEUE_REGION_SIZE + STAT_QUEUE_REGION_SIZE) / PAGE_SIZE;
const MAX_TX_ELEMS: usize = 16;

/// Coherent DMA log ring buffer reader for a single LIBOS task (`LOGINIT`/`LOGINTR`/`LOGRM`).
pub struct GspLogRing {
    pub name: &'static str,
    pub buf: DmaBuf,
    read_pos: u64,
}

impl GspLogRing {
    /// Allocate a LIBOS log ring initialized for the active GSP ABI:
    /// - `R620` (LibOS-3 baremetal, `_setupLogBufferBaremetal`): zeroed buffer with `qword[1] = phys`.
    /// - `R580` (LibOS-2/3 PTE array, `write_log_ptes`): `qword[1 + i] = phys + i * 4096`.
    pub fn alloc_for_abi(
        name: &'static str,
        size: usize,
        abi: GspAbiVersion,
        dma: &mut DmaAllocator,
    ) -> Result<Self, DmaError> {
        let buf = dma.alloc_zeroed(size, PAGE_SIZE)?;
        let phys = buf.phys();
        let ptr = buf.ptr() as *mut u64;
        match abi {
            GspAbiVersion::R620 => unsafe {
                core::ptr::write_volatile(ptr.add(1), phys);
            },
            GspAbiVersion::R580 => {
                for i in 0..(size / PAGE_SIZE) {
                    unsafe {
                        core::ptr::write_volatile(ptr.add(1 + i), phys + (i * PAGE_SIZE) as u64);
                    }
                }
            }
        }
        fence(Ordering::Release);
        Ok(Self {
            name,
            buf,
            read_pos: 0,
        })
    }

    pub fn alloc(name: &'static str, dma: &mut DmaAllocator) -> Result<Self, DmaError> {
        Self::alloc_for_abi(name, LOG_BUF_SIZE, GspAbiVersion::R620, dma)
    }

    fn rd_qword(&self, qidx: usize) -> u64 {
        let off = qidx * 8;
        let mut raw = [0u8; 8];
        for (k, dst) in raw.iter_mut().enumerate() {
            *dst = unsafe { core::ptr::read_volatile(self.buf.ptr().add(off + k)) };
        }
        u64::from_le_bytes(raw)
    }

    /// Drain new `LIBOS_LOG` ring records into `out`.
    ///
    /// Ring layout (matches nvdriver `LibosLogCursor`, `_nv042398rm`/`_nv042399rm`):
    /// `+0x00` is a monotonic **qword** write counter; `+0x08..` is a circular qword ring
    /// (`capacity = len/8 - 1`). Each record ends with `timestamp: u64`, preceded by
    /// `meta_word` (`[63:56]=task`, `[55:48]=entry_qwords`, `[47:0]=fmt_offset`), preceded
    /// by `entry_qwords - 2` argument qwords.
    pub fn drain_to(&mut self, out: &mut impl Write) -> usize {
        if self.buf.len() < 24 {
            return 0;
        }
        fence(Ordering::Acquire);
        let put = unsafe { core::ptr::read_volatile(self.buf.ptr() as *const u64) };
        if put <= self.read_pos {
            return 0;
        }
        let capacity = (self.buf.len() as u64 >> 3) - 1;
        let mut floor = self.read_pos;
        if floor + capacity < put {
            floor = put - capacity;
        }
        let mut recs: [(u64, u64, u64, usize, [u64; 20]); 48] =
            [(0, 0, 0, 0, [0; 20]); 48];
        let mut count = 0usize;
        let mut cursor = put;
        while cursor >= floor + 2 && count < recs.len() {
            let ts = self.rd_qword(1 + ((cursor - 1) % capacity) as usize);
            let meta = self.rd_qword(1 + ((cursor - 2) % capacity) as usize);
            let entry_qwords = (meta >> 48) & 0xff;
            if !(2..=22).contains(&entry_qwords) || cursor < floor + entry_qwords {
                break;
            }
            let arg_count = (entry_qwords - 2) as usize;
            let base = cursor - entry_qwords;
            let mut args = [0u64; 20];
            for (i, slot) in args.iter_mut().take(arg_count).enumerate() {
                *slot = self.rd_qword(1 + ((base + i as u64) % capacity) as usize);
            }
            recs[count] = (ts, meta, (meta >> 56) & 0xff, arg_count, args);
            count += 1;
            cursor = base;
        }
        let _ = writeln!(
            out,
            "[gsp-log:{}] {} records (put={:#x})",
            self.name, count, put
        );
        if count == 0 {
            // Unknown/legacy layout: dump a bounded window of the ring for offline analysis.
            let _ = write!(out, "  raw:");
            for q in 0..16u64 {
                let _ = write!(out, " {:#018x}", self.rd_qword(q as usize % (capacity as usize + 1)));
            }
            let _ = writeln!(out);
        }
        for r in recs[..count].iter().rev() {
            let (ts, meta, task, argc, args) = *r;
            let _ = write!(
                out,
                "  [{}] task={} fmt={:#x} args=",
                ts,
                task,
                meta & 0x0000_ffff_ffff_ffff
            );
            for &a in args.iter().take(argc) {
                let _ = write!(out, "{:#x} ", a);
            }
            let _ = writeln!(out);
        }
        self.read_pos = put;
        count
    }
}

struct TxSlotWriter {
    base_ptr: *mut u8,
    cmd_queue_offset: usize,
    start_slot: usize,
    pos: usize,
}

impl TxSlotWriter {
    fn new_zeroed(
        shared_buf: &DmaBuf,
        cmd_queue_offset: usize,
        start_slot: usize,
        elem_count: usize,
    ) -> Self {
        for s in 0..elem_count {
            let slot = (start_slot + s) % CMD_MSGQ_MSG_COUNT;
            let slot_off = cmd_queue_offset + MSGQ_ENTRY_OFFSET + slot * MSGQ_ELEMENT_SIZE;
            unsafe {
                core::ptr::write_bytes(shared_buf.ptr().add(slot_off), 0, MSGQ_ELEMENT_SIZE);
            }
        }
        Self {
            base_ptr: shared_buf.ptr(),
            cmd_queue_offset,
            start_slot,
            pos: 0,
        }
    }

    fn write(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let slot = (self.start_slot + self.pos / MSGQ_ELEMENT_SIZE) % CMD_MSGQ_MSG_COUNT;
            let page_off = self.pos % MSGQ_ELEMENT_SIZE;
            let take = data.len().min(MSGQ_ELEMENT_SIZE - page_off);
            let dst_off =
                self.cmd_queue_offset + MSGQ_ENTRY_OFFSET + slot * MSGQ_ELEMENT_SIZE + page_off;
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr(), self.base_ptr.add(dst_off), take);
            }
            data = &data[take..];
            self.pos += take;
        }
    }
}

#[inline]
fn struct_as_bytes<T: Copy, const N: usize>(val: &T) -> [u8; N] {
    const { assert!(size_of::<T>() == N) };
    let mut out = [0u8; N];
    unsafe {
        core::ptr::copy_nonoverlapping(val as *const T as *const u8, out.as_mut_ptr(), N);
    }
    out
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
            core::slice::from_raw_parts_mut(shared_buf.ptr() as *mut u64, MSGQ_TOTAL_PAGES)
        };
        for (i, slot) in pte_slice.iter_mut().enumerate() {
            *slot = shared_buf.phys() + (i * PAGE_SIZE) as u64;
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
                field_10: MSGQ_ENTRY_OFFSET as u32,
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
                field_10: 0,
                field_14: 1,
                field_18: 0x20,
                field_1c: MSGQ_ENTRY_OFFSET as u32,
            },
        };
        unsafe {
            core::ptr::write_volatile(
                shared_buf.ptr().add(cmd_queue_offset) as *mut MsgqTxHeader,
                tx_hdr,
            );
        }
        fence(Ordering::Release);

        let init_args = MessageQueueInitArguments {
            flags: 0,
            shared_mem_phys_addr: shared_buf.phys(),
            cmd_queue_offset: cmd_queue_offset as u64,
            stat_queue_offset: stat_queue_offset as u64,
            queue_element_hdr_size: elem_hdr_size,
            queue_element_size_min: PAGE_SIZE as u32,
            queue_element_size_max: (PAGE_SIZE * MAX_TX_ELEMS) as u32,
            queue_header_align: 4,
            queue_element_align: 12,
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

    /// Poll the shared status queue header until GSP-RM initializes it,
    /// then write `NV_PGSP_MSGQ_TAIL(0) = 0`.
    pub fn try_link_status_queue(&mut self, bar0: &MmioRegion) -> bool {
        fence(Ordering::Acquire);
        let hdr = unsafe {
            core::ptr::read_volatile(
                self.shared_buf.ptr().add(self.stat_queue_offset) as *const MsgqTxHeader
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
    fn tx_used_slots(&self, tx_tail: u32) -> usize {
        match self.abi {
            GspAbiVersion::R620 => self.tx_write_ptr.wrapping_sub(tx_tail) as usize,
            GspAbiVersion::R580 => {
                let wp = (self.tx_write_ptr as usize) % CMD_MSGQ_MSG_COUNT;
                let tail = (tx_tail as usize) % CMD_MSGQ_MSG_COUNT;
                if wp >= tail {
                    wp - tail
                } else {
                    CMD_MSGQ_MSG_COUNT - (tail - wp)
                }
            }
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
        if self.abi != GspAbiVersion::R620 {
            return Err(GspBootError::UnsupportedAbi);
        }
        let hdr_size = size_of::<GspMsgQueueElementHeader>();
        let total_nvdm = size_of::<GmcApiHeader>()
            .checked_add(payload.len())
            .ok_or(GspBootError::PayloadTooLarge)?;
        let total_elem = hdr_size
            .checked_add(total_nvdm)
            .ok_or(GspBootError::PayloadTooLarge)?;
        let elem_count = total_elem.div_ceil(MSGQ_ELEMENT_SIZE);
        if elem_count > MAX_TX_ELEMS || total_elem > MSGQ_ELEMENT_SIZE * MAX_TX_ELEMS {
            return Err(GspBootError::PayloadTooLarge);
        }

        let tx_tail = bar0.read32(NV_PGSP_QUEUE_TAIL_0);
        if tx_tail == 0xFFFF_FFFF && crate::gpu::bar0_bus_lost(bar0) {
            return Err(GspBootError::BusLost);
        }
        let used = self.tx_used_slots(tx_tail);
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

        let elem_bytes: [u8; 24] = struct_as_bytes(&elem_hdr);
        let gmc_bytes: [u8; 40] = struct_as_bytes(&gmc_hdr);
        let start_slot = (self.tx_write_ptr as usize) % CMD_MSGQ_MSG_COUNT;
        let mut writer =
            TxSlotWriter::new_zeroed(&self.shared_buf, self.cmd_queue_offset, start_slot, elem_count);
        writer.write(&elem_bytes);
        writer.write(&gmc_bytes);
        writer.write(payload);

        self.tx_write_ptr = self.tx_write_ptr.wrapping_add(elem_count as u32);
        fence(Ordering::Release);
        bar0.write32(NV_PGSP_QUEUE_HEAD_0, self.tx_write_ptr);
        Ok(seq)
    }

    /// Maximum payload bytes carried by a single TX RPC record (`65,480 B` = `0xFFC8` on R620).
    pub const fn max_rpc_payload(&self) -> usize {
        let hdr_size = match self.abi {
            GspAbiVersion::R620 => size_of::<GspMsgQueueElementHeader>(),
            GspAbiVersion::R580 => size_of::<GspMsgQueueElementHeader580>(),
        };
        MAX_TX_ELEMS * MSGQ_ELEMENT_SIZE - hdr_size - size_of::<RpcMessageHeaderV3>()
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
        let total_rpc = size_of::<RpcMessageHeaderV3>()
            .checked_add(payload.len())
            .ok_or(GspBootError::PayloadTooLarge)?;
        let total_elem = hdr_size
            .checked_add(total_rpc)
            .ok_or(GspBootError::PayloadTooLarge)?;
        let elem_count = total_elem.div_ceil(MSGQ_ELEMENT_SIZE);
        if elem_count > MAX_TX_ELEMS || total_elem > MSGQ_ELEMENT_SIZE * MAX_TX_ELEMS {
            return Err(GspBootError::PayloadTooLarge);
        }

        if let Some(b0) = bar0 {
            let tx_tail = b0.read32(NV_PGSP_QUEUE_TAIL_0);
            if tx_tail == 0xFFFF_FFFF && crate::gpu::bar0_bus_lost(b0) {
                return Err(GspBootError::BusLost);
            }
            let used = self.tx_used_slots(tx_tail);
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
        let rpc_bytes: [u8; 32] = struct_as_bytes(&rpc_hdr);

        let start_slot = (self.tx_write_ptr as usize) % CMD_MSGQ_MSG_COUNT;
        let mut writer =
            TxSlotWriter::new_zeroed(&self.shared_buf, self.cmd_queue_offset, start_slot, elem_count);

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
                let elem_bytes: [u8; 24] = struct_as_bytes(&elem_hdr);
                writer.write(&elem_bytes);
            }
            GspAbiVersion::R580 => {
                let mut elem_hdr = GspMsgQueueElementHeader580 {
                    auth_tag: [0; 16],
                    aad: [0; 16],
                    checksum: 0,
                    seq_num: seq,
                    elem_count: elem_count as u32,
                    reserved: 0,
                };
                let mut csum = XorChecksum580::new();
                let hdr_zero_csum: [u8; 48] = struct_as_bytes(&elem_hdr);
                csum.update(&hdr_zero_csum);
                csum.update(&rpc_bytes);
                csum.update(payload);
                elem_hdr.checksum = csum.finish();
                let elem_bytes: [u8; 48] = struct_as_bytes(&elem_hdr);
                writer.write(&elem_bytes);
            }
        }
        writer.write(&rpc_bytes);
        writer.write(payload);

        self.tx_write_ptr = match self.abi {
            GspAbiVersion::R620 => self.tx_write_ptr.wrapping_add(elem_count as u32),
            GspAbiVersion::R580 => {
                ((self.tx_write_ptr as usize + elem_count) % CMD_MSGQ_MSG_COUNT) as u32
            }
        };
        if self.abi == GspAbiVersion::R580 {
            unsafe {
                let wp_ptr = self.shared_buf.ptr().add(self.cmd_queue_offset + 0x10) as *mut u32;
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
        fence(Ordering::Acquire);
        let their_hdr = unsafe {
            core::ptr::read_volatile(
                self.shared_buf.ptr().add(self.stat_queue_offset) as *const MsgqTxHeader
            )
        };
        let rx_head = match self.abi {
            GspAbiVersion::R620 => bar0.read32(NV_PGSP_MSGQ_HEAD_0),
            GspAbiVersion::R580 => {
                let hw = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
                if hw == 0xFFFF_FFFF && crate::gpu::bar0_bus_lost(bar0) {
                    return None;
                }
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

        let (hdr_size, min_msg_size) = match self.abi {
            GspAbiVersion::R620 => (
                size_of::<GspMsgQueueElementHeader>(),
                size_of::<GspMsgQueueElementHeader>() + size_of::<GmcApiHeader>(),
            ),
            GspAbiVersion::R580 => (
                size_of::<GspMsgQueueElementHeader580>(),
                size_of::<GspMsgQueueElementHeader580>() + size_of::<RpcMessageHeaderV3>(),
            ),
        };

        let msg_size = their_hdr.msg_size as usize;
        if msg_size < min_msg_size || !msg_size.is_multiple_of(8) || msg_size > STAT_QUEUE_REGION_SIZE
        {
            return None;
        }

        let raw_entry_off = match self.abi {
            GspAbiVersion::R620 => their_hdr.field_10,
            GspAbiVersion::R580 => their_hdr.field_1c,
        };
        let entry_off = if raw_entry_off == 0 {
            MSGQ_ENTRY_OFFSET
        } else {
            raw_entry_off as usize
        };
        if entry_off < size_of::<MsgqTxHeader>()
            || !entry_off.is_multiple_of(8)
            || entry_off >= STAT_QUEUE_REGION_SIZE
        {
            return None;
        }

        let msg_count = their_hdr.msg_count as usize;
        if msg_count == 0 || msg_count > STAT_MSGQ_MSG_COUNT {
            return None;
        }
        let ring_bytes = msg_count.checked_mul(msg_size)?;
        let stat_end = entry_off.checked_add(ring_bytes)?;
        if stat_end > STAT_QUEUE_REGION_SIZE {
            return None;
        }
        if self.stat_queue_offset.checked_add(stat_end)? > self.shared_buf.len() {
            return None;
        }

        let start_slot = (self.rx_read_ptr as usize) % msg_count;
        let first_off = self
            .stat_queue_offset
            .checked_add(entry_off)?
            .checked_add(start_slot.checked_mul(msg_size)?)?;
        if first_off.checked_add(min_msg_size)? > self.shared_buf.len() {
            return None;
        }

        let src0 = unsafe { self.shared_buf.ptr().add(first_off) };
        let (nvdm_type, mctp_payload_size) = match self.abi {
            GspAbiVersion::R620 => {
                let elem =
                    unsafe { core::ptr::read_volatile(src0 as *const GspMsgQueueElementHeader) };
                if elem.mctp_magic == MCTP_MAGIC_SEEN || elem.mctp_magic != MCTP_MAGIC {
                    return None;
                }
                (
                    ((elem.nvdm_header >> 24) & 0xFF) as u8,
                    elem.mctp_payload_size as usize,
                )
            }
            GspAbiVersion::R580 => (NVDM_TYPE_RM_RPC, 0),
        };

        let (mut result_msg, body_offset, body_len, total_elem) = if nvdm_type == NVDM_TYPE_GMCAPI {
            if self.abi != GspAbiVersion::R620 {
                return None;
            }
            let gmc =
                unsafe { core::ptr::read_volatile(src0.add(hdr_size) as *const GmcApiHeader) };
            let payload_len = gmc.size as usize;
            let body_off = hdr_size.checked_add(size_of::<GmcApiHeader>())?;
            let min_total = body_off.checked_add(payload_len)?;
            let total = mctp_payload_size.max(min_total);
            let rx = RxMessage::GmcApi(RxGmcApiHeader {
                command: gmc.command & GMCAPI_HEADER_CMD_MASK,
                is_response: (gmc.command & GMCAPI_HEADER_FLAG_RESPONSE) != 0,
                sequence: gmc.sequence,
                status: gmc.status_or_max_resp,
                payload_len: 0,
            });
            (rx, body_off, payload_len.min(payload_out.len()), total)
        } else {
            let rpc = unsafe {
                core::ptr::read_volatile(src0.add(hdr_size) as *const RpcMessageHeaderV3)
            };
            let rpc_len = rpc.length as usize;
            if rpc.signature != NV_VGPU_MSG_SIGNATURE_VALID
                || rpc_len < size_of::<RpcMessageHeaderV3>()
            {
                return None;
            }
            let body_off = hdr_size.checked_add(size_of::<RpcMessageHeaderV3>())?;
            let body_len = (rpc_len - size_of::<RpcMessageHeaderV3>()).min(payload_out.len());
            let total = hdr_size.checked_add(rpc_len)?;
            let rx = RxMessage::Rpc(RxRpcHeader {
                nvdm_type,
                function: rpc.function,
                sequence: rpc.sequence,
                result: rpc.rpc_result,
                payload_len: 0,
            });
            (rx, body_off, body_len, total)
        };

        let elem_count = total_elem.div_ceil(msg_size).max(1);
        if elem_count > msg_count {
            return None;
        }

        let mut copied = 0usize;
        let mut byte_pos = body_offset;
        while copied < body_len {
            let page_idx = byte_pos / msg_size;
            let page_off = byte_pos % msg_size;
            let slot = (start_slot + page_idx) % msg_count;
            let Some(slot_off) = self
                .stat_queue_offset
                .checked_add(entry_off)
                .and_then(|o| o.checked_add(slot.checked_mul(msg_size)?))
                .and_then(|o| o.checked_add(page_off))
            else {
                break;
            };
            let take = (body_len - copied).min(msg_size - page_off);
            if slot_off
                .checked_add(take)
                .is_none_or(|e| e > self.shared_buf.len())
            {
                break;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.shared_buf.ptr().add(slot_off),
                    payload_out.as_mut_ptr().add(copied),
                    take,
                );
            }
            copied += take;
            byte_pos = byte_pos.checked_add(take)?;
        }

        match &mut result_msg {
            RxMessage::Rpc(h) => h.payload_len = copied as u32,
            RxMessage::GmcApi(h) => h.payload_len = copied as u32,
        }

        match self.abi {
            GspAbiVersion::R620 => unsafe {
                core::ptr::write_volatile(src0 as *mut u32, MCTP_MAGIC_SEEN);
            },
            GspAbiVersion::R580 => unsafe {
                // Clear `RpcMessageHeaderV3.signature` (`+4`) so stale slots can never be re-read.
                core::ptr::write_volatile(src0.add(hdr_size + 4) as *mut u32, 0);
            },
        }
        self.rx_read_ptr = match self.abi {
            GspAbiVersion::R620 => self.rx_read_ptr.wrapping_add(elem_count as u32),
            GspAbiVersion::R580 => ((self.rx_read_ptr as usize + elem_count) % msg_count) as u32,
        };
        if self.abi == GspAbiVersion::R580 {
            let rx_hdr_off = their_hdr.field_18 as usize;
            if rx_hdr_off >= size_of::<MsgqTxHeader>()
                && rx_hdr_off.is_multiple_of(4)
                && rx_hdr_off.checked_add(4).is_some_and(|e| e <= entry_off)
                && let Some(abs_off) = self.stat_queue_offset.checked_add(rx_hdr_off)
                && abs_off.checked_add(4).is_some_and(|e| e <= self.shared_buf.len())
            {
                unsafe {
                    let rp_ptr = self.shared_buf.ptr().add(abs_off) as *mut u32;
                    core::ptr::write_volatile(rp_ptr, self.rx_read_ptr);
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rpc::{GSP_SET_SYSTEM_INFO_BYTES, GspSystemInfo, rpc_fn};

    extern crate alloc;
    use alloc::alloc::{Layout, alloc_zeroed, dealloc};
    use alloc::string::String;

    #[test]
    fn msgq_init_pre_enqueue_and_libos_log_ring_drain() {
        let total = 2 * 1024 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };

        let (mut msgq, init_args) = GspMsgq::alloc(&mut dma, GspAbiVersion::R620).unwrap();
        assert_eq!(init_args.page_table_entry_count as usize, MSGQ_TOTAL_PAGES);
        let pte0 = unsafe { core::ptr::read_volatile(msgq.shared_buf.ptr() as *const u64) };
        assert_eq!(pte0, msgq.shared_buf.phys());

        let mut sysinfo = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        GspSystemInfo::default().encode(&mut sysinfo).unwrap();
        let seq = msgq.enqueue_rpc(None, rpc_fn::GSP_SET_SYSTEM_INFO, &sysinfo).unwrap();
        assert_eq!(seq, 1);

        let slot0 = msgq.cmd_queue_offset + MSGQ_ENTRY_OFFSET;
        let elem = unsafe {
            core::ptr::read_volatile(
                msgq.shared_buf.ptr().add(slot0) as *const GspMsgQueueElementHeader
            )
        };
        let rpc = unsafe {
            core::ptr::read_volatile(
                msgq.shared_buf.ptr().add(slot0 + size_of::<GspMsgQueueElementHeader>())
                    as *const RpcMessageHeaderV3,
            )
        };
        assert_eq!(elem.mctp_magic, MCTP_MAGIC);
        assert_eq!(
            elem.mctp_payload_size as usize,
            24 + 32 + GSP_SET_SYSTEM_INFO_BYTES
        );
        assert_eq!(rpc.header_version, NV_VGPU_MSG_HEADER_VERSION_3_0);
        assert_eq!(rpc.signature, NV_VGPU_MSG_SIGNATURE_VALID);
        assert_eq!(rpc.function, rpc_fn::GSP_SET_SYSTEM_INFO);
        assert_eq!(rpc.length as usize, 32 + GSP_SET_SYSTEM_INFO_BYTES);

        let mut log = GspLogRing::alloc("LOGINIT", &mut dma).unwrap();
        // One LIBOS record: arg 0x1234, meta (task=3, entry_qwords=3, fmt=0x100), ts=1000, put=3.
        unsafe {
            let p = log.buf.ptr() as *mut u64;
            core::ptr::write_volatile(p.add(1), 0x1234);
            core::ptr::write_volatile(p.add(2), (3u64 << 56) | (3u64 << 48) | 0x100);
            core::ptr::write_volatile(p.add(3), 1000);
            core::ptr::write_volatile(p, 3);
        }
        let mut sink = String::new();
        let drained = log.drain_to(&mut sink);
        assert_eq!(drained, 1);
        assert!(sink.contains("fmt=0x100"));
        assert!(sink.contains("0x1234"));
        assert!(sink.contains("task=3"));
        assert_eq!(log.drain_to(&mut sink), 0);

        let (mut r580, _) = GspMsgq::alloc(&mut dma, GspAbiVersion::R580).unwrap();
        r580.tx_write_ptr = 2;
        assert_eq!(r580.tx_used_slots(60), CMD_MSGQ_MSG_COUNT - 58);

        // Floating 0xFFFF_FFFF BAR0 completions must return BusLost instead of writing to a dead GPU.
        let mut dead_bar0_mem = alloc::vec![0xFFu8; 0x0012_0000];
        let dead_bar0 = unsafe { MmioRegion::new(dead_bar0_mem.as_mut_ptr() as usize, dead_bar0_mem.len()) };
        assert_eq!(msgq.send_rpc(&dead_bar0, rpc_fn::FREE, &[0; 16]), Err(GspBootError::BusLost));
        assert_eq!(
            msgq.send_gmcapi(&dead_bar0, crate::rpc::GMCAPI_CMD_GSP_SUSPEND, &[0; 8], 0),
            Err(GspBootError::BusLost)
        );

        unsafe { dealloc(raw, layout) };
    }
}
