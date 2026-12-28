//! Shared GSP-RM CrashCat packet decoder and boot-failure diagnostics dumper.

use core::fmt::Write;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::DmaBuf;
use chaos_pci::MmioRegion;

use crate::gsp_abi::{
    NV_PGSP_FALCON_MAILBOX0, NV_PGSP_FALCON_MAILBOX1, NV_PGSP_MSGQ_HEAD_0, NV_PGSP_MSGQ_TAIL_0,
    NV_PGSP_QUEUE_HEAD_0, NV_PGSP_QUEUE_TAIL_0, NV_PRISCV_RISCV_BR_RETCODE, NV_PRISCV_RISCV_CPUCTL,
};
use crate::msgq::{GspLogRing, GspMsgq, MsgqTxHeader};

/// CrashCat packet magic signature (`"CCAT"` in little-endian).
pub const CRASHCAT_MAGIC: u32 = 0x5441_4343;

/// `NV_CRASHCAT_CAUSE_TYPE` classifications.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CrashCatCause {
    Exception = 1,
    Timeout = 2,
    Watchdog = 3,
    Panic = 4,
    Unknown = 0xFF,
}

impl CrashCatCause {
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::Exception,
            2 => Self::Timeout,
            3 => Self::Watchdog,
            4 => Self::Panic,
            _ => Self::Unknown,
        }
    }
}

/// Decoded 32-byte little-endian GSP/LIBOS CrashCat header packet (`NV_CRASHCAT_PACKET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrashCatReport {
    pub version: u8,
    pub cause: CrashCatCause,
    pub partition_id: u8,
    pub task_id: u8,
    pub faulting_pc: u64,
    pub trap_cause: u64,
    pub trap_val: u64,
}

/// Decode a 32-byte little-endian CrashCat header packet if `"CCAT"` magic matches.
pub fn decode_crashcat_packet(raw: &[u8]) -> Option<CrashCatReport> {
    if raw.len() < 32 {
        return None;
    }
    let magic = u32::from_le_bytes(raw[0..4].try_into().ok()?);
    if magic != CRASHCAT_MAGIC {
        return None;
    }
    Some(CrashCatReport {
        version: raw[4],
        cause: CrashCatCause::from_raw(raw[5]),
        partition_id: raw[6],
        task_id: raw[7],
        faulting_pc: u64::from_le_bytes(raw[8..16].try_into().ok()?),
        trap_cause: u64::from_le_bytes(raw[16..24].try_into().ok()?),
        trap_val: u64::from_le_bytes(raw[24..32].try_into().ok()?),
    })
}

/// Inspect the CrashCat DMA buffer and log any non-zero report header and raw words.
pub fn dump_crashcat_if_present(crashcat_buf: &DmaBuf, log_sink: &mut impl Write) {
    fence(Ordering::Acquire);
    let word_count = (crashcat_buf.len() / 4).min(64);
    let ptr = crashcat_buf.ptr() as *const u32;
    let mut words = [0u32; 64];
    let mut any_nonzero = false;
    for (i, slot) in words.iter_mut().enumerate().take(word_count) {
        let w = unsafe { core::ptr::read_volatile(ptr.add(i)) };
        *slot = w;
        if w != 0 {
            any_nonzero = true;
        }
    }
    if any_nonzero {
        let mut hdr_bytes = [0u8; 32];
        for (i, &w) in words.iter().take(8).enumerate() {
            hdr_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        if let Some(rep) = decode_crashcat_packet(&hdr_bytes) {
            let _ = writeln!(
                log_sink,
                "[gsp]  CrashCat v{} {:?} part={} task={} pc={:#x} cause={:#x} tval={:#x}",
                rep.version,
                rep.cause,
                rep.partition_id,
                rep.task_id,
                rep.faulting_pc,
                rep.trap_cause,
                rep.trap_val,
            );
        }
        let _ = write!(log_sink, "[gsp]  CrashCat queue non-zero:");
        for &w in words.iter().take(word_count.min(24)) {
            let _ = write!(log_sink, " {:#010x}", w);
        }
        let _ = writeln!(log_sink);
    }
}

/// Drain LIBOS logs, dump CrashCat if present, and print GSP Falcon/RISC-V/MSGQ register state.
#[allow(clippy::too_many_arguments)]
pub fn dump_boot_diagnostics(
    label: &str,
    bar0: &MmioRegion,
    msgq: &GspMsgq,
    logs: [&mut GspLogRing; 3],
    crashcat_buf: &DmaBuf,
    include_stat_hdr: bool,
    include_br_retcode: bool,
    log_sink: &mut impl Write,
) {
    for log in logs {
        log.drain_to(log_sink);
    }
    dump_crashcat_if_present(crashcat_buf, log_sink);
    let mb0 = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
    let mb1 = bar0.read32(NV_PGSP_FALCON_MAILBOX1);
    let cpuctl = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
    let ch = bar0.read32(NV_PGSP_QUEUE_HEAD_0);
    let ct = bar0.read32(NV_PGSP_QUEUE_TAIL_0);
    let qh = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
    let qt = bar0.read32(NV_PGSP_MSGQ_TAIL_0);
    if include_br_retcode {
        let br_ret = bar0.read32(NV_PRISCV_RISCV_BR_RETCODE);
        if include_stat_hdr {
            fence(Ordering::Acquire);
            let stat_hdr = unsafe {
                core::ptr::read_volatile(
                    msgq.shared_buf.ptr().add(msgq.stat_queue_offset) as *const MsgqTxHeader
                )
            };
            let _ = writeln!(
                log_sink,
                "[gsp]  {} (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} BR={:#010x} CMDQ={}/{} MSGQ={}/{} stat={:?})",
                label, mb0, mb1, cpuctl, br_ret, ch, ct, qh, qt, stat_hdr
            );
        } else {
            let _ = writeln!(
                log_sink,
                "[gsp]  {} (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} BR={:#010x} CMDQ={}/{} MSGQ={}/{})",
                label, mb0, mb1, cpuctl, br_ret, ch, ct, qh, qt
            );
        }
    } else if include_stat_hdr {
        fence(Ordering::Acquire);
        let stat_hdr = unsafe {
            core::ptr::read_volatile(
                msgq.shared_buf.ptr().add(msgq.stat_queue_offset) as *const MsgqTxHeader
            )
        };
        let _ = writeln!(
            log_sink,
            "[gsp]  {} (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} CMDQ={}/{} MSGQ={}/{} stat={:?})",
            label, mb0, mb1, cpuctl, ch, ct, qh, qt, stat_hdr
        );
    } else {
        let _ = writeln!(
            log_sink,
            "[gsp]  {} (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} CMDQ={}/{} MSGQ={}/{})",
            label, mb0, mb1, cpuctl, ch, ct, qh, qt
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_crashcat_header_and_rejects_bad_magic() {
        let mut raw = [0u8; 32];
        raw[0..4].copy_from_slice(&CRASHCAT_MAGIC.to_le_bytes());
        raw[4] = 1;
        raw[5] = 4; // Panic
        raw[6] = 2;
        raw[7] = 7;
        raw[8..16].copy_from_slice(&0x0000_0000_0012_3456u64.to_le_bytes());
        raw[16..24].copy_from_slice(&0x0000_0000_0000_000Du64.to_le_bytes());
        raw[24..32].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());

        let rep = decode_crashcat_packet(&raw).expect("valid CrashCat packet");
        assert_eq!(rep.version, 1);
        assert_eq!(rep.cause, CrashCatCause::Panic);
        assert_eq!(rep.partition_id, 2);
        assert_eq!(rep.task_id, 7);
        assert_eq!(rep.faulting_pc, 0x12_3456);
        assert_eq!(rep.trap_cause, 0xD);
        assert_eq!(rep.trap_val, 0xDEAD_BEEF_CAFE_BABE);

        raw[0] = 0;
        assert_eq!(decode_crashcat_packet(&raw), None);
        assert_eq!(decode_crashcat_packet(&raw[..16]), None);
    }
}
