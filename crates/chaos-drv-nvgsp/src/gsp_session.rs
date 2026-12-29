//! Shared live GSP-RM session (`GspSession`) providing synchronous RPCs, multi-record
//! large RM controls, RM object allocation/control/free, CPU sequencer dispatch,
//! async event decoding, and clean driver unload.

use core::fmt::Write;

use chaos_pci::MmioRegion;

use crate::gsp_abi::{GspBootError, NV_PGSP_FALCON_MAILBOX0, NV_PRISCV_RISCV_CPUCTL};
use crate::msgq::{GspLogRing, GspMsgq};
use crate::rpc::{
    GMCAPI_CMD_GSP_SUSPEND, GspAbiVersion, GspStaticInfo, RxMessage, RxRpcHeader, rpc_fn,
};
use crate::sequencer::{self, Bar0SeqBus, GspChipProfile};

/// Minimum receive buffer size needed to receive an entire `EVENT_GSP_RUN_CPU_SEQUENCER`
/// (`SEQUENCER_HEADER_BYTES` + up to 1024 command dwords) without truncation.
const MIN_SEQ_RX_BUF: usize = 4160;

/// Optional chip-specific callback for unsolicited incoming R620 GMCAPI requests
/// (for example `GMCAPI_CMD_EXEC_HS_BINARY` on GA102).
pub type GmcApiHandler = fn(&MmioRegion, u32, &[u8], u64) -> Result<(), GspBootError>;

/// Decoded asynchronous GSP-RM error or fault notification received on the status queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspAsyncEvent {
    /// `EVENT_RC_TRIGGERED` (`0x1004`): Robust Channel recovery triggered on `(chid, rc_type)`.
    RcTriggered { chid: u32, rc_type: u32 },
    /// `EVENT_MMU_FAULT_QUEUED` (`0x1005`): GPU MMU fault packet queued in replayable/non-replayable buffer.
    MmuFaultQueued { fault_lo: u32, fault_hi: u32 },
    /// `EVENT_OS_ERROR_LOG` (`0x1006`): Xid error logged by GSP-RM.
    OsErrorLog { xid: u32, chid: u32 },
    /// `EVENT_GSP_LOCKDOWN_NOTICE` (`0x101C`): GSP entered or exited lockdown.
    LockdownNotice { locked: u32 },
}

/// Decode a GSP-RM async event payload (`0x1004`, `0x1005`, `0x1006`, `0x101C`).
pub fn decode_async_event(function: u32, payload: &[u8]) -> Option<GspAsyncEvent> {
    let rd32 = |off: usize| -> u32 {
        payload
            .get(off..off + 4)
            .and_then(|s| s.try_into().ok())
            .map(u32::from_le_bytes)
            .unwrap_or(0)
    };
    match function {
        rpc_fn::EVENT_RC_TRIGGERED => Some(GspAsyncEvent::RcTriggered {
            chid: rd32(0),
            rc_type: rd32(4),
        }),
        rpc_fn::EVENT_MMU_FAULT_QUEUED => Some(GspAsyncEvent::MmuFaultQueued {
            fault_lo: rd32(0),
            fault_hi: rd32(4),
        }),
        rpc_fn::EVENT_OS_ERROR_LOG => Some(GspAsyncEvent::OsErrorLog {
            xid: rd32(0),
            chid: rd32(4),
        }),
        rpc_fn::EVENT_GSP_LOCKDOWN_NOTICE => Some(GspAsyncEvent::LockdownNotice {
            locked: rd32(0),
        }),
        _ => None,
    }
}

/// Complete live GSP-RM session returned after boot, sequencer, and static info succeed.
pub struct GspSession {
    pub msgq: GspMsgq,
    pub log_init: GspLogRing,
    pub log_intr: GspLogRing,
    pub log_rm: GspLogRing,
    pub libos_dma: u64,
    pub wpr_meta_dma: u64,
    pub fb_size_bytes: u64,
    pub static_info: Option<GspStaticInfo>,
    pub fsp_ucode_major: u8,
    pub fsp_ucode_minor: u8,
    pub last_async_event: Option<GspAsyncEvent>,
    pub async_event_count: u32,
    pub chip: GspChipProfile,
    /// Major version of the running GSP-RM firmware (e.g. `615`, `620`), or `0` when unknown.
    pub fw_version_major: u16,
    pub gmcapi_handler: Option<GmcApiHandler>,
}

impl GspSession {
    fn handle_gmcapi(
        &self,
        bar0: &MmioRegion,
        gmc: crate::rpc::RxGmcApiHeader,
        payload: &[u8],
    ) -> Result<(), GspBootError> {
        if !gmc.is_response
            && let Some(handler) = self.gmcapi_handler
        {
            handler(bar0, gmc.command, payload, self.libos_dma)?;
        }
        Ok(())
    }

    /// Core poll loop shared by [`Self::call_rpc`] and [`Self::rm_control_large`].
    fn poll_rpc_reply(
        &mut self,
        bar0: &MmioRegion,
        function: u32,
        seq: u32,
        rx_buf: &mut [u8],
        max_polls: u32,
    ) -> Result<RxRpcHeader, GspBootError> {
        for poll_idx in 0..max_polls {
            if let Some(msg) = self.msgq.try_recv_msg(bar0, rx_buf) {
                let hdr = match msg {
                    RxMessage::Rpc(h) => h,
                    RxMessage::GmcApi(gmc) => {
                        self.handle_gmcapi(bar0, gmc, &rx_buf[..gmc.payload_len as usize])?;
                        continue;
                    }
                };
                if hdr.function == rpc_fn::EVENT_GSP_RUN_CPU_SEQUENCER {
                    let mut bus = Bar0SeqBus { bar0 };
                    sequencer::run_cpu_sequencer(
                        self.chip,
                        &mut bus,
                        &rx_buf[..hdr.payload_len as usize],
                        self.libos_dma,
                    )?;
                    continue;
                }
                if let Some(ev) =
                    decode_async_event(hdr.function, &rx_buf[..hdr.payload_len as usize])
                {
                    self.last_async_event = Some(ev);
                    self.async_event_count = self.async_event_count.saturating_add(1);
                    continue;
                }
                if hdr.function == function && hdr.sequence == seq {
                    if hdr.result != 0 {
                        return Err(GspBootError::RpcFailed {
                            function,
                            status: hdr.result,
                        });
                    }
                    let mut total = hdr.payload_len as usize;
                    // Only wait for `CONTINUATION_RECORD` (`0x47`) frames when a `GSP_RM_CONTROL`
                    // reply declares `0x28 + paramsSize > total`, so normal replies never consume
                    // a subsequent sequencer or event message from the status queue.
                    let expected = if function == rpc_fn::GSP_RM_CONTROL && total >= 0x14 {
                        let params_sz =
                            u32::from_le_bytes(rx_buf[0x10..0x14].try_into().unwrap()) as usize;
                        0x28usize.saturating_add(params_sz).min(rx_buf.len())
                    } else {
                        total
                    };
                    let mut cont_polls = 0u32;
                    while total < expected && cont_polls < max_polls {
                        if let Some(cmsg) = self.msgq.try_recv_msg(bar0, &mut rx_buf[total..]) {
                            match cmsg {
                                RxMessage::GmcApi(gmc) => {
                                    let end = total + gmc.payload_len as usize;
                                    self.handle_gmcapi(bar0, gmc, &rx_buf[total..end])?;
                                    continue;
                                }
                                RxMessage::Rpc(chdr) => {
                                    if chdr.function == rpc_fn::CONTINUATION_RECORD {
                                        total = total
                                            .saturating_add(chdr.payload_len as usize)
                                            .min(rx_buf.len());
                                        continue;
                                    }
                                    if chdr.function == rpc_fn::EVENT_GSP_RUN_CPU_SEQUENCER {
                                        let end = total + chdr.payload_len as usize;
                                        let mut bus = Bar0SeqBus { bar0 };
                                        sequencer::run_cpu_sequencer(
                                            self.chip,
                                            &mut bus,
                                            &rx_buf[total..end],
                                            self.libos_dma,
                                        )?;
                                        continue;
                                    }
                                    if let Some(ev) = decode_async_event(
                                        chdr.function,
                                        &rx_buf[total..total + chdr.payload_len as usize],
                                    ) {
                                        self.last_async_event = Some(ev);
                                        self.async_event_count =
                                            self.async_event_count.saturating_add(1);
                                        continue;
                                    }
                                }
                            }
                        }
                        if (cont_polls & 0xFFF) == 0xFFF && crate::gpu::bar0_bus_lost(bar0) {
                            return Err(GspBootError::BusLost);
                        }
                        cont_polls += 1;
                        core::hint::spin_loop();
                    }
                    if total < expected {
                        return Err(GspBootError::RpcTimeout(function));
                    }
                    let mut out = hdr;
                    out.payload_len = total as u32;
                    return Ok(out);
                }
            }
            if (poll_idx & 0xFFF) == 0xFFF && crate::gpu::bar0_bus_lost(bar0) {
                return Err(GspBootError::BusLost);
            }
            core::hint::spin_loop();
        }
        Err(GspBootError::RpcTimeout(function))
    }

    #[inline(never)]
    fn call_rpc_with_scratch(
        &mut self,
        bar0: &MmioRegion,
        function: u32,
        seq: u32,
        resp_buf: &mut [u8],
        max_polls: u32,
    ) -> Result<RxRpcHeader, GspBootError> {
        let mut scratch = [0u8; MIN_SEQ_RX_BUF];
        let mut hdr = self.poll_rpc_reply(bar0, function, seq, &mut scratch, max_polls)?;
        let copy_len = (hdr.payload_len as usize).min(resp_buf.len());
        resp_buf[..copy_len].copy_from_slice(&scratch[..copy_len]);
        hdr.payload_len = copy_len as u32;
        Ok(hdr)
    }

    /// Send one synchronous GSP-RM RPC and wait for the matching response function and sequence.
    pub fn call_rpc(
        &mut self,
        bar0: &MmioRegion,
        function: u32,
        req_payload: &[u8],
        resp_buf: &mut [u8],
        max_polls: u32,
    ) -> Result<RxRpcHeader, GspBootError> {
        let seq = self.msgq.send_rpc(bar0, function, req_payload)?;
        if resp_buf.len() >= MIN_SEQ_RX_BUF {
            self.poll_rpc_reply(bar0, function, seq, resp_buf, max_polls)
        } else {
            self.call_rpc_with_scratch(bar0, function, seq, resp_buf, max_polls)
        }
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

    /// Issue a large multi-record `GSP_RM_CONTROL` (`0x4C`) using `CONTINUATION_RECORD` (`0x47`)
    /// chunks for payloads exceeding a single 64 KiB MSGQ element (e.g. `0x2080_E0AF`, `80,904 B`).
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control_large(
        &mut self,
        bar0: &MmioRegion,
        client: u32,
        object: u32,
        cmd: u32,
        scratch: &mut [u8],
        params_len: usize,
        max_polls: u32,
    ) -> Result<u32, GspBootError> {
        let total_len = 0x28usize
            .checked_add(params_len)
            .ok_or(GspBootError::PayloadTooLarge)?;
        if scratch.len() < total_len {
            return Err(GspBootError::PayloadTooLarge);
        }
        scratch[0x00..0x04].copy_from_slice(&client.to_le_bytes());
        scratch[0x04..0x08].copy_from_slice(&object.to_le_bytes());
        scratch[0x08..0x0C].copy_from_slice(&cmd.to_le_bytes());
        scratch[0x0C..0x10].copy_from_slice(&0u32.to_le_bytes());
        scratch[0x10..0x14].copy_from_slice(&(params_len as u32).to_le_bytes());
        scratch[0x14..0x28].fill(0);

        let max_pay = self.msgq.max_rpc_payload();
        let first_len = total_len.min(max_pay);
        let seq = self
            .msgq
            .enqueue_rpc(Some(bar0), rpc_fn::GSP_RM_CONTROL, &scratch[..first_len])?;
        let mut off = first_len;
        while off < total_len {
            let end = off.saturating_add(max_pay).min(total_len);
            self.msgq.enqueue_rpc(
                Some(bar0),
                rpc_fn::CONTINUATION_RECORD,
                &scratch[off..end],
            )?;
            off = end;
        }

        let hdr = self.poll_rpc_reply(
            bar0,
            rpc_fn::GSP_RM_CONTROL,
            seq,
            &mut scratch[..total_len],
            max_polls,
        )?;
        if (hdr.payload_len as usize) < 0x14 {
            return Err(GspBootError::RpcFailed {
                function: rpc_fn::GSP_RM_CONTROL,
                status: 0xFFFF_FFFF,
            });
        }
        Ok(u32::from_le_bytes(scratch[0x0C..0x10].try_into().unwrap()))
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

    /// Non-blocking drain of pending GSP-RM status queue async events (Xid/RC/MMU fault/lockdown),
    /// logging decoded summaries to `log_sink` and returning how many events were decoded.
    pub fn drain_async_events(&mut self, bar0: &MmioRegion, log_sink: &mut impl Write) -> u32 {
        let mut buf = [0u8; 256];
        let mut count = 0u32;
        for _ in 0..32 {
            let Some(msg) = self.msgq.try_recv_msg(bar0, &mut buf) else {
                break;
            };
            match msg {
                RxMessage::GmcApi(gmc) => {
                    let _ = self.handle_gmcapi(bar0, gmc, &buf[..gmc.payload_len as usize]);
                }
                RxMessage::Rpc(hdr) => {
                    let plen = hdr.payload_len as usize;
                    if let Some(ev) = decode_async_event(hdr.function, &buf[..plen]) {
                        self.last_async_event = Some(ev);
                        self.async_event_count = self.async_event_count.saturating_add(1);
                        count += 1;
                        let _ = writeln!(log_sink, "[gsp]  async event: {:?}", ev);
                    }
                }
            }
        }
        count
    }

    /// Send `GMCAPI_CMD_GSP_SUSPEND` (R620) or `UNLOADING_GUEST_DRIVER` (R580) to halt GSP,
    /// then reset the GSP Falcon.
    pub fn unload_driver(&mut self, bar0: &MmioRegion, max_polls: u32) -> Result<(), GspBootError> {
        let req = [0u8; 8];
        match self.msgq.abi {
            GspAbiVersion::R620 => {
                let _ = self.msgq.send_gmcapi(bar0, GMCAPI_CMD_GSP_SUSPEND, &req, 0)?;
            }
            GspAbiVersion::R580 => {
                let _ = self
                    .msgq
                    .send_rpc(bar0, rpc_fn::UNLOADING_GUEST_DRIVER, &req)?;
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
        let _ = sequencer::reset_gsp_falcon(self.chip, &mut bus);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_xid_rc_and_mmu_fault_async_events() {
        let mut xid_payload = [0u8; 8];
        xid_payload[0..4].copy_from_slice(&31u32.to_le_bytes());
        xid_payload[4..8].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(
            decode_async_event(rpc_fn::EVENT_OS_ERROR_LOG, &xid_payload),
            Some(GspAsyncEvent::OsErrorLog { xid: 31, chid: 5 })
        );

        let mut rc_payload = [0u8; 8];
        rc_payload[0..4].copy_from_slice(&2u32.to_le_bytes());
        rc_payload[4..8].copy_from_slice(&13u32.to_le_bytes());
        assert_eq!(
            decode_async_event(rpc_fn::EVENT_RC_TRIGGERED, &rc_payload),
            Some(GspAsyncEvent::RcTriggered { chid: 2, rc_type: 13 })
        );

        let mut fault_payload = [0u8; 8];
        fault_payload[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        fault_payload[4..8].copy_from_slice(&0x0000_0001u32.to_le_bytes());
        assert_eq!(
            decode_async_event(rpc_fn::EVENT_MMU_FAULT_QUEUED, &fault_payload),
            Some(GspAsyncEvent::MmuFaultQueued {
                fault_lo: 0xDEAD_BEEF,
                fault_hi: 1,
            })
        );

        assert_eq!(decode_async_event(rpc_fn::EVENT_GSP_INIT_DONE, &[]), None);
    }
}
