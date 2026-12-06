//! Live GSP-RM session (`GspSession`) providing synchronous RPCs, RM object
//! allocation/control/free, CPU sequencer dispatch, and clean driver unload.

use chaos_pci::MmioRegion;

use crate::gsp_abi::{GspBootError, NV_PGSP_FALCON_MAILBOX0, NV_PRISCV_RISCV_CPUCTL};
use crate::msgq::{GspLogRing, GspMsgq};
use crate::rpc::{
    GMCAPI_CMD_GSP_SUSPEND, GspAbiVersion, GspStaticInfo, RxMessage, RxRpcHeader, rpc_fn,
};
use crate::sequencer::{self, Bar0SeqBus};

/// Minimum receive buffer size needed to receive an entire `EVENT_GSP_RUN_CPU_SEQUENCER`
/// (`SEQUENCER_HEADER_BYTES` + up to 1024 command dwords) without truncation.
const MIN_SEQ_RX_BUF: usize = 4160;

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
    /// Core poll loop shared by [`Self::call_rpc`] for both caller-supplied buffers
    /// and the minimum-sized sequencer-safe scratch buffer.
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
                let RxMessage::Rpc(hdr) = msg else {
                    continue;
                };
                if hdr.function == rpc_fn::EVENT_GSP_RUN_CPU_SEQUENCER {
                    let mut bus = Bar0SeqBus { bar0 };
                    sequencer::run_cpu_sequencer(
                        &mut bus,
                        &rx_buf[..hdr.payload_len as usize],
                        self.libos_dma,
                    )?;
                    continue;
                }
                if hdr.function == function && hdr.sequence == seq {
                    if hdr.result != 0 {
                        return Err(GspBootError::RpcFailed {
                            function,
                            status: hdr.result,
                        });
                    }
                    return Ok(hdr);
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
