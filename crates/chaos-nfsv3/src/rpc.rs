//! ONC-RPC v2 (RFC 5531) over TCP with Record Marking and pipelined XID support.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::NfsError;
use crate::xdr::{XdrDecoder, XdrEncoder};

const RPC_MSG_CALL: u32 = 0;
const RPC_MSG_REPLY: u32 = 1;
const RPC_VERSION_2: u32 = 2;

const REPLY_ACCEPTED: u32 = 0;
const REPLY_DENIED: u32 = 1;

const ACCEPT_SUCCESS: u32 = 0;
const ACCEPT_PROG_UNAVAIL: u32 = 1;
const ACCEPT_PROG_MISMATCH: u32 = 2;
const ACCEPT_PROC_UNAVAIL: u32 = 3;
const ACCEPT_GARBAGE_ARGS: u32 = 4;
const ACCEPT_SYSTEM_ERR: u32 = 5;

const REJECT_RPC_MISMATCH: u32 = 0;
const REJECT_AUTH_ERROR: u32 = 1;

const AUTH_NONE: u32 = 0;
const AUTH_SYS: u32 = 1;

const RM_LAST_FRAG: u32 = 0x8000_0000;
const RM_LEN_MASK: u32 = 0x7FFF_FFFF;

/// Maximum assembled ONC-RPC reply size (16 MiB safety bound).
pub const MAX_RPC_RECORD_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of TCP Record Marking fragments accepted for a single RPC reply.
pub const MAX_RPC_FRAGMENTS: usize = 4096;

/// Transport abstraction for a reliable TCP byte stream (implemented by `smoltcp` in Ring-0
/// and `std::net::TcpStream` in host tests/tools).
pub trait RpcTransport {
    fn send_all(&mut self, buf: &[u8]) -> Result<(), NfsError>;
    fn recv_exact(&mut self, buf: &mut [u8]) -> Result<(), NfsError>;
}

/// ONC-RPC `AUTH_SYS` (RFC 5531 Appendix A) credential parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthSys {
    pub stamp: u32,
    pub machinename: String,
    pub uid: u32,
    pub gid: u32,
    pub gids: Vec<u32>,
}

impl Default for AuthSys {
    fn default() -> Self {
        Self {
            stamp: 0,
            machinename: String::from("chaos"),
            uid: 0,
            gid: 0,
            gids: Vec::new(),
        }
    }
}

/// ONC-RPC credential flavor sent in calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcAuth {
    None,
    Sys(AuthSys),
}

impl Default for RpcAuth {
    fn default() -> Self {
        Self::Sys(AuthSys::default())
    }
}

impl RpcAuth {
    fn encode(&self, enc: &mut XdrEncoder) {
        match self {
            RpcAuth::None => {
                enc.put_u32(AUTH_NONE);
                enc.put_u32(0);
            }
            RpcAuth::Sys(sys) => {
                let mut body = XdrEncoder::with_capacity(64 + sys.machinename.len());
                body.put_u32(sys.stamp);
                let name_bytes = sys.machinename.as_bytes();
                body.put_opaque(&name_bytes[..name_bytes.len().min(255)]);
                body.put_u32(sys.uid);
                body.put_u32(sys.gid);
                let gcount = sys.gids.len().min(16);
                body.put_u32(gcount as u32);
                for &g in &sys.gids[..gcount] {
                    body.put_u32(g);
                }
                enc.put_u32(AUTH_SYS);
                enc.put_opaque(body.as_slice());
            }
        }
    }
}

/// ONC-RPC TCP client holding a transport, monotonically increasing XID, and credentials.
pub struct RpcClient<T: RpcTransport> {
    transport: T,
    next_xid: u32,
    auth: RpcAuth,
}

impl<T: RpcTransport> RpcClient<T> {
    pub fn new(transport: T, initial_xid: u32, auth: RpcAuth) -> Self {
        Self {
            transport,
            next_xid: initial_xid,
            auth,
        }
    }

    pub fn into_transport(self) -> T {
        self.transport
    }

    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Encode and send an ONC-RPC call frame with TCP Record Marking, returning its XID.
    ///
    /// Multiple calls can be queued back-to-back with `send_call` before draining replies
    /// via [`Self::recv_reply`] to pipeline large NFSv3 reads over high-BDP links.
    pub fn send_call(
        &mut self,
        prog: u32,
        vers: u32,
        proc_num: u32,
        args: &[u8],
    ) -> Result<u32, NfsError> {
        let xid = self.next_xid;
        self.next_xid = self.next_xid.wrapping_add(1);

        let mut enc = XdrEncoder::with_capacity(64 + args.len());
        // Reserve 4 bytes for the RFC 5531 Record Marking header.
        enc.put_u32(0);
        enc.put_u32(xid);
        enc.put_u32(RPC_MSG_CALL);
        enc.put_u32(RPC_VERSION_2);
        enc.put_u32(prog);
        enc.put_u32(vers);
        enc.put_u32(proc_num);
        self.auth.encode(&mut enc);
        // Verifier: AUTH_NONE
        enc.put_u32(AUTH_NONE);
        enc.put_u32(0);

        let mut frame = enc.into_inner();
        frame.extend_from_slice(args);

        let payload_len = frame.len() - 4;
        if payload_len > RM_LEN_MASK as usize {
            return Err(NfsError::FrameTooLarge);
        }
        let rm = RM_LAST_FRAG | (payload_len as u32);
        frame[..4].copy_from_slice(&rm.to_be_bytes());

        self.transport.send_all(&frame)?;
        Ok(xid)
    }

    /// Receive one complete RFC 5531 Record-Marked ONC-RPC reply (reassembling multi-fragment
    /// TCP records if needed) and validate the RPC header.
    ///
    /// Returns `(xid, reply_buf, body_offset)` where `&reply_buf[body_offset..]` is the
    /// procedure-specific XDR reply payload.
    pub fn recv_reply(&mut self) -> Result<(u32, Vec<u8>, usize), NfsError> {
        let mut record = Vec::new();
        let mut fragments = 0usize;
        loop {
            fragments += 1;
            if fragments > MAX_RPC_FRAGMENTS {
                return Err(NfsError::FrameTooLarge);
            }
            let mut rm_bytes = [0u8; 4];
            self.transport.recv_exact(&mut rm_bytes)?;
            let rm = u32::from_be_bytes(rm_bytes);
            let last = (rm & RM_LAST_FRAG) != 0;
            let frag_len = (rm & RM_LEN_MASK) as usize;
            if frag_len == 0 && !last {
                return Err(NfsError::MalformedXdr);
            }
            let new_len = record
                .len()
                .checked_add(frag_len)
                .ok_or(NfsError::FrameTooLarge)?;
            if new_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            let old_len = record.len();
            record.resize(new_len, 0);
            if frag_len > 0 {
                self.transport.recv_exact(&mut record[old_len..new_len])?;
            }
            if last {
                break;
            }
        }

        let (xid, body_offset) = parse_rpc_reply_header(&record)?;
        Ok((xid, record, body_offset))
    }

    /// Synchronous RPC call: sends request, waits for matching XID reply, and returns
    /// `(reply_buf, body_offset)`.
    pub fn call(
        &mut self,
        prog: u32,
        vers: u32,
        proc_num: u32,
        args: &[u8],
    ) -> Result<(Vec<u8>, usize), NfsError> {
        let expected_xid = self.send_call(prog, vers, proc_num, args)?;
        let (got_xid, buf, body_offset) = self.recv_reply()?;
        if got_xid != expected_xid {
            return Err(NfsError::XidMismatch {
                expected: expected_xid,
                got: got_xid,
            });
        }
        Ok((buf, body_offset))
    }
}

/// Validate the ONC-RPC v2 reply header in `record` and return `(xid, body_offset)`.
pub fn parse_rpc_reply_header(record: &[u8]) -> Result<(u32, usize), NfsError> {
    let mut dec = XdrDecoder::new(record);
    let xid = dec.get_u32()?;
    let mtype = dec.get_u32()?;
    if mtype != RPC_MSG_REPLY {
        return Err(NfsError::MalformedXdr);
    }
    let reply_stat = dec.get_u32()?;
    match reply_stat {
        REPLY_ACCEPTED => {
            // Skip verifier opaque_auth (flavor + opaque body <= 400 bytes per RFC 5531)
            let _verf_flavor = dec.get_u32()?;
            let _verf_body = dec.get_opaque_slice(400)?;
            let accept_stat = dec.get_u32()?;
            match accept_stat {
                ACCEPT_SUCCESS => Ok((xid, dec.position())),
                ACCEPT_PROG_UNAVAIL => Err(NfsError::RpcAcceptedError(accept_stat)),
                ACCEPT_PROG_MISMATCH => {
                    let low = dec.get_u32()?;
                    let high = dec.get_u32()?;
                    Err(NfsError::RpcProgMismatch { low, high })
                }
                ACCEPT_PROC_UNAVAIL | ACCEPT_GARBAGE_ARGS | ACCEPT_SYSTEM_ERR => {
                    Err(NfsError::RpcAcceptedError(accept_stat))
                }
                other => Err(NfsError::RpcAcceptedError(other)),
            }
        }
        REPLY_DENIED => {
            let reject_stat = dec.get_u32()?;
            match reject_stat {
                REJECT_RPC_MISMATCH => {
                    let low = dec.get_u32()?;
                    let high = dec.get_u32()?;
                    Err(NfsError::RpcVersionMismatch { low, high })
                }
                REJECT_AUTH_ERROR => {
                    let auth_stat = dec.get_u32()?;
                    Err(NfsError::RpcAuthError(auth_stat))
                }
                _ => Err(NfsError::MalformedXdr),
            }
        }
        _ => Err(NfsError::MalformedXdr),
    }
}

/// Wrap a raw ONC-RPC reply payload into a single-fragment RFC 5531 Record-Marked frame
/// (handy for tests and mock servers).
pub fn encode_record_marked(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 4 + payload.len()];
    let rm = RM_LAST_FRAG | (payload.len() as u32);
    out[..4].copy_from_slice(&rm.to_be_bytes());
    out[4..].copy_from_slice(payload);
    out
}
