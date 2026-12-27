//! ONC-RPC v2 (RFC 5531) over TCP with Record Marking and pipelined XID support.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::NfsError;
use crate::xdr::fast_copy_nonoverlapping;

const RPC_MSG_REPLY: u32 = 1;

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

const AUTH_SYS: u32 = 1;

/// Big-endian `(RPC_MSG_CALL = 0, RPC_VERSION_2 = 2)` packed as a native `u64` store constant.
const CALL_AND_VERS2_NE: u64 = u64::from_ne_bytes([0, 0, 0, 0, 0, 0, 0, 2]);
/// Big-endian `(RPC_MSG_REPLY = 1, REPLY_ACCEPTED = 0)` packed as a native `u64` compare constant.
const REPLY_ACCEPTED_W12_NE: u64 = u64::from_ne_bytes([0, 0, 0, 1, 0, 0, 0, 0]);

pub(crate) const RM_LAST_FRAG: u32 = 0x8000_0000;
pub(crate) const RM_LEN_MASK: u32 = 0x7FFF_FFFF;

/// Maximum assembled ONC-RPC reply size (16 MiB safety bound).
pub const MAX_RPC_RECORD_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of TCP Record Marking fragments accepted for a single RPC reply.
pub const MAX_RPC_FRAGMENTS: usize = 4096;

/// Pre-encoded `AUTH_NONE` credential (8B) + `AUTH_NONE` verifier (8B).
const AUTH_NONE_AND_VERF: [u8; 16] = [0u8; 16];

/// Maximum prefix length ever inspected by `parse_rpc_reply_header`
/// (`xid + mtype + rstat + vflav + vlen + 400B verf + astat + low + high` = 432B).
const MAX_REPLY_HEADER_BYTES: usize = 432;

/// Reusable per-client RX staging buffer size (`<= 512B` replies & small multi-frag replies
/// never re-zero after first use and never allocate on error/denied replies).
const RX_STAGE_CAP: usize = 512;

/// Stack send-buffer capacity for `RpcClient::send_call` (`MaybeUninit`, zero init cost).
const SEND_STACK_CAP: usize = 2048;

/// On-stack staging buffer size for large multi-fragment RPC reassembly (fits 8 KiB + header).
const MULTI_STAGE_CAP: usize = 9216;

/// Grow initialized watermark `init` to cover `needed` (in 256B steps below 1 KiB, 1024B above).
#[inline(always)]
pub(crate) unsafe fn ensure_zeroed_step(ptr: *mut u8, init: &mut usize, needed: usize, cap: usize) {
    if needed > *init {
        let target = if needed <= 1024 {
            ((needed + 255) & !255).min(cap)
        } else {
            ((needed + 1023) & !1023).min(cap)
        };
        let cur = *init;
        unsafe {
            core::ptr::write_bytes(ptr.add(cur), 0, target - cur);
        }
        *init = target;
    }
}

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
    #[inline]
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
    #[inline]
    fn default() -> Self {
        Self::Sys(AuthSys::default())
    }
}

/// Pre-encoded ONC-RPC credential + `AUTH_NONE` verifier bytes, computed once in `RpcClient::new`.
enum EncodedAuth {
    None,
    Inline { buf: [u8; 64], len: u8 },
    Heap(Vec<u8>),
}

impl EncodedAuth {
    #[inline(always)]
    fn from_auth(auth: RpcAuth) -> Self {
        match auth {
            RpcAuth::None => Self::None,
            RpcAuth::Sys(sys) => {
                let name = sys.machinename.as_bytes();
                let name_len = name.len().min(255);
                let name_padded = (name_len + 3) & !3;
                let gcount = sys.gids.len().min(16);
                let body_len = 20 + name_padded + gcount * 4;
                let total_len = 16 + body_len;

                let write_into = |p: *mut u8| {
                    // SAFETY: caller guarantees `p` has at least `total_len` writable bytes.
                    unsafe {
                        core::ptr::write_unaligned(p as *mut u32, AUTH_SYS.to_be());
                        core::ptr::write_unaligned(p.add(4) as *mut u32, (body_len as u32).to_be());
                        core::ptr::write_unaligned(p.add(8) as *mut u32, sys.stamp.to_be());
                        core::ptr::write_unaligned(
                            p.add(12) as *mut u32,
                            (name_len as u32).to_be(),
                        );
                        if name_padded != 0 {
                            core::ptr::write_unaligned(p.add(16 + name_padded - 4) as *mut u32, 0);
                            fast_copy_nonoverlapping(name.as_ptr(), p.add(16), name_len);
                        }
                        let mut off = 16 + name_padded;
                        core::ptr::write_unaligned(p.add(off) as *mut u32, sys.uid.to_be());
                        core::ptr::write_unaligned(p.add(off + 4) as *mut u32, sys.gid.to_be());
                        core::ptr::write_unaligned(
                            p.add(off + 8) as *mut u32,
                            (gcount as u32).to_be(),
                        );
                        off += 12;
                        for &g in &sys.gids[..gcount] {
                            core::ptr::write_unaligned(p.add(off) as *mut u32, g.to_be());
                            off += 4;
                        }
                        // Verifier: AUTH_NONE (flavor = 0, len = 0)
                        core::ptr::write_unaligned(p.add(off) as *mut u64, 0);
                    }
                };

                if total_len <= 64 {
                    let mut buf = [0u8; 64];
                    write_into(buf.as_mut_ptr());
                    Self::Inline {
                        buf,
                        len: total_len as u8,
                    }
                } else {
                    let mut v = Vec::<u8>::with_capacity(total_len);
                    write_into(v.as_mut_ptr());
                    // SAFETY: `write_into` initialized all `total_len` bytes.
                    unsafe {
                        v.set_len(total_len);
                    }
                    Self::Heap(v)
                }
            }
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::None => 16,
            Self::Inline { len, .. } => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline(always)]
    unsafe fn write_padded_64(&self, dst: *mut u8) -> usize {
        unsafe {
            match self {
                Self::None => {
                    core::ptr::write_unaligned(dst as *mut u64, 0);
                    core::ptr::write_unaligned(dst.add(8) as *mut u64, 0);
                    16
                }
                Self::Inline { buf, len } => {
                    core::ptr::copy_nonoverlapping(buf.as_ptr(), dst, 64);
                    *len as usize
                }
                Self::Heap(v) => {
                    core::ptr::copy_nonoverlapping(v.as_ptr(), dst, v.len());
                    v.len()
                }
            }
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::None => &AUTH_NONE_AND_VERF,
            Self::Inline { buf, len } => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[inline(always)]
unsafe fn write_call_header_fast(
    p: *mut u8,
    payload_len: usize,
    xid: u32,
    prog: u32,
    vers: u32,
    proc_num: u32,
    auth: &EncodedAuth,
) -> usize {
    let rm = RM_LAST_FRAG | (payload_len as u32);
    // SAFETY: caller guarantees `p` has at least `28 + 64.max(auth.len())` writable bytes.
    unsafe {
        core::ptr::write_unaligned(p as *mut u32, rm.to_be());
        core::ptr::write_unaligned(p.add(4) as *mut u32, xid.to_be());
        core::ptr::write_unaligned(p.add(8) as *mut u64, CALL_AND_VERS2_NE);
        core::ptr::write_unaligned(p.add(16) as *mut u32, prog.to_be());
        core::ptr::write_unaligned(p.add(20) as *mut u32, vers.to_be());
        core::ptr::write_unaligned(p.add(24) as *mut u32, proc_num.to_be());
        28 + auth.write_padded_64(p.add(28))
    }
}

#[inline(always)]
unsafe fn write_call_header_exact(
    p: *mut u8,
    payload_len: usize,
    xid: u32,
    prog: u32,
    vers: u32,
    proc_num: u32,
    auth: &[u8],
) {
    let rm = RM_LAST_FRAG | (payload_len as u32);
    // SAFETY: caller guarantees `p` has at least `28 + auth.len()` writable bytes.
    unsafe {
        core::ptr::write_unaligned(p as *mut u32, rm.to_be());
        core::ptr::write_unaligned(p.add(4) as *mut u32, xid.to_be());
        core::ptr::write_unaligned(p.add(8) as *mut u64, CALL_AND_VERS2_NE);
        core::ptr::write_unaligned(p.add(16) as *mut u32, prog.to_be());
        core::ptr::write_unaligned(p.add(20) as *mut u32, vers.to_be());
        core::ptr::write_unaligned(p.add(24) as *mut u32, proc_num.to_be());
        fast_copy_nonoverlapping(auth.as_ptr(), p.add(28), auth.len());
    }
}

/// Pre-built stack template for repeated `NFSPROC3_READ` calls on the same `FileHandle`.
/// Only patches `(xid, offset, count)` (16 bytes) per pipelined READ request.
pub(crate) struct ReadFrameTemplate {
    buf: MaybeUninit<[u8; 512]>,
    frame_len: usize,
}

impl ReadFrameTemplate {
    #[inline(always)]
    pub(crate) fn new<T: RpcTransport>(
        rpc: &RpcClient<T>,
        prog: u32,
        vers: u32,
        proc_num: u32,
        fh: &[u8],
    ) -> Self {
        let auth_len = rpc.auth.len();
        let hdr_len = 28 + auth_len;
        let fh_len = fh.len();
        let fh_padded = (fh_len + 3) & !3;
        let frame_len = hdr_len + 4 + fh_padded + 12;
        let payload_len = frame_len - 4;
        let mut buf = MaybeUninit::<[u8; 512]>::uninit();
        // SAFETY: `auth.len() <= 356`, `fh_padded <= 64`, so `frame_len <= 464 <= 512`.
        unsafe {
            let p = buf.as_mut_ptr() as *mut u8;
            let h = write_call_header_fast(p, payload_len, 0, prog, vers, proc_num, &rpc.auth);
            let a = p.add(h);
            if fh_padded != 0 {
                core::ptr::write_unaligned(a.add(4 + fh_padded - 4) as *mut u32, 0);
            }
            core::ptr::write_unaligned(a as *mut u32, (fh_len as u32).to_be());
            if fh_len != 0 {
                fast_copy_nonoverlapping(fh.as_ptr(), a.add(4), fh_len);
            }
            let tail = a.add(4 + fh_padded);
            core::ptr::write_unaligned(tail as *mut u64, 0);
            core::ptr::write_unaligned(tail.add(8) as *mut u32, 0);
        }
        Self { buf, frame_len }
    }

    #[inline(always)]
    pub(crate) fn send<T: RpcTransport>(
        &mut self,
        rpc: &mut RpcClient<T>,
        offset: u64,
        count: u32,
    ) -> Result<u32, NfsError> {
        let xid = rpc.alloc_xid();
        let frame_len = self.frame_len;
        // SAFETY: `0..frame_len` was initialized in `new`; patch xid, offset, count in place.
        let slice = unsafe {
            let p = self.buf.as_mut_ptr() as *mut u8;
            core::ptr::write_unaligned(p.add(4) as *mut u32, xid.to_be());
            core::ptr::write_unaligned(p.add(frame_len - 12) as *mut u64, offset.to_be());
            core::ptr::write_unaligned(p.add(frame_len - 4) as *mut u32, count.to_be());
            core::slice::from_raw_parts(p, frame_len)
        };
        rpc.transport.send_all(slice)?;
        Ok(xid)
    }
}

/// ONC-RPC TCP client holding a transport, monotonically increasing XID, credentials, and a
/// lazily-initialized reusable 512B RX staging buffer.
pub struct RpcClient<T: RpcTransport> {
    transport: T,
    next_xid: u32,
    auth: EncodedAuth,
    rx_stage_init: u16,
    rx_stage: MaybeUninit<[u8; RX_STAGE_CAP]>,
}

impl<T: RpcTransport> RpcClient<T> {
    #[inline(always)]
    pub fn new(transport: T, initial_xid: u32, auth: RpcAuth) -> Self {
        Self {
            transport,
            next_xid: initial_xid,
            auth: EncodedAuth::from_auth(auth),
            rx_stage_init: 0,
            rx_stage: MaybeUninit::uninit(),
        }
    }

    #[inline(always)]
    pub fn into_transport(self) -> T {
        self.transport
    }

    #[inline(always)]
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    #[inline(always)]
    fn alloc_xid(&mut self) -> u32 {
        let xid = self.next_xid;
        self.next_xid = self.next_xid.wrapping_add(1);
        xid
    }

    /// Ensure `self.rx_stage[..needed]` (`needed <= RX_STAGE_CAP`) is initialized once per client.
    #[inline(always)]
    fn ensure_rx_stage(&mut self, needed: usize) {
        if needed > self.rx_stage_init as usize {
            if self.rx_stage_init == 0 && needed <= 128 {
                unsafe {
                    core::ptr::write_bytes(self.rx_stage.as_mut_ptr() as *mut u8, 0, 128);
                }
                self.rx_stage_init = 128;
            } else {
                self.grow_rx_stage_cold(needed);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_rx_stage_cold(&mut self, needed: usize) {
        let cur = self.rx_stage_init as usize;
        let target = ((needed + 63) & !63).min(RX_STAGE_CAP);
        unsafe {
            let ptr = self.rx_stage.as_mut_ptr() as *mut u8;
            core::ptr::write_bytes(ptr.add(cur), 0, target - cur);
        }
        self.rx_stage_init = target as u16;
    }

    #[cold]
    #[inline(never)]
    fn send_call_heap(
        &mut self,
        xid: u32,
        prog: u32,
        vers: u32,
        proc_num: u32,
        args: &[u8],
    ) -> Result<u32, NfsError> {
        let auth = self.auth.as_slice();
        let payload_len = 24usize
            .checked_add(auth.len())
            .and_then(|v| v.checked_add(args.len()))
            .ok_or(NfsError::FrameTooLarge)?;
        if payload_len > RM_LEN_MASK as usize {
            return Err(NfsError::FrameTooLarge);
        }
        let frame_len = 4 + payload_len;
        let mut frame = Vec::<u8>::with_capacity(frame_len);
        // SAFETY: `frame` has capacity `frame_len`; all `frame_len` bytes are written before use.
        unsafe {
            let p = frame.as_mut_ptr();
            write_call_header_exact(p, payload_len, xid, prog, vers, proc_num, auth);
            if !args.is_empty() {
                core::ptr::copy_nonoverlapping(args.as_ptr(), p.add(28 + auth.len()), args.len());
            }
            frame.set_len(frame_len);
        }
        self.transport.send_all(&frame)?;
        Ok(xid)
    }

    /// Encode and send an ONC-RPC call frame with TCP Record Marking, returning its XID.
    ///
    /// Multiple calls can be queued back-to-back with `send_call` before draining replies
    /// via [`Self::recv_reply`] to pipeline large NFSv3 reads over high-BDP links.
    #[inline]
    pub fn send_call(
        &mut self,
        prog: u32,
        vers: u32,
        proc_num: u32,
        args: &[u8],
    ) -> Result<u32, NfsError> {
        let xid = self.alloc_xid();
        let hdr_len = 28 + self.auth.len();
        if args.len() <= SEND_STACK_CAP - hdr_len {
            let frame_len = hdr_len + args.len();
            let payload_len = frame_len - 4;
            let mut stack_buf = MaybeUninit::<[u8; SEND_STACK_CAP]>::uninit();
            // SAFETY: `28 + 64 <= SEND_STACK_CAP` and `hdr_len + args.len() <= SEND_STACK_CAP`.
            let slice = unsafe {
                let p = stack_buf.as_mut_ptr() as *mut u8;
                let h =
                    write_call_header_fast(p, payload_len, xid, prog, vers, proc_num, &self.auth);
                if !args.is_empty() {
                    fast_copy_nonoverlapping(args.as_ptr(), p.add(h), args.len());
                }
                core::slice::from_raw_parts(p, frame_len)
            };
            self.transport.send_all(slice)?;
            return Ok(xid);
        }
        self.send_call_heap(xid, prog, vers, proc_num, args)
    }

    /// Zero-allocation stack-framed `NFSPROC3_READ` sender.
    #[inline]
    pub(crate) fn send_call_nfs_read(
        &mut self,
        prog: u32,
        vers: u32,
        proc_num: u32,
        fh: &[u8],
        offset: u64,
        count: u32,
    ) -> Result<u32, NfsError> {
        let xid = self.alloc_xid();
        let hdr_len = 28 + self.auth.len();
        let fh_len = fh.len();
        let fh_padded = (fh_len + 3) & !3;
        let frame_len = hdr_len + 4 + fh_padded + 12;
        let payload_len = frame_len - 4;
        let mut stack_buf = MaybeUninit::<[u8; 512]>::uninit();
        let slice = unsafe {
            let p = stack_buf.as_mut_ptr() as *mut u8;
            let h = write_call_header_fast(p, payload_len, xid, prog, vers, proc_num, &self.auth);
            let a = p.add(h);
            if fh_padded != 0 {
                core::ptr::write_unaligned(a.add(4 + fh_padded - 4) as *mut u32, 0);
            }
            core::ptr::write_unaligned(a as *mut u32, (fh_len as u32).to_be());
            if fh_len != 0 {
                fast_copy_nonoverlapping(fh.as_ptr(), a.add(4), fh_len);
            }
            let tail = a.add(4 + fh_padded);
            core::ptr::write_unaligned(tail as *mut u64, offset.to_be());
            core::ptr::write_unaligned(tail.add(8) as *mut u32, count.to_be());
            core::slice::from_raw_parts(p, frame_len)
        };
        self.transport.send_all(slice)?;
        Ok(xid)
    }

    /// Zero-allocation stack-framed sender for procedures taking a single `fhandle3`.
    #[inline]
    pub(crate) fn send_call_fh(
        &mut self,
        prog: u32,
        vers: u32,
        proc_num: u32,
        fh: &[u8],
    ) -> Result<u32, NfsError> {
        let xid = self.alloc_xid();
        let hdr_len = 28 + self.auth.len();
        let fh_len = fh.len();
        let fh_padded = (fh_len + 3) & !3;
        let frame_len = hdr_len + 4 + fh_padded;
        let payload_len = frame_len - 4;
        let mut stack_buf = MaybeUninit::<[u8; 512]>::uninit();
        let slice = unsafe {
            let p = stack_buf.as_mut_ptr() as *mut u8;
            let h = write_call_header_fast(p, payload_len, xid, prog, vers, proc_num, &self.auth);
            let a = p.add(h);
            if fh_padded != 0 {
                core::ptr::write_unaligned(a.add(4 + fh_padded - 4) as *mut u32, 0);
            }
            core::ptr::write_unaligned(a as *mut u32, (fh_len as u32).to_be());
            if fh_len != 0 {
                fast_copy_nonoverlapping(fh.as_ptr(), a.add(4), fh_len);
            }
            core::slice::from_raw_parts(p, frame_len)
        };
        self.transport.send_all(slice)?;
        Ok(xid)
    }

    /// Zero-allocation stack-framed sender for `NFSPROC3_LOOKUP` (falls back to heap for long names).
    #[inline]
    pub(crate) fn send_call_lookup(
        &mut self,
        prog: u32,
        vers: u32,
        proc_num: u32,
        dir_fh: &[u8],
        name: &str,
    ) -> Result<u32, NfsError> {
        let hdr_len = 28 + self.auth.len();
        let fh_len = dir_fh.len();
        let fh_padded = (fh_len + 3) & !3;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len();
        let name_padded = (name_len + 3) & !3;
        let args_len = 4 + fh_padded + 4 + name_padded;
        if args_len <= 512 - hdr_len {
            let xid = self.alloc_xid();
            let frame_len = hdr_len + args_len;
            let payload_len = frame_len - 4;
            let mut stack_buf = MaybeUninit::<[u8; 512]>::uninit();
            let slice = unsafe {
                let p = stack_buf.as_mut_ptr() as *mut u8;
                let h =
                    write_call_header_fast(p, payload_len, xid, prog, vers, proc_num, &self.auth);
                let a = p.add(h);
                if fh_padded != 0 {
                    core::ptr::write_unaligned(a.add(4 + fh_padded - 4) as *mut u32, 0);
                }
                core::ptr::write_unaligned(a as *mut u32, (fh_len as u32).to_be());
                if fh_len != 0 {
                    fast_copy_nonoverlapping(dir_fh.as_ptr(), a.add(4), fh_len);
                }
                let n = a.add(4 + fh_padded);
                if name_padded != 0 {
                    core::ptr::write_unaligned(n.add(4 + name_padded - 4) as *mut u32, 0);
                }
                core::ptr::write_unaligned(n as *mut u32, (name_len as u32).to_be());
                if name_len != 0 {
                    fast_copy_nonoverlapping(name_bytes.as_ptr(), n.add(4), name_len);
                }
                core::slice::from_raw_parts(p, frame_len)
            };
            self.transport.send_all(slice)?;
            return Ok(xid);
        }
        let mut args = crate::xdr::XdrEncoder::with_capacity(args_len);
        args.put_opaque(dir_fh);
        args.put_string(name);
        self.send_call(prog, vers, proc_num, args.as_slice())
    }

    /// Zero-allocation stack-framed sender for `NFSPROC3_READDIR` / `NFSPROC3_READDIRPLUS`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn send_call_readdir(
        &mut self,
        prog: u32,
        vers: u32,
        proc_num: u32,
        dir_fh: &[u8],
        cookie: u64,
        cookieverf: &[u8; 8],
        dircount: u32,
        maxcount: Option<u32>,
    ) -> Result<u32, NfsError> {
        let xid = self.alloc_xid();
        let hdr_len = 28 + self.auth.len();
        let fh_len = dir_fh.len();
        let fh_padded = (fh_len + 3) & !3;
        let counts_len = if maxcount.is_some() { 8 } else { 4 };
        let frame_len = hdr_len + 4 + fh_padded + 16 + counts_len;
        let payload_len = frame_len - 4;
        let mut stack_buf = MaybeUninit::<[u8; 512]>::uninit();
        let slice = unsafe {
            let p = stack_buf.as_mut_ptr() as *mut u8;
            let h = write_call_header_fast(p, payload_len, xid, prog, vers, proc_num, &self.auth);
            let a = p.add(h);
            if fh_padded != 0 {
                core::ptr::write_unaligned(a.add(4 + fh_padded - 4) as *mut u32, 0);
            }
            core::ptr::write_unaligned(a as *mut u32, (fh_len as u32).to_be());
            if fh_len != 0 {
                fast_copy_nonoverlapping(dir_fh.as_ptr(), a.add(4), fh_len);
            }
            let tail = a.add(4 + fh_padded);
            core::ptr::write_unaligned(tail as *mut u64, cookie.to_be());
            core::ptr::copy_nonoverlapping(cookieverf.as_ptr(), tail.add(8), 8);
            core::ptr::write_unaligned(tail.add(16) as *mut u32, dircount.to_be());
            if let Some(mc) = maxcount {
                core::ptr::write_unaligned(tail.add(20) as *mut u32, mc.to_be());
            }
            core::slice::from_raw_parts(p, frame_len)
        };
        self.transport.send_all(slice)?;
        Ok(xid)
    }

    /// Multi-fragment RFC 5531 reply reassembly: small multi-fragment replies (`<= 512B`) run
    /// directly in `self.rx_stage` (zero stack probe, zero repeated zeroing), spilling to
    /// `recv_reply_multi_large` only when total exceeds 512B.
    #[inline(never)]
    fn recv_reply_multi(&mut self, first_len: usize) -> Result<(u32, Vec<u8>, usize), NfsError> {
        if first_len == 0 {
            return Err(NfsError::MalformedXdr);
        }
        if first_len > MAX_RPC_RECORD_BYTES {
            return Err(NfsError::FrameTooLarge);
        }
        if first_len > RX_STAGE_CAP {
            return self.recv_reply_multi_large(0, 1, first_len, false);
        }

        self.ensure_rx_stage(first_len);
        unsafe {
            let ptr = self.rx_stage.as_mut_ptr() as *mut u8;
            let dst = core::slice::from_raw_parts_mut(ptr, first_len);
            self.transport.recv_exact(dst)?;
        }
        let mut stage_len = first_len;
        let mut fragments = 1usize;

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
            let new_len = stage_len
                .checked_add(frag_len)
                .ok_or(NfsError::FrameTooLarge)?;
            if new_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            if new_len <= RX_STAGE_CAP {
                if frag_len > 0 {
                    self.ensure_rx_stage(new_len);
                    unsafe {
                        let ptr = self.rx_stage.as_mut_ptr() as *mut u8;
                        let dst = core::slice::from_raw_parts_mut(ptr.add(stage_len), frag_len);
                        self.transport.recv_exact(dst)?;
                    }
                    stage_len = new_len;
                }
                if last {
                    if stage_len < 20 {
                        return Err(NfsError::MalformedXdr);
                    }
                    let ptr = self.rx_stage.as_ptr() as *const u8;
                    let staged = unsafe { core::slice::from_raw_parts(ptr, stage_len) };
                    let (xid, body_offset) = parse_rpc_reply_header(staged)?;
                    let mut out = Vec::<u8>::with_capacity(stage_len);
                    unsafe {
                        fast_copy_nonoverlapping(ptr, out.as_mut_ptr(), stage_len);
                        out.set_len(stage_len);
                    }
                    return Ok((xid, out, body_offset));
                }
            } else {
                return self.recv_reply_multi_large(stage_len, fragments, frag_len, last);
            }
        }
    }

    #[inline(never)]
    fn recv_reply_multi_large(
        &mut self,
        prefix_len: usize,
        mut fragments: usize,
        cur_frag_len: usize,
        cur_last: bool,
    ) -> Result<(u32, Vec<u8>, usize), NfsError> {
        let mut stage = MaybeUninit::<[u8; MULTI_STAGE_CAP]>::uninit();
        let stage_ptr = stage.as_mut_ptr() as *mut u8;
        let mut stage_init = 0usize;
        let first_total = prefix_len + cur_frag_len;
        let mut record: Vec<u8>;

        if first_total <= MULTI_STAGE_CAP {
            unsafe {
                ensure_zeroed_step(stage_ptr, &mut stage_init, first_total, MULTI_STAGE_CAP);
                if prefix_len > 0 {
                    core::ptr::copy_nonoverlapping(
                        self.rx_stage.as_ptr() as *const u8,
                        stage_ptr,
                        prefix_len,
                    );
                }
                if cur_frag_len > 0 {
                    let dst =
                        core::slice::from_raw_parts_mut(stage_ptr.add(prefix_len), cur_frag_len);
                    self.transport.recv_exact(dst)?;
                }
            }
            if cur_last {
                let staged = unsafe { core::slice::from_raw_parts(stage_ptr, first_total) };
                let (xid, body_offset) = parse_rpc_reply_header(staged)?;
                let mut out = Vec::<u8>::with_capacity(first_total);
                unsafe {
                    core::ptr::copy_nonoverlapping(stage_ptr, out.as_mut_ptr(), first_total);
                    out.set_len(first_total);
                }
                return Ok((xid, out, body_offset));
            }
            let mut stage_len = first_total;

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
                let new_len = stage_len
                    .checked_add(frag_len)
                    .ok_or(NfsError::FrameTooLarge)?;
                if new_len > MAX_RPC_RECORD_BYTES {
                    return Err(NfsError::FrameTooLarge);
                }

                if new_len <= MULTI_STAGE_CAP {
                    if frag_len > 0 {
                        unsafe {
                            ensure_zeroed_step(
                                stage_ptr,
                                &mut stage_init,
                                new_len,
                                MULTI_STAGE_CAP,
                            );
                            let dst =
                                core::slice::from_raw_parts_mut(stage_ptr.add(stage_len), frag_len);
                            self.transport.recv_exact(dst)?;
                        }
                        stage_len = new_len;
                    }
                    if last {
                        let staged = unsafe { core::slice::from_raw_parts(stage_ptr, stage_len) };
                        let (xid, body_offset) = parse_rpc_reply_header(staged)?;
                        let mut out = Vec::<u8>::with_capacity(stage_len);
                        unsafe {
                            core::ptr::copy_nonoverlapping(stage_ptr, out.as_mut_ptr(), stage_len);
                            out.set_len(stage_len);
                        }
                        return Ok((xid, out, body_offset));
                    }
                } else {
                    let alloc_cap = if last {
                        new_len
                    } else {
                        new_len.clamp(MULTI_STAGE_CAP * 2, MAX_RPC_RECORD_BYTES)
                    };
                    record = Vec::with_capacity(alloc_cap);
                    unsafe {
                        core::ptr::copy_nonoverlapping(stage_ptr, record.as_mut_ptr(), stage_len);
                        record.set_len(stage_len);
                    }
                    if frag_len <= MULTI_STAGE_CAP {
                        unsafe {
                            ensure_zeroed_step(
                                stage_ptr,
                                &mut stage_init,
                                frag_len,
                                MULTI_STAGE_CAP,
                            );
                            let tmp = core::slice::from_raw_parts_mut(stage_ptr, frag_len);
                            self.transport.recv_exact(tmp)?;
                            core::ptr::copy_nonoverlapping(
                                stage_ptr,
                                record.as_mut_ptr().add(stage_len),
                                frag_len,
                            );
                            record.set_len(new_len);
                        }
                    } else {
                        record.resize(new_len, 0);
                        self.transport.recv_exact(&mut record[stage_len..new_len])?;
                    }
                    if last {
                        let (xid, body_offset) = parse_rpc_reply_header(&record)?;
                        return Ok((xid, record, body_offset));
                    }
                    break;
                }
            }
        } else {
            record = vec![0u8; first_total];
            if prefix_len > 0 {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        self.rx_stage.as_ptr() as *const u8,
                        record.as_mut_ptr(),
                        prefix_len,
                    );
                }
            }
            if cur_frag_len > 0 {
                self.transport
                    .recv_exact(&mut record[prefix_len..first_total])?;
            }
            if cur_last {
                let (xid, body_offset) = parse_rpc_reply_header(&record)?;
                return Ok((xid, record, body_offset));
            }
        }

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
            let old_len = record.len();
            let new_len = old_len
                .checked_add(frag_len)
                .ok_or(NfsError::FrameTooLarge)?;
            if new_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            if frag_len > 0 {
                if frag_len <= MULTI_STAGE_CAP {
                    if record.capacity() < new_len {
                        if last {
                            record.reserve_exact(frag_len);
                        } else {
                            record.reserve(frag_len);
                        }
                    }
                    unsafe {
                        ensure_zeroed_step(stage_ptr, &mut stage_init, frag_len, MULTI_STAGE_CAP);
                        let tmp = core::slice::from_raw_parts_mut(stage_ptr, frag_len);
                        self.transport.recv_exact(tmp)?;
                        fast_copy_nonoverlapping(
                            stage_ptr,
                            record.as_mut_ptr().add(old_len),
                            frag_len,
                        );
                        record.set_len(new_len);
                    }
                } else {
                    record.resize(new_len, 0);
                    self.transport.recv_exact(&mut record[old_len..new_len])?;
                }
            }
            if last {
                break;
            }
        }

        let (xid, body_offset) = parse_rpc_reply_header(&record)?;
        Ok((xid, record, body_offset))
    }

    /// Receive one complete RFC 5531 Record-Marked ONC-RPC reply (reassembling multi-fragment
    /// TCP records if needed) and validate the RPC header.
    ///
    /// Returns `(xid, reply_buf, body_offset)` where `&reply_buf[body_offset..]` is the
    /// procedure-specific XDR reply payload.
    #[inline]
    pub fn recv_reply(&mut self) -> Result<(u32, Vec<u8>, usize), NfsError> {
        let mut rm_bytes = [0u8; 4];
        self.transport.recv_exact(&mut rm_bytes)?;
        let rm = u32::from_be_bytes(rm_bytes);
        let last = (rm & RM_LAST_FRAG) != 0;
        let frag_len = (rm & RM_LEN_MASK) as usize;

        if !last {
            return self.recv_reply_multi(frag_len);
        }
        if frag_len > MAX_RPC_RECORD_BYTES {
            return Err(NfsError::FrameTooLarge);
        }
        if frag_len <= RX_STAGE_CAP {
            // Single `recv_exact` into persistent pre-zeroed `self.rx_stage`:
            // zero `memset` after call #1, zero `malloc` on error replies, and unzeroed
            // `Vec::with_capacity` + L1 copy on valid replies.
            if frag_len > 0 {
                self.ensure_rx_stage(frag_len);
                unsafe {
                    let ptr = self.rx_stage.as_mut_ptr() as *mut u8;
                    let dst = core::slice::from_raw_parts_mut(ptr, frag_len);
                    self.transport.recv_exact(dst)?;
                }
            }
            if frag_len < 20 {
                return Err(NfsError::MalformedXdr);
            }
            let ptr = self.rx_stage.as_ptr() as *const u8;
            let slice = unsafe { core::slice::from_raw_parts(ptr, frag_len) };
            let (xid, body_offset) = parse_rpc_reply_header(slice)?;
            let mut record = Vec::<u8>::with_capacity(frag_len);
            unsafe {
                fast_copy_nonoverlapping(ptr, record.as_mut_ptr(), frag_len);
                record.set_len(frag_len);
            }
            return Ok((xid, record, body_offset));
        }

        self.recv_reply_large_single(frag_len)
    }

    #[inline(never)]
    fn recv_reply_large_single(
        &mut self,
        frag_len: usize,
    ) -> Result<(u32, Vec<u8>, usize), NfsError> {
        // Large single-fragment reply (> 512B): peek 24B header first so error/denied replies
        // avoid allocating a huge buffer.
        let mut hdr = [0u8; 24];
        self.transport.recv_exact(&mut hdr)?;
        let (xid_be, w12, w45) = unsafe {
            let p = hdr.as_ptr();
            (
                (p as *const u32).read_unaligned(),
                (p.add(4) as *const u64).read_unaligned(),
                (p.add(16) as *const u64).read_unaligned(),
            )
        };
        if ((w12 ^ REPLY_ACCEPTED_W12_NE) | w45) == 0 {
            let mut record = vec![0u8; frag_len];
            unsafe {
                core::ptr::copy_nonoverlapping(hdr.as_ptr(), record.as_mut_ptr(), 24);
            }
            self.transport.recv_exact(&mut record[24..])?;
            return Ok((u32::from_be(xid_be), record, 24));
        }

        let (mtype_be, rstat_be, vlen_be, astat_be) = unsafe {
            let p = hdr.as_ptr() as *const u32;
            (
                p.add(1).read_unaligned(),
                p.add(2).read_unaligned(),
                p.add(4).read_unaligned(),
                p.add(5).read_unaligned(),
            )
        };
        let rem = frag_len - 24;
        if mtype_be != RPC_MSG_REPLY.to_be()
            || rstat_be == REPLY_DENIED.to_be()
            || rstat_be != REPLY_ACCEPTED.to_be()
            || (vlen_be == 0 && astat_be != ACCEPT_PROG_MISMATCH.to_be())
        {
            self.discard_exact(rem)?;
            return Err(parse_rpc_reply_header_slow(&hdr).unwrap_err());
        }
        if vlen_be == 0 && astat_be == ACCEPT_PROG_MISMATCH.to_be() {
            let mut lh = [0u8; 8];
            self.transport.recv_exact(&mut lh)?;
            if rem > 8 {
                self.discard_exact(rem - 8)?;
            }
            let low = u32::from_be_bytes([lh[0], lh[1], lh[2], lh[3]]);
            let high = u32::from_be_bytes([lh[4], lh[5], lh[6], lh[7]]);
            return Err(NfsError::RpcProgMismatch { low, high });
        }

        let mut record = vec![0u8; frag_len];
        record[..24].copy_from_slice(&hdr);
        self.transport.recv_exact(&mut record[24..])?;
        let (xid, body_offset) = parse_rpc_reply_header_slow(&record)?;
        Ok((xid, record, body_offset))
    }

    #[inline(never)]
    fn recv_reply_reuse_multi(
        &mut self,
        buf: &mut Vec<u8>,
        first_len: usize,
    ) -> Result<(u32, usize, usize), NfsError> {
        if first_len == 0 {
            return Err(NfsError::MalformedXdr);
        }
        if first_len > MAX_RPC_RECORD_BYTES {
            return Err(NfsError::FrameTooLarge);
        }

        let mut rec_len;
        let mut fragments = 1usize;
        if buf.len() < MULTI_STAGE_CAP && first_len <= MULTI_STAGE_CAP {
            let mut stage = MaybeUninit::<[u8; MULTI_STAGE_CAP]>::uninit();
            let stage_ptr = stage.as_mut_ptr() as *mut u8;
            let mut stage_init = 0usize;
            unsafe {
                ensure_zeroed_step(stage_ptr, &mut stage_init, first_len, MULTI_STAGE_CAP);
                let dst = core::slice::from_raw_parts_mut(stage_ptr, first_len);
                self.transport.recv_exact(dst)?;
            }
            let mut stage_len = first_len;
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
                let new_len = stage_len
                    .checked_add(frag_len)
                    .ok_or(NfsError::FrameTooLarge)?;
                if new_len > MAX_RPC_RECORD_BYTES {
                    return Err(NfsError::FrameTooLarge);
                }
                if new_len <= MULTI_STAGE_CAP {
                    if frag_len > 0 {
                        unsafe {
                            ensure_zeroed_step(
                                stage_ptr,
                                &mut stage_init,
                                new_len,
                                MULTI_STAGE_CAP,
                            );
                            let dst =
                                core::slice::from_raw_parts_mut(stage_ptr.add(stage_len), frag_len);
                            self.transport.recv_exact(dst)?;
                        }
                        stage_len = new_len;
                    }
                    if last {
                        let staged = unsafe { core::slice::from_raw_parts(stage_ptr, stage_len) };
                        let (xid, body_offset) = parse_rpc_reply_header(staged)?;
                        if stage_len > buf.len() {
                            if buf.capacity() < stage_len {
                                *buf = Vec::with_capacity(stage_len);
                            }
                            unsafe {
                                fast_copy_nonoverlapping(stage_ptr, buf.as_mut_ptr(), stage_len);
                                buf.set_len(stage_len);
                            }
                        } else {
                            unsafe {
                                fast_copy_nonoverlapping(stage_ptr, buf.as_mut_ptr(), stage_len);
                            }
                        }
                        return Ok((xid, body_offset, stage_len));
                    }
                } else {
                    let target = if last {
                        new_len
                    } else {
                        new_len.clamp(MULTI_STAGE_CAP * 2, MAX_RPC_RECORD_BYTES)
                    };
                    if target > buf.len() {
                        buf.resize(target, 0);
                    }
                    unsafe {
                        core::ptr::copy_nonoverlapping(stage_ptr, buf.as_mut_ptr(), stage_len);
                    }
                    if frag_len > 0 {
                        self.transport.recv_exact(&mut buf[stage_len..new_len])?;
                    }
                    rec_len = new_len;
                    if last {
                        let (xid, body_offset) = parse_rpc_reply_header(&buf[..rec_len])?;
                        return Ok((xid, body_offset, rec_len));
                    }
                    break;
                }
            }
        } else {
            if first_len > buf.len() {
                if buf.is_empty() && buf.capacity() < first_len {
                    *buf = vec![0u8; first_len];
                } else {
                    buf.resize(first_len, 0);
                }
            }
            self.transport.recv_exact(&mut buf[..first_len])?;
            rec_len = first_len;
        }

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
            let new_len = rec_len
                .checked_add(frag_len)
                .ok_or(NfsError::FrameTooLarge)?;
            if new_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            if new_len > buf.len() {
                let grow = if last {
                    new_len
                } else {
                    new_len
                        .max(buf.len().saturating_mul(2))
                        .min(MAX_RPC_RECORD_BYTES)
                };
                buf.resize(grow, 0);
            }
            if frag_len > 0 {
                self.transport.recv_exact(&mut buf[rec_len..new_len])?;
            }
            rec_len = new_len;
            if last {
                break;
            }
        }

        let (xid, body_offset) = parse_rpc_reply_header(&buf[..rec_len])?;
        Ok((xid, body_offset, rec_len))
    }

    /// Receive a reply and decode its procedure body without heap allocation when the reply
    /// is a single fragment `<= 512` bytes, reusing `self.rx_stage`.
    #[inline]
    pub(crate) fn recv_reply_small<R>(
        &mut self,
        expected_xid: u32,
        decode: impl FnOnce(&[u8]) -> Result<R, NfsError>,
    ) -> Result<R, NfsError> {
        let mut rm_bytes = [0u8; 4];
        self.transport.recv_exact(&mut rm_bytes)?;
        let rm = u32::from_be_bytes(rm_bytes);
        let last = (rm & RM_LAST_FRAG) != 0;
        let frag_len = (rm & RM_LEN_MASK) as usize;

        if last && frag_len <= RX_STAGE_CAP {
            if frag_len > 0 {
                self.ensure_rx_stage(frag_len);
                unsafe {
                    let ptr = self.rx_stage.as_mut_ptr() as *mut u8;
                    let dst = core::slice::from_raw_parts_mut(ptr, frag_len);
                    self.transport.recv_exact(dst)?;
                }
            }
            let slice = unsafe {
                core::slice::from_raw_parts(self.rx_stage.as_ptr() as *const u8, frag_len)
            };
            let (got_xid, off) = parse_rpc_reply_header(slice)?;
            if got_xid != expected_xid {
                return Err(NfsError::XidMismatch {
                    expected: expected_xid,
                    got: got_xid,
                });
            }
            return decode(&slice[off..]);
        }

        let (got_xid, record, off) = if !last {
            self.recv_reply_multi(frag_len)?
        } else {
            if frag_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            let mut record = vec![0u8; frag_len];
            self.transport.recv_exact(&mut record)?;
            let (xid, off) = parse_rpc_reply_header(&record)?;
            (xid, record, off)
        };
        if got_xid != expected_xid {
            return Err(NfsError::XidMismatch {
                expected: expected_xid,
                got: got_xid,
            });
        }
        decode(&record[off..])
    }

    /// Consume and validate one complete ONC-RPC reply from the transport using a caller-provided
    /// scratch slice (reused across multiple drained replies for zero repeated zeroing).
    fn recv_and_discard_one(&mut self, scratch: &mut [u8]) -> Result<(), NfsError> {
        let mut rm_bytes = [0u8; 4];
        self.transport.recv_exact(&mut rm_bytes)?;
        let rm = u32::from_be_bytes(rm_bytes);
        let last = (rm & RM_LAST_FRAG) != 0;
        let frag_len = (rm & RM_LEN_MASK) as usize;

        // Fast path: single-fragment reply with standard 24-byte accepted header.
        if last && (24..=MAX_RPC_RECORD_BYTES).contains(&frag_len) {
            let mut hdr24 = [0u8; 24];
            self.transport.recv_exact(&mut hdr24)?;
            let (w12, w45) = unsafe {
                let p = hdr24.as_ptr();
                (
                    (p.add(4) as *const u64).read_unaligned(),
                    (p.add(16) as *const u64).read_unaligned(),
                )
            };
            if ((w12 ^ REPLY_ACCEPTED_W12_NE) | w45) == 0 {
                let mut rem = frag_len - 24;
                let cap = scratch.len();
                while rem > 0 {
                    let take = rem.min(cap);
                    self.transport.recv_exact(&mut scratch[..take])?;
                    rem -= take;
                }
                return Ok(());
            }
            let mut hdr = MaybeUninit::<[u8; MAX_REPLY_HEADER_BYTES]>::uninit();
            let hdr_ptr = hdr.as_mut_ptr() as *mut u8;
            let mut rem = frag_len - 24;
            let mut hdr_len = 24usize;
            unsafe {
                core::ptr::copy_nonoverlapping(hdr24.as_ptr(), hdr_ptr, 24);
                let more = rem.min(MAX_REPLY_HEADER_BYTES - 24);
                if more > 0 {
                    core::ptr::write_bytes(hdr_ptr.add(24), 0, more);
                    let dst = core::slice::from_raw_parts_mut(hdr_ptr.add(24), more);
                    self.transport.recv_exact(dst)?;
                    hdr_len += more;
                    rem -= more;
                }
            }
            let cap = scratch.len();
            while rem > 0 {
                let take = rem.min(cap);
                self.transport.recv_exact(&mut scratch[..take])?;
                rem -= take;
            }
            let hdr_slice = unsafe { core::slice::from_raw_parts(hdr_ptr, hdr_len) };
            let _ = parse_rpc_reply_header_slow(hdr_slice)?;
            return Ok(());
        }

        let mut hdr = MaybeUninit::<[u8; MAX_REPLY_HEADER_BYTES]>::uninit();
        let hdr_ptr = hdr.as_mut_ptr() as *mut u8;
        let mut hdr_len = 0usize;
        let mut total_len = 0usize;
        let mut fragments = 0usize;
        let mut cur_last = last;
        let mut cur_len = frag_len;
        let cap = scratch.len();

        loop {
            fragments += 1;
            if fragments > MAX_RPC_FRAGMENTS {
                return Err(NfsError::FrameTooLarge);
            }
            if cur_len == 0 && !cur_last {
                return Err(NfsError::MalformedXdr);
            }
            total_len = total_len
                .checked_add(cur_len)
                .ok_or(NfsError::FrameTooLarge)?;
            if total_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }

            let mut rem = cur_len;
            if rem > 0 && hdr_len < MAX_REPLY_HEADER_BYTES {
                let take = rem.min(MAX_REPLY_HEADER_BYTES - hdr_len);
                unsafe {
                    core::ptr::write_bytes(hdr_ptr.add(hdr_len), 0, take);
                    let dst = core::slice::from_raw_parts_mut(hdr_ptr.add(hdr_len), take);
                    self.transport.recv_exact(dst)?;
                }
                hdr_len += take;
                rem -= take;
            }
            while rem > 0 {
                let take = rem.min(cap);
                self.transport.recv_exact(&mut scratch[..take])?;
                rem -= take;
            }
            if cur_last {
                break;
            }
            let mut next_rm = [0u8; 4];
            self.transport.recv_exact(&mut next_rm)?;
            let rm_val = u32::from_be_bytes(next_rm);
            cur_last = (rm_val & RM_LAST_FRAG) != 0;
            cur_len = (rm_val & RM_LEN_MASK) as usize;
        }

        let hdr_slice = unsafe { core::slice::from_raw_parts(hdr_ptr, hdr_len) };
        let _ = parse_rpc_reply_header(hdr_slice)?;
        Ok(())
    }

    /// Drain `count` complete ONC-RPC replies, reusing `reuse_buf` if non-empty or a single
    /// 4 KiB stack scratch buffer across all drained replies.
    #[cold]
    #[inline(never)]
    pub(crate) fn drain_replies(
        &mut self,
        count: usize,
        reuse_buf: Option<&mut [u8]>,
        ignore_complete_rpc_err: bool,
    ) -> Result<(), NfsError> {
        if count == 0 {
            return Ok(());
        }
        let mut stack_scratch = MaybeUninit::<[u8; 4096]>::uninit();
        let scratch: &mut [u8] = match reuse_buf {
            Some(b) if b.len() >= 256 => b,
            _ => {
                let ptr = stack_scratch.as_mut_ptr() as *mut u8;
                unsafe {
                    core::ptr::write_bytes(ptr, 0, 4096);
                    core::slice::from_raw_parts_mut(ptr, 4096)
                }
            }
        };
        for _ in 0..count {
            match self.recv_and_discard_one(scratch) {
                Ok(()) => {}
                Err(e) if ignore_complete_rpc_err => {
                    if !matches!(
                        e,
                        NfsError::RpcAcceptedError(_)
                            | NfsError::RpcProgMismatch { .. }
                            | NfsError::RpcVersionMismatch { .. }
                            | NfsError::RpcAuthError(_)
                    ) {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Finish reading remaining fragments into `buf` after fragment 1 (`first_len`, `last == false`)
    /// has already had its RM header read. Used as fallback from direct-into-`dst` reads.
    pub(crate) fn finish_multi_into_buf(
        &mut self,
        buf: &mut Vec<u8>,
        first_len: usize,
    ) -> Result<(u32, usize, usize), NfsError> {
        self.recv_reply_reuse_multi(buf, first_len)
    }

    /// Discard `n` bytes from the underlying transport, reusing `self.rx_stage` for small discards.
    #[inline]
    pub(crate) fn discard_exact(&mut self, mut n: usize) -> Result<(), NfsError> {
        if n == 0 {
            return Ok(());
        }
        if n <= RX_STAGE_CAP {
            self.ensure_rx_stage(n);
            unsafe {
                let ptr = self.rx_stage.as_mut_ptr() as *mut u8;
                let dst = core::slice::from_raw_parts_mut(ptr, n);
                return self.transport.recv_exact(dst);
            }
        }
        let mut scratch = MaybeUninit::<[u8; 4096]>::uninit();
        let ptr = scratch.as_mut_ptr() as *mut u8;
        let mut init = 0usize;
        while n > 0 {
            let take = n.min(4096);
            unsafe {
                ensure_zeroed_step(ptr, &mut init, take, 4096);
                let dst = core::slice::from_raw_parts_mut(ptr, take);
                self.transport.recv_exact(dst)?;
            }
            n -= take;
        }
        Ok(())
    }

    /// Synchronous RPC call: sends request, waits for matching XID reply, and returns
    /// `(reply_buf, body_offset)`.
    #[inline]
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
#[inline(always)]
pub fn parse_rpc_reply_header(record: &[u8]) -> Result<(u32, usize), NfsError> {
    if record.len() >= 24 {
        // SAFETY: `record.len() >= 24`.
        let (xid_be, w12, w45) = unsafe {
            let p = record.as_ptr();
            (
                (p as *const u32).read_unaligned(),
                (p.add(4) as *const u64).read_unaligned(),
                (p.add(16) as *const u64).read_unaligned(),
            )
        };
        if ((w12 ^ REPLY_ACCEPTED_W12_NE) | w45) == 0 {
            return Ok((u32::from_be(xid_be), 24));
        }
    }
    parse_rpc_reply_header_slow(record)
}

#[inline(never)]
fn parse_rpc_reply_header_slow(record: &[u8]) -> Result<(u32, usize), NfsError> {
    let len = record.len();
    if len < 20 {
        return Err(NfsError::MalformedXdr);
    }
    let p = record.as_ptr();
    // SAFETY: `len >= 20`, so offsets 0, 4, 8, 12, 16 are within bounds.
    let (mtype_be, reply_stat_be, w4_be) = unsafe {
        let wp = p as *const u32;
        (
            wp.add(1).read_unaligned(),
            wp.add(2).read_unaligned(),
            wp.add(4).read_unaligned(),
        )
    };
    if mtype_be != RPC_MSG_REPLY.to_be() {
        return Err(NfsError::MalformedXdr);
    }
    if reply_stat_be == REPLY_ACCEPTED.to_be() {
        let verf_len = u32::from_be(w4_be) as usize;
        if verf_len > 400 {
            return Err(NfsError::MalformedXdr);
        }
        let astat_off = 20 + ((verf_len + 3) & !3);
        if astat_off + 4 > len {
            return Err(NfsError::MalformedXdr);
        }
        // SAFETY: `astat_off + 4 <= len`.
        let accept_stat_be = unsafe { (p.add(astat_off) as *const u32).read_unaligned() };
        if accept_stat_be == ACCEPT_SUCCESS.to_be() {
            let xid = unsafe { u32::from_be((p as *const u32).read_unaligned()) };
            return Ok((xid, astat_off + 4));
        }
        let accept_stat = u32::from_be(accept_stat_be);
        match accept_stat {
            ACCEPT_PROG_MISMATCH => {
                if astat_off + 12 > len {
                    return Err(NfsError::MalformedXdr);
                }
                // SAFETY: `astat_off + 12 <= len`.
                let (low, high) = unsafe {
                    (
                        u32::from_be((p.add(astat_off + 4) as *const u32).read_unaligned()),
                        u32::from_be((p.add(astat_off + 8) as *const u32).read_unaligned()),
                    )
                };
                Err(NfsError::RpcProgMismatch { low, high })
            }
            ACCEPT_PROG_UNAVAIL | ACCEPT_PROC_UNAVAIL | ACCEPT_GARBAGE_ARGS | ACCEPT_SYSTEM_ERR => {
                Err(NfsError::RpcAcceptedError(accept_stat))
            }
            other => Err(NfsError::RpcAcceptedError(other)),
        }
    } else if reply_stat_be == REPLY_DENIED.to_be() {
        let w3_be = unsafe { (p.add(12) as *const u32).read_unaligned() };
        if w3_be == REJECT_RPC_MISMATCH.to_be() {
            if len < 24 {
                return Err(NfsError::MalformedXdr);
            }
            let high = unsafe { u32::from_be((p.add(20) as *const u32).read_unaligned()) };
            Err(NfsError::RpcVersionMismatch {
                low: u32::from_be(w4_be),
                high,
            })
        } else if w3_be == REJECT_AUTH_ERROR.to_be() {
            Err(NfsError::RpcAuthError(u32::from_be(w4_be)))
        } else {
            Err(NfsError::MalformedXdr)
        }
    } else {
        Err(NfsError::MalformedXdr)
    }
}

/// Wrap a raw ONC-RPC reply payload into a single-fragment RFC 5531 Record-Marked frame
/// (handy for tests and mock servers).
#[inline]
pub fn encode_record_marked(payload: &[u8]) -> Vec<u8> {
    let len = payload.len();
    let total = 4 + len;
    let mut out = Vec::<u8>::with_capacity(total);
    let rm = RM_LAST_FRAG | (len as u32);
    // SAFETY: `out` has capacity `total`; all `total` bytes are initialized before `set_len`.
    unsafe {
        let p = out.as_mut_ptr();
        core::ptr::write_unaligned(p as *mut u32, rm.to_be());
        if len != 0 {
            fast_copy_nonoverlapping(payload.as_ptr(), p.add(4), len);
        }
        out.set_len(total);
    }
    out
}
