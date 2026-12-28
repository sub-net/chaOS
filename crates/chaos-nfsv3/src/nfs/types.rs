//! RFC 1813 NFSv3 wire constants, types, XDR decoders, and shared RPC record-marking helpers.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::rpc::{
    MAX_RPC_RECORD_BYTES, RM_LAST_FRAG, RM_LEN_MASK, RpcClient, RpcTransport, ensure_zeroed_step,
    parse_rpc_reply_header,
};
use crate::xdr::{MAX_XDR_OPAQUE_LEN, NFS3_FHSIZE, XdrDecoder};
use crate::{FileHandle, NfsError};

pub const NFS_PROG: u32 = 100_003;
pub const NFS_VERS_3: u32 = 3;
pub const NFS_PORT: u16 = 2049;

pub const NFSPROC3_NULL: u32 = 0;
pub const NFSPROC3_GETATTR: u32 = 1;
pub const NFSPROC3_LOOKUP: u32 = 3;
pub const NFSPROC3_READLINK: u32 = 5;
pub const NFSPROC3_READ: u32 = 6;
pub const NFSPROC3_READDIR: u32 = 16;
pub const NFSPROC3_READDIRPLUS: u32 = 17;
pub const NFSPROC3_FSINFO: u32 = 19;

pub(super) const FATTR3_BYTES: usize = 84;

/// Big-endian `(RPC_MSG_REPLY = 1, REPLY_ACCEPTED = 0)` packed as native `u64`.
pub(super) const REPLY_ACCEPTED_W12_NE: u64 = u64::from_ne_bytes([0, 0, 0, 1, 0, 0, 0, 0]);

/// RFC 1813 `nfsstat3` status codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NfsStatus {
    Ok,
    Perm,
    NoEnt,
    Io,
    NxIo,
    Acces,
    Exist,
    XDev,
    NoDev,
    NotDir,
    IsDir,
    Inval,
    FBig,
    NoSpc,
    ROfs,
    MLink,
    NameTooLong,
    NotEmpty,
    DQuot,
    Stale,
    Remote,
    BadHandle,
    NotSync,
    BadCookie,
    NotSupp,
    TooSmall,
    ServerFault,
    BadType,
    Jukebox,
    Other(u32),
}

impl From<u32> for NfsStatus {
    #[inline]
    fn from(code: u32) -> Self {
        match code {
            0 => Self::Ok,
            1 => Self::Perm,
            2 => Self::NoEnt,
            5 => Self::Io,
            6 => Self::NxIo,
            13 => Self::Acces,
            17 => Self::Exist,
            18 => Self::XDev,
            19 => Self::NoDev,
            20 => Self::NotDir,
            21 => Self::IsDir,
            22 => Self::Inval,
            27 => Self::FBig,
            28 => Self::NoSpc,
            30 => Self::ROfs,
            31 => Self::MLink,
            63 => Self::NameTooLong,
            66 => Self::NotEmpty,
            69 => Self::DQuot,
            70 => Self::Stale,
            71 => Self::Remote,
            10_001 => Self::BadHandle,
            10_002 => Self::NotSync,
            10_003 => Self::BadCookie,
            10_004 => Self::NotSupp,
            10_005 => Self::TooSmall,
            10_006 => Self::ServerFault,
            10_007 => Self::BadType,
            10_008 => Self::Jukebox,
            other => Self::Other(other),
        }
    }
}

/// RFC 1813 `ftype3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    Reg,
    Dir,
    Blk,
    Chr,
    Lnk,
    Sock,
    Fifo,
    Unknown(u32),
}

impl From<u32> for FileType {
    #[inline]
    fn from(v: u32) -> Self {
        match v {
            1 => Self::Reg,
            2 => Self::Dir,
            3 => Self::Blk,
            4 => Self::Chr,
            5 => Self::Lnk,
            6 => Self::Sock,
            7 => Self::Fifo,
            other => Self::Unknown(other),
        }
    }
}

/// RFC 1813 `nfstime3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NfsTime {
    pub seconds: u32,
    pub nseconds: u32,
}

/// RFC 1813 `fattr3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileAttr {
    pub ftype: FileType,
    pub mode: u32,
    pub nlink: u32,
    pub uid: u32,
    pub gid: u32,
    pub size: u64,
    pub used: u64,
    pub rdev_major: u32,
    pub rdev_minor: u32,
    pub fsid: u64,
    pub fileid: u64,
    pub atime: NfsTime,
    pub mtime: NfsTime,
    pub ctime: NfsTime,
}

/// Result of `NFSPROC3_LOOKUP`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupResult {
    pub fh: FileHandle,
    pub attr: Option<FileAttr>,
    pub dir_attr: Option<FileAttr>,
}

/// Result of a single `NFSPROC3_READ` RPC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadResult {
    pub attr: Option<FileAttr>,
    pub eof: bool,
    pub data: Vec<u8>,
}

/// One entry returned by `NFSPROC3_READDIR`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirEntry {
    pub fileid: u64,
    pub name: String,
    pub cookie: u64,
}

/// One entry returned by `NFSPROC3_READDIRPLUS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirEntryPlus {
    pub fileid: u64,
    pub name: String,
    pub cookie: u64,
    pub attr: Option<FileAttr>,
    pub fh: Option<FileHandle>,
}

/// Result of `NFSPROC3_FSINFO`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsInfo {
    pub rtmax: u32,
    pub rtpref: u32,
    pub rtmult: u32,
    pub wtmax: u32,
    pub wtpref: u32,
    pub wtmult: u32,
    pub dtpref: u32,
    pub maxfilesize: u64,
    pub time_delta: NfsTime,
    pub properties: u32,
}

#[inline(always)]
pub(super) unsafe fn read_be_u32(p: *const u8, off: usize) -> u32 {
    unsafe { u32::from_be((p.add(off) as *const u32).read_unaligned()) }
}

#[inline(always)]
pub(super) unsafe fn read_be_u64(p: *const u8, off: usize) -> u64 {
    unsafe { u64::from_be((p.add(off) as *const u64).read_unaligned()) }
}

#[inline]
pub(super) fn decode_fattr3_bytes(raw: &[u8]) -> FileAttr {
    debug_assert!(raw.len() >= FATTR3_BYTES);
    let p = raw.as_ptr();
    // SAFETY: `raw.len() >= 84`.
    unsafe {
        FileAttr {
            ftype: FileType::from(read_be_u32(p, 0)),
            mode: read_be_u32(p, 4),
            nlink: read_be_u32(p, 8),
            uid: read_be_u32(p, 12),
            gid: read_be_u32(p, 16),
            size: read_be_u64(p, 20),
            used: read_be_u64(p, 28),
            rdev_major: read_be_u32(p, 36),
            rdev_minor: read_be_u32(p, 40),
            fsid: read_be_u64(p, 44),
            fileid: read_be_u64(p, 52),
            atime: NfsTime {
                seconds: read_be_u32(p, 60),
                nseconds: read_be_u32(p, 64),
            },
            mtime: NfsTime {
                seconds: read_be_u32(p, 68),
                nseconds: read_be_u32(p, 72),
            },
            ctime: NfsTime {
                seconds: read_be_u32(p, 76),
                nseconds: read_be_u32(p, 80),
            },
        }
    }
}

#[inline]
pub(crate) fn decode_fattr3(dec: &mut XdrDecoder<'_>) -> Result<FileAttr, NfsError> {
    let raw = dec.take_raw(FATTR3_BYTES)?;
    Ok(decode_fattr3_bytes(raw))
}

#[inline]
pub(super) fn decode_post_op_attr(dec: &mut XdrDecoder<'_>) -> Result<Option<FileAttr>, NfsError> {
    if dec.get_bool()? {
        Ok(Some(decode_fattr3(dec)?))
    } else {
        Ok(None)
    }
}

/// Validate and skip `post_op_attr` without byte-swapping or constructing `FileAttr`.
#[inline]
pub(super) fn skip_post_op_attr(dec: &mut XdrDecoder<'_>) -> Result<(), NfsError> {
    if dec.get_bool()? {
        dec.skip_raw(FATTR3_BYTES)?;
    }
    Ok(())
}

#[inline]
pub(super) fn decode_post_op_fh(
    dec: &mut XdrDecoder<'_>,
) -> Result<Option<FileHandle>, NfsError> {
    if dec.get_bool()? {
        let bytes = dec.get_opaque_slice(NFS3_FHSIZE)?;
        Ok(Some(FileHandle::from_slice(bytes)?))
    } else {
        Ok(None)
    }
}

#[inline]
pub(super) fn decode_read_reply<'a>(
    dec: &mut XdrDecoder<'a>,
) -> Result<(Option<FileAttr>, bool, &'a [u8]), NfsError> {
    let status_raw = dec.get_u32()?;
    let attr = decode_post_op_attr(dec)?;
    if status_raw != 0 {
        return Err(NfsError::Nfs(NfsStatus::from(status_raw)));
    }
    let count = dec.get_u32()? as usize;
    let eof = dec.get_bool()?;
    let opaque = dec.get_opaque_slice(MAX_XDR_OPAQUE_LEN)?;
    let actual_len = opaque.len().min(count);
    Ok((attr, eof, &opaque[..actual_len]))
}

#[inline]
pub(super) fn decode_read_reply_no_attr<'a>(
    dec: &mut XdrDecoder<'a>,
) -> Result<(bool, &'a [u8]), NfsError> {
    let status_raw = dec.get_u32()?;
    skip_post_op_attr(dec)?;
    if status_raw != 0 {
        return Err(NfsError::Nfs(NfsStatus::from(status_raw)));
    }
    let count = dec.get_u32()? as usize;
    let eof = dec.get_bool()?;
    let opaque = dec.get_opaque_slice(MAX_XDR_OPAQUE_LEN)?;
    let actual_len = opaque.len().min(count);
    Ok((eof, &opaque[..actual_len]))
}

#[inline(always)]
pub(super) fn decode_read_reply_range_no_attr(
    buf: &[u8],
    body_off: usize,
) -> Result<(bool, usize, usize), NfsError> {
    let rem = buf.len() - body_off;
    if rem >= 20 {
        let p = unsafe { buf.as_ptr().add(body_off) };
        let (status_be, has_attr_be) = unsafe {
            let wp = p as *const u32;
            (wp.read_unaligned(), wp.add(1).read_unaligned())
        };
        if status_be == 0 && (has_attr_be == 0 || (has_attr_be == 1u32.to_be() && rem >= 104)) {
            let hdr_len = if has_attr_be == 0 { 20 } else { 104 };
            let (count, eof_u32, opaque_len) = unsafe {
                (
                    read_be_u32(p, hdr_len - 12) as usize,
                    read_be_u32(p, hdr_len - 8),
                    read_be_u32(p, hdr_len - 4) as usize,
                )
            };
            if eof_u32 <= 1 && opaque_len <= MAX_XDR_OPAQUE_LEN {
                let padded = (opaque_len + 3) & !3;
                if hdr_len + padded <= rem {
                    return Ok((eof_u32 != 0, body_off + hdr_len, opaque_len.min(count)));
                }
            }
        }
    }
    decode_read_reply_range_no_attr_slow(buf, body_off)
}

#[cold]
#[inline(never)]
fn decode_read_reply_range_no_attr_slow(
    buf: &[u8],
    body_off: usize,
) -> Result<(bool, usize, usize), NfsError> {
    let mut dec = XdrDecoder::new(&buf[body_off..]);
    let status_raw = dec.get_u32()?;
    skip_post_op_attr(&mut dec)?;
    if status_raw != 0 {
        return Err(NfsError::Nfs(NfsStatus::from(status_raw)));
    }
    let count = dec.get_u32()? as usize;
    let eof = dec.get_bool()?;
    let opaque_len = dec.get_u32()? as usize;
    if opaque_len > MAX_XDR_OPAQUE_LEN {
        return Err(NfsError::MalformedXdr);
    }
    let data_start = body_off + dec.position();
    let _ = dec.get_fixed_opaque(opaque_len)?;
    let actual_len = opaque_len.min(count);
    Ok((eof, data_start, actual_len))
}

#[inline]
pub(super) fn is_complete_record_rpc_error(err: &NfsError) -> bool {
    matches!(
        err,
        NfsError::RpcAcceptedError(_)
            | NfsError::RpcProgMismatch { .. }
            | NfsError::RpcVersionMismatch { .. }
            | NfsError::RpcAuthError(_)
    )
}

/// Read the 4-byte ONC-RPC TCP record-marking header, returning `(is_last_fragment, frag_len)`.
#[inline(always)]
pub(super) fn read_rm_header<T: RpcTransport>(
    rpc: &mut RpcClient<T>,
) -> Result<(bool, usize), NfsError> {
    let mut rm_bytes = [0u8; 4];
    rpc.transport_mut().recv_exact(&mut rm_bytes)?;
    let rm = u32::from_be_bytes(rm_bytes);
    Ok(((rm & RM_LAST_FRAG) != 0, (rm & RM_LEN_MASK) as usize))
}

/// Discard `remaining` trailing record bytes (fast 4B stack read for XDR padding).
#[inline(always)]
pub(super) fn discard_tail_bytes<T: RpcTransport>(
    rpc: &mut RpcClient<T>,
    remaining: usize,
) -> Result<(), NfsError> {
    if remaining == 0 {
        return Ok(());
    }
    if remaining <= 4 {
        let mut pad = [0u8; 4];
        rpc.transport_mut()
            .recv_exact(unsafe { pad.get_unchecked_mut(..remaining) })
    } else {
        rpc.discard_exact(remaining)
    }
}

/// Fast-path validation of the first 32 bytes of an accepted `NFSPROC3_READ` RPC reply header
/// (`AUTH_NONE` verifier, `NFS3_OK` status, valid `has_attr` boolean).
///
/// # Safety
/// `hdr_ptr` must point to at least 32 initialized bytes of the reply prefix.
#[inline(always)]
pub(super) unsafe fn parse_fast_read_prefix(
    hdr_ptr: *const u8,
    min_frag_len_for_attr: Option<usize>,
) -> Option<(u32, bool)> {
    let (xid_be, w12, w45, status_be, has_attr_be) = unsafe {
        (
            (hdr_ptr as *const u32).read_unaligned(),
            (hdr_ptr.add(4) as *const u64).read_unaligned(),
            (hdr_ptr.add(16) as *const u64).read_unaligned(),
            (hdr_ptr.add(24) as *const u32).read_unaligned(),
            (hdr_ptr.add(28) as *const u32).read_unaligned(),
        )
    };
    if ((w12 ^ REPLY_ACCEPTED_W12_NE) | w45) != 0 || status_be != 0 {
        return None;
    }
    if has_attr_be == 0 {
        Some((u32::from_be(xid_be), false))
    } else if has_attr_be == 1u32.to_be() && min_frag_len_for_attr.is_none_or(|len| len >= 128) {
        Some((u32::from_be(xid_be), true))
    } else {
        None
    }
}

/// Receive a single-fragment RPC reply into an uninitialized stack staging buffer (`frag_len <= stack_cap`)
/// and parse its ONC-RPC reply header, returning `(xid, body_off, record_slice)`.
///
/// # Safety
/// `stack_rx_ptr` must be valid for `stack_cap` bytes and `frag_len <= stack_cap`.
#[inline(always)]
pub(super) unsafe fn recv_stack_reply_record<'a, T: RpcTransport>(
    rpc: &mut RpcClient<T>,
    stack_rx_ptr: *mut u8,
    stack_rx_init: &mut usize,
    stack_cap: usize,
    frag_len: usize,
) -> Result<(u32, usize, &'a [u8]), NfsError> {
    let rec_slice = unsafe {
        if frag_len > 0 {
            ensure_zeroed_step(stack_rx_ptr, stack_rx_init, frag_len, stack_cap);
            let dst = core::slice::from_raw_parts_mut(stack_rx_ptr, frag_len);
            rpc.transport_mut().recv_exact(dst)?;
        }
        core::slice::from_raw_parts(stack_rx_ptr, frag_len)
    };
    let (xid, body_off) = parse_rpc_reply_header(rec_slice)?;
    Ok((xid, body_off, rec_slice))
}

/// Receive a multi-fragment or heap-sized single-fragment RPC reply into `rx_buf` and parse its
/// ONC-RPC reply header, returning `(xid, body_off, rec_len)`.
#[inline]
pub(super) fn recv_heap_reply_record<T: RpcTransport>(
    rpc: &mut RpcClient<T>,
    rx_buf: &mut Vec<u8>,
    last: bool,
    frag_len: usize,
) -> Result<(u32, usize, usize), NfsError> {
    if !last {
        rpc.finish_multi_into_buf(rx_buf, frag_len)
    } else {
        if frag_len > MAX_RPC_RECORD_BYTES {
            return Err(NfsError::FrameTooLarge);
        }
        if frag_len > rx_buf.len() {
            if rx_buf.is_empty() && rx_buf.capacity() < frag_len {
                *rx_buf = vec![0u8; frag_len];
            } else {
                rx_buf.resize(frag_len, 0);
            }
        }
        if frag_len > 0 {
            rpc.transport_mut().recv_exact(&mut rx_buf[..frag_len])?;
        }
        let (xid, body_off) = parse_rpc_reply_header(&rx_buf[..frag_len])?;
        Ok((xid, body_off, frag_len))
    }
}
