//! RFC 1813 NFSv3 (`program = 100003`, `version = 3`) client with pipelined streaming reads.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::rpc::{
    MAX_RPC_FRAGMENTS, MAX_RPC_RECORD_BYTES, RM_LAST_FRAG, RM_LEN_MASK, ReadFrameTemplate, RpcAuth,
    RpcClient, RpcTransport, ensure_zeroed_step, parse_rpc_reply_header,
};
use crate::xdr::{MAX_XDR_OPAQUE_LEN, NFS3_FHSIZE, XdrDecoder, fast_copy_nonoverlapping};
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

const MAX_SYMLINK_DEPTH: usize = 8;
const MAX_READDIR_PAGES: usize = 16_384;
const DEFAULT_READDIR_COUNT: u32 = 32 * 1024;
const DEFAULT_READDIRPLUS_DIRCOUNT: u32 = 8 * 1024;
const DEFAULT_READDIRPLUS_MAXCOUNT: u32 = 64 * 1024;
const FATTR3_BYTES: usize = 84;

/// On-stack full-reply staging capacity for `stream_file_pipelined` (fits an 8 KiB READ chunk +
/// 128B attr + verifier in a single `recv_exact` call with zero heap allocation in-order).
const STREAM_STACK_CAP: usize = 8704;

/// On-stack RX staging capacity for `paginate_dir`.
const DIR_STACK_CAP: usize = 4096;

/// Big-endian `(RPC_MSG_REPLY = 1, REPLY_ACCEPTED = 0)` packed as native `u64`.
const REPLY_ACCEPTED_W12_NE: u64 = u64::from_ne_bytes([0, 0, 0, 1, 0, 0, 0, 0]);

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
unsafe fn read_be_u32(p: *const u8, off: usize) -> u32 {
    unsafe { u32::from_be((p.add(off) as *const u32).read_unaligned()) }
}

#[inline(always)]
unsafe fn read_be_u64(p: *const u8, off: usize) -> u64 {
    unsafe { u64::from_be((p.add(off) as *const u64).read_unaligned()) }
}

#[inline]
fn decode_fattr3_bytes(raw: &[u8]) -> FileAttr {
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
fn decode_post_op_attr(dec: &mut XdrDecoder<'_>) -> Result<Option<FileAttr>, NfsError> {
    if dec.get_bool()? {
        Ok(Some(decode_fattr3(dec)?))
    } else {
        Ok(None)
    }
}

/// Validate and skip `post_op_attr` without byte-swapping or constructing `FileAttr`.
#[inline]
fn skip_post_op_attr(dec: &mut XdrDecoder<'_>) -> Result<(), NfsError> {
    if dec.get_bool()? {
        dec.skip_raw(FATTR3_BYTES)?;
    }
    Ok(())
}

#[inline]
fn decode_post_op_fh(dec: &mut XdrDecoder<'_>) -> Result<Option<FileHandle>, NfsError> {
    if dec.get_bool()? {
        let bytes = dec.get_opaque_slice(NFS3_FHSIZE)?;
        Ok(Some(FileHandle::from_slice(bytes)?))
    } else {
        Ok(None)
    }
}

#[inline]
fn decode_read_reply<'a>(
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
fn decode_read_reply_no_attr<'a>(dec: &mut XdrDecoder<'a>) -> Result<(bool, &'a [u8]), NfsError> {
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
fn decode_read_reply_range_no_attr(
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
fn is_complete_record_rpc_error(err: &NfsError) -> bool {
    matches!(
        err,
        NfsError::RpcAcceptedError(_)
            | NfsError::RpcProgMismatch { .. }
            | NfsError::RpcVersionMismatch { .. }
            | NfsError::RpcAuthError(_)
    )
}

/// Compact 4-slot inline stack for short-read retries (64B on stack, zero entry zeroing,
/// cold `Vec` spill only if > 4 concurrent retries).
struct SmallRetryStack<T: Copy> {
    inline: [MaybeUninit<T>; 4],
    inline_len: usize,
    spill: Vec<T>,
}

impl<T: Copy> SmallRetryStack<T> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            inline: [const { MaybeUninit::uninit() }; 4],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.spill.is_empty()
    }

    #[inline(always)]
    fn push(&mut self, v: T) {
        if self.inline_len < 4 {
            self.inline[self.inline_len].write(v);
            self.inline_len += 1;
        } else {
            self.push_cold(v);
        }
    }

    #[cold]
    #[inline(never)]
    fn push_cold(&mut self, v: T) {
        self.spill.push(v);
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        if !self.spill.is_empty() {
            return self.spill.pop();
        }
        if self.inline_len > 0 {
            self.inline_len -= 1;
            // SAFETY: `0..inline_len` slots were initialized by `push`.
            return Some(unsafe { self.inline[self.inline_len].assume_init() });
        }
        None
    }
}

/// Inline small stack for `lookup_path` parent directory handles (up to 8 entries on stack).
struct SmallFhStack {
    inline: [MaybeUninit<FileHandle>; 8],
    inline_len: usize,
    spill: Vec<FileHandle>,
}

impl SmallFhStack {
    #[inline(always)]
    fn new() -> Self {
        Self {
            inline: [const { MaybeUninit::uninit() }; 8],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline(always)]
    fn push(&mut self, fh: FileHandle) {
        if self.inline_len < 8 {
            self.inline[self.inline_len].write(fh);
            self.inline_len += 1;
        } else {
            self.spill.push(fh);
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<FileHandle> {
        if !self.spill.is_empty() {
            return self.spill.pop();
        }
        if self.inline_len > 0 {
            self.inline_len -= 1;
            // SAFETY: `0..inline_len` elements are initialized.
            return Some(unsafe { self.inline[self.inline_len].assume_init_read() });
        }
        None
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.spill.clear();
        while self.inline_len > 0 {
            self.inline_len -= 1;
            unsafe {
                self.inline[self.inline_len].assume_init_drop();
            }
        }
    }
}

impl Drop for SmallFhStack {
    fn drop(&mut self) {
        while self.inline_len > 0 {
            self.inline_len -= 1;
            unsafe {
                self.inline[self.inline_len].assume_init_drop();
            }
        }
    }
}

/// Direct-mapped 16-slot stack map for in-flight pipelined RPC XIDs (`pipeline_depth <= 16`).
/// Indexed by `xid & 15` for O(1) insert and O(1) remove on both in-order and out-of-order
/// replies, with zero heap allocations and zero entry zeroing (`MaybeUninit`).
struct InFlightMap<V: Copy> {
    xids: [MaybeUninit<u32>; 16],
    vals: [MaybeUninit<V>; 16],
    occupied: u16,
    len: u8,
}

impl<V: Copy> InFlightMap<V> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            xids: [const { MaybeUninit::uninit() }; 16],
            vals: [const { MaybeUninit::uninit() }; 16],
            occupied: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.occupied = 0;
        self.len = 0;
    }

    #[inline(always)]
    fn insert(&mut self, xid: u32, val: V) {
        debug_assert!((self.len as usize) < 16);
        let h = (xid as usize) & 15;
        let slot = if (self.occupied & (1u16 << h)) == 0 {
            h
        } else {
            (!self.occupied).trailing_zeros() as usize
        };
        self.xids[slot].write(xid);
        self.vals[slot].write(val);
        self.occupied |= 1u16 << slot;
        self.len += 1;
    }

    #[inline(always)]
    fn remove(&mut self, xid: u32) -> Option<V> {
        let h = (xid as usize) & 15;
        let bit = 1u16 << h;
        if (self.occupied & bit) != 0 && unsafe { self.xids[h].assume_init() } == xid {
            self.occupied &= !bit;
            self.len -= 1;
            return Some(unsafe { self.vals[h].assume_init() });
        }
        self.remove_scan(xid)
    }

    #[cold]
    #[inline(never)]
    fn remove_scan(&mut self, xid: u32) -> Option<V> {
        let mut mask = self.occupied;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            if unsafe { self.xids[i].assume_init() } == xid {
                self.occupied &= !(1u16 << i);
                self.len -= 1;
                return Some(unsafe { self.vals[i].assume_init() });
            }
            mask &= mask - 1;
        }
        None
    }
}

struct CompletedChunk {
    off: u64,
    buf: Vec<u8>,
    data_start: usize,
    data_len: usize,
    eof: bool,
    req_len: u32,
}

#[inline]
fn insert_completed(completed: &mut VecDeque<CompletedChunk>, item: CompletedChunk) {
    if completed.is_empty() || completed.back().unwrap().off < item.off {
        completed.push_back(item);
    } else if completed.front().unwrap().off > item.off {
        completed.push_front(item);
    } else {
        let pos = completed.partition_point(|e| e.off < item.off);
        if pos < completed.len() && completed[pos].off == item.off {
            completed[pos] = item;
        } else {
            completed.insert(pos, item);
        }
    }
}

/// Inline 16-slot recycled `Vec<u8>` pool (`MaybeUninit` — zero entry zeroing, single-branch drop
/// when empty).
struct FreeBufPool {
    slots: [MaybeUninit<Vec<u8>>; 16],
    len: usize,
}

impl FreeBufPool {
    #[inline(always)]
    fn new() -> Self {
        Self {
            slots: [const { MaybeUninit::uninit() }; 16],
            len: 0,
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> Vec<u8> {
        if self.len > 0 {
            self.len -= 1;
            // SAFETY: `0..len` slots are initialized.
            unsafe { self.slots[self.len].assume_init_read() }
        } else {
            Vec::new()
        }
    }

    #[inline(always)]
    fn push(&mut self, buf: Vec<u8>) {
        if self.len < 16 {
            self.slots[self.len].write(buf);
            self.len += 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn drop_nonempty(&mut self) {
        while self.len > 0 {
            self.len -= 1;
            unsafe {
                self.slots[self.len].assume_init_drop();
            }
        }
    }
}

impl Drop for FreeBufPool {
    #[inline(always)]
    fn drop(&mut self) {
        if self.len != 0 {
            self.drop_nonempty();
        }
    }
}

/// Stateful RFC 1813 NFSv3 client running over a single ONC-RPC TCP connection.
pub struct NfsClient<T: RpcTransport> {
    rpc: RpcClient<T>,
}

impl<T: RpcTransport> NfsClient<T> {
    #[inline(always)]
    pub fn new(transport: T, initial_xid: u32, auth: RpcAuth) -> Self {
        Self {
            rpc: RpcClient::new(transport, initial_xid, auth),
        }
    }

    #[inline(always)]
    pub fn into_transport(self) -> T {
        self.rpc.into_transport()
    }

    #[inline(always)]
    pub fn transport_mut(&mut self) -> &mut T {
        self.rpc.transport_mut()
    }

    /// `NFSPROC3_NULL (0)` — round-trip connectivity check.
    pub fn null(&mut self) -> Result<(), NfsError> {
        let xid = self
            .rpc
            .send_call(NFS_PROG, NFS_VERS_3, NFSPROC3_NULL, &[])?;
        self.rpc.recv_reply_small(xid, |_| Ok(()))
    }

    /// `NFSPROC3_GETATTR (1)` — retrieve attributes (size, type, timestamps) for `fh`.
    pub fn getattr(&mut self, fh: &FileHandle) -> Result<FileAttr, NfsError> {
        let xid = self
            .rpc
            .send_call_fh(NFS_PROG, NFS_VERS_3, NFSPROC3_GETATTR, fh.as_slice())?;
        self.rpc.recv_reply_small(xid, |body| {
            let mut dec = XdrDecoder::new(body);
            let status_raw = dec.get_u32()?;
            if status_raw != 0 {
                return Err(NfsError::Nfs(NfsStatus::from(status_raw)));
            }
            decode_fattr3(&mut dec)
        })
    }

    /// `NFSPROC3_FSINFO (19)` — retrieve server transfer limits (`rtmax`, `rtpref`, `maxfilesize`).
    pub fn fsinfo(&mut self, root_fh: &FileHandle) -> Result<FsInfo, NfsError> {
        let xid =
            self.rpc
                .send_call_fh(NFS_PROG, NFS_VERS_3, NFSPROC3_FSINFO, root_fh.as_slice())?;
        self.rpc.recv_reply_small(xid, |body| {
            let mut dec = XdrDecoder::new(body);
            let status_raw = dec.get_u32()?;
            skip_post_op_attr(&mut dec)?;
            if status_raw != 0 {
                return Err(NfsError::Nfs(NfsStatus::from(status_raw)));
            }
            let raw = dec.take_raw(48)?;
            let p = raw.as_ptr();
            // SAFETY: `raw.len() == 48`.
            Ok(unsafe {
                FsInfo {
                    rtmax: read_be_u32(p, 0),
                    rtpref: read_be_u32(p, 4),
                    rtmult: read_be_u32(p, 8),
                    wtmax: read_be_u32(p, 12),
                    wtpref: read_be_u32(p, 16),
                    wtmult: read_be_u32(p, 20),
                    dtpref: read_be_u32(p, 24),
                    maxfilesize: read_be_u64(p, 28),
                    time_delta: NfsTime {
                        seconds: read_be_u32(p, 36),
                        nseconds: read_be_u32(p, 40),
                    },
                    properties: read_be_u32(p, 44),
                }
            })
        })
    }

    /// `NFSPROC3_LOOKUP (3)` — look up a single child name inside `dir_fh`.
    pub fn lookup(&mut self, dir_fh: &FileHandle, name: &str) -> Result<LookupResult, NfsError> {
        let xid = self.rpc.send_call_lookup(
            NFS_PROG,
            NFS_VERS_3,
            NFSPROC3_LOOKUP,
            dir_fh.as_slice(),
            name,
        )?;
        self.rpc.recv_reply_small(xid, |body| {
            let mut dec = XdrDecoder::new(body);
            let status_raw = dec.get_u32()?;
            if status_raw != 0 {
                return Err(NfsError::Nfs(NfsStatus::from(status_raw)));
            }
            let fh_bytes = dec.get_opaque_slice(NFS3_FHSIZE)?;
            let fh = FileHandle::from_slice(fh_bytes)?;
            let attr = decode_post_op_attr(&mut dec)?;
            let dir_attr = decode_post_op_attr(&mut dec)?;
            Ok(LookupResult { fh, attr, dir_attr })
        })
    }

    /// `NFSPROC3_READLINK (5)` — read symlink target path.
    pub fn readlink(&mut self, symlink_fh: &FileHandle) -> Result<String, NfsError> {
        let xid = self.rpc.send_call_fh(
            NFS_PROG,
            NFS_VERS_3,
            NFSPROC3_READLINK,
            symlink_fh.as_slice(),
        )?;
        self.rpc.recv_reply_small(xid, |body| {
            let mut dec = XdrDecoder::new(body);
            let status_raw = dec.get_u32()?;
            skip_post_op_attr(&mut dec)?;
            if status_raw != 0 {
                return Err(NfsError::Nfs(NfsStatus::from(status_raw)));
            }
            dec.get_string(4096)
        })
    }

    /// Walk a relative path (e.g. `"qwen3/model-00001-of-00004.safetensors"`) starting from
    /// `root_fh`, resolving any intermediate or final symlinks (common in HuggingFace model dirs).
    pub fn lookup_path(
        &mut self,
        root_fh: &FileHandle,
        rel_path: &str,
    ) -> Result<LookupResult, NfsError> {
        let mut cur_fh = root_fh.clone();
        let mut dir_stack = SmallFhStack::new();
        let (attr, dir_attr) =
            self.lookup_path_inner(root_fh, &mut cur_fh, &mut dir_stack, rel_path, 0)?;
        Ok(LookupResult {
            fh: cur_fh,
            attr,
            dir_attr,
        })
    }

    fn lookup_path_inner(
        &mut self,
        export_root: &FileHandle,
        cur_fh: &mut FileHandle,
        dir_stack: &mut SmallFhStack,
        path: &str,
        symlink_depth: usize,
    ) -> Result<(Option<FileAttr>, Option<FileAttr>), NfsError> {
        if symlink_depth > MAX_SYMLINK_DEPTH {
            return Err(NfsError::TooManySymlinks);
        }

        if path.starts_with('/') {
            *cur_fh = export_root.clone();
            dir_stack.clear();
        }
        let mut cur_attr: Option<FileAttr> = None;
        let mut last_dir_attr: Option<FileAttr> = None;
        let mut saw_part = false;

        for part in path.split('/').filter(|s| !s.is_empty()) {
            saw_part = true;
            if part == "." {
                continue;
            }
            if part == ".." {
                if let Some(parent) = dir_stack.pop() {
                    *cur_fh = parent;
                    cur_attr = None;
                    last_dir_attr = None;
                }
                continue;
            }

            let res = self.lookup(cur_fh, part)?;
            let ftype = match res.attr {
                Some(a) => a.ftype,
                None => self.getattr(&res.fh)?.ftype,
            };

            if ftype == FileType::Lnk {
                let target = self.readlink(&res.fh)?;
                let (resolved_attr, resolved_dir_attr) = self.lookup_path_inner(
                    export_root,
                    cur_fh,
                    dir_stack,
                    &target,
                    symlink_depth + 1,
                )?;
                cur_attr = resolved_attr;
                last_dir_attr = resolved_dir_attr;
            } else {
                let prev = core::mem::replace(cur_fh, res.fh);
                dir_stack.push(prev);
                cur_attr = res.attr;
                last_dir_attr = res.dir_attr;
            }
        }

        if !saw_part {
            let attr = self.getattr(cur_fh)?;
            return Ok((Some(attr), None));
        }

        Ok((cur_attr, last_dir_attr))
    }

    #[cold]
    #[inline(never)]
    fn drain_in_flight(&mut self, count: usize) {
        let _ = self.rpc.drain_replies(count, None, true);
    }

    /// `NFSPROC3_READ (6)` — perform a single READ RPC at `offset` for up to `count` bytes.
    pub fn read(
        &mut self,
        fh: &FileHandle,
        offset: u64,
        count: u32,
    ) -> Result<ReadResult, NfsError> {
        let expected_xid = self.rpc.send_call_nfs_read(
            NFS_PROG,
            NFS_VERS_3,
            NFSPROC3_READ,
            fh.as_slice(),
            offset,
            count,
        )?;

        let mut rm_bytes = [0u8; 4];
        self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
        let rm = u32::from_be_bytes(rm_bytes);
        let last = (rm & RM_LAST_FRAG) != 0;
        let frag_len = (rm & RM_LEN_MASK) as usize;

        if last && (44..=MAX_RPC_RECORD_BYTES).contains(&frag_len) {
            let mut hdr = [0u8; 128];
            let hdr_ptr = hdr.as_ptr();
            let initial_take = if frag_len <= 128 { frag_len } else { 44 };
            self.rpc
                .transport_mut()
                .recv_exact(&mut hdr[..initial_take])?;
            let mut hdr_take = initial_take;
            let mut remaining = frag_len - hdr_take;

            let (xid_be, w12, w45, status_be, has_attr_be) = unsafe {
                let p = hdr_ptr;
                (
                    (p as *const u32).read_unaligned(),
                    (p.add(4) as *const u64).read_unaligned(),
                    (p.add(16) as *const u64).read_unaligned(),
                    (p.add(24) as *const u32).read_unaligned(),
                    (p.add(28) as *const u32).read_unaligned(),
                )
            };

            let got_xid = u32::from_be(xid_be);
            if ((w12 ^ REPLY_ACCEPTED_W12_NE) | w45) == 0
                && status_be == 0
                && got_xid == expected_xid
                && (has_attr_be == 0 || (has_attr_be == 1u32.to_be() && frag_len >= 128))
            {
                let has_attr = has_attr_be != 0;
                if has_attr && hdr_take < 128 {
                    self.rpc.transport_mut().recv_exact(&mut hdr[44..128])?;
                    hdr_take = 128;
                    remaining = frag_len - 128;
                }
                let data_off = if has_attr { 128 } else { 44 };
                let (cnt, eof_u32, opaque_len) = unsafe {
                    (
                        read_be_u32(hdr_ptr, data_off - 12) as usize,
                        read_be_u32(hdr_ptr, data_off - 8),
                        read_be_u32(hdr_ptr, data_off - 4) as usize,
                    )
                };
                if eof_u32 <= 1
                    && opaque_len <= MAX_XDR_OPAQUE_LEN
                    && data_off + ((opaque_len + 3) & !3) <= frag_len
                {
                    let attr = if has_attr {
                        Some(decode_fattr3_bytes(&hdr[32..32 + FATTR3_BYTES]))
                    } else {
                        None
                    };
                    let actual_len = opaque_len.min(cnt);
                    let in_hdr = hdr_take - data_off;
                    let from_hdr = actual_len.min(in_hdr);
                    let direct = actual_len - from_hdr;
                    let data = if direct == 0 {
                        let mut v = Vec::<u8>::with_capacity(actual_len);
                        if actual_len > 0 {
                            unsafe {
                                fast_copy_nonoverlapping(
                                    hdr_ptr.add(data_off),
                                    v.as_mut_ptr(),
                                    actual_len,
                                );
                                v.set_len(actual_len);
                            }
                        }
                        v
                    } else {
                        let mut v = vec![0u8; actual_len];
                        if from_hdr > 0 {
                            v[..from_hdr].copy_from_slice(&hdr[data_off..data_off + from_hdr]);
                        }
                        self.rpc.transport_mut().recv_exact(&mut v[from_hdr..])?;
                        remaining -= direct;
                        v
                    };
                    if remaining > 0 {
                        if remaining <= 4 {
                            let mut pad = [0u8; 4];
                            self.rpc.transport_mut().recv_exact(&mut pad[..remaining])?;
                        } else {
                            self.rpc.discard_exact(remaining)?;
                        }
                    }
                    return Ok(ReadResult {
                        attr,
                        eof: eof_u32 != 0,
                        data,
                    });
                }
            }

            return self.read_single_fallback(expected_xid, &hdr[..hdr_take], frag_len, remaining);
        }

        self.read_slow(expected_xid, last, frag_len)
    }

    #[cold]
    #[inline(never)]
    fn read_single_fallback(
        &mut self,
        expected_xid: u32,
        prefix: &[u8],
        frag_len: usize,
        remaining: usize,
    ) -> Result<ReadResult, NfsError> {
        let mut buf = vec![0u8; frag_len];
        buf[..prefix.len()].copy_from_slice(prefix);
        if remaining > 0 {
            self.rpc
                .transport_mut()
                .recv_exact(&mut buf[prefix.len()..])?;
        }
        let (rxid, off) = parse_rpc_reply_header(&buf)?;
        if rxid != expected_xid {
            return Err(NfsError::XidMismatch {
                expected: expected_xid,
                got: rxid,
            });
        }
        let mut dec = XdrDecoder::new(&buf[off..]);
        let (attr, eof, slice) = decode_read_reply(&mut dec)?;
        Ok(ReadResult {
            attr,
            eof,
            data: slice.to_vec(),
        })
    }

    #[cold]
    #[inline(never)]
    fn read_slow(
        &mut self,
        expected_xid: u32,
        last: bool,
        frag_len: usize,
    ) -> Result<ReadResult, NfsError> {
        let mut buf = Vec::new();
        let (rxid, off, rec_len) = if !last {
            self.rpc.finish_multi_into_buf(&mut buf, frag_len)?
        } else {
            if frag_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            buf.resize(frag_len, 0);
            if frag_len > 0 {
                self.rpc.transport_mut().recv_exact(&mut buf[..frag_len])?;
            }
            let (rxid, off) = parse_rpc_reply_header(&buf[..frag_len])?;
            (rxid, off, frag_len)
        };
        if rxid != expected_xid {
            return Err(NfsError::XidMismatch {
                expected: expected_xid,
                got: rxid,
            });
        }
        let mut dec = XdrDecoder::new(&buf[off..rec_len]);
        let (attr, eof, slice) = decode_read_reply(&mut dec)?;
        Ok(ReadResult {
            attr,
            eof,
            data: slice.to_vec(),
        })
    }

    #[cold]
    #[inline(never)]
    fn read_into_single_fallback(
        &mut self,
        in_flight: &mut InFlightMap<(usize, usize)>,
        fallback_buf: &mut Vec<u8>,
        dst: &mut [u8],
        prefix: &[u8],
        frag_len: usize,
        remaining: usize,
    ) -> Result<(usize, usize, usize, bool), NfsError> {
        if frag_len > fallback_buf.len() {
            fallback_buf.resize(frag_len, 0);
        }
        fallback_buf[..prefix.len()].copy_from_slice(prefix);
        if remaining > 0 {
            self.rpc
                .transport_mut()
                .recv_exact(&mut fallback_buf[prefix.len()..frag_len])?;
        }
        let (xid, body_off) = match parse_rpc_reply_header(&fallback_buf[..frag_len]) {
            Ok(r) => r,
            Err(e) => {
                if is_complete_record_rpc_error(&e) {
                    self.drain_in_flight(in_flight.len().saturating_sub(1));
                }
                return Err(e);
            }
        };
        let Some((rel_off, req_len)) = in_flight.remove(xid) else {
            self.drain_in_flight(in_flight.len().saturating_sub(1));
            return Err(NfsError::XidMismatch {
                expected: 0,
                got: xid,
            });
        };
        let mut dec = XdrDecoder::new(&fallback_buf[body_off..frag_len]);
        let (eof, data) = match decode_read_reply_no_attr(&mut dec) {
            Ok(r) => r,
            Err(e) => {
                self.drain_in_flight(in_flight.len());
                return Err(e);
            }
        };
        let got = data.len().min(req_len);
        if got > 0 {
            dst[rel_off..rel_off + got].copy_from_slice(&data[..got]);
        }
        Ok((rel_off, req_len, got, eof))
    }

    /// Direct-into-`dst` multi-fragment READ reply handler for `read_into_pipelined`.
    #[inline(never)]
    fn read_into_multi_or_tiny(
        &mut self,
        in_flight: &mut InFlightMap<(usize, usize)>,
        fallback_buf: &mut Vec<u8>,
        dst: &mut [u8],
        last: bool,
        first_len: usize,
        expect_attr: &mut bool,
    ) -> Result<(usize, usize, usize, bool), NfsError> {
        if last {
            if first_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            let mut tiny = [0u8; 44];
            if first_len > 0 {
                self.rpc
                    .transport_mut()
                    .recv_exact(&mut tiny[..first_len])?;
            }
            let (xid, body_off) = match parse_rpc_reply_header(&tiny[..first_len]) {
                Ok(r) => r,
                Err(e) => {
                    if is_complete_record_rpc_error(&e) {
                        self.drain_in_flight(in_flight.len().saturating_sub(1));
                    }
                    return Err(e);
                }
            };
            let Some((rel_off, req_len)) = in_flight.remove(xid) else {
                self.drain_in_flight(in_flight.len().saturating_sub(1));
                return Err(NfsError::XidMismatch {
                    expected: 0,
                    got: xid,
                });
            };
            let mut dec = XdrDecoder::new(&tiny[body_off..first_len]);
            let (eof, data) = match decode_read_reply_no_attr(&mut dec) {
                Ok(r) => r,
                Err(e) => {
                    self.drain_in_flight(in_flight.len());
                    return Err(e);
                }
            };
            let got = data.len().min(req_len);
            if got > 0 {
                dst[rel_off..rel_off + got].copy_from_slice(&data[..got]);
            }
            return Ok((rel_off, req_len, got, eof));
        }

        if first_len == 0 {
            return Err(NfsError::MalformedXdr);
        }
        if first_len > MAX_RPC_RECORD_BYTES {
            return Err(NfsError::FrameTooLarge);
        }

        let mut hdr = [0u8; 128];
        let mut hdr_len = 0usize;
        let mut fragments = 1usize;
        let mut total_len = first_len;
        let mut frag_rem = first_len;
        let mut cur_last = false;

        while hdr_len < 44 {
            if frag_rem > 0 {
                let take = frag_rem.min(44 - hdr_len);
                self.rpc
                    .transport_mut()
                    .recv_exact(&mut hdr[hdr_len..hdr_len + take])?;
                hdr_len += take;
                frag_rem -= take;
                if hdr_len == 44 {
                    break;
                }
            }
            if cur_last {
                break;
            }
            fragments += 1;
            if fragments > MAX_RPC_FRAGMENTS {
                return Err(NfsError::FrameTooLarge);
            }
            let mut rm_bytes = [0u8; 4];
            self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
            let rm = u32::from_be_bytes(rm_bytes);
            cur_last = (rm & RM_LAST_FRAG) != 0;
            let fl = (rm & RM_LEN_MASK) as usize;
            if fl == 0 && !cur_last {
                return Err(NfsError::MalformedXdr);
            }
            total_len = total_len.checked_add(fl).ok_or(NfsError::FrameTooLarge)?;
            if total_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            frag_rem = fl;
        }

        if hdr_len == 44 {
            let p = hdr.as_ptr();
            let (xid_be, w12, w45, status_be, has_attr_be) = unsafe {
                (
                    (p as *const u32).read_unaligned(),
                    (p.add(4) as *const u64).read_unaligned(),
                    (p.add(16) as *const u64).read_unaligned(),
                    (p.add(24) as *const u32).read_unaligned(),
                    (p.add(28) as *const u32).read_unaligned(),
                )
            };
            if ((w12 ^ REPLY_ACCEPTED_W12_NE) | w45) == 0
                && status_be == 0
                && (has_attr_be == 0 || has_attr_be == 1u32.to_be())
            {
                let has_attr = has_attr_be != 0;
                *expect_attr = has_attr;
                let data_off = if has_attr { 128 } else { 44 };
                if has_attr {
                    while hdr_len < 128 {
                        if frag_rem > 0 {
                            let take = frag_rem.min(128 - hdr_len);
                            self.rpc
                                .transport_mut()
                                .recv_exact(&mut hdr[hdr_len..hdr_len + take])?;
                            hdr_len += take;
                            frag_rem -= take;
                            if hdr_len == 128 {
                                break;
                            }
                        }
                        if cur_last {
                            break;
                        }
                        fragments += 1;
                        if fragments > MAX_RPC_FRAGMENTS {
                            return Err(NfsError::FrameTooLarge);
                        }
                        let mut rm_bytes = [0u8; 4];
                        self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
                        let rm = u32::from_be_bytes(rm_bytes);
                        cur_last = (rm & RM_LAST_FRAG) != 0;
                        let fl = (rm & RM_LEN_MASK) as usize;
                        if fl == 0 && !cur_last {
                            return Err(NfsError::MalformedXdr);
                        }
                        total_len = total_len.checked_add(fl).ok_or(NfsError::FrameTooLarge)?;
                        if total_len > MAX_RPC_RECORD_BYTES {
                            return Err(NfsError::FrameTooLarge);
                        }
                        frag_rem = fl;
                    }
                }

                if hdr_len == data_off {
                    let (cnt, eof_u32, opaque_len) = unsafe {
                        (
                            read_be_u32(p, data_off - 12) as usize,
                            read_be_u32(p, data_off - 8),
                            read_be_u32(p, data_off - 4) as usize,
                        )
                    };
                    if eof_u32 <= 1 && opaque_len <= MAX_XDR_OPAQUE_LEN {
                        let xid = u32::from_be(xid_be);
                        let Some((rel_off, req_len)) = in_flight.remove(xid) else {
                            loop {
                                if frag_rem > 0 {
                                    self.rpc.discard_exact(frag_rem)?;
                                }
                                if cur_last {
                                    break;
                                }
                                fragments += 1;
                                if fragments > MAX_RPC_FRAGMENTS {
                                    return Err(NfsError::FrameTooLarge);
                                }
                                let mut rm_bytes = [0u8; 4];
                                self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
                                let rm = u32::from_be_bytes(rm_bytes);
                                cur_last = (rm & RM_LAST_FRAG) != 0;
                                let fl = (rm & RM_LEN_MASK) as usize;
                                if fl == 0 && !cur_last {
                                    return Err(NfsError::MalformedXdr);
                                }
                                total_len =
                                    total_len.checked_add(fl).ok_or(NfsError::FrameTooLarge)?;
                                if total_len > MAX_RPC_RECORD_BYTES {
                                    return Err(NfsError::FrameTooLarge);
                                }
                                frag_rem = fl;
                            }
                            self.drain_in_flight(in_flight.len().saturating_sub(1));
                            return Err(NfsError::XidMismatch {
                                expected: 0,
                                got: xid,
                            });
                        };

                        let actual_len = opaque_len.min(cnt);
                        let got = actual_len.min(req_len);
                        let padded_end = data_off + ((opaque_len + 3) & !3);
                        let mut written = 0usize;

                        loop {
                            if frag_rem > 0 {
                                if written < got {
                                    let take = frag_rem.min(got - written);
                                    let slice = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            dst.as_mut_ptr().add(rel_off + written),
                                            take,
                                        )
                                    };
                                    self.rpc.transport_mut().recv_exact(slice)?;
                                    written += take;
                                    frag_rem -= take;
                                }
                                if frag_rem > 0 {
                                    if frag_rem <= 4 {
                                        let mut pad = [0u8; 4];
                                        self.rpc
                                            .transport_mut()
                                            .recv_exact(&mut pad[..frag_rem])?;
                                    } else {
                                        self.rpc.discard_exact(frag_rem)?;
                                    }
                                }
                            }
                            if cur_last {
                                break;
                            }
                            fragments += 1;
                            if fragments > MAX_RPC_FRAGMENTS {
                                return Err(NfsError::FrameTooLarge);
                            }
                            let mut rm_bytes = [0u8; 4];
                            self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
                            let rm = u32::from_be_bytes(rm_bytes);
                            cur_last = (rm & RM_LAST_FRAG) != 0;
                            let fl = (rm & RM_LEN_MASK) as usize;
                            if fl == 0 && !cur_last {
                                return Err(NfsError::MalformedXdr);
                            }
                            total_len = total_len.checked_add(fl).ok_or(NfsError::FrameTooLarge)?;
                            if total_len > MAX_RPC_RECORD_BYTES {
                                return Err(NfsError::FrameTooLarge);
                            }
                            frag_rem = fl;
                        }

                        if total_len < padded_end {
                            self.drain_in_flight(in_flight.len());
                            return Err(NfsError::MalformedXdr);
                        }
                        return Ok((rel_off, req_len, got, eof_u32 != 0));
                    }
                }
            }
        }

        if total_len > fallback_buf.len() {
            fallback_buf.resize(total_len, 0);
        }
        fallback_buf[..hdr_len].copy_from_slice(&hdr[..hdr_len]);
        let mut rec_len = hdr_len;
        if frag_rem > 0 {
            self.rpc
                .transport_mut()
                .recv_exact(&mut fallback_buf[rec_len..rec_len + frag_rem])?;
            rec_len += frag_rem;
        }
        while !cur_last {
            fragments += 1;
            if fragments > MAX_RPC_FRAGMENTS {
                return Err(NfsError::FrameTooLarge);
            }
            let mut rm_bytes = [0u8; 4];
            self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
            let rm = u32::from_be_bytes(rm_bytes);
            cur_last = (rm & RM_LAST_FRAG) != 0;
            let fl = (rm & RM_LEN_MASK) as usize;
            if fl == 0 && !cur_last {
                return Err(NfsError::MalformedXdr);
            }
            let new_len = rec_len.checked_add(fl).ok_or(NfsError::FrameTooLarge)?;
            if new_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            if new_len > fallback_buf.len() {
                let grow = if cur_last {
                    new_len
                } else {
                    new_len
                        .max(fallback_buf.len().saturating_mul(2))
                        .min(MAX_RPC_RECORD_BYTES)
                };
                fallback_buf.resize(grow, 0);
            }
            if fl > 0 {
                self.rpc
                    .transport_mut()
                    .recv_exact(&mut fallback_buf[rec_len..new_len])?;
            }
            rec_len = new_len;
        }
        let (xid, body_off) = match parse_rpc_reply_header(&fallback_buf[..rec_len]) {
            Ok(r) => r,
            Err(e) => {
                if is_complete_record_rpc_error(&e) {
                    self.drain_in_flight(in_flight.len().saturating_sub(1));
                }
                return Err(e);
            }
        };
        let Some((rel_off, req_len)) = in_flight.remove(xid) else {
            self.drain_in_flight(in_flight.len().saturating_sub(1));
            return Err(NfsError::XidMismatch {
                expected: 0,
                got: xid,
            });
        };
        let mut dec = XdrDecoder::new(&fallback_buf[body_off..rec_len]);
        let (eof, data) = match decode_read_reply_no_attr(&mut dec) {
            Ok(r) => r,
            Err(e) => {
                self.drain_in_flight(in_flight.len());
                return Err(e);
            }
        };
        let got = data.len().min(req_len);
        if got > 0 {
            dst[rel_off..rel_off + got].copy_from_slice(&data[..got]);
        }
        Ok((rel_off, req_len, got, eof))
    }

    /// Read up to `dst.len()` bytes starting at `offset` directly into `dst`, pipelining up to
    /// `pipeline_depth` concurrent `NFSPROC3_READ` RPCs of `chunk_size` bytes on the TCP stream.
    ///
    /// Returns the total number of bytes actually written into `dst` (less than `dst.len()`
    /// only if EOF is reached). Handles short reads and out-of-order server replies cleanly.
    pub fn read_into_pipelined(
        &mut self,
        fh: &FileHandle,
        offset: u64,
        dst: &mut [u8],
        chunk_size: u32,
        pipeline_depth: usize,
    ) -> Result<usize, NfsError> {
        let dst_len = dst.len();
        if dst_len == 0 {
            return Ok(0);
        }
        let chunk = (chunk_size as usize).clamp(1, 1024 * 1024);
        let depth = pipeline_depth.clamp(1, 16);

        let mut next_pos = 0usize;
        let mut limit = dst_len;
        let no_overflow = offset.checked_add(dst_len as u64).is_some();
        let mut retries: SmallRetryStack<(usize, usize)> = SmallRetryStack::new();
        let mut in_flight: InFlightMap<(usize, usize)> = InFlightMap::new();

        let mut frame_tmpl = ReadFrameTemplate::new(
            &self.rpc,
            NFS_PROG,
            NFS_VERS_3,
            NFSPROC3_READ,
            fh.as_slice(),
        );

        let mut fallback_buf: Vec<u8> = Vec::new();
        let mut hdr = MaybeUninit::<[u8; 128]>::uninit();
        let hdr_ptr = hdr.as_mut_ptr() as *mut u8;
        // Constant 48B inline zero (3 XMM / 6 u64 stores, zero `memset` PLT call).
        unsafe {
            core::ptr::write_bytes(hdr_ptr, 0, 48);
        }
        let mut hdr_full_init = false;
        let mut expect_attr = false;
        let dst_ptr = dst.as_mut_ptr();

        loop {
            while in_flight.len() < depth {
                let (rel_off, req_len) = if !retries.is_empty() {
                    let mut picked = None;
                    while let Some((ro, rl)) = retries.pop() {
                        if ro < limit {
                            picked = Some((ro, rl.min(limit - ro)));
                            break;
                        }
                    }
                    match picked {
                        Some(r) => r,
                        None if next_pos < limit => {
                            let take = (limit - next_pos).min(chunk);
                            let ro = next_pos;
                            next_pos += take;
                            (ro, take)
                        }
                        None => break,
                    }
                } else if next_pos < limit {
                    let take = (limit - next_pos).min(chunk);
                    let ro = next_pos;
                    next_pos += take;
                    (ro, take)
                } else {
                    break;
                };

                let file_off = if no_overflow {
                    offset.wrapping_add(rel_off as u64)
                } else {
                    match offset.checked_add(rel_off as u64) {
                        Some(v) => v,
                        None => {
                            self.drain_in_flight(in_flight.len());
                            return Err(NfsError::Overflow);
                        }
                    }
                };
                let xid = match frame_tmpl.send(&mut self.rpc, file_off, req_len as u32) {
                    Ok(xid) => xid,
                    Err(e) => {
                        if matches!(e, NfsError::FrameTooLarge) {
                            self.drain_in_flight(in_flight.len());
                        }
                        return Err(e);
                    }
                };
                in_flight.insert(xid, (rel_off, req_len));
            }

            if in_flight.is_empty() {
                break;
            }

            let mut rm_bytes = [0u8; 4];
            self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
            let rm = u32::from_be_bytes(rm_bytes);
            let last = (rm & RM_LAST_FRAG) != 0;
            let frag_len = (rm & RM_LEN_MASK) as usize;

            let (rel_off, req_len, got, eof) = 'chunk: {
                if last && (44..=MAX_RPC_RECORD_BYTES).contains(&frag_len) {
                    let initial_take = if frag_len <= 128 {
                        frag_len
                    } else if expect_attr {
                        128
                    } else {
                        44
                    };
                    if initial_take > 48 && !hdr_full_init {
                        unsafe {
                            core::ptr::write_bytes(hdr_ptr.add(48), 0, 80);
                        }
                        hdr_full_init = true;
                    }
                    self.rpc.transport_mut().recv_exact(unsafe {
                        core::slice::from_raw_parts_mut(hdr_ptr, initial_take)
                    })?;
                    let mut hdr_take = initial_take;
                    let mut remaining = frag_len - hdr_take;

                    let (xid_be, w12, w45, status_be, has_attr_be) = unsafe {
                        (
                            (hdr_ptr as *const u32).read_unaligned(),
                            (hdr_ptr.add(4) as *const u64).read_unaligned(),
                            (hdr_ptr.add(16) as *const u64).read_unaligned(),
                            (hdr_ptr.add(24) as *const u32).read_unaligned(),
                            (hdr_ptr.add(28) as *const u32).read_unaligned(),
                        )
                    };

                    if ((w12 ^ REPLY_ACCEPTED_W12_NE) | w45) == 0
                        && status_be == 0
                        && (has_attr_be == 0 || (has_attr_be == 1u32.to_be() && frag_len >= 128))
                    {
                        let has_attr = has_attr_be != 0;
                        expect_attr = has_attr;
                        if has_attr && hdr_take < 128 {
                            if !hdr_full_init {
                                unsafe {
                                    core::ptr::write_bytes(hdr_ptr.add(48), 0, 80);
                                }
                                hdr_full_init = true;
                            }
                            self.rpc.transport_mut().recv_exact(unsafe {
                                core::slice::from_raw_parts_mut(hdr_ptr.add(44), 84)
                            })?;
                            hdr_take = 128;
                            remaining = frag_len - 128;
                        }
                        let data_off = if has_attr { 128 } else { 44 };
                        let (cnt, eof_u32, opaque_len) = unsafe {
                            (
                                read_be_u32(hdr_ptr, data_off - 12) as usize,
                                read_be_u32(hdr_ptr, data_off - 8),
                                read_be_u32(hdr_ptr, data_off - 4) as usize,
                            )
                        };
                        if eof_u32 <= 1
                            && opaque_len <= MAX_XDR_OPAQUE_LEN
                            && data_off + ((opaque_len + 3) & !3) <= frag_len
                        {
                            let xid = u32::from_be(xid_be);
                            let Some((rel_off, req_len)) = in_flight.remove(xid) else {
                                if remaining > 0 {
                                    self.rpc.discard_exact(remaining)?;
                                }
                                self.drain_in_flight(in_flight.len().saturating_sub(1));
                                return Err(NfsError::XidMismatch {
                                    expected: 0,
                                    got: xid,
                                });
                            };
                            let actual_len = opaque_len.min(cnt);
                            let got = actual_len.min(req_len);
                            if hdr_take == data_off {
                                if got > 0 {
                                    let slice = unsafe {
                                        core::slice::from_raw_parts_mut(dst_ptr.add(rel_off), got)
                                    };
                                    self.rpc.transport_mut().recv_exact(slice)?;
                                    remaining -= got;
                                }
                            } else {
                                let in_hdr = hdr_take - data_off;
                                let from_hdr = got.min(in_hdr);
                                if from_hdr > 0 {
                                    unsafe {
                                        fast_copy_nonoverlapping(
                                            hdr_ptr.add(data_off),
                                            dst_ptr.add(rel_off),
                                            from_hdr,
                                        );
                                    }
                                }
                                let direct = got - from_hdr;
                                if direct > 0 {
                                    let slice = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            dst_ptr.add(rel_off + from_hdr),
                                            direct,
                                        )
                                    };
                                    self.rpc.transport_mut().recv_exact(slice)?;
                                    remaining -= direct;
                                }
                            }
                            if remaining > 0 {
                                if remaining <= 4 {
                                    let mut pad = [0u8; 4];
                                    self.rpc.transport_mut().recv_exact(unsafe {
                                        pad.get_unchecked_mut(..remaining)
                                    })?;
                                } else {
                                    self.rpc.discard_exact(remaining)?;
                                }
                            }
                            break 'chunk (rel_off, req_len, got, eof_u32 != 0);
                        }
                    }

                    let prefix = unsafe { core::slice::from_raw_parts(hdr_ptr, hdr_take) };
                    self.read_into_single_fallback(
                        &mut in_flight,
                        &mut fallback_buf,
                        dst,
                        prefix,
                        frag_len,
                        remaining,
                    )?
                } else {
                    self.read_into_multi_or_tiny(
                        &mut in_flight,
                        &mut fallback_buf,
                        dst,
                        last,
                        frag_len,
                        &mut expect_attr,
                    )?
                }
            };

            if eof {
                limit = limit.min(rel_off + got);
            } else if got < req_len {
                if got == 0 {
                    limit = limit.min(rel_off);
                } else {
                    retries.push((rel_off + got, req_len - got));
                }
            }
        }

        Ok(limit)
    }

    /// Read an entire small file (such as `config.json` or `tokenizer.json`) into a `Vec<u8>`,
    /// enforcing `max_bytes` so a caller never OOMs on an unexpectedly huge file.
    pub fn read_all(
        &mut self,
        fh: &FileHandle,
        max_bytes: usize,
        chunk_size: u32,
        pipeline_depth: usize,
    ) -> Result<Vec<u8>, NfsError> {
        let attr = self.getattr(fh)?;
        if attr.size > max_bytes as u64 {
            return Err(NfsError::FileTooLarge {
                size: attr.size,
                limit: max_bytes as u64,
            });
        }
        let mut out = vec![0u8; attr.size as usize];
        let got = self.read_into_pipelined(fh, 0, &mut out, chunk_size, pipeline_depth)?;
        out.truncate(got);
        Ok(out)
    }

    /// Stream a file (for example multi-GiB `.safetensors` or `.gguf` LLM weights) in pipelined
    /// chunks without allocating the full file in heap RAM.
    ///
    /// `on_chunk(file_offset, bytes)` is always invoked strictly in ascending `file_offset` order.
    /// When `len` is `None`, queries `GETATTR` first so reads stop cleanly at EOF.
    /// Returns total bytes delivered.
    pub fn stream_file_pipelined<F>(
        &mut self,
        fh: &FileHandle,
        start_offset: u64,
        len: Option<u64>,
        chunk_size: u32,
        pipeline_depth: usize,
        mut on_chunk: F,
    ) -> Result<u64, NfsError>
    where
        F: FnMut(u64, &[u8]) -> Result<(), NfsError>,
    {
        let total_len = match len {
            Some(l) => l,
            None => {
                let attr = self.getattr(fh)?;
                attr.size.saturating_sub(start_offset)
            }
        };
        if total_len == 0 {
            return Ok(0);
        }

        let chunk = (chunk_size as u64).clamp(1, 1024 * 1024);
        let depth = pipeline_depth.clamp(1, 16);
        let end_offset = start_offset
            .checked_add(total_len)
            .ok_or(NfsError::Overflow)?;

        let mut next_submit = start_offset;
        let mut next_deliver = start_offset;
        let mut delivered = 0u64;

        let mut frame_tmpl = ReadFrameTemplate::new(
            &self.rpc,
            NFS_PROG,
            NFS_VERS_3,
            NFSPROC3_READ,
            fh.as_slice(),
        );

        let mut retries: SmallRetryStack<(u64, u32)> = SmallRetryStack::new();
        let mut in_flight: InFlightMap<(u64, u32)> = InFlightMap::new();
        let mut completed: VecDeque<CompletedChunk> = VecDeque::new();

        // Single-`recv_exact` on-stack buffer for replies <= 8704B (fits 8 KiB chunk + full header
        // with zero heap allocation on the in-order path and only 2 `recv_exact` calls per chunk).
        let mut stack_rx = MaybeUninit::<[u8; STREAM_STACK_CAP]>::uninit();
        let stack_rx_ptr = stack_rx.as_mut_ptr() as *mut u8;
        let mut stack_rx_init = 0usize;

        let mut rx_buf: Vec<u8> = Vec::new();
        let mut free_bufs = FreeBufPool::new();

        'stream: while !retries.is_empty()
            || next_submit < end_offset
            || !in_flight.is_empty()
            || !completed.is_empty()
        {
            while in_flight.len() < depth {
                let (req_off, req_len) = if let Some(retry) = retries.pop() {
                    retry
                } else if next_submit < end_offset {
                    let rl = (end_offset - next_submit).min(chunk) as u32;
                    let off = next_submit;
                    next_submit += rl as u64;
                    (off, rl)
                } else {
                    break;
                };
                let xid = match frame_tmpl.send(&mut self.rpc, req_off, req_len) {
                    Ok(xid) => xid,
                    Err(e) => {
                        if matches!(e, NfsError::FrameTooLarge) {
                            self.drain_in_flight(in_flight.len());
                        }
                        return Err(e);
                    }
                };
                in_flight.insert(xid, (req_off, req_len));
            }

            let next_ready = completed.front().is_some_and(|c| c.off == next_deliver);
            if !in_flight.is_empty() && !next_ready {
                let mut rm_bytes = [0u8; 4];
                self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
                let rm = u32::from_be_bytes(rm_bytes);
                let last = (rm & RM_LAST_FRAG) != 0;
                let frag_len = (rm & RM_LEN_MASK) as usize;

                if last && frag_len <= STREAM_STACK_CAP {
                    let rec_slice = unsafe {
                        if frag_len > 0 {
                            ensure_zeroed_step(
                                stack_rx_ptr,
                                &mut stack_rx_init,
                                frag_len,
                                STREAM_STACK_CAP,
                            );
                            let dst = core::slice::from_raw_parts_mut(stack_rx_ptr, frag_len);
                            self.rpc.transport_mut().recv_exact(dst)?;
                        }
                        core::slice::from_raw_parts(stack_rx_ptr, frag_len)
                    };
                    let (xid, body_off) = match parse_rpc_reply_header(rec_slice) {
                        Ok(r) => r,
                        Err(e) => {
                            if is_complete_record_rpc_error(&e) {
                                self.drain_in_flight(in_flight.len().saturating_sub(1));
                            }
                            return Err(e);
                        }
                    };
                    let Some((off, req_len)) = in_flight.remove(xid) else {
                        self.drain_in_flight(in_flight.len().saturating_sub(1));
                        return Err(NfsError::XidMismatch {
                            expected: 0,
                            got: xid,
                        });
                    };
                    let (eof, data_start, data_len) =
                        match decode_read_reply_range_no_attr(rec_slice, body_off) {
                            Ok(r) => r,
                            Err(e) => {
                                self.drain_in_flight(in_flight.len());
                                return Err(e);
                            }
                        };

                    let clamped_len = data_len.min(req_len as usize);
                    if off == next_deliver {
                        let slice = unsafe {
                            core::slice::from_raw_parts(stack_rx_ptr.add(data_start), clamped_len)
                        };
                        if !slice.is_empty() {
                            if let Err(e) = on_chunk(next_deliver, slice) {
                                self.drain_in_flight(in_flight.len());
                                return Err(e);
                            }
                            next_deliver += clamped_len as u64;
                            delivered += clamped_len as u64;
                        }
                        if eof || clamped_len == 0 {
                            let rem = in_flight.len();
                            in_flight.clear();
                            let reuse = if stack_rx_init >= 256 {
                                Some(unsafe {
                                    core::slice::from_raw_parts_mut(stack_rx_ptr, stack_rx_init)
                                })
                            } else {
                                None
                            };
                            self.rpc.drain_replies(rem, reuse, false)?;
                            break 'stream;
                        }
                        if (clamped_len as u32) < req_len {
                            retries.push((next_deliver, req_len - (clamped_len as u32)));
                        }
                    } else {
                        let mut owned_buf = free_bufs.pop();
                        if owned_buf.capacity() < clamped_len {
                            owned_buf = Vec::with_capacity(clamped_len);
                        }
                        if clamped_len > 0 {
                            unsafe {
                                fast_copy_nonoverlapping(
                                    stack_rx_ptr.add(data_start),
                                    owned_buf.as_mut_ptr(),
                                    clamped_len,
                                );
                                owned_buf.set_len(clamped_len);
                            }
                        } else {
                            owned_buf.clear();
                        }
                        insert_completed(
                            &mut completed,
                            CompletedChunk {
                                off,
                                buf: owned_buf,
                                data_start: 0,
                                data_len: clamped_len,
                                eof,
                                req_len,
                            },
                        );
                    }
                } else {
                    let (xid, body_off, rec_len) = if !last {
                        match self.rpc.finish_multi_into_buf(&mut rx_buf, frag_len) {
                            Ok(r) => r,
                            Err(e) => {
                                if is_complete_record_rpc_error(&e) {
                                    self.drain_in_flight(in_flight.len().saturating_sub(1));
                                }
                                return Err(e);
                            }
                        }
                    } else {
                        if frag_len > MAX_RPC_RECORD_BYTES {
                            return Err(NfsError::FrameTooLarge);
                        }
                        if frag_len > rx_buf.len() {
                            if rx_buf.is_empty() && rx_buf.capacity() < frag_len {
                                rx_buf = vec![0u8; frag_len];
                            } else {
                                rx_buf.resize(frag_len, 0);
                            }
                        }
                        self.rpc
                            .transport_mut()
                            .recv_exact(&mut rx_buf[..frag_len])?;
                        match parse_rpc_reply_header(&rx_buf[..frag_len]) {
                            Ok((xid, body_off)) => (xid, body_off, frag_len),
                            Err(e) => {
                                if is_complete_record_rpc_error(&e) {
                                    self.drain_in_flight(in_flight.len().saturating_sub(1));
                                }
                                return Err(e);
                            }
                        }
                    };
                    let Some((off, req_len)) = in_flight.remove(xid) else {
                        self.drain_in_flight(in_flight.len().saturating_sub(1));
                        return Err(NfsError::XidMismatch {
                            expected: 0,
                            got: xid,
                        });
                    };
                    let (eof, data_start, data_len) =
                        match decode_read_reply_range_no_attr(&rx_buf[..rec_len], body_off) {
                            Ok(r) => r,
                            Err(e) => {
                                self.drain_in_flight(in_flight.len());
                                return Err(e);
                            }
                        };

                    if off == next_deliver {
                        let clamped_len = data_len.min(req_len as usize);
                        let slice = &rx_buf[data_start..data_start + clamped_len];
                        if !slice.is_empty() {
                            if let Err(e) = on_chunk(next_deliver, slice) {
                                self.drain_in_flight(in_flight.len());
                                return Err(e);
                            }
                            next_deliver += clamped_len as u64;
                            delivered += clamped_len as u64;
                        }
                        if eof || clamped_len == 0 {
                            let rem = in_flight.len();
                            in_flight.clear();
                            self.rpc
                                .drain_replies(rem, Some(rx_buf.as_mut_slice()), false)?;
                            break 'stream;
                        }
                        if (clamped_len as u32) < req_len {
                            retries.push((next_deliver, req_len - (clamped_len as u32)));
                        }
                    } else {
                        let spare = free_bufs.pop();
                        let owned_buf = core::mem::replace(&mut rx_buf, spare);
                        insert_completed(
                            &mut completed,
                            CompletedChunk {
                                off,
                                buf: owned_buf,
                                data_start,
                                data_len,
                                eof,
                                req_len,
                            },
                        );
                    }
                }
            } else if in_flight.is_empty() && !next_ready {
                break;
            }

            while completed.front().is_some_and(|c| c.off == next_deliver) {
                let item = completed.pop_front().unwrap();
                let clamped_len = item.data_len.min(item.req_len as usize);
                let slice = &item.buf[item.data_start..item.data_start + clamped_len];
                if !slice.is_empty() {
                    if let Err(e) = on_chunk(next_deliver, slice) {
                        self.drain_in_flight(in_flight.len());
                        return Err(e);
                    }
                    next_deliver += clamped_len as u64;
                    delivered += clamped_len as u64;
                }
                free_bufs.push(item.buf);
                if item.eof || clamped_len == 0 {
                    let rem = in_flight.len();
                    in_flight.clear();
                    let reuse = if rx_buf.len() >= 256 {
                        Some(rx_buf.as_mut_slice())
                    } else if stack_rx_init >= 256 {
                        Some(unsafe {
                            core::slice::from_raw_parts_mut(stack_rx_ptr, stack_rx_init)
                        })
                    } else {
                        None
                    };
                    self.rpc.drain_replies(rem, reuse, false)?;
                    break 'stream;
                }
                if (clamped_len as u32) < item.req_len {
                    retries.push((next_deliver, item.req_len - (clamped_len as u32)));
                }
            }
        }

        Ok(delivered)
    }

    fn paginate_dir<E, FDecode>(
        &mut self,
        dir_fh: &FileHandle,
        proc_num: u32,
        dircount: u32,
        maxcount: Option<u32>,
        mut decode_entry: FDecode,
    ) -> Result<Vec<E>, NfsError>
    where
        FDecode: FnMut(&mut XdrDecoder<'_>) -> Result<(E, u64), NfsError>,
    {
        let mut entries = Vec::new();
        let mut cookie = 0u64;
        let mut cookieverf = [0u8; 8];
        let mut stack_rx = MaybeUninit::<[u8; DIR_STACK_CAP]>::uninit();
        let stack_rx_ptr = stack_rx.as_mut_ptr() as *mut u8;
        let mut stack_rx_init = 0usize;
        let mut rx_buf = Vec::new();
        let fh_slice = dir_fh.as_slice();

        for _ in 0..MAX_READDIR_PAGES {
            let expected_xid = self.rpc.send_call_readdir(
                NFS_PROG,
                NFS_VERS_3,
                proc_num,
                fh_slice,
                cookie,
                &cookieverf,
                dircount,
                maxcount,
            )?;

            let mut rm_bytes = [0u8; 4];
            self.rpc.transport_mut().recv_exact(&mut rm_bytes)?;
            let rm = u32::from_be_bytes(rm_bytes);
            let last = (rm & RM_LAST_FRAG) != 0;
            let frag_len = (rm & RM_LEN_MASK) as usize;

            let body: &[u8] = if last && frag_len <= DIR_STACK_CAP {
                let rec_slice = unsafe {
                    if frag_len > 0 {
                        ensure_zeroed_step(
                            stack_rx_ptr,
                            &mut stack_rx_init,
                            frag_len,
                            DIR_STACK_CAP,
                        );
                        let dst = core::slice::from_raw_parts_mut(stack_rx_ptr, frag_len);
                        self.rpc.transport_mut().recv_exact(dst)?;
                    }
                    core::slice::from_raw_parts(stack_rx_ptr, frag_len)
                };
                let (got_xid, off) = parse_rpc_reply_header(rec_slice)?;
                if got_xid != expected_xid {
                    return Err(NfsError::XidMismatch {
                        expected: expected_xid,
                        got: got_xid,
                    });
                }
                &rec_slice[off..]
            } else {
                let (got_xid, off, rec_len) = if !last {
                    self.rpc.finish_multi_into_buf(&mut rx_buf, frag_len)?
                } else {
                    if frag_len > MAX_RPC_RECORD_BYTES {
                        return Err(NfsError::FrameTooLarge);
                    }
                    if frag_len > rx_buf.len() {
                        if rx_buf.is_empty() && rx_buf.capacity() < frag_len {
                            rx_buf = vec![0u8; frag_len];
                        } else {
                            rx_buf.resize(frag_len, 0);
                        }
                    }
                    self.rpc
                        .transport_mut()
                        .recv_exact(&mut rx_buf[..frag_len])?;
                    let (got_xid, off) = parse_rpc_reply_header(&rx_buf[..frag_len])?;
                    (got_xid, off, frag_len)
                };
                if got_xid != expected_xid {
                    return Err(NfsError::XidMismatch {
                        expected: expected_xid,
                        got: got_xid,
                    });
                }
                &rx_buf[off..rec_len]
            };

            let mut dec = XdrDecoder::new(body);
            let status_raw = dec.get_u32()?;
            skip_post_op_attr(&mut dec)?;
            if status_raw != 0 {
                return Err(NfsError::Nfs(NfsStatus::from(status_raw)));
            }
            let verf = dec.get_fixed_opaque(8)?;
            cookieverf.copy_from_slice(verf);

            let prev_cookie = cookie;
            let mut page_count = 0usize;
            while dec.get_bool()? {
                let (entry, entry_cookie) = decode_entry(&mut dec)?;
                cookie = entry_cookie;
                page_count += 1;
                entries.push(entry);
            }
            let eof = dec.get_bool()?;
            if eof || page_count == 0 {
                return Ok(entries);
            }
            if cookie == prev_cookie {
                return Err(NfsError::MalformedXdr);
            }
        }
        Err(NfsError::MalformedXdr)
    }

    /// `NFSPROC3_READDIR (16)` — paginate through all entries in `dir_fh`.
    pub fn readdir(&mut self, dir_fh: &FileHandle) -> Result<Vec<DirEntry>, NfsError> {
        self.paginate_dir(
            dir_fh,
            NFSPROC3_READDIR,
            DEFAULT_READDIR_COUNT,
            None,
            |dec| {
                let fileid = dec.get_u64()?;
                let name = dec.get_string(1024)?;
                let cookie = dec.get_u64()?;
                Ok((
                    DirEntry {
                        fileid,
                        name,
                        cookie,
                    },
                    cookie,
                ))
            },
        )
    }

    /// `NFSPROC3_READDIRPLUS (17)` — paginate through all entries with attributes and file handles.
    pub fn readdirplus(&mut self, dir_fh: &FileHandle) -> Result<Vec<DirEntryPlus>, NfsError> {
        self.paginate_dir(
            dir_fh,
            NFSPROC3_READDIRPLUS,
            DEFAULT_READDIRPLUS_DIRCOUNT,
            Some(DEFAULT_READDIRPLUS_MAXCOUNT),
            |dec| {
                let fileid = dec.get_u64()?;
                let name = dec.get_string(1024)?;
                let cookie = dec.get_u64()?;
                let attr = decode_post_op_attr(dec)?;
                let fh = decode_post_op_fh(dec)?;
                Ok((
                    DirEntryPlus {
                        fileid,
                        name,
                        cookie,
                        attr,
                        fh,
                    },
                    cookie,
                ))
            },
        )
    }
}
