//! RFC 1813 NFSv3 (`program = 100003`, `version = 3`) client with pipelined streaming reads.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::rpc::{RpcAuth, RpcClient, RpcTransport};
use crate::xdr::{NFS3_FHSIZE, XdrDecoder, XdrEncoder};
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
const DEFAULT_READDIR_COUNT: u32 = 32 * 1024;
const DEFAULT_READDIRPLUS_DIRCOUNT: u32 = 8 * 1024;
const DEFAULT_READDIRPLUS_MAXCOUNT: u32 = 64 * 1024;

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

fn decode_nfstime(dec: &mut XdrDecoder<'_>) -> Result<NfsTime, NfsError> {
    Ok(NfsTime {
        seconds: dec.get_u32()?,
        nseconds: dec.get_u32()?,
    })
}

pub(crate) fn decode_fattr3(dec: &mut XdrDecoder<'_>) -> Result<FileAttr, NfsError> {
    let ftype = FileType::from(dec.get_u32()?);
    let mode = dec.get_u32()?;
    let nlink = dec.get_u32()?;
    let uid = dec.get_u32()?;
    let gid = dec.get_u32()?;
    let size = dec.get_u64()?;
    let used = dec.get_u64()?;
    let rdev_major = dec.get_u32()?;
    let rdev_minor = dec.get_u32()?;
    let fsid = dec.get_u64()?;
    let fileid = dec.get_u64()?;
    let atime = decode_nfstime(dec)?;
    let mtime = decode_nfstime(dec)?;
    let ctime = decode_nfstime(dec)?;
    Ok(FileAttr {
        ftype,
        mode,
        nlink,
        uid,
        gid,
        size,
        used,
        rdev_major,
        rdev_minor,
        fsid,
        fileid,
        atime,
        mtime,
        ctime,
    })
}

fn decode_post_op_attr(dec: &mut XdrDecoder<'_>) -> Result<Option<FileAttr>, NfsError> {
    if dec.get_bool()? {
        Ok(Some(decode_fattr3(dec)?))
    } else {
        Ok(None)
    }
}

fn decode_post_op_fh(dec: &mut XdrDecoder<'_>) -> Result<Option<FileHandle>, NfsError> {
    if dec.get_bool()? {
        let bytes = dec.get_opaque_slice(NFS3_FHSIZE)?;
        Ok(Some(FileHandle::from_slice(bytes)?))
    } else {
        Ok(None)
    }
}

fn decode_read_reply<'a>(
    dec: &mut XdrDecoder<'a>,
) -> Result<(Option<FileAttr>, bool, &'a [u8]), NfsError> {
    let status = NfsStatus::from(dec.get_u32()?);
    let attr = decode_post_op_attr(dec)?;
    if status != NfsStatus::Ok {
        return Err(NfsError::Nfs(status));
    }
    let count = dec.get_u32()? as usize;
    let eof = dec.get_bool()?;
    let opaque = dec.get_opaque_slice(crate::xdr::MAX_XDR_OPAQUE_LEN)?;
    let actual_len = opaque.len().min(count);
    Ok((attr, eof, &opaque[..actual_len]))
}

/// Stateful RFC 1813 NFSv3 client running over a single ONC-RPC TCP connection.
pub struct NfsClient<T: RpcTransport> {
    rpc: RpcClient<T>,
}

impl<T: RpcTransport> NfsClient<T> {
    pub fn new(transport: T, initial_xid: u32, auth: RpcAuth) -> Self {
        Self {
            rpc: RpcClient::new(transport, initial_xid, auth),
        }
    }

    pub fn into_transport(self) -> T {
        self.rpc.into_transport()
    }

    pub fn transport_mut(&mut self) -> &mut T {
        self.rpc.transport_mut()
    }

    /// `NFSPROC3_NULL (0)` — round-trip connectivity check.
    pub fn null(&mut self) -> Result<(), NfsError> {
        let _ = self.rpc.call(NFS_PROG, NFS_VERS_3, NFSPROC3_NULL, &[])?;
        Ok(())
    }

    /// `NFSPROC3_GETATTR (1)` — retrieve attributes (size, type, timestamps) for `fh`.
    pub fn getattr(&mut self, fh: &FileHandle) -> Result<FileAttr, NfsError> {
        let mut args = XdrEncoder::with_capacity(72);
        args.put_opaque(fh.as_slice());
        let (buf, off) = self
            .rpc
            .call(NFS_PROG, NFS_VERS_3, NFSPROC3_GETATTR, args.as_slice())?;
        let mut dec = XdrDecoder::new(&buf[off..]);
        let status = NfsStatus::from(dec.get_u32()?);
        if status != NfsStatus::Ok {
            return Err(NfsError::Nfs(status));
        }
        decode_fattr3(&mut dec)
    }

    /// `NFSPROC3_FSINFO (19)` — retrieve server transfer limits (`rtmax`, `rtpref`, `maxfilesize`).
    pub fn fsinfo(&mut self, root_fh: &FileHandle) -> Result<FsInfo, NfsError> {
        let mut args = XdrEncoder::with_capacity(72);
        args.put_opaque(root_fh.as_slice());
        let (buf, off) = self
            .rpc
            .call(NFS_PROG, NFS_VERS_3, NFSPROC3_FSINFO, args.as_slice())?;
        let mut dec = XdrDecoder::new(&buf[off..]);
        let status = NfsStatus::from(dec.get_u32()?);
        let _attr = decode_post_op_attr(&mut dec)?;
        if status != NfsStatus::Ok {
            return Err(NfsError::Nfs(status));
        }
        Ok(FsInfo {
            rtmax: dec.get_u32()?,
            rtpref: dec.get_u32()?,
            rtmult: dec.get_u32()?,
            wtmax: dec.get_u32()?,
            wtpref: dec.get_u32()?,
            wtmult: dec.get_u32()?,
            dtpref: dec.get_u32()?,
            maxfilesize: dec.get_u64()?,
            time_delta: decode_nfstime(&mut dec)?,
            properties: dec.get_u32()?,
        })
    }

    /// `NFSPROC3_LOOKUP (3)` — look up a single child name inside `dir_fh`.
    pub fn lookup(&mut self, dir_fh: &FileHandle, name: &str) -> Result<LookupResult, NfsError> {
        let mut args = XdrEncoder::with_capacity(80 + name.len());
        args.put_opaque(dir_fh.as_slice());
        args.put_string(name);
        let (buf, off) = self
            .rpc
            .call(NFS_PROG, NFS_VERS_3, NFSPROC3_LOOKUP, args.as_slice())?;
        let mut dec = XdrDecoder::new(&buf[off..]);
        let status = NfsStatus::from(dec.get_u32()?);
        if status != NfsStatus::Ok {
            return Err(NfsError::Nfs(status));
        }
        let fh_bytes = dec.get_opaque_slice(NFS3_FHSIZE)?;
        let fh = FileHandle::from_slice(fh_bytes)?;
        let attr = decode_post_op_attr(&mut dec)?;
        let dir_attr = decode_post_op_attr(&mut dec)?;
        Ok(LookupResult { fh, attr, dir_attr })
    }

    /// `NFSPROC3_READLINK (5)` — read symlink target path.
    pub fn readlink(&mut self, symlink_fh: &FileHandle) -> Result<String, NfsError> {
        let mut args = XdrEncoder::with_capacity(72);
        args.put_opaque(symlink_fh.as_slice());
        let (buf, off) = self
            .rpc
            .call(NFS_PROG, NFS_VERS_3, NFSPROC3_READLINK, args.as_slice())?;
        let mut dec = XdrDecoder::new(&buf[off..]);
        let status = NfsStatus::from(dec.get_u32()?);
        let _attr = decode_post_op_attr(&mut dec)?;
        if status != NfsStatus::Ok {
            return Err(NfsError::Nfs(status));
        }
        dec.get_string(4096)
    }

    /// Walk a relative path (e.g. `"qwen3/model-00001-of-00004.safetensors"`) starting from
    /// `root_fh`, resolving any intermediate or final symlinks (common in HuggingFace model dirs).
    pub fn lookup_path(
        &mut self,
        root_fh: &FileHandle,
        rel_path: &str,
    ) -> Result<LookupResult, NfsError> {
        self.lookup_path_inner(root_fh, root_fh, rel_path, 0)
    }

    fn lookup_path_inner(
        &mut self,
        export_root: &FileHandle,
        start_dir: &FileHandle,
        path: &str,
        symlink_depth: usize,
    ) -> Result<LookupResult, NfsError> {
        if symlink_depth > MAX_SYMLINK_DEPTH {
            return Err(NfsError::TooManySymlinks);
        }

        let mut dir_stack: Vec<FileHandle> = Vec::new();
        let mut cur_fh = if path.starts_with('/') {
            export_root.clone()
        } else {
            start_dir.clone()
        };
        let mut cur_attr: Option<FileAttr> = None;
        let mut last_dir_attr: Option<FileAttr> = None;

        let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        if parts.is_empty() {
            let attr = self.getattr(&cur_fh)?;
            return Ok(LookupResult {
                fh: cur_fh,
                attr: Some(attr),
                dir_attr: None,
            });
        }

        for part in parts {
            if part == "." {
                continue;
            }
            if part == ".." {
                if let Some(parent) = dir_stack.pop() {
                    cur_fh = parent;
                    cur_attr = None;
                }
                continue;
            }

            let res = self.lookup(&cur_fh, part)?;
            let ftype = match res.attr {
                Some(a) => a.ftype,
                None => self.getattr(&res.fh)?.ftype,
            };

            if ftype == FileType::Lnk {
                let target = self.readlink(&res.fh)?;
                let resolved =
                    self.lookup_path_inner(export_root, &cur_fh, &target, symlink_depth + 1)?;
                dir_stack.push(cur_fh);
                cur_fh = resolved.fh;
                cur_attr = resolved.attr;
                last_dir_attr = resolved.dir_attr;
            } else {
                dir_stack.push(cur_fh);
                cur_fh = res.fh;
                cur_attr = res.attr;
                last_dir_attr = res.dir_attr;
            }
        }

        Ok(LookupResult {
            fh: cur_fh,
            attr: cur_attr,
            dir_attr: last_dir_attr,
        })
    }

    /// `NFSPROC3_READ (6)` — perform a single READ RPC at `offset` for up to `count` bytes.
    pub fn read(
        &mut self,
        fh: &FileHandle,
        offset: u64,
        count: u32,
    ) -> Result<ReadResult, NfsError> {
        let mut args = XdrEncoder::with_capacity(88);
        args.put_opaque(fh.as_slice());
        args.put_u64(offset);
        args.put_u32(count);
        let (buf, off) = self
            .rpc
            .call(NFS_PROG, NFS_VERS_3, NFSPROC3_READ, args.as_slice())?;
        let mut dec = XdrDecoder::new(&buf[off..]);
        let (attr, eof, slice) = decode_read_reply(&mut dec)?;
        Ok(ReadResult {
            attr,
            eof,
            data: slice.to_vec(),
        })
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
        if dst.is_empty() {
            return Ok(0);
        }
        let chunk = (chunk_size as usize).clamp(4096, 1024 * 1024);
        let depth = pipeline_depth.clamp(1, 16);

        // Queue of `(rel_offset, req_len)` slices still needing transmission.
        let mut pending: Vec<(usize, usize)> = Vec::new();
        let mut pos = 0usize;
        while pos < dst.len() {
            let take = (dst.len() - pos).min(chunk);
            pending.push((pos, take));
            pos += take;
        }
        // Reverse so `pop()` yields chunks in ascending offset order.
        pending.reverse();

        // Active in-flight RPCs keyed by XID: `xid -> (rel_offset, req_len)`.
        let mut in_flight: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
        let mut eof_limit: Option<usize> = None;

        while !pending.is_empty() || !in_flight.is_empty() {
            // Submit new READs up to `depth`, skipping chunks strictly past a known EOF.
            while in_flight.len() < depth {
                let Some((rel_off, req_len)) = pending.pop() else {
                    break;
                };
                if let Some(lim) = eof_limit
                    && rel_off >= lim
                {
                    continue;
                }
                let mut args = XdrEncoder::with_capacity(88);
                args.put_opaque(fh.as_slice());
                args.put_u64(offset.checked_add(rel_off as u64).ok_or(NfsError::Overflow)?);
                args.put_u32(req_len as u32);
                let xid = self
                    .rpc
                    .send_call(NFS_PROG, NFS_VERS_3, NFSPROC3_READ, args.as_slice())?;
                in_flight.insert(xid, (rel_off, req_len));
            }

            if in_flight.is_empty() {
                break;
            }

            let (xid, buf, body_off) = self.rpc.recv_reply()?;
            let (rel_off, req_len) = in_flight.remove(&xid).ok_or(NfsError::XidMismatch {
                expected: 0,
                got: xid,
            })?;
            let mut dec = XdrDecoder::new(&buf[body_off..]);
            let (_attr, eof, data) = decode_read_reply(&mut dec)?;
            let got = data.len().min(req_len);
            if got > 0 {
                dst[rel_off..rel_off + got].copy_from_slice(&data[..got]);
            }

            if eof {
                let end = rel_off + got;
                eof_limit = Some(eof_limit.map_or(end, |prev| prev.min(end)));
            } else if got < req_len {
                if got == 0 {
                    // Server returned 0 bytes without setting EOF: avoid infinite retry loop.
                    let end = rel_off;
                    eof_limit = Some(eof_limit.map_or(end, |prev| prev.min(end)));
                } else {
                    // RFC 1813 permits short non-EOF reads: re-queue the remaining tail.
                    pending.push((rel_off + got, req_len - got));
                }
            }
        }

        Ok(eof_limit.unwrap_or(dst.len()).min(dst.len()))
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
        let mut out = alloc::vec![0u8; attr.size as usize];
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

        let chunk = (chunk_size as u64).clamp(4096, 1024 * 1024);
        let depth = pipeline_depth.clamp(1, 16);
        let end_offset = start_offset
            .checked_add(total_len)
            .ok_or(NfsError::Overflow)?;

        let mut next_submit = start_offset;
        let mut next_deliver = start_offset;
        let mut delivered = 0u64;
        let mut hit_eof = false;

        // `xid -> (file_offset, req_len)`
        let mut in_flight: BTreeMap<u32, (u64, u32)> = BTreeMap::new();
        // Out-of-order completed chunks buffered by `file_offset`: `(data, eof, req_len)`.
        let mut completed: BTreeMap<u64, (Vec<u8>, bool, u32)> = BTreeMap::new();

        while !hit_eof && next_submit < end_offset || !in_flight.is_empty() || !completed.is_empty()
        {
            while !hit_eof && in_flight.len() < depth && next_submit < end_offset {
                let req_len = (end_offset - next_submit).min(chunk) as u32;
                let mut args = XdrEncoder::with_capacity(88);
                args.put_opaque(fh.as_slice());
                args.put_u64(next_submit);
                args.put_u32(req_len);
                let xid = self
                    .rpc
                    .send_call(NFS_PROG, NFS_VERS_3, NFSPROC3_READ, args.as_slice())?;
                in_flight.insert(xid, (next_submit, req_len));
                next_submit += req_len as u64;
            }

            if !in_flight.is_empty() && !completed.contains_key(&next_deliver) {
                let (xid, buf, body_off) = self.rpc.recv_reply()?;
                let (off, req_len) = in_flight.remove(&xid).ok_or(NfsError::XidMismatch {
                    expected: 0,
                    got: xid,
                })?;
                let mut dec = XdrDecoder::new(&buf[body_off..]);
                let (_attr, eof, slice) = decode_read_reply(&mut dec)?;
                completed.insert(off, (slice.to_vec(), eof, req_len));
            }

            while let Some((data, eof, req_len)) = completed.remove(&next_deliver) {
                if !data.is_empty() {
                    on_chunk(next_deliver, &data)?;
                    next_deliver += data.len() as u64;
                    delivered += data.len() as u64;
                }
                if eof || data.is_empty() {
                    hit_eof = true;
                    completed.clear();
                    // Drain any remaining speculative in-flight replies so the TCP stream stays
                    // aligned for subsequent RPCs on the same connection.
                    while !in_flight.is_empty() {
                        let (xid, _, _) = self.rpc.recv_reply()?;
                        in_flight.remove(&xid);
                    }
                    break;
                }
                if (data.len() as u32) < req_len {
                    // Server returned a short non-EOF chunk: synchronously fetch the missing gap
                    // before delivering any higher-offset chunk.
                    let mut gap_off = next_deliver;
                    let mut gap_rem = req_len - (data.len() as u32);
                    while gap_rem > 0 {
                        let res = self.read(fh, gap_off, gap_rem)?;
                        if !res.data.is_empty() {
                            on_chunk(gap_off, &res.data)?;
                            gap_off += res.data.len() as u64;
                            next_deliver += res.data.len() as u64;
                            delivered += res.data.len() as u64;
                            gap_rem = gap_rem.saturating_sub(res.data.len() as u32);
                        }
                        if res.eof || res.data.is_empty() {
                            hit_eof = true;
                            completed.clear();
                            while !in_flight.is_empty() {
                                let (xid, _, _) = self.rpc.recv_reply()?;
                                in_flight.remove(&xid);
                            }
                            break;
                        }
                    }
                }
            }
        }

        Ok(delivered)
    }

    /// `NFSPROC3_READDIR (16)` — paginate through all entries in `dir_fh`.
    pub fn readdir(&mut self, dir_fh: &FileHandle) -> Result<Vec<DirEntry>, NfsError> {
        let mut entries = Vec::new();
        let mut cookie = 0u64;
        let mut cookieverf = [0u8; 8];

        loop {
            let mut args = XdrEncoder::with_capacity(96);
            args.put_opaque(dir_fh.as_slice());
            args.put_u64(cookie);
            args.put_fixed_opaque(&cookieverf);
            args.put_u32(DEFAULT_READDIR_COUNT);

            let (buf, off) =
                self.rpc
                    .call(NFS_PROG, NFS_VERS_3, NFSPROC3_READDIR, args.as_slice())?;
            let mut dec = XdrDecoder::new(&buf[off..]);
            let status = NfsStatus::from(dec.get_u32()?);
            let _dir_attr = decode_post_op_attr(&mut dec)?;
            if status != NfsStatus::Ok {
                return Err(NfsError::Nfs(status));
            }
            let verf = dec.get_fixed_opaque(8)?;
            cookieverf.copy_from_slice(verf);

            let mut page_count = 0usize;
            while dec.get_bool()? {
                let fileid = dec.get_u64()?;
                let name = dec.get_string(1024)?;
                let entry_cookie = dec.get_u64()?;
                cookie = entry_cookie;
                page_count += 1;
                entries.push(DirEntry {
                    fileid,
                    name,
                    cookie: entry_cookie,
                });
            }
            let eof = dec.get_bool()?;
            if eof || page_count == 0 {
                break;
            }
        }
        Ok(entries)
    }

    /// `NFSPROC3_READDIRPLUS (17)` — paginate through all entries with attributes and file handles.
    pub fn readdirplus(&mut self, dir_fh: &FileHandle) -> Result<Vec<DirEntryPlus>, NfsError> {
        let mut entries = Vec::new();
        let mut cookie = 0u64;
        let mut cookieverf = [0u8; 8];

        loop {
            let mut args = XdrEncoder::with_capacity(96);
            args.put_opaque(dir_fh.as_slice());
            args.put_u64(cookie);
            args.put_fixed_opaque(&cookieverf);
            args.put_u32(DEFAULT_READDIRPLUS_DIRCOUNT);
            args.put_u32(DEFAULT_READDIRPLUS_MAXCOUNT);

            let (buf, off) =
                self.rpc
                    .call(NFS_PROG, NFS_VERS_3, NFSPROC3_READDIRPLUS, args.as_slice())?;
            let mut dec = XdrDecoder::new(&buf[off..]);
            let status = NfsStatus::from(dec.get_u32()?);
            let _dir_attr = decode_post_op_attr(&mut dec)?;
            if status != NfsStatus::Ok {
                return Err(NfsError::Nfs(status));
            }
            let verf = dec.get_fixed_opaque(8)?;
            cookieverf.copy_from_slice(verf);

            let mut page_count = 0usize;
            while dec.get_bool()? {
                let fileid = dec.get_u64()?;
                let name = dec.get_string(1024)?;
                let entry_cookie = dec.get_u64()?;
                let attr = decode_post_op_attr(&mut dec)?;
                let fh = decode_post_op_fh(&mut dec)?;
                cookie = entry_cookie;
                page_count += 1;
                entries.push(DirEntryPlus {
                    fileid,
                    name,
                    cookie: entry_cookie,
                    attr,
                    fh,
                });
            }
            let eof = dec.get_bool()?;
            if eof || page_count == 0 {
                break;
            }
        }
        Ok(entries)
    }
}
