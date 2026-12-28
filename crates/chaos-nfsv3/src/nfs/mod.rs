//! RFC 1813 NFSv3 (`program = 100003`, `version = 3`) client with pipelined streaming reads.

mod pipeline;
mod readdir;
mod types;

use alloc::string::String;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::rpc::{RpcAuth, RpcClient, RpcTransport};
use crate::xdr::{NFS3_FHSIZE, XdrDecoder};
use crate::{FileHandle, NfsError};

pub(crate) use types::decode_fattr3;
use types::{decode_post_op_attr, read_be_u32, read_be_u64, skip_post_op_attr};
pub use types::{
    DirEntry, DirEntryPlus, FileAttr, FileType, FsInfo, LookupResult, NFS_PORT, NFS_PROG,
    NFS_VERS_3, NFSPROC3_FSINFO, NFSPROC3_GETATTR, NFSPROC3_LOOKUP, NFSPROC3_NULL, NFSPROC3_READ,
    NFSPROC3_READDIR, NFSPROC3_READDIRPLUS, NFSPROC3_READLINK, NfsStatus, NfsTime, ReadResult,
};

const MAX_SYMLINK_DEPTH: usize = 8;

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

/// Stateful RFC 1813 NFSv3 client running over a single ONC-RPC TCP connection.
pub struct NfsClient<T: RpcTransport> {
    pub(super) rpc: RpcClient<T>,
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
                } else {
                    let res = self.lookup(cur_fh, "..")?;
                    *cur_fh = res.fh;
                    cur_attr = res.attr;
                    last_dir_attr = res.dir_attr;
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
                if target.is_empty() {
                    return Err(NfsError::MalformedXdr);
                }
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
}
