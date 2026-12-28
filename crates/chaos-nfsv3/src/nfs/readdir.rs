//! `NFSPROC3_READDIR` and `NFSPROC3_READDIRPLUS` pagination for [`NfsClient`].

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::rpc::RpcTransport;
use crate::xdr::XdrDecoder;
use crate::{FileHandle, NfsError};

use super::NfsClient;
use super::types::{
    DirEntry, DirEntryPlus, NFS_PROG, NFS_VERS_3, NFSPROC3_READDIR, NFSPROC3_READDIRPLUS,
    NfsStatus, decode_post_op_attr, decode_post_op_fh, read_rm_header, recv_heap_reply_record,
    recv_stack_reply_record, skip_post_op_attr,
};

const MAX_READDIR_PAGES: usize = 16_384;
const DEFAULT_READDIR_COUNT: u32 = 32 * 1024;
const DEFAULT_READDIRPLUS_DIRCOUNT: u32 = 8 * 1024;
const DEFAULT_READDIRPLUS_MAXCOUNT: u32 = 64 * 1024;

/// On-stack RX staging capacity for `paginate_dir`.
const DIR_STACK_CAP: usize = 4096;

impl<T: RpcTransport> NfsClient<T> {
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

            let (last, frag_len) = read_rm_header(&mut self.rpc)?;

            let body: &[u8] = if last && frag_len <= DIR_STACK_CAP {
                let (got_xid, off, rec_slice) = unsafe {
                    recv_stack_reply_record(
                        &mut self.rpc,
                        stack_rx_ptr,
                        &mut stack_rx_init,
                        DIR_STACK_CAP,
                        frag_len,
                    )?
                };
                if got_xid != expected_xid {
                    return Err(NfsError::XidMismatch {
                        expected: expected_xid,
                        got: got_xid,
                    });
                }
                &rec_slice[off..]
            } else {
                let (got_xid, off, rec_len) =
                    recv_heap_reply_record(&mut self.rpc, &mut rx_buf, last, frag_len)?;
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
