#![no_std]

//! Pure `no_std` + `alloc` ONC-RPC v2, RPCBIND v3/v4, MOUNT v3, and NFSv3 client for `chaOS`.
//!
//! Designed for Ring-0 streaming of large read-only assets (such as multi-GiB LLM weight shards
//! from `nfs01` over IPv6 TCP + MTU 9000 jumbo frames) directly into DMA/VRAM/staging buffers
//! with pipelined `NFSPROC3_READ` RPCs and zero external crate dependencies.

extern crate alloc;

pub mod mount;
pub mod nfs;
pub mod rpc;
pub mod rpcbind;
pub mod xdr;

use alloc::vec::Vec;

pub use mount::{ExportEntry, MOUNT_PROG, MOUNT_VERS_3, MountReply, MountStatus};
pub use nfs::{
    DirEntry, DirEntryPlus, FileAttr, FileType, FsInfo, LookupResult, NFS_PORT, NFS_PROG,
    NFS_VERS_3, NfsClient, NfsStatus, NfsTime, ReadResult,
};
pub use rpc::{AuthSys, RpcAuth, RpcClient, RpcTransport};
pub use rpcbind::{RPCB_PROG, RPCB_VERS_3, RPCB_VERS_4, RPCBIND_PORT};
pub use xdr::NFS3_FHSIZE;

/// Opaque NFSv3 file handle (`fhandle3`, up to 64 bytes per RFC 1813).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FileHandle {
    bytes: [u8; NFS3_FHSIZE],
    len: u8,
}

impl FileHandle {
    pub fn from_slice(raw: &[u8]) -> Result<Self, NfsError> {
        if raw.is_empty() || raw.len() > NFS3_FHSIZE {
            return Err(NfsError::InvalidFileHandle);
        }
        let mut bytes = [0u8; NFS3_FHSIZE];
        bytes[..raw.len()].copy_from_slice(raw);
        Ok(Self {
            bytes,
            len: raw.len() as u8,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl core::fmt::Debug for FileHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "FileHandle({}B:", self.len)?;
        for b in self.as_slice().iter().take(8) {
            write!(f, "{:02x}", b)?;
        }
        if self.len as usize > 8 {
            write!(f, "..")?;
        }
        write!(f, ")")
    }
}

/// Errors produced by the `chaos-nfsv3` protocol stack or underlying transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NfsError {
    /// Underlying TCP/transport I/O failure or premature EOF.
    Transport,
    /// Connection or RPC exceeded the configured timeout.
    Timeout,
    /// Malformed or truncated XDR / ONC-RPC payload.
    MalformedXdr,
    /// RPC record exceeded safety length limit.
    FrameTooLarge,
    /// Reply XID did not match any outstanding RPC call.
    XidMismatch { expected: u32, got: u32 },
    /// ONC-RPC call accepted with non-success `accept_stat`.
    RpcAcceptedError(u32),
    /// ONC-RPC program version mismatch.
    RpcProgMismatch { low: u32, high: u32 },
    /// ONC-RPC protocol version mismatch.
    RpcVersionMismatch { low: u32, high: u32 },
    /// ONC-RPC authentication rejection (`auth_stat`).
    RpcAuthError(u32),
    /// RPCBIND returned an empty universal address (service/netid not registered).
    ProgramNotRegistered,
    /// RPCBIND returned an unparseable universal address.
    InvalidUaddr,
    /// Server returned an empty or >64-byte file handle.
    InvalidFileHandle,
    /// MOUNT v3 error status.
    Mount(MountStatus),
    /// NFS v3 error status.
    Nfs(NfsStatus),
    /// Symlink chain exceeded recursion depth limit.
    TooManySymlinks,
    /// File exceeded caller's `max_bytes` cap in `read_all`.
    FileTooLarge { size: u64, limit: u64 },
    /// Offset arithmetic overflow.
    Overflow,
    /// Caller callback returned an error during streaming.
    CallbackFailed,
}

/// Helper to build a test/mock reply buffer (used by unit tests and the QEMU proof server).
pub fn build_rpc_accepted_reply(xid: u32, body: &[u8]) -> Vec<u8> {
    let mut enc = xdr::XdrEncoder::with_capacity(28 + body.len());
    enc.put_u32(xid);
    enc.put_u32(1); // REPLY
    enc.put_u32(0); // MSG_ACCEPTED
    enc.put_u32(0); // AUTH_NONE verifier
    enc.put_u32(0); // verifier len 0
    enc.put_u32(0); // SUCCESS
    let mut payload = enc.into_inner();
    payload.extend_from_slice(body);
    rpc::encode_record_marked(&payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xdr::XdrEncoder;
    use alloc::collections::VecDeque;
    use alloc::vec;

    struct ScriptedTransport {
        tx_log: Vec<u8>,
        rx_queue: VecDeque<u8>,
    }

    impl ScriptedTransport {
        fn new(rx_frames: &[Vec<u8>]) -> Self {
            let mut rx_queue = VecDeque::new();
            for frame in rx_frames {
                rx_queue.extend(frame.iter().copied());
            }
            Self {
                tx_log: Vec::new(),
                rx_queue,
            }
        }
    }

    impl RpcTransport for ScriptedTransport {
        fn send_all(&mut self, buf: &[u8]) -> Result<(), NfsError> {
            self.tx_log.extend_from_slice(buf);
            Ok(())
        }

        fn recv_exact(&mut self, buf: &mut [u8]) -> Result<(), NfsError> {
            if self.rx_queue.len() < buf.len() {
                return Err(NfsError::Transport);
            }
            for b in buf.iter_mut() {
                *b = self.rx_queue.pop_front().unwrap();
            }
            Ok(())
        }
    }

    #[test]
    fn uaddr_ipv6_port_parsing() {
        assert_eq!(rpcbind::parse_uaddr_port("::.132.175").unwrap(), 33_967);
        assert_eq!(
            rpcbind::parse_uaddr_port("2a10:bd40:dead:3103::11.8.1").unwrap(),
            2049
        );
        assert_eq!(
            rpcbind::parse_uaddr_port(""),
            Err(NfsError::ProgramNotRegistered)
        );
        assert_eq!(
            rpcbind::parse_uaddr_port("bad-uaddr"),
            Err(NfsError::InvalidUaddr)
        );
    }

    #[test]
    fn multi_fragment_rpc_record_marking_and_rpcbind_decode() {
        let mut body = XdrEncoder::with_capacity(32);
        body.put_string("::.132.175");
        let full = build_rpc_accepted_reply(42, body.as_slice());
        // Strip the single-fragment RM header and split into two TCP record-marking fragments.
        let payload = &full[4..];
        let mid = payload.len() / 2;
        let mut frag1 = Vec::new();
        frag1.extend_from_slice(&(mid as u32).to_be_bytes()); // last=0
        frag1.extend_from_slice(&payload[..mid]);
        let mut frag2 = Vec::new();
        frag2.extend_from_slice(&(0x8000_0000u32 | ((payload.len() - mid) as u32)).to_be_bytes());
        frag2.extend_from_slice(&payload[mid..]);

        let tr = ScriptedTransport::new(&[frag1, frag2]);
        let port = rpcbind::getaddr_port(tr, 42, MOUNT_PROG, MOUNT_VERS_3, "tcp6").unwrap();
        assert_eq!(port, 33_967);
    }

    #[test]
    fn pipelined_read_handles_out_of_order_xids_and_short_reads() {
        let fh = FileHandle::from_slice(&[1, 2, 3, 4]).unwrap();
        let make_read_reply = |xid: u32, data: &[u8], eof: bool| {
            let mut body = XdrEncoder::with_capacity(32 + data.len());
            body.put_u32(0); // NFS3_OK
            body.put_bool(false); // no post_op_attr
            body.put_u32(data.len() as u32);
            body.put_bool(eof);
            body.put_opaque(data);
            build_rpc_accepted_reply(xid, body.as_slice())
        };

        // Request 10_000 bytes with chunk=4096, depth=4 -> XIDs 10 (0..4096), 11 (4096..8192), 12 (8192..10000).
        // Deliver XID 12 FIRST, then XID 10 with a short read of 3000 bytes (triggers retry XID 13 for 3000..4096),
        // then XID 11, then XID 13!
        let expected: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let r12 = make_read_reply(12, &expected[8192..10_000], true);
        let r10_short = make_read_reply(10, &expected[0..3000], false);
        let r11 = make_read_reply(11, &expected[4096..8192], false);
        let r13_tail = make_read_reply(13, &expected[3000..4096], false);

        let tr = ScriptedTransport::new(&[r12, r10_short, r11, r13_tail]);
        let mut client = NfsClient::new(tr, 10, RpcAuth::default());
        let mut dst = vec![0u8; 10_000];
        let got = client
            .read_into_pipelined(&fh, 0, &mut dst, 4096, 4)
            .unwrap();
        assert_eq!(got, 10_000);
        assert_eq!(dst, expected);
    }

    #[test]
    fn mount_v3_and_fsinfo_decode() {
        let mut mnt_body = XdrEncoder::with_capacity(64);
        mnt_body.put_u32(0); // MNT3_OK
        mnt_body.put_opaque(&[0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44]);
        mnt_body.put_u32(1); // 1 auth flavor
        mnt_body.put_u32(1); // AUTH_SYS
        let mnt_tr = ScriptedTransport::new(&[build_rpc_accepted_reply(1, mnt_body.as_slice())]);
        let mnt = mount::mount_v3(mnt_tr, 1, RpcAuth::default(), "/exports-v3/nvme-ai-models")
            .unwrap();
        assert_eq!(mnt.root_fh.len(), 8);
        assert_eq!(mnt.auth_flavors, vec![1]);

        let mut fsi_body = XdrEncoder::with_capacity(64);
        fsi_body.put_u32(0); // NFS3_OK
        fsi_body.put_bool(false); // no post_op_attr
        fsi_body.put_u32(1_048_576); // rtmax
        fsi_body.put_u32(262_144); // rtpref
        fsi_body.put_u32(4096); // rtmult
        fsi_body.put_u32(1_048_576); // wtmax
        fsi_body.put_u32(262_144); // wtpref
        fsi_body.put_u32(4096); // wtmult
        fsi_body.put_u32(16_384); // dtpref
        fsi_body.put_u64(1u64 << 44); // maxfilesize
        fsi_body.put_u32(0); // time_delta.sec
        fsi_body.put_u32(1); // time_delta.nsec
        fsi_body.put_u32(0x1b); // properties
        let fsi_tr = ScriptedTransport::new(&[build_rpc_accepted_reply(5, fsi_body.as_slice())]);
        let mut nfs = NfsClient::new(fsi_tr, 5, RpcAuth::default());
        let info = nfs.fsinfo(&mnt.root_fh).unwrap();
        assert_eq!(info.rtmax, 1_048_576);
        assert_eq!(info.rtpref, 262_144);
        assert_eq!(info.maxfilesize, 1u64 << 44);
    }

    #[test]
    fn stream_file_pipelined_handles_short_non_eof_read_while_pipelined() {
        let fh = FileHandle::from_slice(&[1, 2, 3, 4]).unwrap();
        let make_read_reply = |xid: u32, data: &[u8], eof: bool| {
            let mut body = XdrEncoder::with_capacity(32 + data.len());
            body.put_u32(0); // NFS3_OK
            body.put_bool(false); // no post_op_attr
            body.put_u32(data.len() as u32);
            body.put_bool(eof);
            body.put_opaque(data);
            build_rpc_accepted_reply(xid, body.as_slice())
        };

        // 10_000 bytes with chunk=4096, depth=4 submits XIDs 10 (0..4096), 11 (4096..8192), 12 (8192..10000).
        // XID 10 returns a short non-EOF read (0..3000) while XID 11 & 12 are still in flight.
        // Client must queue gap XID 13 (3000..4096) into the pipeline rather than calling sync read().
        let expected: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let r10_short = make_read_reply(10, &expected[0..3000], false);
        let r11 = make_read_reply(11, &expected[4096..8192], false);
        let r12 = make_read_reply(12, &expected[8192..10_000], true);
        let r13_gap = make_read_reply(13, &expected[3000..4096], false);

        let tr = ScriptedTransport::new(&[r10_short, r11, r12, r13_gap]);
        let mut client = NfsClient::new(tr, 10, RpcAuth::default());
        let mut out = Vec::new();
        let mut expected_off = 0u64;
        let delivered = client
            .stream_file_pipelined(&fh, 0, Some(10_000), 4096, 4, |off, chunk| {
                assert_eq!(off, expected_off);
                expected_off += chunk.len() as u64;
                out.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(delivered, 10_000);
        assert_eq!(out, expected);
    }

    #[test]
    fn lookup_path_resolves_relative_parent_symlink() {
        use crate::xdr::XdrDecoder;

        const FH_ROOT: &[u8] = b"ROOT";
        const FH_SNAPS: &[u8] = b"SNAP";
        const FH_REV1: &[u8] = b"REV1";
        const FH_LINK: &[u8] = b"LINK";
        const FH_BLOBS: &[u8] = b"BLOB";
        const FH_FOO: &[u8] = b"FOO!";

        fn put_fattr(enc: &mut XdrEncoder, ftype: u32) {
            enc.put_u32(ftype); // 1=Reg, 2=Dir, 5=Lnk
            enc.put_u32(0o644);
            enc.put_u32(1);
            enc.put_u32(0);
            enc.put_u32(0);
            enc.put_u64(0);
            enc.put_u64(0);
            enc.put_u32(0);
            enc.put_u32(0);
            enc.put_u64(1);
            enc.put_u64(1);
            for _ in 0..3 {
                enc.put_u32(0);
                enc.put_u32(0);
            }
        }

        struct SymlinkMockTransport {
            rx_queue: VecDeque<u8>,
        }

        impl RpcTransport for SymlinkMockTransport {
            fn send_all(&mut self, buf: &[u8]) -> Result<(), NfsError> {
                let mut dec = XdrDecoder::new(&buf[4..]);
                let xid = dec.get_u32()?;
                let _mtype = dec.get_u32()?;
                let _rpcvers = dec.get_u32()?;
                let _prog = dec.get_u32()?;
                let _vers = dec.get_u32()?;
                let proc_num = dec.get_u32()?;
                let _cred_flav = dec.get_u32()?;
                let _cred_body = dec.get_opaque_slice(400)?;
                let _verf_flav = dec.get_u32()?;
                let _verf_body = dec.get_opaque_slice(400)?;

                let mut body = XdrEncoder::with_capacity(128);
                match proc_num {
                    nfs::NFSPROC3_LOOKUP => {
                        let dir_fh = dec.get_opaque_slice(64)?;
                        let name = dec.get_string(255)?;
                        let (fh, ftype) = match (dir_fh, name.as_str()) {
                            (FH_ROOT, "snapshots") => (FH_SNAPS, 2),
                            (FH_SNAPS, "rev1") => (FH_REV1, 2),
                            (FH_REV1, "model.bin") => (FH_LINK, 5),
                            (FH_ROOT, "blobs") => (FH_BLOBS, 2),
                            (FH_BLOBS, "foo") => (FH_FOO, 1),
                            _ => {
                                body.put_u32(2); // NFS3ERR_NOENT
                                body.put_bool(false);
                                self.rx_queue
                                    .extend(build_rpc_accepted_reply(xid, body.as_slice()));
                                return Ok(());
                            }
                        };
                        body.put_u32(0); // NFS3_OK
                        body.put_opaque(fh);
                        body.put_bool(true);
                        put_fattr(&mut body, ftype);
                        body.put_bool(false);
                    }
                    nfs::NFSPROC3_READLINK => {
                        let fh = dec.get_opaque_slice(64)?;
                        assert_eq!(fh, FH_LINK);
                        body.put_u32(0); // NFS3_OK
                        body.put_bool(false);
                        body.put_string("../../blobs/foo");
                    }
                    other => panic!("unexpected proc {other}"),
                }
                self.rx_queue
                    .extend(build_rpc_accepted_reply(xid, body.as_slice()));
                Ok(())
            }

            fn recv_exact(&mut self, buf: &mut [u8]) -> Result<(), NfsError> {
                if self.rx_queue.len() < buf.len() {
                    return Err(NfsError::Transport);
                }
                for b in buf.iter_mut() {
                    *b = self.rx_queue.pop_front().unwrap();
                }
                Ok(())
            }
        }

        let root = FileHandle::from_slice(FH_ROOT).unwrap();
        let mut client = NfsClient::new(
            SymlinkMockTransport {
                rx_queue: VecDeque::new(),
            },
            1,
            RpcAuth::None,
        );
        let res = client
            .lookup_path(&root, "snapshots/rev1/model.bin")
            .unwrap();
        assert_eq!(res.fh.as_slice(), FH_FOO);
    }

    #[test]
    fn recv_reply_rejects_zero_length_non_last_rm_fragment() {
        let mut bad_frag = Vec::new();
        bad_frag.extend_from_slice(&0u32.to_be_bytes()); // last=0, frag_len=0
        let valid_tail = build_rpc_accepted_reply(1, &[]);
        let tr = ScriptedTransport::new(&[bad_frag, valid_tail]);
        let mut rpc = RpcClient::new(tr, 1, RpcAuth::None);
        assert_eq!(rpc.recv_reply(), Err(NfsError::MalformedXdr));
    }

    #[test]
    fn lookup_path_parent_on_empty_stack_issues_dotdot_lookup() {
        use crate::xdr::XdrDecoder;

        const FH_SUBDIR: &[u8] = b"SUBD";
        const FH_PARENT: &[u8] = b"PRNT";
        const FH_SIBLING: &[u8] = b"SIB!";

        fn put_fattr(enc: &mut XdrEncoder, ftype: u32) {
            enc.put_u32(ftype);
            enc.put_u32(0o644);
            enc.put_u32(1);
            enc.put_u32(0);
            enc.put_u32(0);
            enc.put_u64(0);
            enc.put_u64(0);
            enc.put_u32(0);
            enc.put_u32(0);
            enc.put_u64(1);
            enc.put_u64(1);
            for _ in 0..3 {
                enc.put_u32(0);
                enc.put_u32(0);
            }
        }

        struct DotDotTransport {
            rx_queue: VecDeque<u8>,
            saw_dotdot: bool,
        }

        impl RpcTransport for DotDotTransport {
            fn send_all(&mut self, buf: &[u8]) -> Result<(), NfsError> {
                let mut dec = XdrDecoder::new(&buf[4..]);
                let xid = dec.get_u32()?;
                for _ in 0..4 {
                    let _ = dec.get_u32()?;
                }
                let proc_num = dec.get_u32()?;
                let _ = dec.get_u32()?;
                let _ = dec.get_opaque_slice(400)?;
                let _ = dec.get_u32()?;
                let _ = dec.get_opaque_slice(400)?;

                assert_eq!(proc_num, nfs::NFSPROC3_LOOKUP);
                let dir_fh = dec.get_opaque_slice(64)?;
                let name = dec.get_string(255)?;
                let mut body = XdrEncoder::with_capacity(128);
                let (fh, ftype) = match (dir_fh, name.as_str()) {
                    (FH_SUBDIR, "..") => {
                        self.saw_dotdot = true;
                        (FH_PARENT, 2)
                    }
                    (FH_PARENT, "sibling.bin") => (FH_SIBLING, 1),
                    _ => panic!("unexpected lookup ({dir_fh:?}, {name})"),
                };
                body.put_u32(0);
                body.put_opaque(fh);
                body.put_bool(true);
                put_fattr(&mut body, ftype);
                body.put_bool(false);
                self.rx_queue
                    .extend(build_rpc_accepted_reply(xid, body.as_slice()));
                Ok(())
            }

            fn recv_exact(&mut self, buf: &mut [u8]) -> Result<(), NfsError> {
                if self.rx_queue.len() < buf.len() {
                    return Err(NfsError::Transport);
                }
                for b in buf.iter_mut() {
                    *b = self.rx_queue.pop_front().unwrap();
                }
                Ok(())
            }
        }

        let subdir = FileHandle::from_slice(FH_SUBDIR).unwrap();
        let mut client = NfsClient::new(
            DotDotTransport {
                rx_queue: VecDeque::new(),
                saw_dotdot: false,
            },
            1,
            RpcAuth::None,
        );
        let res = client.lookup_path(&subdir, "../sibling.bin").unwrap();
        assert_eq!(res.fh.as_slice(), FH_SIBLING);
        assert!(client.into_transport().saw_dotdot);
    }

    #[test]
    fn lookup_path_rejects_empty_symlink_target() {
        use crate::xdr::XdrDecoder;

        const FH_ROOT: &[u8] = b"ROOT";
        const FH_LINK: &[u8] = b"LINK";

        fn put_fattr(enc: &mut XdrEncoder, ftype: u32) {
            enc.put_u32(ftype);
            enc.put_u32(0o777);
            enc.put_u32(1);
            enc.put_u32(0);
            enc.put_u32(0);
            enc.put_u64(0);
            enc.put_u64(0);
            enc.put_u32(0);
            enc.put_u32(0);
            enc.put_u64(1);
            enc.put_u64(1);
            for _ in 0..3 {
                enc.put_u32(0);
                enc.put_u32(0);
            }
        }

        struct EmptyLinkTransport {
            rx_queue: VecDeque<u8>,
        }

        impl RpcTransport for EmptyLinkTransport {
            fn send_all(&mut self, buf: &[u8]) -> Result<(), NfsError> {
                let mut dec = XdrDecoder::new(&buf[4..]);
                let xid = dec.get_u32()?;
                for _ in 0..4 {
                    let _ = dec.get_u32()?;
                }
                let proc_num = dec.get_u32()?;
                let _ = dec.get_u32()?;
                let _ = dec.get_opaque_slice(400)?;
                let _ = dec.get_u32()?;
                let _ = dec.get_opaque_slice(400)?;

                let mut body = XdrEncoder::with_capacity(128);
                match proc_num {
                    nfs::NFSPROC3_LOOKUP => {
                        let _dir_fh = dec.get_opaque_slice(64)?;
                        let name = dec.get_string(255)?;
                        assert_eq!(name, "badlink");
                        body.put_u32(0);
                        body.put_opaque(FH_LINK);
                        body.put_bool(true);
                        put_fattr(&mut body, 5); // FileType::Lnk
                        body.put_bool(false);
                    }
                    nfs::NFSPROC3_READLINK => {
                        let fh = dec.get_opaque_slice(64)?;
                        assert_eq!(fh, FH_LINK);
                        body.put_u32(0);
                        body.put_bool(false);
                        body.put_string("");
                    }
                    other => panic!("unexpected proc {other} (must not fall through to GETATTR)"),
                }
                self.rx_queue
                    .extend(build_rpc_accepted_reply(xid, body.as_slice()));
                Ok(())
            }

            fn recv_exact(&mut self, buf: &mut [u8]) -> Result<(), NfsError> {
                if self.rx_queue.len() < buf.len() {
                    return Err(NfsError::Transport);
                }
                for b in buf.iter_mut() {
                    *b = self.rx_queue.pop_front().unwrap();
                }
                Ok(())
            }
        }

        let root = FileHandle::from_slice(FH_ROOT).unwrap();
        let mut client = NfsClient::new(
            EmptyLinkTransport {
                rx_queue: VecDeque::new(),
            },
            1,
            RpcAuth::None,
        );
        assert_eq!(
            client.lookup_path(&root, "badlink"),
            Err(NfsError::MalformedXdr)
        );
    }
}
