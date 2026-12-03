//! RFC 1813 Appendix I MOUNT v3 (`program = 100005`, `version = 3`) client.

use alloc::string::String;
use alloc::vec::Vec;

use crate::rpc::{RpcAuth, RpcClient, RpcTransport};
use crate::xdr::{NFS3_FHSIZE, XdrDecoder, XdrEncoder};
use crate::{FileHandle, NfsError};

pub const MOUNT_PROG: u32 = 100_005;
pub const MOUNT_VERS_3: u32 = 3;

pub const MOUNTPROC3_NULL: u32 = 0;
pub const MOUNTPROC3_MNT: u32 = 1;
pub const MOUNTPROC3_UMNT: u32 = 3;
pub const MOUNTPROC3_EXPORT: u32 = 5;

/// MOUNT v3 `mountstat3` status codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MountStatus {
    Ok,
    Perm,
    NoEnt,
    Io,
    Acces,
    NotDir,
    Inval,
    NameTooLong,
    NotSupp,
    ServerFault,
    Other(u32),
}

impl From<u32> for MountStatus {
    fn from(code: u32) -> Self {
        match code {
            0 => Self::Ok,
            1 => Self::Perm,
            2 => Self::NoEnt,
            5 => Self::Io,
            13 => Self::Acces,
            20 => Self::NotDir,
            22 => Self::Inval,
            63 => Self::NameTooLong,
            10_004 => Self::NotSupp,
            10_006 => Self::ServerFault,
            other => Self::Other(other),
        }
    }
}

/// Result of `MOUNTPROC3_MNT`: the export root file handle and server-accepted auth flavors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountReply {
    pub root_fh: FileHandle,
    pub auth_flavors: Vec<u32>,
}

/// One export entry returned by `MOUNTPROC3_EXPORT`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportEntry {
    pub dir: String,
    pub groups: Vec<String>,
}

/// Mount an NFSv3 export path (`MOUNTPROC3_MNT`) and return the root [`FileHandle`].
pub fn mount_v3<T: RpcTransport>(
    transport: T,
    initial_xid: u32,
    auth: RpcAuth,
    export_path: &str,
) -> Result<MountReply, NfsError> {
    let mut rpc = RpcClient::new(transport, initial_xid, auth);
    let mut args = XdrEncoder::with_capacity(16 + export_path.len());
    args.put_string(export_path);

    let (buf, off) = rpc.call(MOUNT_PROG, MOUNT_VERS_3, MOUNTPROC3_MNT, args.as_slice())?;
    let mut dec = XdrDecoder::new(&buf[off..]);
    let status = MountStatus::from(dec.get_u32()?);
    if status != MountStatus::Ok {
        return Err(NfsError::Mount(status));
    }
    let fh_bytes = dec.get_opaque_slice(NFS3_FHSIZE)?;
    let root_fh = FileHandle::from_slice(fh_bytes)?;
    let flavor_count = dec.get_u32()? as usize;
    if flavor_count > 64 {
        return Err(NfsError::MalformedXdr);
    }
    let mut auth_flavors = Vec::with_capacity(flavor_count);
    for _ in 0..flavor_count {
        auth_flavors.push(dec.get_u32()?);
    }
    Ok(MountReply {
        root_fh,
        auth_flavors,
    })
}

/// Unmount an NFSv3 export path (`MOUNTPROC3_UMNT`).
pub fn umount_v3<T: RpcTransport>(
    transport: T,
    initial_xid: u32,
    auth: RpcAuth,
    export_path: &str,
) -> Result<(), NfsError> {
    let mut rpc = RpcClient::new(transport, initial_xid, auth);
    let mut args = XdrEncoder::with_capacity(16 + export_path.len());
    args.put_string(export_path);
    let _ = rpc.call(MOUNT_PROG, MOUNT_VERS_3, MOUNTPROC3_UMNT, args.as_slice())?;
    Ok(())
}

/// List server exports (`MOUNTPROC3_EXPORT`, equivalent to `showmount -e`).
pub fn export_list<T: RpcTransport>(
    transport: T,
    initial_xid: u32,
) -> Result<Vec<ExportEntry>, NfsError> {
    let mut rpc = RpcClient::new(transport, initial_xid, RpcAuth::None);
    let (buf, off) = rpc.call(MOUNT_PROG, MOUNT_VERS_3, MOUNTPROC3_EXPORT, &[])?;
    let mut dec = XdrDecoder::new(&buf[off..]);
    let mut exports = Vec::new();
    while dec.get_bool()? {
        let dir = dec.get_string(1024)?;
        let mut groups = Vec::new();
        while dec.get_bool()? {
            groups.push(dec.get_string(255)?);
        }
        exports.push(ExportEntry { dir, groups });
    }
    Ok(exports)
}
