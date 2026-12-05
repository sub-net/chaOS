//! RFC 1833 RPCBIND v3/v4 (`program = 100000`) `RPCBPROC_GETADDR` client for IPv6 (`tcp6`).

use crate::NfsError;
use crate::rpc::{RpcAuth, RpcClient, RpcTransport};
use crate::xdr::{XdrDecoder, XdrEncoder};

pub const RPCB_PROG: u32 = 100_000;
pub const RPCB_VERS_3: u32 = 3;
pub const RPCB_VERS_4: u32 = 4;
pub const RPCBPROC_GETADDR: u32 = 3;

/// Default well-known RPCBIND / portmapper TCP port.
pub const RPCBIND_PORT: u16 = 111;

/// Query `RPCBPROC_GETADDR` on an already-connected RPCBIND TCP transport (usually port 111)
/// for `(prog, vers, netid)` (for example `(MOUNT_PROG, 3, "tcp6")`) and parse the TCP port
/// from the returned RFC 1833 universal address (e.g. `"::.132.175"` -> `33967`).
pub fn getaddr_port<T: RpcTransport>(
    transport: T,
    initial_xid: u32,
    prog: u32,
    vers: u32,
    netid: &str,
) -> Result<u16, NfsError> {
    let mut rpc = RpcClient::new(transport, initial_xid, RpcAuth::None);
    let mut args = XdrEncoder::with_capacity(64);
    args.put_u32(prog);
    args.put_u32(vers);
    args.put_string(netid);
    args.put_string(""); // r_addr hint (empty)
    args.put_string(""); // r_owner (empty)

    let (buf, off) = match rpc.call(RPCB_PROG, RPCB_VERS_3, RPCBPROC_GETADDR, args.as_slice()) {
        Ok(reply) => reply,
        Err(NfsError::RpcProgMismatch { low, high })
            if low <= RPCB_VERS_4 && RPCB_VERS_4 <= high =>
        {
            rpc.call(RPCB_PROG, RPCB_VERS_4, RPCBPROC_GETADDR, args.as_slice())?
        }
        Err(e) => return Err(e),
    };
    let mut dec = XdrDecoder::new(&buf[off..]);
    let uaddr = dec.get_string(256)?;
    parse_uaddr_port(&uaddr)
}

/// Parse the 16-bit TCP/UDP port from an RFC 1833 / RFC 5665 universal address
/// (`"<ip>.<p1>.<p2>"`, such as `"::.132.175"` or `"2a10:bd40:dead:3103::11.8.1"`).
pub fn parse_uaddr_port(uaddr: &str) -> Result<u16, NfsError> {
    if uaddr.is_empty() {
        return Err(NfsError::ProgramNotRegistered);
    }
    let (prefix, p2_str) = uaddr.rsplit_once('.').ok_or(NfsError::InvalidUaddr)?;
    let (_addr, p1_str) = prefix.rsplit_once('.').ok_or(NfsError::InvalidUaddr)?;
    let p1: u16 = p1_str.parse::<u8>().map_err(|_| NfsError::InvalidUaddr)? as u16;
    let p2: u16 = p2_str.parse::<u8>().map_err(|_| NfsError::InvalidUaddr)? as u16;
    let port = (p1 << 8) | p2;
    if port == 0 {
        return Err(NfsError::ProgramNotRegistered);
    }
    Ok(port)
}
