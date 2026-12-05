#![cfg_attr(any(target_os = "uefi", target_os = "none"), no_std)]
#![cfg_attr(any(target_os = "uefi", target_os = "none"), no_main)]

//! Live QEMU PVH end-to-end proof for the `chaOS` `nfsv3` extension (`feature = "nfsv3"`).
//!
//! - When compiled for `x86_64-unknown-none` (PVH ELF), boots Ring-0 `chaOS`, discovers
//!   `mountd` via RPCBIND v3 (`tcp6`), mounts `/exports-v3/nvme-ai-models` from a privileged
//!   source port (`< 1024`), inspects `FSINFO` and `READDIRPLUS`, reads `config.json`, follows
//!   a symlink via `READLINK`, streams a 4 MiB synthetic LLM weight shard via pipelined
//!   `NFSPROC3_READ` (`depth = 4`, MTU 9000 jumbo frames), verifies its FNV-1a checksum, and
//!   cleanly calls `MOUNTPROC3_UMNT`.
//! - When compiled for the host target:
//!   - `nfsv3_smoke <host.sock> <guest.sock>` runs a `smoltcp` IPv6 MTU-9000 RFC 1833 / RFC 1813
//!     RPCBIND + MOUNT v3 + NFSv3 server over QEMU `-netdev dgram`.
//!   - `nfsv3_smoke --probe-real <ipv6-addr>` runs live read-only wire probes (`RPCBPROC_GETADDR`,
//!     `MOUNTPROC3_EXPORT`, `NFSPROC3_NULL`) against a real IPv6 NFSv3 server such as `nfs01`.

const WEIGHT_SHARD_LEN: usize = 4 * 1024 * 1024;
const EXPORT_PATH: &str = "/exports-v3/nvme-ai-models";
const CONFIG_JSON: &[u8] = br#"{"model_type":"chaos-llm","hidden_size":8192,"dtype":"bf16"}"#;

#[inline]
const fn shard_byte(offset: usize) -> u8 {
    let x = (offset as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_left(17);
    (x ^ (x >> 32)) as u8
}

#[cfg(any(target_os = "uefi", target_os = "none"))]
#[inline]
fn fnv1a_update(mut hash: u64, data: &[u8]) -> u64 {
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(any(target_os = "uefi", target_os = "none"))]
fn expected_shard_fnv64() -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut chunk = [0u8; 4096];
    let mut off = 0usize;
    while off < WEIGHT_SHARD_LEN {
        let take = (WEIGHT_SHARD_LEN - off).min(chunk.len());
        for (i, b) in chunk[..take].iter_mut().enumerate() {
            *b = shard_byte(off + i);
        }
        hash = fnv1a_update(hash, &chunk[..take]);
        off += take;
    }
    hash
}

#[cfg(any(target_os = "uefi", target_os = "none"))]
mod guest {
    extern crate alloc;

    use chaos::ipv6::smoltcp::wire::Ipv6Address;
    use chaos::nfsv3::{ChaosNfsMount, NfsClientConfig};
    use chaos::{BootContext, Module, kprintln};

    use super::{CONFIG_JSON, EXPORT_PATH, WEIGHT_SHARD_LEN, expected_shard_fnv64, fnv1a_update};

    struct NfsSmokeModule;

    impl Module for NfsSmokeModule {
        const NAME: &'static str = "chaos-nfsv3-smoke";
        const VERSION: &'static str = "0.1.0";

        fn run(ctx: &mut BootContext) -> ! {
            let Some(ref mut net) = ctx.net else {
                kprintln!("[nfsv3] FAIL: ipv6 netstack missing");
                chaos::halt();
            };

            let guest_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x10);
            let server_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x01);
            net.add_ipv6_cidr(guest_ip, 64);
            net.set_default_gateway_v6(server_ip);

            let mut cfg = NfsClientConfig::new(server_ip, EXPORT_PATH);
            cfg.read_chunk_size = 256 * 1024;
            cfg.pipeline_depth = 4;
            cfg.tcp_rx_buf = 512 * 1024;

            kprintln!(
                "[nfsv3] connecting server=[{}] export={} mtu={} priv_ports={}",
                server_ip,
                EXPORT_PATH,
                net.ip_mtu(),
                cfg.privileged_ports
            );

            let mut mount = match ChaosNfsMount::connect(net, &cfg) {
                Ok(m) => m,
                Err(e) => {
                    kprintln!("[nfsv3] FAIL: connect {:?}", e);
                    chaos::halt();
                }
            };

            let info = mount.fsinfo();
            kprintln!(
                "[nfsv3] mounted mount_port={} rtmax={} rtpref={} chunk={}",
                mount.mount_port(),
                info.rtmax,
                info.rtpref,
                mount.chunk_size()
            );

            // 1. Directory listing via READDIRPLUS
            let root_fh = mount.root_fh().clone();
            let entries = match mount.readdirplus(&root_fh) {
                Ok(v) => v,
                Err(e) => {
                    kprintln!("[nfsv3] FAIL: readdirplus {:?}", e);
                    chaos::halt();
                }
            };
            let has_config = entries.iter().any(|e| e.name == "config.json");
            let has_shard = entries
                .iter()
                .any(|e| e.name == "model-00001-of-00001.safetensors");
            let has_link = entries.iter().any(|e| e.name == "latest.safetensors");
            if !(has_config && has_shard && has_link) {
                kprintln!("[nfsv3] FAIL: readdirplus missing entries ({})", entries.len());
                chaos::halt();
            }
            kprintln!("[nfsv3] readdirplus=OK entries={}", entries.len());

            // 2. Small config read via lookup_path + read_all
            let cfg_res = match mount.lookup_path("config.json") {
                Ok(r) => r,
                Err(e) => {
                    kprintln!("[nfsv3] FAIL: lookup config.json {:?}", e);
                    chaos::halt();
                }
            };
            let cfg_bytes = match mount.read_all(&cfg_res.fh, 64 * 1024) {
                Ok(b) => b,
                Err(e) => {
                    kprintln!("[nfsv3] FAIL: read_all config.json {:?}", e);
                    chaos::halt();
                }
            };
            if cfg_bytes.as_slice() != CONFIG_JSON {
                kprintln!("[nfsv3] FAIL: config.json mismatch");
                chaos::halt();
            }
            kprintln!("[nfsv3] config_json=OK len={}", cfg_bytes.len());

            // 3. Symlink resolution + pipelined streaming weight read (4 MiB)
            let shard_res = match mount.lookup_path("latest.safetensors") {
                Ok(r) => r,
                Err(e) => {
                    kprintln!("[nfsv3] FAIL: lookup symlink {:?}", e);
                    chaos::halt();
                }
            };

            let t0 = chaos::time::now_ns();
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut expected_off = 0u64;
            let mut chunk_count = 0u32;
            let streamed = match mount.stream_file(&shard_res.fh, 0, None, |off, data| {
                if off != expected_off {
                    return Err(chaos::nfsv3::NfsError::CallbackFailed);
                }
                hash = fnv1a_update(hash, data);
                expected_off += data.len() as u64;
                chunk_count += 1;
                Ok(())
            }) {
                Ok(n) => n,
                Err(e) => {
                    kprintln!("[nfsv3] FAIL: stream_file {:?}", e);
                    chaos::halt();
                }
            };
            let elapsed_us = (chaos::time::now_ns().saturating_sub(t0) / 1_000).max(1);
            let mb_s = streamed / elapsed_us;

            let want_hash = expected_shard_fnv64();
            if streamed != WEIGHT_SHARD_LEN as u64 || hash != want_hash {
                kprintln!(
                    "[nfsv3] FAIL: shard verify bytes={} (want {}) hash={:#018x} (want {:#018x})",
                    streamed,
                    WEIGHT_SHARD_LEN,
                    hash,
                    want_hash
                );
                chaos::halt();
            }

            if let Err(e) = mount.unmount() {
                kprintln!("[nfsv3] FAIL: unmount {:?}", e);
                chaos::halt();
            }

            kprintln!(
                "[nfsv3] PROOF_OK bytes={} chunks={} fnv64={:#018x} elapsed_ms={} mb_s={}",
                streamed,
                chunk_count,
                hash,
                elapsed_us / 1_000,
                mb_s
            );
            chaos::halt()
        }
    }

    chaos::entry!(NfsSmokeModule);
}

#[cfg(not(any(target_os = "uefi", target_os = "none")))]
fn main() {
    use std::collections::VecDeque;
    use std::io::{Read, Write};
    use std::net::{Ipv6Addr, SocketAddr, TcpStream};
    use std::os::unix::net::UnixDatagram;
    use std::path::PathBuf;
    use std::time::{Duration, Instant as StdInstant};

    use chaos::ipv6::smoltcp::iface::{Config, Interface, SocketSet};
    use chaos::ipv6::smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
    use chaos::ipv6::smoltcp::socket::tcp;
    use chaos::ipv6::smoltcp::time::Instant;
    use chaos::ipv6::smoltcp::wire::{
        EthernetAddress, HardwareAddress, IpCidr, Ipv6Address, Ipv6Cidr,
    };
    use chaos::nfsv3::xdr::{XdrDecoder, XdrEncoder};
    use chaos::nfsv3::{
        MOUNT_PROG, MOUNT_VERS_3, NFS_PORT, NFS_PROG, NFS_VERS_3, NfsClient, NfsError, RPCB_PROG,
        RPCB_VERS_3, RPCBIND_PORT, RpcAuth, RpcTransport, build_rpc_accepted_reply, mount, nfs,
        rpcbind,
    };

    let args: Vec<String> = std::env::args().collect();

    // Live real-server read-only probe mode (`nfsv3_smoke --probe-real 2a10:bd40:dead:3103::11`)
    if args.len() == 3 && args[1] == "--probe-real" {
        struct StdTcpTransport(TcpStream);
        impl RpcTransport for StdTcpTransport {
            fn send_all(&mut self, buf: &[u8]) -> Result<(), NfsError> {
                self.0.write_all(buf).map_err(|_| NfsError::Transport)
            }
            fn recv_exact(&mut self, buf: &mut [u8]) -> Result<(), NfsError> {
                self.0.read_exact(buf).map_err(|_| NfsError::Transport)
            }
        }

        let ip: Ipv6Addr = args[2].parse().expect("valid IPv6 address");
        let connect = |port: u16| -> StdTcpTransport {
            let s = TcpStream::connect_timeout(&SocketAddr::from((ip, port)), Duration::from_secs(5))
                .unwrap_or_else(|e| panic!("connect [{ip}]:{port} failed: {e}"));
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
            StdTcpTransport(s)
        };

        let mount_port =
            rpcbind::getaddr_port(connect(RPCBIND_PORT), 100, MOUNT_PROG, MOUNT_VERS_3, "tcp6")
                .expect("RPCBPROC_GETADDR(MOUNT, 3, tcp6) failed");
        println!("probe_real rpcbind mount_v3_tcp6_port={mount_port}");

        let exports = mount::export_list(connect(mount_port), 200)
            .expect("MOUNTPROC3_EXPORT failed");
        println!("probe_real mount_export count={}", exports.len());
        for ex in &exports {
            if ex.dir.contains("ai-models") {
                println!("probe_real export dir={} groups={}", ex.dir, ex.groups.len());
            }
        }

        let mut nfs_client = NfsClient::new(connect(NFS_PORT), 300, RpcAuth::None);
        nfs_client.null().expect("NFSPROC3_NULL failed");
        println!("probe_real nfs_null=OK");
        return;
    }

    assert!(
        args.len() >= 3,
        "usage: nfsv3_smoke <host.sock> <guest.sock> | --probe-real <ipv6>"
    );
    let host_sock = PathBuf::from(&args[1]);
    let guest_sock = PathBuf::from(&args[2]);
    let _ = std::fs::remove_file(&host_sock);

    let ud = UnixDatagram::bind(&host_sock).expect("bind host dgram sock");
    ud.set_nonblocking(true).unwrap();

    struct DgramEth {
        sock: UnixDatagram,
        peer: PathBuf,
    }
    struct DgramRx(Vec<u8>);
    impl RxToken for DgramRx {
        fn consume<R, F>(self, f: F) -> R
        where
            F: FnOnce(&[u8]) -> R,
        {
            f(&self.0)
        }
    }
    struct DgramTx<'a>(&'a UnixDatagram, &'a PathBuf);
    impl TxToken for DgramTx<'_> {
        fn consume<R, F>(self, len: usize, f: F) -> R
        where
            F: FnOnce(&mut [u8]) -> R,
        {
            let mut buf = vec![0u8; len];
            let res = f(&mut buf);
            let _ = self.0.send_to(&buf, self.1);
            res
        }
    }
    impl Device for DgramEth {
        type RxToken<'a> = DgramRx where Self: 'a;
        type TxToken<'a> = DgramTx<'a> where Self: 'a;

        fn receive(&mut self, _ts: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
            let mut buf = vec![0u8; 16_384];
            match self.sock.recv(&mut buf) {
                Ok(n) if n > 0 => {
                    buf.truncate(n);
                    Some((DgramRx(buf), DgramTx(&self.sock, &self.peer)))
                }
                _ => None,
            }
        }
        fn transmit(&mut self, _ts: Instant) -> Option<Self::TxToken<'_>> {
            Some(DgramTx(&self.sock, &self.peer))
        }
        fn capabilities(&self) -> DeviceCapabilities {
            let mut caps = DeviceCapabilities::default();
            caps.medium = Medium::Ethernet;
            caps.max_transmission_unit = 14 + 9000;
            caps
        }
    }

    let mut dev = DgramEth {
        sock: ud,
        peer: guest_sock.clone(),
    };
    let mac = EthernetAddress([0x02, 0xca, 0xfe, 0x00, 0x00, 0x01]);
    let t_start = StdInstant::now();
    let now_ts = || Instant::from_micros(t_start.elapsed().as_micros() as i64);

    let mut cfg = Config::new(HardwareAddress::Ethernet(mac));
    cfg.random_seed = 0x5150_4e46_5333_0001;
    let mut iface = Interface::new(cfg, &mut dev, now_ts());
    let server_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x01);
    iface.update_ip_addrs(|addrs| {
        let _ = addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(server_ip, 64)));
        let _ = addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(
            chaos::ipv6::eui64_link_local(mac.0),
            64,
        )));
    });

    const MOCK_MOUNT_PORT: u16 = 33_967; // 132 * 256 + 175 -> "::.132.175"

    let mk_sock = |rx: usize, tx: usize| {
        let mut s = tcp::Socket::new(
            tcp::SocketBuffer::new(vec![0u8; rx]),
            tcp::SocketBuffer::new(vec![0u8; tx]),
        );
        s.set_nagle_enabled(false);
        s
    };

    let mut sockets = SocketSet::new(vec![]);
    let h_rpcb = sockets.add(mk_sock(32 * 1024, 32 * 1024));
    let h_mount = sockets.add(mk_sock(32 * 1024, 32 * 1024));
    let h_nfs = sockets.add(mk_sock(64 * 1024, 1024 * 1024));

    sockets.get_mut::<tcp::Socket>(h_rpcb).listen(RPCBIND_PORT).unwrap();
    sockets.get_mut::<tcp::Socket>(h_mount).listen(MOCK_MOUNT_PORT).unwrap();
    sockets.get_mut::<tcp::Socket>(h_nfs).listen(NFS_PORT).unwrap();

    // Signal readiness to the wrapper script before QEMU boots.
    let ready_flag = format!("{}.ready", host_sock.display());
    std::fs::write(&ready_flag, b"ok").unwrap();

    // Synthetic NFSv3 export file handles:
    const FH_ROOT: &[u8] = b"CHAOS_ROOT_FH001";
    const FH_CFG: &[u8] = b"CHAOS_CFG__FH002";
    const FH_SHARD: &[u8] = b"CHAOS_SHRD_FH003";
    const FH_LINK: &[u8] = b"CHAOS_LINK_FH004";

    fn put_fattr3(enc: &mut XdrEncoder, ftype: u32, size: u64, fileid: u64) {
        enc.put_u32(ftype); // ftype
        enc.put_u32(if ftype == 2 { 0o755 } else { 0o644 }); // mode
        enc.put_u32(1); // nlink
        enc.put_u32(0); // uid
        enc.put_u32(0); // gid
        enc.put_u64(size); // size
        enc.put_u64(size); // used
        enc.put_u32(0); // rdev1
        enc.put_u32(0); // rdev2
        enc.put_u64(1); // fsid
        enc.put_u64(fileid); // fileid
        for _ in 0..3 {
            enc.put_u32(1_795_000_000);
            enc.put_u32(0);
        }
    }

    struct StreamState {
        rx_buf: Vec<u8>,
        tx_queue: VecDeque<u8>,
    }
    impl StreamState {
        fn new() -> Self {
            Self {
                rx_buf: Vec::new(),
                tx_queue: VecDeque::new(),
            }
        }
        fn pop_rpc_record(&mut self) -> Option<Vec<u8>> {
            if self.rx_buf.len() < 4 {
                return None;
            }
            let rm = u32::from_be_bytes([
                self.rx_buf[0],
                self.rx_buf[1],
                self.rx_buf[2],
                self.rx_buf[3],
            ]);
            let len = (rm & 0x7FFF_FFFF) as usize;
            if self.rx_buf.len() < 4 + len {
                return None;
            }
            let payload = self.rx_buf[4..4 + len].to_vec();
            self.rx_buf.drain(..4 + len);
            Some(payload)
        }
    }

    fn parse_call(payload: &[u8]) -> (u32, u32, u32, u32, usize) {
        let mut dec = XdrDecoder::new(payload);
        let xid = dec.get_u32().unwrap();
        let mtype = dec.get_u32().unwrap();
        assert_eq!(mtype, 0, "expected RPC CALL");
        let rpcvers = dec.get_u32().unwrap();
        assert_eq!(rpcvers, 2, "expected RPC v2");
        let prog = dec.get_u32().unwrap();
        let vers = dec.get_u32().unwrap();
        let proc_num = dec.get_u32().unwrap();
        let _cred_flav = dec.get_u32().unwrap();
        let _cred_body = dec.get_opaque_slice(400).unwrap();
        let _verf_flav = dec.get_u32().unwrap();
        let _verf_body = dec.get_opaque_slice(400).unwrap();
        (xid, prog, vers, proc_num, dec.position())
    }

    let mut st_rpcb = StreamState::new();
    let mut st_mount = StreamState::new();
    let mut st_nfs = StreamState::new();

    let mut saw_rpcbind = false;
    let mut saw_priv_mount = false;
    let mut saw_priv_nfs = false;
    let mut saw_umnt = false;
    let mut reads_served = 0u32;

    let deadline = StdInstant::now() + Duration::from_secs(20);
    while StdInstant::now() < deadline {
        iface.poll(now_ts(), &mut dev, &mut sockets);

        // Pump RPCBIND (port 111)
        {
            let sock = sockets.get_mut::<tcp::Socket>(h_rpcb);
            if sock.can_recv() {
                let mut tmp = [0u8; 4096];
                if let Ok(n) = sock.recv_slice(&mut tmp) {
                    st_rpcb.rx_buf.extend_from_slice(&tmp[..n]);
                }
            }
            while let Some(rec) = st_rpcb.pop_rpc_record() {
                let (xid, prog, vers, proc_num, off) = parse_call(&rec);
                assert_eq!(prog, RPCB_PROG);
                assert_eq!(vers, RPCB_VERS_3);
                assert_eq!(proc_num, rpcbind::RPCBPROC_GETADDR);
                let mut dec = XdrDecoder::new(&rec[off..]);
                let q_prog = dec.get_u32().unwrap();
                let q_vers = dec.get_u32().unwrap();
                let q_netid = dec.get_string(64).unwrap();
                assert_eq!((q_prog, q_vers, q_netid.as_str()), (MOUNT_PROG, MOUNT_VERS_3, "tcp6"));
                saw_rpcbind = true;
                let mut body = XdrEncoder::with_capacity(32);
                body.put_string("::.132.175");
                st_rpcb.tx_queue.extend(build_rpc_accepted_reply(xid, body.as_slice()));
            }
            while sock.can_send() && !st_rpcb.tx_queue.is_empty() {
                let slice = st_rpcb.tx_queue.as_slices().0;
                if let Ok(n) = sock.send_slice(slice) {
                    if n == 0 {
                        break;
                    }
                    st_rpcb.tx_queue.drain(..n);
                } else {
                    break;
                }
            }
            if sock.state() == tcp::State::CloseWait && st_rpcb.tx_queue.is_empty() {
                sock.close();
            }
            if !sock.is_open() {
                st_rpcb = StreamState::new();
                sock.listen(RPCBIND_PORT).unwrap();
            }
        }

        // Pump MOUNT v3 (port 33967)
        {
            let sock = sockets.get_mut::<tcp::Socket>(h_mount);
            if let Some(ep) = sock.remote_endpoint()
                && ep.port < 1024
            {
                saw_priv_mount = true;
            }
            if sock.can_recv() {
                let mut tmp = [0u8; 4096];
                if let Ok(n) = sock.recv_slice(&mut tmp) {
                    st_mount.rx_buf.extend_from_slice(&tmp[..n]);
                }
            }
            while let Some(rec) = st_mount.pop_rpc_record() {
                let (xid, prog, vers, proc_num, off) = parse_call(&rec);
                assert_eq!((prog, vers), (MOUNT_PROG, MOUNT_VERS_3));
                let mut dec = XdrDecoder::new(&rec[off..]);
                let path = dec.get_string(1024).unwrap();
                assert_eq!(path, EXPORT_PATH);
                match proc_num {
                    mount::MOUNTPROC3_MNT => {
                        let mut body = XdrEncoder::with_capacity(64);
                        body.put_u32(0); // MNT3_OK
                        body.put_opaque(FH_ROOT);
                        body.put_u32(1); // 1 auth flavor
                        body.put_u32(1); // AUTH_SYS
                        st_mount.tx_queue.extend(build_rpc_accepted_reply(xid, body.as_slice()));
                    }
                    mount::MOUNTPROC3_UMNT => {
                        saw_umnt = true;
                        st_mount.tx_queue.extend(build_rpc_accepted_reply(xid, &[]));
                    }
                    other => panic!("unexpected MOUNT proc {other}"),
                }
            }
            while sock.can_send() && !st_mount.tx_queue.is_empty() {
                let slice = st_mount.tx_queue.as_slices().0;
                if let Ok(n) = sock.send_slice(slice) {
                    if n == 0 {
                        break;
                    }
                    st_mount.tx_queue.drain(..n);
                } else {
                    break;
                }
            }
            if sock.state() == tcp::State::CloseWait && st_mount.tx_queue.is_empty() {
                sock.close();
            }
            if !sock.is_open() {
                st_mount = StreamState::new();
                sock.listen(MOCK_MOUNT_PORT).unwrap();
            }
        }

        // Pump NFS v3 (port 2049)
        {
            let sock = sockets.get_mut::<tcp::Socket>(h_nfs);
            if let Some(ep) = sock.remote_endpoint()
                && ep.port < 1024
            {
                saw_priv_nfs = true;
            }
            if sock.can_recv() {
                let mut tmp = [0u8; 8192];
                if let Ok(n) = sock.recv_slice(&mut tmp) {
                    st_nfs.rx_buf.extend_from_slice(&tmp[..n]);
                }
            }
            while let Some(rec) = st_nfs.pop_rpc_record() {
                let (xid, prog, vers, proc_num, off) = parse_call(&rec);
                assert_eq!((prog, vers), (NFS_PROG, NFS_VERS_3));
                let mut dec = XdrDecoder::new(&rec[off..]);
                let mut body = XdrEncoder::with_capacity(256);

                match proc_num {
                    nfs::NFSPROC3_NULL => {}
                    nfs::NFSPROC3_FSINFO => {
                        let _fh = dec.get_opaque_slice(64).unwrap();
                        body.put_u32(0); // NFS3_OK
                        body.put_bool(false);
                        body.put_u32(1_048_576); // rtmax
                        body.put_u32(262_144); // rtpref
                        body.put_u32(4096); // rtmult
                        body.put_u32(1_048_576);
                        body.put_u32(262_144);
                        body.put_u32(4096);
                        body.put_u32(16_384);
                        body.put_u64(1u64 << 44);
                        body.put_u32(0);
                        body.put_u32(1);
                        body.put_u32(0x1b);
                    }
                    nfs::NFSPROC3_GETATTR => {
                        let fh = dec.get_opaque_slice(64).unwrap();
                        body.put_u32(0);
                        match fh {
                            FH_ROOT => put_fattr3(&mut body, 2, 4096, 1),
                            FH_CFG => put_fattr3(&mut body, 1, CONFIG_JSON.len() as u64, 2),
                            FH_SHARD => put_fattr3(&mut body, 1, WEIGHT_SHARD_LEN as u64, 3),
                            FH_LINK => put_fattr3(&mut body, 5, 32, 4),
                            _ => panic!("unknown FH in GETATTR"),
                        }
                    }
                    nfs::NFSPROC3_LOOKUP => {
                        let _dir_fh = dec.get_opaque_slice(64).unwrap();
                        let name = dec.get_string(255).unwrap();
                        match name.as_str() {
                            "config.json" => {
                                body.put_u32(0);
                                body.put_opaque(FH_CFG);
                                body.put_bool(true);
                                put_fattr3(&mut body, 1, CONFIG_JSON.len() as u64, 2);
                                body.put_bool(false);
                            }
                            "model-00001-of-00001.safetensors" => {
                                body.put_u32(0);
                                body.put_opaque(FH_SHARD);
                                body.put_bool(true);
                                put_fattr3(&mut body, 1, WEIGHT_SHARD_LEN as u64, 3);
                                body.put_bool(false);
                            }
                            "latest.safetensors" => {
                                body.put_u32(0);
                                body.put_opaque(FH_LINK);
                                body.put_bool(true);
                                put_fattr3(&mut body, 5, 32, 4);
                                body.put_bool(false);
                            }
                            _ => {
                                body.put_u32(2); // NFS3ERR_NOENT
                                body.put_bool(false);
                            }
                        }
                    }
                    nfs::NFSPROC3_READLINK => {
                        let fh = dec.get_opaque_slice(64).unwrap();
                        assert_eq!(fh, FH_LINK);
                        body.put_u32(0);
                        body.put_bool(false);
                        body.put_string("model-00001-of-00001.safetensors");
                    }
                    nfs::NFSPROC3_READDIRPLUS => {
                        let _fh = dec.get_opaque_slice(64).unwrap();
                        let _cookie = dec.get_u64().unwrap();
                        let _verf = dec.get_fixed_opaque(8).unwrap();
                        let _dircount = dec.get_u32().unwrap();
                        let _maxcount = dec.get_u32().unwrap();
                        body.put_u32(0); // NFS3_OK
                        body.put_bool(false); // dir_attr
                        body.put_fixed_opaque(&[1, 2, 3, 4, 5, 6, 7, 8]); // cookieverf
                        struct DirRow<'a> {
                            fid: u64,
                            name: &'a str,
                            ck: u64,
                            ft: u32,
                            sz: u64,
                            fh: &'a [u8],
                        }
                        let rows = [
                            DirRow {
                                fid: 2,
                                name: "config.json",
                                ck: 1,
                                ft: 1,
                                sz: CONFIG_JSON.len() as u64,
                                fh: FH_CFG,
                            },
                            DirRow {
                                fid: 3,
                                name: "model-00001-of-00001.safetensors",
                                ck: 2,
                                ft: 1,
                                sz: WEIGHT_SHARD_LEN as u64,
                                fh: FH_SHARD,
                            },
                            DirRow {
                                fid: 4,
                                name: "latest.safetensors",
                                ck: 3,
                                ft: 5,
                                sz: 32,
                                fh: FH_LINK,
                            },
                        ];
                        for row in &rows {
                            body.put_bool(true);
                            body.put_u64(row.fid);
                            body.put_string(row.name);
                            body.put_u64(row.ck);
                            body.put_bool(true);
                            put_fattr3(&mut body, row.ft, row.sz, row.fid);
                            body.put_bool(true);
                            body.put_opaque(row.fh);
                        }
                        body.put_bool(false); // end of entries
                        body.put_bool(true); // eof
                    }
                    nfs::NFSPROC3_READ => {
                        let fh = dec.get_opaque_slice(64).unwrap();
                        let offset = dec.get_u64().unwrap() as usize;
                        let count = dec.get_u32().unwrap() as usize;
                        reads_served += 1;
                        body.put_u32(0); // NFS3_OK
                        body.put_bool(false);
                        match fh {
                            FH_CFG => {
                                let start = offset.min(CONFIG_JSON.len());
                                let end = (start + count).min(CONFIG_JSON.len());
                                let slice = &CONFIG_JSON[start..end];
                                body.put_u32(slice.len() as u32);
                                body.put_bool(end >= CONFIG_JSON.len());
                                body.put_opaque(slice);
                            }
                            FH_SHARD => {
                                let start = offset.min(WEIGHT_SHARD_LEN);
                                let end = (start + count).min(WEIGHT_SHARD_LEN);
                                let len = end - start;
                                let mut data = vec![0u8; len];
                                for (i, b) in data.iter_mut().enumerate() {
                                    *b = shard_byte(start + i);
                                }
                                body.put_u32(len as u32);
                                body.put_bool(end >= WEIGHT_SHARD_LEN);
                                body.put_opaque(&data);
                            }
                            _ => panic!("unknown FH in READ"),
                        }
                    }
                    other => panic!("unexpected NFSv3 proc {other}"),
                }

                st_nfs.tx_queue.extend(build_rpc_accepted_reply(xid, body.as_slice()));
            }
            while sock.can_send() && !st_nfs.tx_queue.is_empty() {
                let slice = st_nfs.tx_queue.as_slices().0;
                if let Ok(n) = sock.send_slice(slice) {
                    if n == 0 {
                        break;
                    }
                    st_nfs.tx_queue.drain(..n);
                } else {
                    break;
                }
            }
            if sock.state() == tcp::State::CloseWait && st_nfs.tx_queue.is_empty() {
                sock.close();
            }
            if !sock.is_open() {
                st_nfs = StreamState::new();
                sock.listen(NFS_PORT).unwrap();
            }
        }

        if saw_umnt && st_mount.tx_queue.is_empty() {
            // Pump one final tick so UMNT reply + FIN reach the guest.
            for _ in 0..8 {
                iface.poll(now_ts(), &mut dev, &mut sockets);
                std::thread::sleep(Duration::from_millis(2));
            }
            break;
        }
        std::thread::sleep(Duration::from_micros(50));
    }

    assert!(saw_rpcbind, "guest did not query RPCBIND v3");
    assert!(saw_priv_mount, "guest MOUNT connection did not use privileged port < 1024");
    assert!(saw_priv_nfs, "guest NFS connection did not use privileged port < 1024");
    assert!(saw_umnt, "guest did not send MOUNTPROC3_UMNT");
    assert!(reads_served >= 17, "expected >=17 READ RPCs (config + 16x256KiB shard), got {reads_served}");
    println!(
        "HOST_NFSV3_SERVER_OK rpcbind=true priv_mount=true priv_nfs=true umnt=true reads_served={reads_served}"
    );
}
