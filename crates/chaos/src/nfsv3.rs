//! Ring-0 IPv6 TCP NFSv3 client (`feature = "nfsv3"`) built on `chaos-nfsv3` + `smoltcp`.
//!
//! Designed for streaming large read-only assets (such as multi-GiB LLM weight shards from
//! `nfs01` over IPv6 + MTU 9000 jumbo frames) directly into RAM, DMA buffers, or GPU staging
//! rings with pipelined `NFSPROC3_READ` RPCs and privileged source ports (`< 1024`) required
//! by Linux `knfsd` `secure` exports.

extern crate alloc;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU16, Ordering};

pub use chaos_nfsv3::*;

use smoltcp::iface::{SocketHandle, SocketSet};
use smoltcp::socket::tcp;
use smoltcp::wire::{IpAddress, Ipv6Address};

use crate::ipv6::NetStack;

/// Monotonic source port counter seeded once from `chaos::rng`.
static NEXT_PRIV_PORT: AtomicU16 = AtomicU16::new(0);
static NEXT_EPHEM_PORT: AtomicU16 = AtomicU16::new(0);

fn alloc_port_in_range(counter: &AtomicU16, min: u16, max: u16, seed_span: u64) -> u16 {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let port = if cur == 0 {
            min + (crate::rng::next_u64() % seed_span) as u16
        } else {
            cur
        };
        let next = if port >= max { min } else { port + 1 };
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return port,
            Err(observed) => cur = observed,
        }
    }
}

fn alloc_local_port(privileged: bool) -> u16 {
    if privileged {
        alloc_port_in_range(&NEXT_PRIV_PORT, 700, 1019, 300)
    } else {
        alloc_port_in_range(&NEXT_EPHEM_PORT, 49_152, 65_000, 15_000)
    }
}

/// Configuration for connecting a Ring-0 `chaOS` unikernel to an IPv6 NFSv3 server.
#[derive(Debug, Clone)]
pub struct NfsClientConfig<'a> {
    /// IPv6 address of the NFSv3 server (for example `2a10:bd40:dead:3103::11` for `nfs01`).
    pub server: Ipv6Address,
    /// Full NFSv3 export path on the server (for example `"/exports-v3/nvme-ai-models"`).
    pub export: &'a str,
    /// RPCBIND / portmapper TCP6 port used to discover `mountd` when `mount_port` is `None`.
    pub rpcbind_port: u16,
    /// Optional fixed `mountd` TCP6 port (skips RPCBIND port 111 lookup when `Some`).
    pub mount_port: Option<u16>,
    /// NFSv3 daemon TCP6 port (standard `2049`).
    pub nfs_port: u16,
    /// ONC-RPC credentials (`AUTH_SYS` uid=0/gid=0 `"chaos"` by default).
    pub auth: RpcAuth,
    /// Bind local TCP source ports `< 1024` (`700..=1019`) for `mountd` and `nfsd`.
    /// Required by Linux `knfsd` unless the export sets `insecure`.
    pub privileged_ports: bool,
    /// `smoltcp` TCP receive buffer size in bytes for the persistent NFS data connection.
    pub tcp_rx_buf: usize,
    /// `smoltcp` TCP transmit buffer size in bytes.
    pub tcp_tx_buf: usize,
    /// Preferred `NFSPROC3_READ` chunk size in bytes (clamped to server `FSINFO.rtmax`).
    pub read_chunk_size: u32,
    /// Maximum concurrent in-flight `NFSPROC3_READ` RPCs on the TCP connection (`1..=16`).
    pub pipeline_depth: usize,
    /// Per-connect / per-transfer inactivity timeout in milliseconds.
    pub timeout_ms: u64,
}

impl<'a> NfsClientConfig<'a> {
    /// Construct sensible high-throughput IPv6 defaults for `server` and `export`.
    pub fn new(server: Ipv6Address, export: &'a str) -> Self {
        Self {
            server,
            export,
            rpcbind_port: RPCBIND_PORT,
            mount_port: None,
            nfs_port: NFS_PORT,
            auth: RpcAuth::default(),
            privileged_ports: true,
            tcp_rx_buf: 512 * 1024,
            tcp_tx_buf: 64 * 1024,
            read_chunk_size: 256 * 1024,
            pipeline_depth: 4,
            timeout_ms: 10_000,
        }
    }
}

/// Synchronous `smoltcp` IPv6 TCP transport implementing [`chaos_nfsv3::RpcTransport`].
pub struct SmoltcpRpcTransport<'a> {
    net: Option<&'a mut NetStack>,
    sockets: SocketSet<'static>,
    handle: SocketHandle,
    timeout_ns: u64,
}

impl<'a> SmoltcpRpcTransport<'a> {
    /// Open an IPv6 TCP connection to `(remote_ip, remote_port)` over `net`.
    pub fn connect(
        net: &'a mut NetStack,
        remote_ip: Ipv6Address,
        remote_port: u16,
        privileged_port: bool,
        rx_buf: usize,
        tx_buf: usize,
        timeout_ms: u64,
    ) -> Result<Self, NfsError> {
        let mut sock = tcp::Socket::new(
            tcp::SocketBuffer::new(vec![0u8; rx_buf.max(4096)]),
            tcp::SocketBuffer::new(vec![0u8; tx_buf.max(4096)]),
        );
        sock.set_nagle_enabled(false);

        let local_port = alloc_local_port(privileged_port);
        sock.connect(
            net.interface_mut().context(),
            (IpAddress::Ipv6(remote_ip), remote_port),
            local_port,
        )
        .map_err(|_| NfsError::Transport)?;

        let mut sockets = SocketSet::new(vec![]);
        let handle = sockets.add(sock);
        let timeout_ns = timeout_ms.saturating_mul(1_000_000);
        let deadline = crate::time::now_ns().saturating_add(timeout_ns);

        let mut spin_streak = 0u32;
        loop {
            net.poll(&mut sockets);
            let state = sockets.get::<tcp::Socket>(handle).state();
            match state {
                tcp::State::Established => break,
                tcp::State::CloseWait
                | tcp::State::Closing
                | tcp::State::LastAck
                | tcp::State::TimeWait
                | tcp::State::Closed => return Err(NfsError::Transport),
                _ => {}
            }
            if crate::time::now_ns() >= deadline {
                return Err(NfsError::Timeout);
            }
            Self::wait_briefly(net, &mut spin_streak);
        }

        Ok(Self {
            net: Some(net),
            sockets,
            handle,
            timeout_ns,
        })
    }

    fn close_gracefully(&mut self) {
        let Some(net) = self.net.as_deref_mut() else {
            return;
        };
        let sock = self.sockets.get_mut::<tcp::Socket>(self.handle);
        if sock.is_open() {
            sock.close();
        }
        // Pump FIN handshake briefly so the server reclaims the socket cleanly.
        let deadline = crate::time::now_ns().saturating_add(5_000_000);
        while crate::time::now_ns() < deadline {
            net.poll(&mut self.sockets);
            if matches!(
                self.sockets.get::<tcp::Socket>(self.handle).state(),
                tcp::State::Closed | tcp::State::TimeWait
            ) {
                break;
            }
            core::hint::spin_loop();
        }
    }

    /// Close the TCP socket cleanly and return the borrowed [`NetStack`].
    pub fn close_into_net(mut self) -> &'a mut NetStack {
        self.close_gracefully();
        self.net.take().expect("SmoltcpRpcTransport net missing")
    }

    fn wait_briefly(net: &mut NetStack, spin_streak: &mut u32) {
        if net.has_rx_ready() {
            *spin_streak = 0;
        } else if *spin_streak < 64 {
            *spin_streak += 1;
            core::hint::spin_loop();
        } else {
            net.set_rx_irq(true);
            if !net.has_rx_ready() {
                let _ = crate::idle_us(25);
            }
            net.set_rx_irq(false);
        }
    }
}

impl Drop for SmoltcpRpcTransport<'_> {
    fn drop(&mut self) {
        self.close_gracefully();
    }
}

impl RpcTransport for SmoltcpRpcTransport<'_> {
    fn send_all(&mut self, buf: &[u8]) -> Result<(), NfsError> {
        let net = self.net.as_deref_mut().ok_or(NfsError::Transport)?;
        let mut sent = 0usize;
        let mut deadline = crate::time::now_ns().saturating_add(self.timeout_ns);
        let mut spin_streak = 0u32;

        while sent < buf.len() {
            net.poll(&mut self.sockets);
            let sock = self.sockets.get_mut::<tcp::Socket>(self.handle);
            if !sock.may_send() {
                return Err(NfsError::Transport);
            }
            if sock.can_send() {
                let n = sock
                    .send_slice(&buf[sent..])
                    .map_err(|_| NfsError::Transport)?;
                if n > 0 {
                    sent += n;
                    deadline = crate::time::now_ns().saturating_add(self.timeout_ns);
                    spin_streak = 0;
                    continue;
                }
            }
            if crate::time::now_ns() >= deadline {
                return Err(NfsError::Timeout);
            }
            Self::wait_briefly(net, &mut spin_streak);
        }
        // Flush the final segment onto the VirtIO TX ring immediately.
        net.poll(&mut self.sockets);
        Ok(())
    }

    fn recv_exact(&mut self, buf: &mut [u8]) -> Result<(), NfsError> {
        let net = self.net.as_deref_mut().ok_or(NfsError::Transport)?;
        let mut got = 0usize;
        let mut deadline = crate::time::now_ns().saturating_add(self.timeout_ns);
        let mut spin_streak = 0u32;

        while got < buf.len() {
            net.poll(&mut self.sockets);
            let sock = self.sockets.get_mut::<tcp::Socket>(self.handle);
            if sock.can_recv() {
                let n = sock
                    .recv_slice(&mut buf[got..])
                    .map_err(|_| NfsError::Transport)?;
                if n > 0 {
                    got += n;
                    deadline = crate::time::now_ns().saturating_add(self.timeout_ns);
                    spin_streak = 0;
                    continue;
                }
            }
            if !sock.may_recv() {
                return Err(NfsError::Transport);
            }
            if crate::time::now_ns() >= deadline {
                return Err(NfsError::Timeout);
            }
            Self::wait_briefly(net, &mut spin_streak);
        }
        Ok(())
    }
}

/// Active Ring-0 NFSv3 mount backed by a persistent `smoltcp` IPv6 TCP connection.
pub struct ChaosNfsMount<'a> {
    client: NfsClient<SmoltcpRpcTransport<'a>>,
    server: Ipv6Address,
    mount_port: u16,
    export: String,
    auth: RpcAuth,
    privileged_ports: bool,
    timeout_ms: u64,
    root_fh: FileHandle,
    fsinfo: FsInfo,
    chunk_size: u32,
    pipeline_depth: usize,
}

impl<'a> ChaosNfsMount<'a> {
    /// Discover `mountd` via RPCBIND v3 (`tcp6`, unless `cfg.mount_port` is set), mount
    /// `cfg.export` using MOUNT v3, connect to `nfsd`, and query `FSINFO`.
    pub fn connect(net: &'a mut NetStack, cfg: &NfsClientConfig<'_>) -> Result<Self, NfsError> {
        let mut xid = (crate::rng::next_u64() as u32) | 1;

        // 1. Resolve mountd TCP6 port via RPCBIND v3 (port 111) if not statically configured.
        let mount_port = match cfg.mount_port {
            Some(port) => port,
            None => {
                let tr = SmoltcpRpcTransport::connect(
                    net,
                    cfg.server,
                    cfg.rpcbind_port,
                    false,
                    16 * 1024,
                    8 * 1024,
                    cfg.timeout_ms,
                )?;
                let port = rpcbind::getaddr_port(tr, xid, MOUNT_PROG, MOUNT_VERS_3, "tcp6")?;
                xid = xid.wrapping_add(16);
                port
            }
        };

        // 2. Mount export via MOUNT v3 (uses privileged source port < 1024 by default).
        let root_fh = {
            let tr = SmoltcpRpcTransport::connect(
                net,
                cfg.server,
                mount_port,
                cfg.privileged_ports,
                16 * 1024,
                8 * 1024,
                cfg.timeout_ms,
            )?;
            let reply = mount::mount_v3(tr, xid, cfg.auth.clone(), cfg.export)?;
            xid = xid.wrapping_add(16);
            reply.root_fh
        };

        // 3. Connect persistent high-throughput TCP6 socket to NFSv3 (port 2049).
        let nfs_tr = SmoltcpRpcTransport::connect(
            net,
            cfg.server,
            cfg.nfs_port,
            cfg.privileged_ports,
            cfg.tcp_rx_buf,
            cfg.tcp_tx_buf,
            cfg.timeout_ms,
        )?;
        let mut client = NfsClient::new(nfs_tr, xid, cfg.auth.clone());

        // 4. Negotiate optimal read chunk size from FSINFO.
        let fsinfo = client.fsinfo(&root_fh)?;
        let rt_cap = if fsinfo.rtmax > 0 {
            fsinfo.rtmax
        } else {
            1024 * 1024
        };
        let chunk_size = cfg.read_chunk_size.clamp(1, rt_cap.min(1024 * 1024));

        Ok(Self {
            client,
            server: cfg.server,
            mount_port,
            export: String::from(cfg.export),
            auth: cfg.auth.clone(),
            privileged_ports: cfg.privileged_ports,
            timeout_ms: cfg.timeout_ms,
            root_fh,
            fsinfo,
            chunk_size,
            pipeline_depth: cfg.pipeline_depth.clamp(1, 16),
        })
    }

    pub fn root_fh(&self) -> &FileHandle {
        &self.root_fh
    }

    pub fn mount_port(&self) -> u16 {
        self.mount_port
    }

    pub fn fsinfo(&self) -> FsInfo {
        self.fsinfo
    }

    pub fn chunk_size(&self) -> u32 {
        self.chunk_size
    }

    pub fn null(&mut self) -> Result<(), NfsError> {
        self.client.null()
    }

    pub fn getattr(&mut self, fh: &FileHandle) -> Result<FileAttr, NfsError> {
        self.client.getattr(fh)
    }

    pub fn lookup(&mut self, dir_fh: &FileHandle, name: &str) -> Result<LookupResult, NfsError> {
        self.client.lookup(dir_fh, name)
    }

    pub fn readlink(&mut self, symlink_fh: &FileHandle) -> Result<String, NfsError> {
        self.client.readlink(symlink_fh)
    }

    /// Resolve a relative path from the mounted export root (following symlinks).
    pub fn lookup_path(&mut self, rel_path: &str) -> Result<LookupResult, NfsError> {
        let root = self.root_fh.clone();
        self.client.lookup_path(&root, rel_path)
    }

    pub fn readdir(&mut self, dir_fh: &FileHandle) -> Result<Vec<DirEntry>, NfsError> {
        self.client.readdir(dir_fh)
    }

    pub fn readdirplus(&mut self, dir_fh: &FileHandle) -> Result<Vec<DirEntryPlus>, NfsError> {
        self.client.readdirplus(dir_fh)
    }

    /// Read a small file (such as `config.json` or `tokenizer.json`) into a `Vec<u8>`.
    pub fn read_all(&mut self, fh: &FileHandle, max_bytes: usize) -> Result<Vec<u8>, NfsError> {
        self.client
            .read_all(fh, max_bytes, self.chunk_size, self.pipeline_depth)
    }

    /// Read bytes at `offset` directly into `dst` using pipelined `NFSPROC3_READ` RPCs.
    pub fn read_into(
        &mut self,
        fh: &FileHandle,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, NfsError> {
        self.client
            .read_into_pipelined(fh, offset, dst, self.chunk_size, self.pipeline_depth)
    }

    /// Stream a file (such as multi-GiB `.safetensors` or `.gguf` LLM weights) in pipelined
    /// chunks without allocating the full file on the heap.
    pub fn stream_file<F>(
        &mut self,
        fh: &FileHandle,
        start_offset: u64,
        len: Option<u64>,
        on_chunk: F,
    ) -> Result<u64, NfsError>
    where
        F: FnMut(u64, &[u8]) -> Result<(), NfsError>,
    {
        self.client.stream_file_pipelined(
            fh,
            start_offset,
            len,
            self.chunk_size,
            self.pipeline_depth,
            on_chunk,
        )
    }

    /// Close the NFSv3 data socket and send `MOUNTPROC3_UMNT` to `mountd`.
    pub fn unmount(self) -> Result<(), NfsError> {
        let server = self.server;
        let mount_port = self.mount_port;
        let export = self.export;
        let auth = self.auth;
        let privileged_ports = self.privileged_ports;
        let timeout_ms = self.timeout_ms;

        let net = self.client.into_transport().close_into_net();
        let tr = SmoltcpRpcTransport::connect(
            net,
            server,
            mount_port,
            privileged_ports,
            16 * 1024,
            8 * 1024,
            timeout_ms,
        )?;
        let xid = (crate::rng::next_u64() as u32) | 1;
        mount::umount_v3(tr, xid, auth, &export)
    }
}
