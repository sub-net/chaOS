#![cfg_attr(target_os = "uefi", no_std)]
#![cfg_attr(target_os = "uefi", no_main)]

//! Live QEMU + OVMF smoke test proving all five `chaOS-blobd` base features:
//! 1. `alloc` (`#[global_allocator]` with `Vec`, `BTreeMap`, heap TCP socket buffers)
//! 2. `time` (calibrated monotonic `now_ns()` driving a 20 ms check + `smoltcp` timers)
//! 3. `rng` (hardware `RDSEED`/`RDRAND`/`virtio-rng` entropy)
//! 4. `virtio-pmem` + `nvdimm` safe mapped `&'static [u8]` zero-copy apertures
//! 5. `ipv6` (`virtio-net-pci` RX/TX virtqueues + `smoltcp` IPv6/NDP/plain TCP HTTP server)
//!
//! When built for `x86_64-unknown-uefi`, this binary is the Ring-0 `chaOS` unikernel.
//! When built for the host target, it acts as the IPv6/NDP/TCP client speaking raw
//! Ethernet frames over QEMU `-netdev dgram` UNIX sockets.

#[cfg(target_os = "uefi")]
mod uefi_app {
    extern crate alloc;

    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use chaos::ipv6::smoltcp::iface::SocketSet;
    use chaos::ipv6::smoltcp::socket::tcp;
    use chaos::ipv6::smoltcp::wire::Ipv6Address;
    use chaos::{BootContext, Module, kprintln};

    struct BlobdSmokeModule;

    impl Module for BlobdSmokeModule {
        const NAME: &'static str = "chaos-blobd-smoke";
        const VERSION: &'static str = "0.1.0";

        fn run(ctx: &mut BootContext) -> ! {
            // 1. Prove `alloc` (#[global_allocator])
            let mut idx: BTreeMap<String, &'static [u8]> = BTreeMap::new();
            let mut scratch: Vec<u64> = Vec::with_capacity(64);
            for i in 0..64u64 {
                scratch.push(i.wrapping_mul(3));
            }
            let sum: u64 = scratch.iter().sum();
            kprintln!(
                "[blobd] alloc=OK heap_mib={} vec_sum={} stats={:?}",
                ctx.heap.size / (1024 * 1024),
                sum,
                chaos::heap::stats(),
            );

            // 2. Prove `time` monotonic clock
            let t0 = chaos::time::now_ns();
            chaos::time::delay_us(20_000);
            let t1 = chaos::time::now_ns();
            let elapsed_ms = (t1.saturating_sub(t0)) / 1_000_000;
            kprintln!(
                "[blobd] time=OK source={} tsc_hz={} delta_ms={}",
                ctx.clock.source.label(),
                ctx.clock.tsc_hz,
                elapsed_ms,
            );

            // 3. Prove `rng` hardware entropy
            let r1 = chaos::rng::next_u64();
            let r2 = chaos::rng::next_u64();
            let seed = chaos::rng::seed_32();
            kprintln!(
                "[blobd] rng=OK source={} hw={} r1={:#018x} r2={:#018x} seed0={:#04x}",
                ctx.rng.source.label(),
                ctx.rng.hardware_backed,
                r1,
                r2,
                seed[0],
            );

            // 4. Prove mapped `&'static [u8]` zero-copy apertures for both virtio-pmem & nvdimm
            if let Some(pmem) = ctx.pmem_dev {
                let bytes = pmem.aperture();
                let line_len = bytes.iter().position(|&b| b == b'\n').unwrap_or(0).min(128);
                let slice = &bytes[..line_len];
                idx.insert(String::from("/pmem"), slice);
                kprintln!(
                    "[blobd] virtio_pmem=OK base={:#018x} size_mib={} preview={:?}",
                    pmem.start,
                    pmem.size / (1024 * 1024),
                    core::str::from_utf8(slice).unwrap_or("<bin>"),
                );
            } else {
                kprintln!("[blobd] virtio_pmem=MISSING");
            }

            if let Some(bytes) = ctx.nvdimm.primary_aperture() {
                let line_len = bytes.iter().position(|&b| b == b'\n').unwrap_or(0).min(128);
                let slice = &bytes[..line_len];
                idx.insert(String::from("/nvdimm"), slice);
                kprintln!(
                    "[blobd] nvdimm=OK size_mib={} preview={:?}",
                    bytes.len() / (1024 * 1024),
                    core::str::from_utf8(slice).unwrap_or("<bin>"),
                );
            } else {
                kprintln!("[blobd] nvdimm=MISSING");
            }

            // 5. Prove real `virtio-net` + `smoltcp` IPv6 plain TCP server
            let Some(ref mut net) = ctx.net else {
                kprintln!("[blobd] ipv6=MISSING");
                chaos::halt();
            };

            let guest_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x10);
            let gw_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x01);
            net.add_ipv6_cidr(guest_ip, 64);
            net.set_default_gateway_v6(gw_ip);

            let mut sockets = SocketSet::new(vec![]);
            let mut handles = Vec::new();
            let mut req_bufs = Vec::new();
            let mut req_lens = Vec::new();
            let mut pending: Vec<Option<(Vec<u8>, usize, &'static [u8], usize)>> = Vec::new();
            for _ in 0..4 {
                let rx_buf = tcp::SocketBuffer::new(vec![0u8; 16 * 1024]);
                let tx_buf = tcp::SocketBuffer::new(vec![0u8; 64 * 1024]);
                let mut tcp_sock = tcp::Socket::new(rx_buf, tx_buf);
                tcp_sock.listen(8080).expect("tcp listen");
                handles.push(sockets.add(tcp_sock));
                req_bufs.push([0u8; 1024]);
                req_lens.push(0usize);
                pending.push(None);
            }

            kprintln!("[blobd] ipv6=READY listen=[{}]:8080", guest_ip);

            loop {
                let _ = net.poll(&mut sockets);

                for slot in 0..handles.len() {
                    let sock = sockets.get_mut::<tcp::Socket>(handles[slot]);

                    if !sock.is_active() && !sock.is_listening() {
                        req_lens[slot] = 0;
                        pending[slot] = None;
                        let _ = sock.listen(8080);
                        continue;
                    }

                    if pending[slot].is_none() && sock.can_recv() {
                        let pos = req_lens[slot];
                        if let Ok(n) = sock.recv_slice(&mut req_bufs[slot][pos..]) {
                            req_lens[slot] += n;
                        }
                        if let Some(req_str) =
                            core::str::from_utf8(&req_bufs[slot][..req_lens[slot]]).ok()
                            && req_str.contains("\r\n\r\n")
                        {
                            let path = req_str
                                .lines()
                                .next()
                                .and_then(|l| l.split_whitespace().nth(1))
                                .unwrap_or("/");
                            kprintln!("[blobd] http_req path={}", path);

                            let body: &'static [u8] =
                                idx.get(path).copied().unwrap_or(b"NOT_FOUND");
                            let status = if idx.contains_key(path) {
                                "200 OK"
                            } else {
                                "404 Not Found"
                            };

                            let hdr = alloc::format!(
                                "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                status,
                                body.len(),
                            )
                            .into_bytes();
                            pending[slot] = Some((hdr, 0, body, 0));
                            req_lens[slot] = 0;
                        } else if req_lens[slot] >= req_bufs[slot].len() {
                            let hdr = b"HTTP/1.1 413 Payload Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec();
                            pending[slot] = Some((hdr, 0, b"", 0));
                            req_lens[slot] = 0;
                        }
                    }

                    if let Some((ref hdr, ref mut hdr_sent, body, ref mut body_sent)) =
                        pending[slot]
                        && sock.can_send()
                    {
                        if *hdr_sent < hdr.len()
                            && let Ok(n) = sock.send_slice(&hdr[*hdr_sent..])
                        {
                            *hdr_sent += n;
                        }
                        if *hdr_sent >= hdr.len()
                            && *body_sent < body.len()
                            && sock.can_send()
                            && let Ok(n) = sock.send_slice(&body[*body_sent..])
                        {
                            *body_sent += n;
                        }
                        if *hdr_sent >= hdr.len() && *body_sent >= body.len() {
                            sock.close();
                            pending[slot] = None;
                        }
                    }
                }

                core::hint::spin_loop();
            }
        }
    }

    chaos::entry!(BlobdSmokeModule);
}

#[cfg(not(target_os = "uefi"))]
fn main() {
    use std::os::unix::net::UnixDatagram;
    use std::path::PathBuf;
    use std::time::{Duration, Instant as StdInstant};

    use chaos::ipv6::smoltcp::iface::{Config, Interface, SocketSet};
    use chaos::ipv6::smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
    use chaos::ipv6::smoltcp::socket::tcp;
    use chaos::ipv6::smoltcp::time::Instant;
    use chaos::ipv6::smoltcp::wire::{
        EthernetAddress, HardwareAddress, IpCidr, IpEndpoint, Ipv6Address, Ipv6Cidr,
    };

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
        type RxToken<'a>
            = DgramRx
        where
            Self: 'a;
        type TxToken<'a>
            = DgramTx<'a>
        where
            Self: 'a;

        fn receive(&mut self, _ts: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
            let mut buf = vec![0u8; 16384];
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
            caps.max_transmission_unit = 9014;
            caps
        }
    }

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: {} <host.sock> <guest.sock> <path>...", args[0]);
        std::process::exit(2);
    }
    let host_sock_path = PathBuf::from(&args[1]);
    let guest_sock_path = PathBuf::from(&args[2]);
    let paths = &args[3..];

    let _ = std::fs::remove_file(&host_sock_path);
    let sock = UnixDatagram::bind(&host_sock_path).expect("bind host dgram socket");
    sock.set_nonblocking(true).expect("set nonblocking");

    // Signal readiness to harness by creating `<host.sock>.ready`, then wait for guest.sock.
    let ready_flag = format!("{}.ready", host_sock_path.display());
    std::fs::write(&ready_flag, b"ok").expect("write ready flag");

    let wait_deadline = StdInstant::now() + Duration::from_secs(15);
    while !guest_sock_path.exists() && StdInstant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    // Wait for guest's ready signal file `<guest.sock>.ready`
    let guest_ready_flag = format!("{}.ready", guest_sock_path.display());
    while !std::path::Path::new(&guest_ready_flag).exists() && StdInstant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(50));
    }

    let mut dev = DgramEth {
        sock,
        peer: guest_sock_path,
    };

    let start = StdInstant::now();
    let now = || Instant::from_micros(start.elapsed().as_micros() as i64);

    let host_mac = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
    let mut cfg = Config::new(HardwareAddress::Ethernet(EthernetAddress(host_mac)));
    cfg.random_seed = 0x1234_5678_9abc_def0;
    let mut iface = Interface::new(cfg, &mut dev, now());

    let host_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x01);
    let guest_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x10);
    let host_ll = chaos::ipv6::eui64_link_local(host_mac);
    iface.update_ip_addrs(|addrs| {
        addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(host_ll, 64))).unwrap();
        addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(host_ip, 64))).unwrap();
    });

    for (idx, req_path) in paths.iter().enumerate() {
        let rx_buf = tcp::SocketBuffer::new(vec![0u8; 16 * 1024]);
        let tx_buf = tcp::SocketBuffer::new(vec![0u8; 16 * 1024]);
        let mut client = tcp::Socket::new(rx_buf, tx_buf);
        let local_port = 40000 + (idx as u16);
        client
            .connect(iface.context(), IpEndpoint::new(guest_ip.into(), 8080), local_port)
            .expect("tcp connect");

        let mut sockets = SocketSet::new(vec![]);
        let h = sockets.add(client);

        let req = format!(
            "GET {} HTTP/1.1\r\nHost: [fd00:dead:beef::10]\r\n\r\n",
            req_path
        );
        let mut sent = false;
        let mut resp = Vec::new();
        let deadline = StdInstant::now() + Duration::from_secs(10);

        while StdInstant::now() < deadline {
            let _ = iface.poll(now(), &mut dev, &mut sockets);
            let s = sockets.get_mut::<tcp::Socket>(h);

            if !sent && s.can_send() {
                s.send_slice(req.as_bytes()).expect("send HTTP request");
                sent = true;
            }
            while s.can_recv() {
                let mut chunk = [0u8; 1024];
                match s.recv_slice(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => resp.extend_from_slice(&chunk[..n]),
                }
            }
            if sent && !s.may_recv() && !s.can_recv() && !resp.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        let text = String::from_utf8_lossy(&resp);
        let Some((hdr, body)) = text.split_once("\r\n\r\n") else {
            eprintln!(
                "FAIL [{}]: incomplete HTTP response ({} bytes): {:?}",
                req_path,
                resp.len(),
                text
            );
            std::process::exit(1);
        };
        if !hdr.starts_with("HTTP/1.1 200 OK") {
            eprintln!("FAIL [{}]: unexpected status header: {}", req_path, hdr);
            std::process::exit(1);
        }
        println!("{}={}", req_path, body);
    }
}
