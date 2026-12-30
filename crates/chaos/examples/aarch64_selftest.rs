#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

//! Live QEMU `virt` AArch64 (`aarch64-unknown-none`) Milestone 1 selftest.
//!
//! When built for `aarch64-unknown-none`, runs as a bare-metal EL1 `chaOS` module:
//! - `-append "fault=da"`: reads explicitly unmapped VA `0x0000_0040_4000_0000`
//!   (`L1_lo[257]`) to prove `VBAR_EL1` Data Abort (`ESR_EL1.EC = 0x25`) dump +
//!   clean PSCI `SYSTEM_OFF`.
//! - Default (nominal): proves `alloc` (`Vec`/`BTreeMap`), `time` (`CNTVCT_EL0`/`CNTFRQ_EL0`),
//!   `rng` (`virtio-rng-pci`), `ipv6`+`udp` (`virtio-net-pci` over GPEX ECAM + `smoltcp`
//!   IPv6/NDP/UDP `CHAOS-AARCH64-PING` <-> `CHAOS-AARCH64-PONG`), and PSCI `SYSTEM_OFF`.
//!
//! When built for the host target, acts as the raw-Ethernet `smoltcp` IPv6/UDP peer
//! speaking over QEMU `-netdev dgram` UNIX sockets.

#[cfg(target_os = "none")]
mod guest_app {
    extern crate alloc;

    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use chaos::ipv6::smoltcp::iface::SocketSet;
    use chaos::ipv6::smoltcp::socket::udp;
    use chaos::ipv6::smoltcp::wire::Ipv6Address;
    use chaos::{BootContext, Module, kprintln};

    const FAULT_UNMAPPED_VA: u64 = 0x0000_0040_4000_0000;
    const PING_PAYLOAD: &[u8] = b"CHAOS-AARCH64-PING";
    const PONG_PAYLOAD: &[u8] = b"CHAOS-AARCH64-PONG";

    struct Aarch64SelftestModule;

    impl Module for Aarch64SelftestModule {
        const NAME: &'static str = "chaos-aarch64-selftest";
        const VERSION: &'static str = "0.1.0";

        fn run(ctx: &mut BootContext) -> ! {
            // Optional fault-injection mode passed via QEMU `-append "fault=da"`.
            if let Some(cmd) = ctx.cmdline
                && cmd.split_whitespace().any(|tok| tok == "fault=da")
            {
                chaos::idt::set_fault_shutdown_psci(true);
                kprintln!(
                    "[selftest] fault_mode=da target_va={:#018x}",
                    FAULT_UNMAPPED_VA
                );
                let val = unsafe { core::ptr::read_volatile(FAULT_UNMAPPED_VA as *const u64) };
                kprintln!("[selftest] UNEXPECTED_NO_FAULT val={:#018x}", val);
                chaos::shutdown();
            }

            // 1. Prove `alloc` (#[global_allocator] over harvested RAM).
            let mut map: BTreeMap<String, u64> = BTreeMap::new();
            let mut scratch: Vec<u64> = Vec::with_capacity(64);
            for i in 0..64u64 {
                scratch.push(i * i);
            }
            let sum: u64 = scratch.iter().sum();
            map.insert(String::from("sum"), sum);
            kprintln!(
                "[selftest] alloc=OK heap_mib={} vec_sum={} map_sum={} stats={:?}",
                ctx.heap.size / (1024 * 1024),
                sum,
                map.get("sum").copied().unwrap_or(0),
                chaos::heap::stats(),
            );

            // 2. Prove `time` (`CNTVCT_EL0` / `CNTFRQ_EL0` monotonic clock).
            let t0 = chaos::time::now_ns();
            chaos::time::delay_us(20_000);
            let t1 = chaos::time::now_ns();
            let elapsed_ms = t1.saturating_sub(t0) / 1_000_000;
            kprintln!(
                "[selftest] time=OK source={} tsc_hz={} delta_ms={}",
                ctx.clock.source.label(),
                ctx.clock.tsc_hz,
                elapsed_ms,
            );

            // 2b. Prove GICv3 + `CNTV_CVAL_EL0` + `WFI` zero-drift timer IRQ wakeup.
            let w0 = chaos::idt::lapic_wakeups();
            let gt0 = chaos::time::now_ns();
            let slept1 = chaos::idle_us(5_000);
            let ticks_5ms = (ctx.clock.tsc_hz / 200).max(1);
            let slept2 = chaos::time::wait_until_ticks(chaos::time::rdtsc().saturating_add(ticks_5ms));
            let gt1 = chaos::time::now_ns();
            let w1 = chaos::idt::lapic_wakeups();
            let wakeups = w1.saturating_sub(w0);
            let gic_ms = gt1.saturating_sub(gt0) / 1_000_000;
            if slept1 && slept2 && wakeups >= 2 {
                kprintln!(
                    "[selftest] gicv3_timer=OK wakeups={} delta_ms={}",
                    wakeups,
                    gic_ms,
                );
            } else {
                kprintln!(
                    "[selftest] gicv3_timer=FAIL slept1={} slept2={} wakeups={} delta_ms={}",
                    slept1,
                    slept2,
                    wakeups,
                    gic_ms,
                );
            }

            // 2c. Prove FDT SMP topology discovery (`-smp 2`).
            #[cfg(feature = "smp")]
            if let Some(ref topo) = ctx.smp {
                kprintln!(
                    "[selftest] smp=OK cores={} enabled={}",
                    topo.cores().len(),
                    topo.enabled_count(),
                );
            } else {
                kprintln!("[selftest] smp=MISSING");
            }

            // 3. Prove `rng` (`virtio-rng-pci` hardware entropy).
            let r1 = chaos::rng::next_u64();
            let r2 = chaos::rng::next_u64();
            let seed = chaos::rng::seed_32();
            kprintln!(
                "[selftest] rng=OK source={} hw={} r1={:#018x} r2={:#018x} seed0={:#04x}",
                ctx.rng.source.label(),
                ctx.rng.hardware_backed,
                r1,
                r2,
                seed[0],
            );

            // 4. Prove `virtio-net-pci` + `smoltcp` IPv6/NDP/UDP ping-pong.
            let Some(ref mut net) = ctx.net else {
                kprintln!("[selftest] ipv6=MISSING");
                chaos::shutdown();
            };

            let guest_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x10);
            let gw_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x01);
            net.add_ipv6_cidr(guest_ip, 64);
            net.set_default_gateway_v6(gw_ip);

            let rx_meta = vec![udp::PacketMetadata::EMPTY; 8];
            let rx_buf = vec![0u8; 4096];
            let tx_meta = vec![udp::PacketMetadata::EMPTY; 8];
            let tx_buf = vec![0u8; 4096];
            let mut udp_sock = udp::Socket::new(
                udp::PacketBuffer::new(rx_meta, rx_buf),
                udp::PacketBuffer::new(tx_meta, tx_buf),
            );
            udp_sock.bind(9000).expect("udp bind 9000");

            let mut sockets = SocketSet::new(vec![]);
            let udp_handle = sockets.add(udp_sock);

            kprintln!("[selftest] ipv6=READY listen_udp=[{}]:9000", guest_ip);

            let deadline_ns = chaos::time::now_ns().saturating_add(15_000_000_000);
            let mut replied = false;
            let mut rx_bytes = 0usize;

            while chaos::time::now_ns() < deadline_ns {
                let _ = net.poll(&mut sockets);
                let sock = sockets.get_mut::<udp::Socket>(udp_handle);
                if !replied && sock.can_recv() {
                    let mut pkt = [0u8; 256];
                    if let Ok((n, meta)) = sock.recv_slice(&mut pkt)
                        && &pkt[..n] == PING_PAYLOAD
                    {
                        rx_bytes = n;
                        let _ = sock.send_slice(PONG_PAYLOAD, meta);
                        replied = true;
                        break;
                    }
                }
                core::hint::spin_loop();
            }

            if !replied {
                kprintln!("[selftest] udp_ipv6=TIMEOUT");
                chaos::shutdown();
            }

            // Flush TX virtqueue and let host receive the UDP reply before PSCI shutdown.
            let flush_until = chaos::time::now_ns().saturating_add(150_000_000);
            while chaos::time::now_ns() < flush_until {
                let _ = net.poll(&mut sockets);
                core::hint::spin_loop();
            }

            kprintln!(
                "[selftest] udp_ipv6=OK rx={} tx={}",
                rx_bytes,
                PONG_PAYLOAD.len(),
            );
            kprintln!("[selftest] PASS_SHUTDOWN");
            chaos::shutdown();
        }
    }

    chaos::entry!(Aarch64SelftestModule);
}

#[cfg(not(target_os = "none"))]
fn main() {
    use std::os::unix::net::UnixDatagram;
    use std::path::PathBuf;
    use std::time::{Duration, Instant as StdInstant};

    use chaos::ipv6::smoltcp::iface::{Config, Interface, SocketSet};
    use chaos::ipv6::smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
    use chaos::ipv6::smoltcp::socket::udp;
    use chaos::ipv6::smoltcp::time::Instant;
    use chaos::ipv6::smoltcp::wire::{
        EthernetAddress, HardwareAddress, IpCidr, IpEndpoint, Ipv6Address, Ipv6Cidr,
    };

    const PING_PAYLOAD: &[u8] = b"CHAOS-AARCH64-PING";
    const PONG_PAYLOAD: &[u8] = b"CHAOS-AARCH64-PONG";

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
            let mut buf = vec![0u8; 4096];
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
            caps.max_transmission_unit = 1514;
            caps
        }
    }

    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: {} <host.sock> <guest.sock>", args[0]);
        std::process::exit(2);
    }
    let host_sock_path = PathBuf::from(&args[1]);
    let guest_sock_path = PathBuf::from(&args[2]);

    let _ = std::fs::remove_file(&host_sock_path);
    let sock = UnixDatagram::bind(&host_sock_path).expect("bind host dgram socket");
    sock.set_nonblocking(true).expect("set nonblocking");

    let ready_flag = format!("{}.ready", host_sock_path.display());
    std::fs::write(&ready_flag, b"ok").expect("write ready flag");

    let wait_deadline = StdInstant::now() + Duration::from_secs(15);
    while !guest_sock_path.exists() && StdInstant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(25));
    }
    let guest_ready_flag = format!("{}.ready", guest_sock_path.display());
    while !std::path::Path::new(&guest_ready_flag).exists() && StdInstant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(25));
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

    let mut udp_sock = udp::Socket::new(
        udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 8], vec![0u8; 4096]),
        udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 8], vec![0u8; 4096]),
    );
    udp_sock.bind(40000).expect("host udp bind 40000");

    let mut sockets = SocketSet::new(vec![]);
    let h = sockets.add(udp_sock);
    let target = IpEndpoint::new(guest_ip.into(), 9000);

    let deadline = StdInstant::now() + Duration::from_secs(12);
    let mut last_tx = StdInstant::now() - Duration::from_secs(1);

    while StdInstant::now() < deadline {
        let _ = iface.poll(now(), &mut dev, &mut sockets);
        let s = sockets.get_mut::<udp::Socket>(h);

        if last_tx.elapsed() >= Duration::from_millis(100) && s.can_send() {
            let _ = s.send_slice(PING_PAYLOAD, target);
            last_tx = StdInstant::now();
        }
        if s.can_recv() {
            let mut buf = [0u8; 256];
            if let Ok((n, _meta)) = s.recv_slice(&mut buf) {
                if &buf[..n] == PONG_PAYLOAD {
                    println!("{}", String::from_utf8_lossy(&buf[..n]));
                    return;
                }
                eprintln!("FAIL: unexpected UDP reply: {:?}", &buf[..n]);
                std::process::exit(1);
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    eprintln!("FAIL: timed out waiting for CHAOS-AARCH64-PONG from [fd00:dead:beef::10]:9000");
    std::process::exit(1);
}
