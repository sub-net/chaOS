//! IPv6-first networking stack (`feature = "ipv6"`): VirtIO-net 1.0 PCI driver + `smoltcp`.
//!
//! Excluded completely from binaries that disable `ipv6` (such as zero-network
//! GPU inference appliances). When enabled, drives `virtio-net-pci` RX/TX split
//! virtqueues over `chaos-dma` and wraps `smoltcp` with IPv6 (EUI-64 link-local,
//! static CIDR / NDP / SLAAC, ICMPv6, and plain TCP).

pub use smoltcp;

use chaos_dma::{DmaAllocator, DmaBuf};
use chaos_pci::{Ecam, PciDevice};
use smoltcp::iface::{Config, Interface, PollResult, SocketSet};
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::time::Instant;
use smoltcp::wire::{EthernetAddress, HardwareAddress, IpCidr, Ipv6Address, Ipv6Cidr};

use crate::virtio::{SplitVirtqueue, VirtioPciTransport};

const VIRTIO_NET_F_MAC: u64 = 1 << 5;
const VIRTIO_NET_F_STATUS: u64 = 1 << 16;

/// Size of `struct virtio_net_hdr_v1` under VirtIO 1.0 (`VIRTIO_F_VERSION_1`).
const VIRTIO_NET_HDR_LEN: usize = 12;
const QUEUE_SIZE: usize = 64;
const BUF_SIZE: usize = 2048;
const ETH_MTU: usize = 1514;

struct RxRing {
    queue: SplitVirtqueue,
    pool: DmaBuf,
    slots: u16,
}

impl RxRing {
    #[inline]
    fn slot_phys(&self, idx: u16) -> u64 {
        self.pool.phys + (idx as u64) * (BUF_SIZE as u64)
    }

    #[inline]
    fn slot_slice_mut(&mut self, idx: u16) -> &mut [u8] {
        let start = (idx as usize) * BUF_SIZE;
        &mut self.pool.as_mut_slice()[start..start + BUF_SIZE]
    }

    fn post_all(&mut self) {
        for i in 0..self.slots {
            let phys = self.slot_phys(i);
            self.queue.push_desc(i, phys, BUF_SIZE as u32, true);
        }
        self.queue.notify();
    }

    fn recycle(&mut self, idx: u16) {
        let phys = self.slot_phys(idx);
        self.queue.push_desc(idx, phys, BUF_SIZE as u32, true);
        self.queue.notify();
    }
}

struct TxRing {
    queue: SplitVirtqueue,
    pool: DmaBuf,
    free_stack: [u16; QUEUE_SIZE],
    free_count: usize,
}

impl TxRing {
    #[inline]
    fn slot_phys(&self, idx: u16) -> u64 {
        self.pool.phys + (idx as u64) * (BUF_SIZE as u64)
    }

    #[inline]
    fn slot_slice_mut(&mut self, idx: u16) -> &mut [u8] {
        let start = (idx as usize) * BUF_SIZE;
        &mut self.pool.as_mut_slice()[start..start + BUF_SIZE]
    }

    fn reclaim(&mut self) {
        while let Some((id, _len)) = self.queue.poll_used() {
            if self.free_count < self.free_stack.len() {
                self.free_stack[self.free_count] = id;
                self.free_count += 1;
            }
        }
    }

    fn pop_free(&mut self) -> Option<u16> {
        self.reclaim();
        if self.free_count == 0 {
            return None;
        }
        self.free_count -= 1;
        Some(self.free_stack[self.free_count])
    }
}

/// Polling `virtio-net-pci` driver implementing [`smoltcp::phy::Device`].
pub struct VirtioNetDriver {
    pub pci: PciDevice,
    pub mac: [u8; 6],
    rx: RxRing,
    tx: TxRing,
}

pub struct VirtioRxToken<'a> {
    rx: &'a mut RxRing,
    desc_idx: u16,
    frame_len: usize,
}

impl RxToken for VirtioRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        let result = {
            let buf = self.rx.slot_slice_mut(self.desc_idx);
            let end = (VIRTIO_NET_HDR_LEN + self.frame_len).min(BUF_SIZE);
            f(&buf[VIRTIO_NET_HDR_LEN..end])
        };
        self.rx.recycle(self.desc_idx);
        result
    }
}

pub struct VirtioTxToken<'a> {
    tx: &'a mut TxRing,
    desc_idx: u16,
}

impl TxToken for VirtioTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        let clamped = len.min(BUF_SIZE - VIRTIO_NET_HDR_LEN);
        let result = {
            let buf = self.tx.slot_slice_mut(self.desc_idx);
            buf[..VIRTIO_NET_HDR_LEN].fill(0);
            f(&mut buf[VIRTIO_NET_HDR_LEN..VIRTIO_NET_HDR_LEN + clamped])
        };
        let phys = self.tx.slot_phys(self.desc_idx);
        self.tx
            .queue
            .push_desc(self.desc_idx, phys, (VIRTIO_NET_HDR_LEN + clamped) as u32, false);
        self.tx.queue.notify();
        result
    }
}

impl Device for VirtioNetDriver {
    type RxToken<'a>
        = VirtioRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = VirtioTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let tx_idx = self.tx.pop_free()?;
        match self.rx.queue.poll_used() {
            Some((rx_idx, used_len)) => {
                let frame_len = (used_len as usize).saturating_sub(VIRTIO_NET_HDR_LEN);
                Some((
                    VirtioRxToken {
                        rx: &mut self.rx,
                        desc_idx: rx_idx,
                        frame_len,
                    },
                    VirtioTxToken {
                        tx: &mut self.tx,
                        desc_idx: tx_idx,
                    },
                ))
            }
            None => {
                // Return unused TX slot to free stack
                self.tx.free_stack[self.tx.free_count] = tx_idx;
                self.tx.free_count += 1;
                None
            }
        }
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        let tx_idx = self.tx.pop_free()?;
        Some(VirtioTxToken {
            tx: &mut self.tx,
            desc_idx: tx_idx,
        })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = ETH_MTU;
        caps.max_burst_size = Some(16);
        caps
    }
}

/// Complete IPv6-first `smoltcp` network stack bound to a `virtio-net-pci` device.
pub struct NetStack {
    driver: VirtioNetDriver,
    iface: Interface,
    link_local: Ipv6Address,
}

impl NetStack {
    /// Return the current monotonic `smoltcp` timestamp derived from `chaos::time::now_ns()`.
    #[inline]
    pub fn now() -> Instant {
        Instant::from_micros((crate::time::now_ns() / 1_000) as i64)
    }

    pub fn mac(&self) -> [u8; 6] {
        self.driver.mac
    }

    pub fn link_local_ipv6(&self) -> Ipv6Address {
        self.link_local
    }

    /// Assign an additional static IPv6 address/prefix (e.g. `fec0::10/64` or ULA/GUA).
    pub fn add_ipv6_cidr(&mut self, addr: Ipv6Address, prefix_len: u8) {
        let cidr = IpCidr::Ipv6(Ipv6Cidr::new(addr, prefix_len));
        self.iface.update_ip_addrs(|addrs| {
            if !addrs.contains(&cidr) {
                let _ = addrs.push(cidr);
            }
        });
    }

    /// Set the default IPv6 router/gateway (e.g. `fe80::1` or `fec0::2`).
    pub fn set_default_gateway_v6(&mut self, gateway: Ipv6Address) {
        let _ = self.iface.routes_mut().add_default_ipv6_route(gateway);
    }

    /// Poll RX/TX virtqueues and advance all TCP/ICMPv6/NDP timers in `sockets`.
    pub fn poll(&mut self, sockets: &mut SocketSet<'_>) -> PollResult {
        self.iface.poll(Self::now(), &mut self.driver, sockets)
    }

    pub fn interface(&self) -> &Interface {
        &self.iface
    }

    pub fn interface_mut(&mut self) -> &mut Interface {
        &mut self.iface
    }

    pub fn driver_mut(&mut self) -> &mut VirtioNetDriver {
        &mut self.driver
    }
}

/// Compute RFC 4291 modified EUI-64 link-local IPv6 address (`fe80::/64`) from a MAC.
pub fn eui64_link_local(mac: [u8; 6]) -> Ipv6Address {
    let u0 = u16::from_be_bytes([mac[0] ^ 0x02, mac[1]]);
    let u1 = u16::from_be_bytes([mac[2], 0xFF]);
    let u2 = u16::from_be_bytes([0xFE, mac[3]]);
    let u3 = u16::from_be_bytes([mac[4], mac[5]]);
    Ipv6Address::new(0xfe80, 0, 0, 0, u0, u1, u2, u3)
}

/// Probe and initialize `virtio-net-pci` with RX/TX split virtqueues and a `smoltcp` IPv6 interface.
pub fn init_virtio_net(
    ecam: &Ecam,
    pci: PciDevice,
    dma: &mut DmaAllocator,
) -> Option<NetStack> {
    let transport = VirtioPciTransport::from_pci(ecam, pci.addr)?;
    let device_cfg = transport.device_cfg?;
    if device_cfg.len() < 6 {
        crate::kprintln!("[ipv6] virtio-net DEVICE_CFG too small");
        return None;
    }

    let accepted = transport.negotiate_features(VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS)?;

    let mut mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    if (accepted & VIRTIO_NET_F_MAC) != 0 {
        for (i, b) in mac.iter_mut().enumerate() {
            *b = device_cfg.read8(i);
        }
    }

    let rx_q = transport.setup_queue(0, QUEUE_SIZE as u16, dma)?;
    let tx_q = transport.setup_queue(1, QUEUE_SIZE as u16, dma)?;
    let rx_slots = rx_q.size();
    let tx_slots = tx_q.size().min(QUEUE_SIZE as u16);

    let rx_pool = dma.alloc_zeroed((rx_slots as usize) * BUF_SIZE, 4096).ok()?;
    let tx_pool = dma.alloc_zeroed((tx_slots as usize) * BUF_SIZE, 4096).ok()?;

    let mut free_stack = [0u16; QUEUE_SIZE];
    for i in 0..(tx_slots as usize) {
        free_stack[i] = i as u16;
    }

    let mut rx = RxRing {
        queue: rx_q,
        pool: rx_pool,
        slots: rx_slots,
    };
    let tx = TxRing {
        queue: tx_q,
        pool: tx_pool,
        free_stack,
        free_count: tx_slots as usize,
    };

    transport.set_driver_ok();
    rx.post_all();

    let mut driver = VirtioNetDriver { pci, mac, rx, tx };

    let mut cfg = Config::new(HardwareAddress::Ethernet(EthernetAddress(mac)));
    cfg.random_seed = crate::rng::next_u64();
    let mut iface = Interface::new(cfg, &mut driver, NetStack::now());

    let link_local = eui64_link_local(mac);
    iface.update_ip_addrs(|addrs| {
        let _ = addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(link_local, 64)));
    });

    crate::kprintln!(
        "[ipv6] virtio-net {:02x}:{:02x}.{} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} ll={} rx={} tx={} (smoltcp ready)",
        pci.addr.bus,
        pci.addr.dev,
        pci.addr.func,
        mac[0],
        mac[1],
        mac[2],
        mac[3],
        mac[4],
        mac[5],
        link_local,
        rx_slots,
        tx_slots,
    );

    Some(NetStack {
        driver,
        iface,
        link_local,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eui64_flips_universal_local_bit() {
        let ll = eui64_link_local([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
        assert_eq!(ll, Ipv6Address::new(0xfe80, 0, 0, 0, 0x5054, 0x00ff, 0xfe12, 0x3456));
    }
}
