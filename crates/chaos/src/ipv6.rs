//! IPv6-first networking stack (`feature = "ipv6"`): VirtIO-net 1.0 PCI driver + `smoltcp`.
//!
//! Excluded completely from binaries that disable `ipv6` (such as zero-network
//! GPU inference appliances). When enabled, drives `virtio-net-pci` RX/TX split
//! virtqueues over `chaos-dma` with negotiated MTU support (1500..=9000 jumbo
//! frames) and wraps `smoltcp` with IPv6 (EUI-64 link-local, static CIDR / NDP /
//! SLAAC, ICMPv6, plain TCP, and optional `udp` sockets via `feature = "udp"`).

pub use smoltcp;

use chaos_dma::{DmaAllocator, DmaBuf};
use chaos_pci::{Ecam, PciDevice};
use smoltcp::iface::{Config, Interface, PollResult, SocketSet};
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::time::Instant;
use smoltcp::wire::{EthernetAddress, HardwareAddress, IpCidr, Ipv6Address, Ipv6Cidr};

use crate::virtio::{SplitVirtqueue, VirtioPciTransport};

const VIRTIO_NET_F_MTU: u64 = 1 << 3;
const VIRTIO_NET_F_MAC: u64 = 1 << 5;
const VIRTIO_NET_F_STATUS: u64 = 1 << 16;

/// Size of `struct virtio_net_hdr_v1` under VirtIO 1.0 (`VIRTIO_F_VERSION_1`).
const VIRTIO_NET_HDR_LEN: usize = 12;
const ETH_HDR_LEN: usize = 14;
const DEFAULT_IP_MTU: usize = 1500;
const MAX_IP_MTU: usize = 9000;
const QUEUE_SIZE: usize = 64;

/// Compute power-of-two DMA buffer slot size for an IP MTU (2 KiB for 1500, 16 KiB for 9000).
pub const fn slot_size_for_mtu(ip_mtu: usize) -> usize {
    let clamped = if ip_mtu < DEFAULT_IP_MTU {
        DEFAULT_IP_MTU
    } else if ip_mtu > MAX_IP_MTU {
        MAX_IP_MTU
    } else {
        ip_mtu
    };
    let raw = VIRTIO_NET_HDR_LEN + ETH_HDR_LEN + clamped + 4; // +4 for optional VLAN tag
    let pow2 = raw.next_power_of_two();
    if pow2 < 2048 { 2048 } else { pow2 }
}

struct RxRing {
    queue: SplitVirtqueue,
    pool: DmaBuf,
    slots: u16,
    slot_size: usize,
    defer_notify: bool,
    dirty: bool,
}

impl RxRing {
    #[inline]
    fn slot_phys(&self, idx: u16) -> u64 {
        self.pool.phys + (idx as u64) * (self.slot_size as u64)
    }

    #[inline]
    fn slot_slice_mut(&mut self, idx: u16) -> &mut [u8] {
        let start = (idx as usize) * self.slot_size;
        &mut self.pool.as_mut_slice()[start..start + self.slot_size]
    }

    fn post_all(&mut self) {
        let len = self.slot_size as u32;
        for i in 0..self.slots {
            let phys = self.slot_phys(i);
            self.queue.push_desc(i, phys, len, true);
        }
        self.queue.notify();
    }

    #[inline]
    fn recycle(&mut self, idx: u16) {
        let phys = self.slot_phys(idx);
        self.queue.push_desc(idx, phys, self.slot_size as u32, true);
        if self.defer_notify {
            self.dirty = true;
        } else {
            self.queue.notify();
        }
    }

    #[inline]
    fn flush_notify(&mut self) {
        if self.dirty {
            self.dirty = false;
            self.queue.notify();
        }
    }
}

struct TxRing {
    queue: SplitVirtqueue,
    pool: DmaBuf,
    slot_size: usize,
    free_stack: [u16; QUEUE_SIZE],
    free_count: usize,
    defer_notify: bool,
    dirty: bool,
}

impl TxRing {
    #[inline]
    fn slot_phys(&self, idx: u16) -> u64 {
        self.pool.phys + (idx as u64) * (self.slot_size as u64)
    }

    #[inline]
    fn slot_slice_mut(&mut self, idx: u16) -> &mut [u8] {
        let start = (idx as usize) * self.slot_size;
        &mut self.pool.as_mut_slice()[start..start + self.slot_size]
    }

    #[inline]
    fn push_free(&mut self, id: u16) {
        if self.free_count < self.free_stack.len() {
            self.free_stack[self.free_count] = id;
            self.free_count += 1;
        }
    }

    fn reclaim(&mut self) {
        while let Some((id, _len)) = self.queue.poll_used() {
            self.push_free(id);
        }
    }

    #[inline]
    fn pop_free(&mut self) -> Option<u16> {
        if self.free_count == 0 {
            self.reclaim();
            if self.free_count == 0 {
                return None;
            }
        }
        self.free_count -= 1;
        Some(self.free_stack[self.free_count])
    }

    #[inline]
    fn flush_notify(&mut self) {
        if self.dirty {
            self.dirty = false;
            self.queue.notify();
        }
    }
}

/// Polling `virtio-net-pci` driver implementing [`smoltcp::phy::Device`].
pub struct VirtioNetDriver {
    pub pci: PciDevice,
    pub mac: [u8; 6],
    pub ip_mtu: usize,
    rx: RxRing,
    tx: TxRing,
}

impl VirtioNetDriver {
    /// Return `true` when at least one completed RX frame is waiting in the virtqueue.
    #[inline]
    pub fn has_rx_ready(&self) -> bool {
        self.rx.queue.has_used()
    }

    /// Return `true` when the RX virtqueue is wired to a PCI MSI-X wakeup vector.
    #[inline]
    pub fn rx_irq_capable(&self) -> bool {
        self.rx.queue.irq_capable()
    }

    /// Enable (`true`) or suppress (`false`) RX virtqueue MSI-X wakeups.
    #[inline]
    pub fn set_rx_irq(&mut self, enable: bool) {
        self.rx.queue.set_interrupts(enable);
    }

    #[inline]
    fn set_deferred_notify(&mut self, defer: bool) {
        self.rx.defer_notify = defer;
        self.tx.defer_notify = defer;
    }

    #[inline]
    fn flush_doorbells(&mut self) {
        self.rx.flush_notify();
        self.tx.flush_notify();
    }
}

pub struct VirtioRxToken<'a> {
    rx: &'a mut RxRing,
    desc_idx: u16,
    frame_len: usize,
    consumed: bool,
}

impl Drop for VirtioRxToken<'_> {
    fn drop(&mut self) {
        if !self.consumed {
            self.rx.recycle(self.desc_idx);
        }
    }
}

impl RxToken for VirtioRxToken<'_> {
    fn consume<R, F>(mut self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        self.consumed = true;
        let max_len = self.rx.slot_size;
        let result = {
            let buf = self.rx.slot_slice_mut(self.desc_idx);
            let end = (VIRTIO_NET_HDR_LEN + self.frame_len).min(max_len);
            f(&buf[VIRTIO_NET_HDR_LEN..end])
        };
        self.rx.recycle(self.desc_idx);
        result
    }
}

pub struct VirtioTxToken<'a> {
    tx: &'a mut TxRing,
    desc_idx: u16,
    consumed: bool,
}

impl Drop for VirtioTxToken<'_> {
    fn drop(&mut self) {
        if !self.consumed {
            self.tx.push_free(self.desc_idx);
        }
    }
}

impl TxToken for VirtioTxToken<'_> {
    fn consume<R, F>(mut self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        self.consumed = true;
        let clamped = len.min(self.tx.slot_size - VIRTIO_NET_HDR_LEN);
        let result = {
            let buf = self.tx.slot_slice_mut(self.desc_idx);
            buf[..VIRTIO_NET_HDR_LEN].fill(0);
            f(&mut buf[VIRTIO_NET_HDR_LEN..VIRTIO_NET_HDR_LEN + clamped])
        };
        let phys = self.tx.slot_phys(self.desc_idx);
        self.tx.queue.push_desc(
            self.desc_idx,
            phys,
            (VIRTIO_NET_HDR_LEN + clamped) as u32,
            false,
        );
        if self.tx.defer_notify {
            self.tx.dirty = true;
        } else {
            self.tx.queue.notify();
        }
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
        if !self.rx.queue.has_used() {
            return None;
        }
        let tx_idx = self.tx.pop_free()?;
        match self.rx.queue.poll_used() {
            Some((rx_idx, used_len)) => {
                let frame_len = (used_len as usize).saturating_sub(VIRTIO_NET_HDR_LEN);
                Some((
                    VirtioRxToken {
                        rx: &mut self.rx,
                        desc_idx: rx_idx,
                        frame_len,
                        consumed: false,
                    },
                    VirtioTxToken {
                        tx: &mut self.tx,
                        desc_idx: tx_idx,
                        consumed: false,
                    },
                ))
            }
            None => {
                self.tx.push_free(tx_idx);
                None
            }
        }
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        let tx_idx = self.tx.pop_free()?;
        Some(VirtioTxToken {
            tx: &mut self.tx,
            desc_idx: tx_idx,
            consumed: false,
        })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = ETH_HDR_LEN + self.ip_mtu;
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

    /// Negotiated IP MTU in bytes (e.g. `1500` standard or `9000` jumbo frames).
    pub fn ip_mtu(&self) -> usize {
        self.driver.ip_mtu
    }

    pub fn link_local_ipv6(&self) -> Ipv6Address {
        self.link_local
    }

    /// Assign an additional static IPv6 address/prefix (e.g. `fd00::10/64` or GUA).
    pub fn add_ipv6_cidr(&mut self, addr: Ipv6Address, prefix_len: u8) {
        let cidr = IpCidr::Ipv6(Ipv6Cidr::new(addr, prefix_len));
        self.iface.update_ip_addrs(|addrs| {
            if !addrs.contains(&cidr) {
                let _ = addrs.push(cidr);
            }
        });
    }

    /// Set the default IPv6 router/gateway (e.g. `fe80::1`).
    pub fn set_default_gateway_v6(&mut self, gateway: Ipv6Address) {
        let _ = self.iface.routes_mut().add_default_ipv6_route(gateway);
    }

    /// Return `true` when at least one completed RX frame is waiting in the virtqueue.
    #[inline]
    pub fn has_rx_ready(&self) -> bool {
        self.driver.has_rx_ready()
    }

    /// Return `true` when the RX virtqueue is wired to a PCI MSI-X wakeup vector.
    #[inline]
    pub fn rx_irq_capable(&self) -> bool {
        self.driver.rx_irq_capable()
    }

    /// Enable (`true`) or suppress (`false`) RX virtqueue MSI-X wakeups.
    #[inline]
    pub fn set_rx_irq(&mut self, enable: bool) {
        self.driver.set_rx_irq(enable);
    }

    /// Return microseconds until the next `smoltcp` protocol timer fires, or `None` if idle.
    #[inline]
    pub fn poll_delay_us(&mut self, sockets: &SocketSet<'_>) -> Option<u64> {
        self.iface
            .poll_delay(Self::now(), sockets)
            .map(|d| d.total_micros())
    }

    /// Poll RX/TX virtqueues and advance all TCP/UDP/ICMPv6/NDP timers in `sockets`.
    ///
    /// Batches VirtIO RX/TX doorbells across the entire `smoltcp` poll burst so
    /// multi-packet exchanges trigger at most one RX + one TX VMEXIT.
    pub fn poll(&mut self, sockets: &mut SocketSet<'_>) -> PollResult {
        self.driver.tx.reclaim();
        self.driver.set_deferred_notify(true);
        let res = self.iface.poll(Self::now(), &mut self.driver, sockets);
        self.driver.flush_doorbells();
        self.driver.set_deferred_notify(false);
        res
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
pub fn init_virtio_net(ecam: &Ecam, pci: PciDevice, dma: &mut DmaAllocator) -> Option<NetStack> {
    let mut transport = VirtioPciTransport::from_pci(ecam, pci.addr)?;
    let device_cfg = transport.device_cfg?;
    if device_cfg.len() < 6 {
        crate::kprintln!("[ipv6] virtio-net DEVICE_CFG too small");
        return None;
    }

    let accepted =
        transport.negotiate_features(VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS | VIRTIO_NET_F_MTU)?;
    let msix_ok = transport.enable_msix(ecam, pci.addr);

    let mut mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    if (accepted & VIRTIO_NET_F_MAC) != 0 {
        for (i, b) in mac.iter_mut().enumerate() {
            *b = device_cfg.read8(i);
        }
    }

    // VirtIO 1.0 Section 5.1.4: `mtu` is u16 at DEVICE_CFG offset 10 when VIRTIO_NET_F_MTU is set.
    let ip_mtu = if (accepted & VIRTIO_NET_F_MTU) != 0 && device_cfg.len() >= 12 {
        let dev_mtu = device_cfg.read16(10) as usize;
        dev_mtu.clamp(DEFAULT_IP_MTU, MAX_IP_MTU)
    } else {
        DEFAULT_IP_MTU
    };
    let slot_size = slot_size_for_mtu(ip_mtu);

    let rx_q = transport.setup_queue_with_msix(0, QUEUE_SIZE as u16, msix_ok.then_some(0), dma)?;
    let tx_q = transport.setup_queue_with_msix(1, QUEUE_SIZE as u16, None, dma)?;
    let rx_irq = rx_q.irq_capable();
    let rx_slots = rx_q.size();
    let tx_slots = tx_q.size().min(QUEUE_SIZE as u16);

    let rx_pool = dma
        .alloc_zeroed((rx_slots as usize) * slot_size, 4096)
        .ok()?;
    let tx_pool = dma
        .alloc_zeroed((tx_slots as usize) * slot_size, 4096)
        .ok()?;

    let mut free_stack = [0u16; QUEUE_SIZE];
    for i in 0..(tx_slots as usize) {
        free_stack[i] = i as u16;
    }

    let mut rx = RxRing {
        queue: rx_q,
        pool: rx_pool,
        slots: rx_slots,
        slot_size,
        defer_notify: false,
        dirty: false,
    };
    let tx = TxRing {
        queue: tx_q,
        pool: tx_pool,
        slot_size,
        free_stack,
        free_count: tx_slots as usize,
        defer_notify: false,
        dirty: false,
    };

    transport.set_driver_ok();
    rx.post_all();

    let mut driver = VirtioNetDriver {
        pci,
        mac,
        ip_mtu,
        rx,
        tx,
    };

    let mut cfg = Config::new(HardwareAddress::Ethernet(EthernetAddress(mac)));
    cfg.random_seed = crate::rng::next_u64();
    let mut iface = Interface::new(cfg, &mut driver, NetStack::now());

    let link_local = eui64_link_local(mac);
    iface.update_ip_addrs(|addrs| {
        let _ = addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(link_local, 64)));
    });

    crate::kprintln!(
        "[ipv6] virtio-net {:02x}:{:02x}.{} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} mtu={} slot={}B ll={} rx={} tx={} msix={} (smoltcp ready)",
        pci.addr.bus,
        pci.addr.dev,
        pci.addr.func,
        mac[0],
        mac[1],
        mac[2],
        mac[3],
        mac[4],
        mac[5],
        ip_mtu,
        slot_size,
        link_local,
        rx_slots,
        tx_slots,
        if rx_irq { "on" } else { "off" },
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
    fn eui64_flips_universal_local_bit_and_mtu_slots_scale() {
        let ll = eui64_link_local([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
        assert_eq!(
            ll,
            Ipv6Address::new(0xfe80, 0, 0, 0, 0x5054, 0x00ff, 0xfe12, 0x3456)
        );
        assert_eq!(slot_size_for_mtu(1500), 2048);
        assert_eq!(slot_size_for_mtu(9000), 16384);
    }
}
