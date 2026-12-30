//! IPv6-first networking stack (`feature = "ipv6"`): VirtIO-net 1.0 PCI driver + `smoltcp`.
//!
//! Excluded completely from binaries that disable `ipv6` (such as zero-network
//! GPU inference appliances). When enabled, drives `virtio-net-pci` RX/TX split
//! virtqueues over `chaos-dma` with negotiated MTU support (1500..=9000 jumbo
//! frames) and wraps `smoltcp` with IPv6 (EUI-64 link-local, static CIDR / NDP /
//! SLAAC, ICMPv6, plain TCP, and optional `udp` sockets via `feature = "udp"`).

pub use smoltcp;

use chaos_dma::DmaAllocator;
use chaos_pci::{Ecam, PciDevice};
use smoltcp::iface::{Config, Interface, PollResult, SocketSet};
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::time::Instant;
use smoltcp::wire::{EthernetAddress, HardwareAddress, IpCidr, Ipv6Address, Ipv6Cidr};

use crate::virtio::net_rings::{
    ETH_HDR_LEN, VIRTIO_NET_HDR_LEN, VirtioNetRxRing as RxRing, VirtioNetTxRing as TxRing,
    init_virtio_net_rings,
};
pub use crate::virtio::net_rings::slot_size_for_mtu;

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
            let buf = self.rx.slot_slice(self.desc_idx);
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
        assert!(len <= self.tx.slot_size - VIRTIO_NET_HDR_LEN);
        let result = {
            let buf = self.tx.slot_slice_mut(self.desc_idx);
            buf[..VIRTIO_NET_HDR_LEN].fill(0);
            f(&mut buf[VIRTIO_NET_HDR_LEN..VIRTIO_NET_HDR_LEN + len])
        };
        let phys = self.tx.slot_phys(self.desc_idx);
        self.tx.queue.push_desc(
            self.desc_idx,
            phys,
            (VIRTIO_NET_HDR_LEN + len) as u32,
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

/// Extension trait over [`smoltcp::phy::Device`] for polling bare-metal NIC drivers
/// (`VirtioNetDriver`, `dwmac::DwmacDriver`, etc.).
pub trait PollNetDevice: Device {
    /// Return `true` when at least one completed RX frame is waiting.
    fn has_rx_ready(&self) -> bool;

    /// Return `true` when the RX path is wired to an interrupt wakeup vector.
    fn rx_irq_capable(&self) -> bool {
        false
    }

    /// Enable (`true`) or suppress (`false`) RX interrupt wakeups if supported.
    fn set_rx_irq(&mut self, _enable: bool) {}

    /// Reclaim completed TX descriptors before polling `smoltcp`.
    fn reclaim_tx(&mut self) {}

    /// Enable or disable doorbell batching across a `smoltcp` poll burst.
    fn set_deferred_notify(&mut self, _defer: bool) {}

    /// Flush any deferred RX/TX doorbells queued during a `smoltcp` poll burst.
    fn flush_doorbells(&mut self) {}
}

impl PollNetDevice for VirtioNetDriver {
    #[inline]
    fn has_rx_ready(&self) -> bool {
        VirtioNetDriver::has_rx_ready(self)
    }

    #[inline]
    fn rx_irq_capable(&self) -> bool {
        VirtioNetDriver::rx_irq_capable(self)
    }

    #[inline]
    fn set_rx_irq(&mut self, enable: bool) {
        VirtioNetDriver::set_rx_irq(self, enable);
    }

    #[inline]
    fn reclaim_tx(&mut self) {
        self.tx.reclaim();
    }

    #[inline]
    fn set_deferred_notify(&mut self, defer: bool) {
        VirtioNetDriver::set_deferred_notify(self, defer);
    }

    #[inline]
    fn flush_doorbells(&mut self) {
        VirtioNetDriver::flush_doorbells(self);
    }
}

/// Complete IPv6-first `smoltcp` network stack bound to any [`PollNetDevice`]
/// (defaults to `VirtioNetDriver`; also supports `dwmac::DwmacDriver`).
pub struct NetStack<D: Device = VirtioNetDriver> {
    driver: D,
    iface: Interface,
    mac: [u8; 6],
    ip_mtu: usize,
    link_local: Ipv6Address,
}

impl<D: Device> NetStack<D> {
    /// Construct a `NetStack` over any [`smoltcp::phy::Device`] with an EUI-64 link-local IPv6 address.
    pub fn from_device(mut driver: D, mac: [u8; 6], ip_mtu: usize) -> Self {
        let mut cfg = Config::new(HardwareAddress::Ethernet(EthernetAddress(mac)));
        cfg.random_seed = crate::rng::next_u64();
        let mut iface = Interface::new(cfg, &mut driver, Self::now());

        let link_local = eui64_link_local(mac);
        iface.update_ip_addrs(|addrs| {
            let _ = addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(link_local, 64)));
        });

        Self {
            driver,
            iface,
            mac,
            ip_mtu,
            link_local,
        }
    }

    /// Return the current monotonic `smoltcp` timestamp derived from `chaos::time::now_ns()`.
    #[inline]
    pub fn now() -> Instant {
        Instant::from_micros((crate::time::now_ns() / 1_000) as i64)
    }

    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    /// Negotiated IP MTU in bytes (e.g. `1500` standard or `9000` jumbo frames).
    pub fn ip_mtu(&self) -> usize {
        self.ip_mtu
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

    /// Return microseconds until the next `smoltcp` protocol timer fires, or `None` if idle.
    #[inline]
    pub fn poll_delay_us(&mut self, sockets: &SocketSet<'_>) -> Option<u64> {
        self.iface
            .poll_delay(Self::now(), sockets)
            .map(|d| d.total_micros())
    }

    pub fn interface(&self) -> &Interface {
        &self.iface
    }

    pub fn interface_mut(&mut self) -> &mut Interface {
        &mut self.iface
    }

    pub fn driver_mut(&mut self) -> &mut D {
        &mut self.driver
    }
}

impl<D: PollNetDevice> NetStack<D> {
    /// Return `true` when at least one completed RX frame is waiting.
    #[inline]
    pub fn has_rx_ready(&self) -> bool {
        self.driver.has_rx_ready()
    }

    /// Return `true` when the RX path is wired to an interrupt wakeup vector.
    #[inline]
    pub fn rx_irq_capable(&self) -> bool {
        self.driver.rx_irq_capable()
    }

    /// Enable (`true`) or suppress (`false`) RX interrupt wakeups.
    #[inline]
    pub fn set_rx_irq(&mut self, enable: bool) {
        self.driver.set_rx_irq(enable);
    }

    /// Poll RX/TX rings and advance all TCP/UDP/ICMPv6/NDP timers in `sockets`.
    ///
    /// Batches doorbells across the entire `smoltcp` poll burst when supported.
    pub fn poll(&mut self, sockets: &mut SocketSet<'_>) -> PollResult {
        self.driver.reclaim_tx();
        self.driver.set_deferred_notify(true);
        let res = self.iface.poll(Self::now(), &mut self.driver, sockets);
        self.driver.flush_doorbells();
        self.driver.set_deferred_notify(false);
        res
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
    let rings = init_virtio_net_rings(ecam, pci, [0x52, 0x54, 0x00, 0x12, 0x34, 0x56], dma)?;
    let mac = rings.mac;
    let ip_mtu = rings.ip_mtu;
    let slot_size = rings.slot_size;
    let rx_irq = rings.rx_irq;
    let rx_slots = rings.rx.slots;
    let tx_slots = rings.tx.free_count as u16;

    let driver = VirtioNetDriver {
        pci,
        mac,
        ip_mtu,
        rx: rings.rx,
        tx: rings.tx,
    };

    let stack = NetStack::from_device(driver, mac, ip_mtu);
    let link_local = stack.link_local_ipv6();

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

    Some(stack)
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
