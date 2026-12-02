//! Opt-in IPv6-first networking subsystem (`feature = "ipv6"`).
//!
//! Excluded completely from binaries that disable the `ipv6` feature (such as
//! zero-network inference appliances). When enabled, discovers `virtio-net`
//! over PCIe ECAM for NDP/SLAAC and IPv6 transport.

use chaos_pci::{Ecam, PciBar, PciDevice};

#[derive(Debug, Clone, Copy)]
pub struct NetDevice {
    pub pci: PciDevice,
    pub bar0: Option<PciBar>,
}

/// Probe a discovered `virtio-net` PCI device and enable bus mastering.
pub fn init_virtio_net(ecam: &Ecam, pci: PciDevice) -> NetDevice {
    ecam.enable_mmio_and_bus_master(pci.addr);
    let bar0 = ecam.probe_bar(pci.addr, 0);
    crate::kprintln!(
        "[ipv6] virtio-net {:02x}:{:02x}.{} ({:04x}:{:04x}) ready for IPv6 bring-up",
        pci.addr.bus,
        pci.addr.dev,
        pci.addr.func,
        pci.vendor_id,
        pci.device_id
    );
    NetDevice { pci, bar0 }
}
