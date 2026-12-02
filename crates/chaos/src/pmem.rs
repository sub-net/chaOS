//! Opt-in `virtio-pmem` zero-copy host file aperture discovery (`feature = "virtio-pmem"`).

use chaos_pci::{Ecam, PciBar, PciDevice};

#[derive(Debug, Clone, Copy)]
pub struct PmemDevice {
    pub pci: PciDevice,
    pub bar0: Option<PciBar>,
}

pub fn init_virtio_pmem(ecam: &Ecam, pci: PciDevice) -> PmemDevice {
    ecam.enable_mmio_and_bus_master(pci.addr);
    let bar0 = ecam.probe_bar(pci.addr, 0);
    crate::kprintln!(
        "[pmem] virtio-pmem {:02x}:{:02x}.{} ({:04x}:{:04x}) detected",
        pci.addr.bus,
        pci.addr.dev,
        pci.addr.func,
        pci.vendor_id,
        pci.device_id
    );
    PmemDevice { pci, bar0 }
}
