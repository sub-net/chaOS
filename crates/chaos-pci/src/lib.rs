#![no_std]

//! `no_std` PCIe ECAM scanner, 64-bit BAR prober, and volatile MMIO regions for `chaOS`.

pub mod mmio;
pub mod pci;

pub use mmio::MmioRegion;
pub use pci::{Ecam, PciAddr, PciBar, PciDevice};
