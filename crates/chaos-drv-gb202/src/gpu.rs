//! NVIDIA Blackwell (GB202) register probe and silicon identification.
//!
//! Register offsets follow NVIDIA's MIT-licensed `open-gpu-kernel-modules`
//! published hardware definitions (`NV_PMC_BOOT_0` at `0x0000_0000`,
//! `NV_PMC_BOOT_42` at `0x0000_0A00`).

use chaos_pci::MmioRegion;
use chaos_pci::pci::{
    Ecam, PCI_DEVICE_RTX_5090, PCI_DEVICE_RTX_PRO_6000_SERVER, PCI_DEVICE_RTX_PRO_6000_WS,
    PCI_DEVICE_RTX_PRO_6000_WS_ALT, PCI_DEVICE_RTX_PRO_6000D_MAXQ, PciBar, PciDevice,
};

/// Legacy PMC boot identification register offset in BAR0.
pub const NV_PMC_BOOT_0: usize = 0x0000_0000;
/// Extended PMC boot identification register offset in BAR0 (Blackwell+).
pub const NV_PMC_BOOT_42: usize = 0x0000_0A00;

/// NVIDIA architecture ID for Blackwell (`GB2xx` family).
pub const ARCH_BLACKWELL_GB2XX: u8 = 0x1B;
/// Implementation ID for `GB202` die (RTX 5090 / RTX PRO 6000 Blackwell).
pub const IMPL_GB202: u8 = 0x02;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChipId {
    pub raw_boot_0: u32,
    pub raw_boot_42: u32,
    pub arch: u8,
    pub implementation: u8,
    pub major_rev: u8,
    pub minor_rev: u8,
}

impl ChipId {
    /// Decode silicon architecture and stepping from `NV_PMC_BOOT_0` and
    /// `NV_PMC_BOOT_42`. Uses `NV_PMC_BOOT_42` when populated (Blackwell and
    /// newer), falling back to `NV_PMC_BOOT_0` otherwise.
    pub fn decode(raw_boot_0: u32, raw_boot_42: u32) -> Self {
        if raw_boot_42 != 0 && raw_boot_42 != 0xFFFF_FFFF {
            let arch = ((raw_boot_42 >> 24) & 0x3F) as u8;
            let implementation = ((raw_boot_42 >> 20) & 0x0F) as u8;
            let major_rev = ((raw_boot_42 >> 16) & 0x0F) as u8;
            let minor_rev = ((raw_boot_42 >> 12) & 0x0F) as u8;
            Self {
                raw_boot_0,
                raw_boot_42,
                arch,
                implementation,
                major_rev,
                minor_rev,
            }
        } else {
            let arch_0 = ((raw_boot_0 >> 24) & 0x1F) as u8;
            let arch_1 = ((raw_boot_0 >> 8) & 0x01) as u8;
            let arch = (arch_1 << 5) | arch_0;
            let implementation = ((raw_boot_0 >> 20) & 0x0F) as u8;
            let major_rev = ((raw_boot_0 >> 4) & 0x0F) as u8;
            let minor_rev = (raw_boot_0 & 0x0F) as u8;
            Self {
                raw_boot_0,
                raw_boot_42,
                arch,
                implementation,
                major_rev,
                minor_rev,
            }
        }
    }

    pub fn is_gb202(&self) -> bool {
        self.arch == ARCH_BLACKWELL_GB2XX && self.implementation == IMPL_GB202
    }
}

pub fn card_name(device_id: u16) -> &'static str {
    match device_id {
        PCI_DEVICE_RTX_5090 => "NVIDIA GeForce RTX 5090 (GB202)",
        PCI_DEVICE_RTX_PRO_6000_WS | PCI_DEVICE_RTX_PRO_6000_WS_ALT => {
            "NVIDIA RTX PRO 6000 Blackwell Workstation (GB202GL)"
        }
        PCI_DEVICE_RTX_PRO_6000D_MAXQ => "NVIDIA RTX PRO 6000D Blackwell Max-Q (GB202GL)",
        PCI_DEVICE_RTX_PRO_6000_SERVER => "NVIDIA RTX PRO 6000 Blackwell Server (GB202GL)",
        _ => "NVIDIA GPU (unknown PCI device ID)",
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ProbedGpu {
    pub pci: PciDevice,
    pub bar0: PciBar,
    pub bar1: Option<PciBar>,
    pub chip: ChipId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeError {
    MissingBar0,
    Bar0TooSmall,
    Bar0ReadFailed,
}

/// Enable MMIO + Bus Master on an NVIDIA GPU, probe BAR0/BAR1, and read
/// `NV_PMC_BOOT_0` and `NV_PMC_BOOT_42` directly from BAR0.
///
/// # Safety
/// Caller must ensure BAR0 is identity-mapped in the active page tables.
pub unsafe fn probe_nvidia_gpu(ecam: &Ecam, pci: PciDevice) -> Result<ProbedGpu, ProbeError> {
    let bar0 = ecam.probe_bar(pci.addr, 0).ok_or(ProbeError::MissingBar0)?;
    if bar0.addr == 0 || bar0.size < 0x1000 {
        return Err(ProbeError::Bar0TooSmall);
    }
    let bar1 = ecam.probe_bar(pci.addr, 1);

    ecam.enable_mmio_and_bus_master(pci.addr);

    let mmio = unsafe { MmioRegion::new(bar0.addr as usize, bar0.size as usize) };
    let raw_boot_0 = mmio.read32(NV_PMC_BOOT_0);
    let raw_boot_42 = mmio.read32(NV_PMC_BOOT_42);

    if raw_boot_0 == 0xFFFF_FFFF && raw_boot_42 == 0xFFFF_FFFF {
        return Err(ProbeError::Bar0ReadFailed);
    }

    let chip = ChipId::decode(raw_boot_0, raw_boot_42);

    Ok(ProbedGpu {
        pci,
        bar0,
        bar1,
        chip,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_gb202_boot42_and_legacy_boot0() {
        // GB202 A1 in NV_PMC_BOOT_42: arch=0x1B, impl=0x2, major=0xA, minor=0x1
        let boot42 = (0x1B << 24) | (0x2 << 20) | (0xA << 16) | (0x1 << 12);
        let id = ChipId::decode(0, boot42);
        assert!(id.is_gb202());
        assert_eq!((id.arch, id.implementation, id.major_rev, id.minor_rev), (0x1B, 0x02, 0xA, 0x1));

        // Fallback when NV_PMC_BOOT_42 is zeroed on older silicon: arch=0x19 (Ada), impl=0x2 (AD102)
        let boot0 = (0x19 << 24) | (0x2 << 20) | 0xA1;
        let legacy = ChipId::decode(boot0, 0);
        assert!(!legacy.is_gb202());
        assert_eq!((legacy.arch, legacy.implementation, legacy.major_rev, legacy.minor_rev), (0x19, 0x02, 0xA, 0x1));
    }
}
