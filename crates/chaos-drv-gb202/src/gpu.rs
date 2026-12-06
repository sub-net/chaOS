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
/// Ampere/Ada/Hopper/Blackwell usable framebuffer size in MiB (`[19:0] << 20`).
pub const NV_USABLE_FB_SIZE_IN_MB: usize = 0x0011_83A4;
/// Sysmem flush buffer physical address registers (`dma >> 8`, `dma >> 40`).
pub const NV_PFB_NISO_FLUSH_SYSMEM_ADDR: usize = 0x0010_0C10;
pub const NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI: usize = 0x0010_0C40;
/// WPR2 hardware range registers (`>> 4` = 128 KiB aligned).
pub const NV_PFB_PRI_MMU_WPR2_ADDR_LO: usize = 0x001F_A824;
pub const NV_PFB_PRI_MMU_WPR2_ADDR_HI: usize = 0x001F_A828;
/// Confidential Computing control register (bit 0 = CC enabled).
pub const NV_PFB_PRI_MMU_CC_CTL: usize = 0x0010_0E00;
/// BAR0 usermode doorbell aperture (`HOPPER_USERMODE_A`, 64 KiB).
pub const NV_USERMODE_BAR0_BASE: usize = 0x00BB_0000;
pub const NV_USERMODE_BAR0_SIZE: usize = 0x0001_0000;

/// NVIDIA Blackwell 2 (`GB202`) & core RM hardware class IDs.
pub mod classes {
    pub const NV01_ROOT: u32 = 0x0000;
    pub const NV01_ROOT_CLIENT: u32 = 0x0041;
    pub const NV01_MEMORY_SYSTEM: u32 = 0x003E;
    pub const NV01_MEMORY_LOCAL_PRIVILEGED: u32 = 0x003F;
    pub const NV01_MEMORY_LOCAL_USER: u32 = 0x0040;
    pub const NV01_DEVICE_0: u32 = 0x0080;
    pub const NV20_SUBDEVICE_0: u32 = 0x2080;
    pub const NV50_MEMORY_VIRTUAL: u32 = 0x50A0;
    pub const FERMI_CONTEXT_SHARE_A: u32 = 0x9067;
    pub const GF100_SUBDEVICE_MASTER: u32 = 0x90E6;
    pub const FERMI_VASPACE_A: u32 = 0x90F1;
    pub const KEPLER_CHANNEL_GROUP_A: u32 = 0xA06C;
    pub const HOPPER_USERMODE_A: u32 = 0xC661;
    pub const BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0xCA6F;
    pub const BLACKWELL_DMA_COPY_B: u32 = 0xCAB5;
    pub const BLACKWELL_A: u32 = 0xCD97;
    pub const BLACKWELL_COMPUTE_A: u32 = 0xCDC0;
    pub const BLACKWELL_B: u32 = 0xCE97;
    pub const BLACKWELL_COMPUTE_B: u32 = 0xCEC0;
}

/// NVIDIA architecture ID for Blackwell (`GB2xx` family).
pub const ARCH_BLACKWELL_GB2XX: u8 = 0x1B;
/// Implementation ID for `GB202` die (RTX 5090 / RTX PRO 6000 Blackwell).
pub const IMPL_GB202: u8 = 0x02;

/// Read actual usable VRAM capacity in bytes from `NV_USABLE_FB_SIZE_IN_MB` (`0x0011_83A4`).
/// Returns `None` if the register reads zero or all-ones (e.g. unpopulated QEMU mock).
#[inline]
pub fn read_usable_vram_bytes(bar0: &MmioRegion) -> Option<u64> {
    let raw = bar0.read32(NV_USABLE_FB_SIZE_IN_MB);
    if raw == 0 || raw == 0xFFFF_FFFF {
        return None;
    }
    let mib = (raw & 0x000F_FFFF) as u64;
    if mib == 0 {
        None
    } else {
        Some(mib << 20)
    }
}

/// Program the required 4 KiB sysmem flush buffer physical address into
/// `NV_PFB_NISO_FLUSH_SYSMEM_ADDR` / `_HI` before booting GSP-RM.
#[inline]
pub fn program_sysmem_flush_page(bar0: &MmioRegion, phys_addr: u64) {
    bar0.write32(NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, (phys_addr >> 40) as u32);
    bar0.write32(NV_PFB_NISO_FLUSH_SYSMEM_ADDR, (phys_addr >> 8) as u32);
}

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
    /// BAR2/3 (`gpuPhysInstAddr`, 32 MiB 64-bit BAR on Blackwell).
    pub bar2: Option<PciBar>,
    /// PCI Subsystem ID (`(subdevice_id << 16) | subvendor_id` at config offset `0x2C`).
    pub subsystem_id: u32,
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
    let bar2 = ecam.probe_bar(pci.addr, 3);
    let subsystem_id = ecam.read32(pci.addr, 0x2C);

    ecam.enable_mmio_and_bus_master(pci.addr);

    let mmio = unsafe { MmioRegion::new(bar0.addr as usize, bar0.size as usize) };
    let raw_boot_0 = mmio.read32(NV_PMC_BOOT_0);
    let raw_boot_42 = mmio.read32(NV_PMC_BOOT_42);

    if (raw_boot_0 == 0xFFFF_FFFF && raw_boot_42 == 0xFFFF_FFFF)
        || (raw_boot_0 == 0 && raw_boot_42 == 0)
    {
        return Err(ProbeError::Bar0ReadFailed);
    }

    let chip = ChipId::decode(raw_boot_0, raw_boot_42);

    Ok(ProbedGpu {
        pci,
        bar0,
        bar1,
        bar2,
        subsystem_id,
        chip,
    })
}

/// Detect PCIe BAR0 bus loss (`0xFFFF_FFFF` floating completions on both `NV_PMC_BOOT_0`
/// and `NV_PMC_BOOT_42`), matching `nvdriver` commit `821fb8ea`.
#[inline]
pub fn bar0_bus_lost(bar0: &MmioRegion) -> bool {
    bar0.len() >= NV_PMC_BOOT_42 + 4
        && bar0.read32(NV_PMC_BOOT_0) == 0xFFFF_FFFF
        && bar0.read32(NV_PMC_BOOT_42) == 0xFFFF_FFFF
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
