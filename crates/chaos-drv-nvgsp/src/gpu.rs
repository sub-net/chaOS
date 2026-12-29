//! Shared NVIDIA GPU register probe, silicon identification, and RM class IDs.
//!
//! Register offsets follow NVIDIA's MIT-licensed `open-gpu-kernel-modules`
//! published hardware definitions.

use chaos_pci::MmioRegion;
use chaos_pci::pci::{Ecam, PciBar, PciDevice};

/// Legacy PMC boot identification register offset in BAR0.
pub const NV_PMC_BOOT_0: usize = 0x0000_0000;
/// Extended PMC boot identification register offset in BAR0 (Ampere+).
pub const NV_PMC_BOOT_42: usize = 0x0000_0A00;
/// Ampere/Ada/Hopper/Blackwell usable framebuffer size in MiB (`[19:0] << 20`).
pub const NV_USABLE_FB_SIZE_IN_MB: usize = 0x0011_83A4;
/// Ampere/Turing/Ada NISO sysmem flush page registers (`dma >> 8`, `(dma >> 40) & 0xFF_FFFF`).
pub const NV_PFB_NISO_FLUSH_SYSMEM_ADDR: usize = 0x0010_0C10;
pub const NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI: usize = 0x0010_0C40;
/// Blackwell `NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO/HI` (4 KiB flush page DMA address >> 8).
pub const NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO: usize = 0x008A_1D58;
pub const NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI: usize = 0x008A_1D5C;
/// WPR2 hardware range registers (`>> 4` = 128 KiB aligned).
pub const NV_PFB_PRI_MMU_WPR2_ADDR_LO: usize = 0x001F_A824;
pub const NV_PFB_PRI_MMU_WPR2_ADDR_HI: usize = 0x001F_A828;
/// Confidential Computing control register (bit 0 = CC enabled).
pub const NV_PFB_PRI_MMU_CC_CTL: usize = 0x0010_0E00;
/// GSP Falcon / RISC-V BAR0 base (runs FWSEC-FRTS / GSP-RM).
pub const NV_PGSP_BASE: usize = 0x0011_0000;
/// SEC2 Falcon BAR0 base (runs `booter_load` / `booter_unload` on GA102).
pub const NV_PSEC_BASE: usize = 0x0084_0000;
/// BAR0 usermode doorbell aperture (`TURING_USERMODE_A` / `HOPPER_USERMODE_A`, 64 KiB).
pub const NV_USERMODE_BAR0_BASE: usize = 0x00BB_0000;
pub const NV_USERMODE_BAR0_SIZE: usize = 0x0001_0000;

/// NVIDIA core, Ampere (`GA102`), and Blackwell (`GB202`) RM hardware class IDs.
pub mod classes {
    pub const NV01_ROOT: u32 = 0x0000;
    pub const NV01_ROOT_CLIENT: u32 = 0x0041;
    pub const NV01_DEVICE_0: u32 = 0x0080;
    pub const NV20_SUBDEVICE_0: u32 = 0x2080;
    pub const NV01_MEMORY_LOCAL_USER: u32 = 0x0040;
    pub const NV01_MEMORY_SYSTEM: u32 = 0x003E;
    pub const NV50_MEMORY_VIRTUAL: u32 = 0x0070;
    pub const NV01_EVENT_OS_EVENT: u32 = 0x0079;
    pub const GF100_SUBDEVICE_MASTER: u32 = 0x90E6;
    pub const FERMI_VASPACE_A: u32 = 0x90F1;
    pub const KEPLER_CHANNEL_GROUP_A: u32 = 0xA06C;
    pub const TURING_USERMODE_A: u32 = 0xC461;
    pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xC56F;
    pub const HOPPER_USERMODE_A: u32 = 0xC661;
    pub const AMPERE_B: u32 = 0xC797;
    pub const AMPERE_DMA_COPY_B: u32 = 0xC7B5;
    pub const AMPERE_COMPUTE_B: u32 = 0xC7C0;
    pub const BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0xCA6F;
    pub const BLACKWELL_DMA_COPY_B: u32 = 0xCAB5;
    pub const BLACKWELL_A: u32 = 0xCD97;
    pub const BLACKWELL_COMPUTE_A: u32 = 0xCDC0;
    pub const BLACKWELL_B: u32 = 0xCE97;
    pub const BLACKWELL_COMPUTE_B: u32 = 0xCEC0;
}

/// NVIDIA architecture ID for Ampere (`GA10x` family).
pub const ARCH_AMPERE: u8 = 0x17;
/// Implementation ID for `GA102` die (RTX 3080 / RTX 3080 Ti / RTX 3090 / RTX A6000).
pub const IMPL_GA102: u8 = 0x02;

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
    let mb = (raw & 0x000F_FFFF) as u64;
    if mb == 0 { None } else { Some(mb << 20) }
}

/// Program the Ampere/GA102 4 KiB sysmem flush page into
/// `NV_PFB_NISO_FLUSH_SYSMEM_ADDR` (`0x10_0C10`) / `_HI` (`0x10_0C40`)
/// before booting GSP-RM (`kmemsysProgramSysmemFlushBuffer_GA100`).
#[inline]
pub fn program_niso_sysmem_flush_page(bar0: &MmioRegion, flush_page_phys: u64) {
    let shifted = flush_page_phys >> 8;
    bar0.write32(
        NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI,
        ((shifted >> 32) as u32) & 0x00FF_FFFF,
    );
    bar0.write32(NV_PFB_NISO_FLUSH_SYSMEM_ADDR, shifted as u32);
}

/// Program the Blackwell/GB202 4 KiB sysmem flush page into
/// `NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO/HI` (`0x8A_1D58` / `0x8A_1D5C`)
/// before GSP-RM boot and GPU FB flush operations.
#[inline]
pub fn program_fbhub0_sysmem_flush_page(bar0: &MmioRegion, flush_page_phys: u64) {
    let shifted = flush_page_phys >> 8;
    bar0.write32(
        NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI,
        (shifted >> 32) as u32,
    );
    bar0.write32(NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO, shifted as u32);
}

/// Decoded NVIDIA GPU silicon identity.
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
    /// Decode silicon architecture and stepping from `NV_PMC_BOOT_0` and `NV_PMC_BOOT_42`.
    /// Uses `NV_PMC_BOOT_42` when populated (Ampere and newer), falling back to `NV_PMC_BOOT_0`.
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
            let arch = ((raw_boot_0 >> 24) & 0x1F) as u8;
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

    pub fn is_ga102(&self) -> bool {
        self.arch == ARCH_AMPERE && self.implementation == IMPL_GA102
    }

    pub fn is_gb202(&self) -> bool {
        self.arch == ARCH_BLACKWELL_GB2XX && self.implementation == IMPL_GB202
    }
}

/// Complete PCI + BAR0 probe result for an NVIDIA GPU.
#[derive(Debug, Clone, Copy)]
pub struct ProbedGpu {
    pub pci: PciDevice,
    pub bar0: PciBar,
    pub bar1: Option<PciBar>,
    /// BAR2/3 (`gpuPhysInstAddr`, 32 MiB 64-bit BAR).
    pub bar2: Option<PciBar>,
    /// PCI Subsystem ID (`(subdevice_id << 16) | subvendor_id` at config offset `0x2C`).
    pub subsystem_id: u32,
    pub chip: ChipId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeError {
    MissingBar0,
    Bar0ReadFailed,
}

/// Enable MMIO + Bus Master on an NVIDIA GPU, probe BAR0/BAR1/BAR2, and read
/// `NV_PMC_BOOT_0` and `NV_PMC_BOOT_42` directly from BAR0.
///
/// # Safety
/// Caller must ensure `bar0` is mapped for uncached MMIO access in the current
/// Ring-0 page tables.
pub unsafe fn probe_nvidia_gpu(ecam: &Ecam, pci: PciDevice) -> Result<ProbedGpu, ProbeError> {
    let bar0 = ecam.probe_bar(pci.addr, 0).ok_or(ProbeError::MissingBar0)?;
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
    extern crate std;
    use super::*;

    #[test]
    fn decode_ga102_and_gb202_boot42_and_boot0_fallback() {
        let ga = ChipId::decode(0x1720_00A1, 0x172A_1000);
        assert!(ga.is_ga102());
        assert!(!ga.is_gb202());
        assert_eq!((ga.arch, ga.implementation, ga.major_rev, ga.minor_rev), (0x17, 0x02, 0xA, 0x1));

        let ga_legacy = ChipId::decode(0x1720_00A1, 0);
        assert!(ga_legacy.is_ga102());
        assert_eq!((ga_legacy.major_rev, ga_legacy.minor_rev), (0xA, 0x1));

        let boot42 = (0x1B << 24) | (0x2 << 20) | (0xA << 16) | (0x1 << 12);
        let gb = ChipId::decode(0, boot42);
        assert!(gb.is_gb202());
        assert!(!gb.is_ga102());
        assert_eq!((gb.arch, gb.implementation, gb.major_rev, gb.minor_rev), (0x1B, 0x02, 0xA, 0x1));

        let ada = ChipId::decode((0x19 << 24) | (0x2 << 20) | 0xA1, 0);
        assert!(!ada.is_ga102() && !ada.is_gb202());
        assert_eq!((ada.arch, ada.implementation, ada.major_rev, ada.minor_rev), (0x19, 0x02, 0xA, 0x1));
    }

    #[test]
    fn sysmem_flush_page_targets_chip_specific_registers() {
        let mut backing = std::vec![0u8; 0x008B_0000];
        let bar0 = unsafe { MmioRegion::new(backing.as_mut_ptr() as usize, backing.len()) };
        let phys: u64 = 0x0000_03AB_1234_5000;

        program_niso_sysmem_flush_page(&bar0, phys);
        assert_eq!(bar0.read32(NV_PFB_NISO_FLUSH_SYSMEM_ADDR), (phys >> 8) as u32);
        assert_eq!(bar0.read32(NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI), (phys >> 40) as u32);
        assert_eq!(bar0.read32(NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO), 0);
        assert_eq!(bar0.read32(NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI), 0);

        backing.fill(0);
        program_fbhub0_sysmem_flush_page(&bar0, phys);
        assert_eq!(
            bar0.read32(NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO),
            (phys >> 8) as u32
        );
        assert_eq!(
            bar0.read32(NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI),
            (phys >> 40) as u32
        );
        assert_eq!(bar0.read32(NV_PFB_NISO_FLUSH_SYSMEM_ADDR), 0);
        assert_eq!(bar0.read32(NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI), 0);
    }
}
