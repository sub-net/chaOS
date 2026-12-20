//! NVIDIA Ampere (`GA102`) register probe and silicon identification.
//!
//! Register offsets follow NVIDIA's MIT-licensed `open-gpu-kernel-modules`
//! published hardware definitions.

use chaos_pci::MmioRegion;
use chaos_pci::pci::{
    Ecam, PCI_DEVICE_RTX_3080, PCI_DEVICE_RTX_3080_12G, PCI_DEVICE_RTX_3080_LHR,
    PCI_DEVICE_RTX_3080_TI, PCI_DEVICE_RTX_3090, PCI_DEVICE_RTX_3090_TI, PCI_DEVICE_RTX_A10,
    PCI_DEVICE_RTX_A40, PCI_DEVICE_RTX_A4500, PCI_DEVICE_RTX_A5000, PCI_DEVICE_RTX_A6000, PciBar,
    PciDevice,
};

/// Legacy PMC boot identification register offset in BAR0.
pub const NV_PMC_BOOT_0: usize = 0x0000_0000;
/// Extended PMC boot identification register offset in BAR0 (Ampere+).
pub const NV_PMC_BOOT_42: usize = 0x0000_0A00;
/// Ampere/Ada/Hopper/Blackwell usable framebuffer size in MiB (`[19:0] << 20`).
pub const NV_USABLE_FB_SIZE_IN_MB: usize = 0x0011_83A4;
/// Sysmem flush buffer physical address registers (`dma >> 8`, `dma >> 40`).
pub const NV_PFB_NISO_FLUSH_SYSMEM_ADDR: usize = 0x0010_0C10;
pub const NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI: usize = 0x0010_0C40;
/// WPR2 hardware range registers (`>> 4` = 128 KiB aligned).
pub const NV_PFB_PRI_MMU_WPR2_ADDR_LO: usize = 0x001F_A824;
pub const NV_PFB_PRI_MMU_WPR2_ADDR_HI: usize = 0x001F_A828;
/// GSP Falcon / RISC-V BAR0 base on GA102 (runs FWSEC-FRTS / GSP-RM).
pub const NV_PGSP_BASE: usize = 0x0011_0000;
/// SEC2 Falcon BAR0 base on GA102 (runs `booter_load` / `booter_unload`).
pub const NV_PSEC_BASE: usize = 0x0084_0000;
/// BAR0 usermode doorbell aperture (`NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET + 0x3_0000`
/// = `0x00B8_0000 + 0x0003_0000 = 0x00BB_0000`, `TURING_USERMODE_A` `0xC461`, 64 KiB).
pub const NV_USERMODE_BAR0_BASE: usize = 0x00BB_0000;
pub const NV_USERMODE_BAR0_SIZE: usize = 0x0001_0000;

/// NVIDIA Ampere (`GA102`) & core RM hardware class IDs.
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
    pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xC56F;
    pub const TURING_USERMODE_A: u32 = 0xC461;
    pub const AMPERE_B: u32 = 0xC797;
    pub const AMPERE_DMA_COPY_B: u32 = 0xC7B5;
    pub const AMPERE_COMPUTE_B: u32 = 0xC7C0;
}

/// NVIDIA architecture ID for Ampere (`GA10x` family).
pub const ARCH_AMPERE: u8 = 0x17;
/// Implementation ID for `GA102` die (RTX 3080 / RTX 3080 Ti / RTX 3090 / RTX A6000).
pub const IMPL_GA102: u8 = 0x02;

/// Read actual usable VRAM capacity in bytes from `NV_USABLE_FB_SIZE_IN_MB` (`0x0011_83A4`).
/// Returns `None` if the register reads zero or all-ones.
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
    /// Decode silicon architecture and stepping from `NV_PMC_BOOT_0` and `NV_PMC_BOOT_42`.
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

    pub fn is_ga102(&self) -> bool {
        self.arch == ARCH_AMPERE && self.implementation == IMPL_GA102
    }
}

pub fn card_name(device_id: u16) -> &'static str {
    match device_id {
        PCI_DEVICE_RTX_3090_TI => "NVIDIA GeForce RTX 3090 Ti (GA102)",
        PCI_DEVICE_RTX_3090 => "NVIDIA GeForce RTX 3090 (GA102)",
        PCI_DEVICE_RTX_3080 => "NVIDIA GeForce RTX 3080 (GA102)",
        PCI_DEVICE_RTX_3080_TI => "NVIDIA GeForce RTX 3080 Ti (GA102)",
        PCI_DEVICE_RTX_3080_12G => "NVIDIA GeForce RTX 3080 12GB (GA102)",
        PCI_DEVICE_RTX_3080_LHR => "NVIDIA GeForce RTX 3080 LHR (GA102)",
        PCI_DEVICE_RTX_A6000 => "NVIDIA RTX A6000 (GA102GL)",
        PCI_DEVICE_RTX_A5000 => "NVIDIA RTX A5000 (GA102GL)",
        PCI_DEVICE_RTX_A4500 => "NVIDIA RTX A4500 (GA102GL)",
        PCI_DEVICE_RTX_A40 => "NVIDIA A40 (GA102GL)",
        PCI_DEVICE_RTX_A10 => "NVIDIA A10 (GA102GL)",
        _ => "NVIDIA GPU (unknown GA102 PCI device ID)",
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ProbedGpu {
    pub pci: PciDevice,
    pub bar0: PciBar,
    pub bar1: Option<PciBar>,
    /// BAR2/3 (`gpuPhysInstAddr`, 32 MiB 64-bit BAR on GA102).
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

/// Enable MMIO + Bus Master on an NVIDIA GPU, probe BAR0/BAR1/BAR2, and read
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
    let boot0 = mmio.read32(NV_PMC_BOOT_0);
    let boot42 = mmio.read32(NV_PMC_BOOT_42);
    if (boot0 == 0xFFFF_FFFF && boot42 == 0xFFFF_FFFF) || (boot0 == 0 && boot42 == 0) {
        return Err(ProbeError::Bar0ReadFailed);
    }

    Ok(ProbedGpu {
        pci,
        bar0,
        bar1,
        bar2,
        subsystem_id,
        chip: ChipId::decode(boot0, boot42),
    })
}

/// Detect PCIe BAR0 bus loss (`0xFFFF_FFFF` floating completions on both `NV_PMC_BOOT_0`
/// and `NV_PMC_BOOT_42`).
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
    fn decode_ga102_boot42() {
        // Real GA102 A1 NV_PMC_BOOT_42: arch=0x17, impl=0x2, major=0xA, minor=0x1
        let id = ChipId::decode(0x1720_00A1, 0x172A_1000);
        assert!(id.is_ga102());
        assert_eq!(id.arch, ARCH_AMPERE);
        assert_eq!(id.implementation, IMPL_GA102);
        assert_eq!(id.major_rev, 0xA);
        assert_eq!(id.minor_rev, 0x1);
    }

    #[test]
    fn decode_ga102_boot0_fallback() {
        let id = ChipId::decode(0x1720_00A1, 0);
        assert!(id.is_ga102());
        assert_eq!(id.major_rev, 0xA);
        assert_eq!(id.minor_rev, 0x1);
    }

    #[test]
    fn card_names_cover_3080_and_3090() {
        assert_eq!(card_name(PCI_DEVICE_RTX_3090), "NVIDIA GeForce RTX 3090 (GA102)");
        assert_eq!(card_name(PCI_DEVICE_RTX_3080_LHR), "NVIDIA GeForce RTX 3080 LHR (GA102)");
    }
}
