//! Intel Arc Battlemage (Xe2-HPG / BMG-G31 / BMG-G21) register probe and `GMD_ID` identification.
//!
//! Hardware register definitions follow Intel's MIT-licensed Linux `drm/xe` headers
//! (`GMD_ID` at `0x0000_0D8C`, BAR0 = GTTMMADR, BAR2 = LMEMBAR).

use chaos_pci::MmioRegion;
use chaos_pci::pci::{
    Ecam, PCI_DEVICE_ARC_B570, PCI_DEVICE_ARC_B580, PCI_DEVICE_ARC_PRO_B50,
    PCI_DEVICE_ARC_PRO_B60, PCI_DEVICE_ARC_PRO_B70, PCI_DEVICE_BMG_G31_0, PCI_DEVICE_BMG_G31_1,
    PCI_DEVICE_BMG_G31_2, PciBar, PciDevice,
};

/// Graphics Module Design ID register offset in BAR0 (GTTMMADR).
pub const GMD_ID_REG: usize = 0x0000_0D8C;
/// Standalone Media GT `GMD_ID` offset in BAR0 (when Media GT is present at +0x380000).
pub const GMD_ID_MEDIA_REG: usize = 0x0038_0D8C;
/// Start of the 8 MiB Global Graphics Translation Table (GGTT) inside 16 MiB BAR0.
pub const GGTT_OFFSET: usize = 0x0080_0000;

/// Xe2 architecture version reported in `GMD_ID[31:22]`.
pub const XE2_ARCH: u16 = 20;
/// Xe2-HPG release IDs reported in `GMD_ID[21:14]`: `1` = BMG-G21, `2` = BMG-G31 (Arc Pro B70).
pub const XE2_HPG_G21_RELEASE: u8 = 1;
pub const XE2_HPG_G31_RELEASE: u8 = 2;

/// Decoded Intel `GMD_ID` (`0x0D8C`) silicon IP version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GmdId {
    pub raw: u32,
    pub arch: u16,
    pub release: u8,
    pub step: u8,
}

impl GmdId {
    /// Decode `GMD_ID`: bits `[31:22]` = arch, `[21:14]` = release, `[5:0]` = step.
    pub fn decode(raw: u32) -> Self {
        let arch = ((raw >> 22) & 0x3FF) as u16;
        let release = ((raw >> 14) & 0xFF) as u8;
        let step = (raw & 0x3F) as u8;
        Self {
            raw,
            arch,
            release,
            step,
        }
    }

    /// True when silicon identifies as discrete Xe2-HPG (Battlemage `20.01` G21 or `20.02` G31).
    pub fn is_xe2_hpg(&self) -> bool {
        self.arch == XE2_ARCH
            && (self.release == XE2_HPG_G21_RELEASE || self.release == XE2_HPG_G31_RELEASE)
    }
}

pub fn card_name(device_id: u16) -> &'static str {
    match device_id {
        PCI_DEVICE_ARC_PRO_B70 => "Intel Arc Pro B70 32 GB (BMG-G31)",
        PCI_DEVICE_BMG_G31_0 | PCI_DEVICE_BMG_G31_1 | PCI_DEVICE_BMG_G31_2 => {
            "Intel Arc Battlemage (BMG-G31)"
        }
        PCI_DEVICE_ARC_PRO_B60 => "Intel Arc Pro B60 24 GB (BMG-G21)",
        PCI_DEVICE_ARC_PRO_B50 => "Intel Arc Pro B50 16 GB (BMG-G21)",
        PCI_DEVICE_ARC_B580 => "Intel Arc B580 12 GB (BMG-G21)",
        PCI_DEVICE_ARC_B570 => "Intel Arc B570 10 GB (BMG-G21)",
        _ => "Intel Arc / Xe GPU (unknown PCI device ID)",
    }
}

/// Infer expected VRAM capacity in bytes from BAR2 (when ReBAR is active) or PCI SKU ID.
pub fn infer_vram_bytes(device_id: u16, bar2_lmem: Option<PciBar>) -> u64 {
    if let Some(b2) = bar2_lmem
        && b2.size >= 8 * 1024 * 1024 * 1024
    {
        return b2.size;
    }
    match device_id {
        PCI_DEVICE_ARC_PRO_B70
        | PCI_DEVICE_BMG_G31_0
        | PCI_DEVICE_BMG_G31_1
        | PCI_DEVICE_BMG_G31_2 => 32 * 1024 * 1024 * 1024,
        PCI_DEVICE_ARC_PRO_B60 => 24 * 1024 * 1024 * 1024,
        PCI_DEVICE_ARC_PRO_B50 => 16 * 1024 * 1024 * 1024,
        PCI_DEVICE_ARC_B580 => 12 * 1024 * 1024 * 1024,
        PCI_DEVICE_ARC_B570 => 10 * 1024 * 1024 * 1024,
        _ => 16 * 1024 * 1024 * 1024,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ProbedGpu {
    pub pci: PciDevice,
    /// BAR0 = GTTMMADR (16 MiB: 8 MiB MMIO + 8 MiB GGTT).
    pub bar0: PciBar,
    /// BAR2 = LMEMBAR (VRAM aperture: 256 MiB default or 32 GiB with ReBAR).
    pub bar2: Option<PciBar>,
    pub gmd: GmdId,
    pub media_gmd: Option<GmdId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeError {
    MissingBar0,
    Bar0TooSmall,
    Bar0ReadFailed,
}

/// Enable MMIO + Bus Master on an Intel Battlemage GPU, probe BAR0 (GTTMMADR)
/// and BAR2 (LMEMBAR), and read primary + media `GMD_ID` registers.
///
/// # Safety
/// Caller must ensure BAR0 is identity-mapped in the active page tables.
pub unsafe fn probe_intel_gpu(ecam: &Ecam, pci: PciDevice) -> Result<ProbedGpu, ProbeError> {
    let bar0 = ecam.probe_bar(pci.addr, 0).ok_or(ProbeError::MissingBar0)?;
    if bar0.addr == 0 || bar0.size < 0x10_0000 {
        return Err(ProbeError::Bar0TooSmall);
    }
    // BAR0 is 64-bit (occupies BAR0 + BAR1), so LMEMBAR sits at BAR2.
    let bar2 = ecam.probe_bar(pci.addr, 2);

    ecam.enable_mmio_and_bus_master(pci.addr);

    let mmio = unsafe { MmioRegion::new(bar0.addr as usize, bar0.size as usize) };
    let raw_gmd = mmio.read32(GMD_ID_REG);
    if raw_gmd == 0 || raw_gmd == 0xFFFF_FFFF {
        return Err(ProbeError::Bar0ReadFailed);
    }
    let gmd = GmdId::decode(raw_gmd);

    let media_gmd = if bar0.size as usize >= GMD_ID_MEDIA_REG + 4 {
        let raw_media = mmio.read32(GMD_ID_MEDIA_REG);
        if raw_media != 0 && raw_media != 0xFFFF_FFFF {
            Some(GmdId::decode(raw_media))
        } else {
            None
        }
    } else {
        None
    };

    Ok(ProbedGpu {
        pci,
        bar0,
        bar2,
        gmd,
        media_gmd,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_xe2_hpg_gmd_id_and_b70_vram() {
        // Xe2-HPG 20.01 (BMG-G21) and 20.02 (BMG-G31 Arc Pro B70, verified live: 0x05008000)
        let g21 = GmdId::decode((20u32 << 22) | (1u32 << 14) | 0x04);
        assert!(g21.is_xe2_hpg());
        assert_eq!((g21.arch, g21.release, g21.step), (20, 1, 4));

        let g31 = GmdId::decode(0x0500_8000);
        assert!(g31.is_xe2_hpg());
        assert_eq!((g31.arch, g31.release, g31.step), (20, 2, 0));

        // Xe2-LPG (Lunar Lake) 20.04 should not report as discrete Xe2-HPG
        let lnl = GmdId::decode((20u32 << 22) | (4u32 << 14));
        assert!(!lnl.is_xe2_hpg());

        for dev_id in [
            PCI_DEVICE_ARC_PRO_B70,
            PCI_DEVICE_BMG_G31_0,
            PCI_DEVICE_BMG_G31_1,
            PCI_DEVICE_BMG_G31_2,
        ] {
            assert_eq!(infer_vram_bytes(dev_id, None), 32 * 1024 * 1024 * 1024);
        }
    }
}
