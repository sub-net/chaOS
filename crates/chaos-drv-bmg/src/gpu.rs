//! Intel Arc Battlemage (Xe2-HPG / BMG-G31 / BMG-G21) register probe and `GMD_ID` identification.
//!
//! Hardware register definitions follow Intel's MIT-licensed Linux `drm/xe` headers
//! (`GMD_ID` at `0x0000_0D8C`, BAR0 = GTTMMADR, BAR2 = LMEMBAR).

use chaos_pci::MmioRegion;
use chaos_pci::pci::{
    Ecam, PCI_DEVICE_ARC_B570, PCI_DEVICE_ARC_B580, PCI_DEVICE_ARC_PRO_B50,
    PCI_DEVICE_ARC_PRO_B60, PCI_DEVICE_ARC_PRO_B60_ALT, PCI_DEVICE_ARC_PRO_B60_DUAL,
    PCI_DEVICE_ARC_PRO_B70, PCI_DEVICE_BMG_G21_0, PCI_DEVICE_BMG_G21_1, PCI_DEVICE_BMG_G21_2,
    PCI_DEVICE_BMG_G21_3, PCI_DEVICE_BMG_G31_0, PCI_DEVICE_BMG_G31_1, PCI_DEVICE_BMG_G31_2, PciBar,
    PciDevice,
};

/// Graphics Module Design ID register offset in BAR0 (GTTMMADR).
pub const GMD_ID_REG: usize = 0x0000_0D8C;
/// Standalone Media GT `GMD_ID` offset in BAR0 (when Media GT is present at +0x380000).
pub const GMD_ID_MEDIA_REG: usize = 0x0038_0D8C;
/// Start of Graphics Stolen Memory (`GSMBASE`, 64-bit SGUNIT register at `0x108100`).
/// Marks the top-of-VRAM reserved region boundary (`drm/xe` `xe_vram.c`).
pub const GSMBASE_REG: usize = 0x0010_8100;
/// Start of the 8 MiB Global Graphics Translation Table (GGTT) inside 16 MiB BAR0.
pub const GGTT_OFFSET: usize = 0x0080_0000;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const HUGE_PAGE_2M: u64 = 2 * MIB;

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
        PCI_DEVICE_ARC_PRO_B60 | PCI_DEVICE_ARC_PRO_B60_DUAL | PCI_DEVICE_ARC_PRO_B60_ALT => {
            "Intel Arc Pro B60 24 GB (BMG-G21)"
        }
        PCI_DEVICE_ARC_PRO_B50 => "Intel Arc Pro B50 16 GB (BMG-G21)",
        PCI_DEVICE_ARC_B580 => "Intel Arc B580 12 GB (BMG-G21)",
        PCI_DEVICE_ARC_B570 => "Intel Arc B570 10 GB (BMG-G21)",
        PCI_DEVICE_BMG_G21_0
        | PCI_DEVICE_BMG_G21_1
        | PCI_DEVICE_BMG_G21_2
        | PCI_DEVICE_BMG_G21_3 => "Intel Arc Battlemage (BMG-G21)",
        _ => "Intel Arc / Xe GPU (unknown PCI device ID)",
    }
}

/// Infer expected nominal VRAM capacity in bytes from PCI SKU ID (or BAR2 for unknown IDs).
///
/// Known SKUs are checked before BAR2 so non-power-of-two cards with ReBAR (e.g. a 24 GiB
/// Arc Pro B60 exposed via a 32 GiB PCIe BAR2) report their true installed GDDR6 capacity,
/// and non-ReBAR cards (256 MiB BAR2) still report full GPU-addressable VRAM.
pub fn infer_vram_bytes(device_id: u16, bar2_lmem: Option<PciBar>) -> u64 {
    match device_id {
        PCI_DEVICE_ARC_PRO_B70
        | PCI_DEVICE_BMG_G31_0
        | PCI_DEVICE_BMG_G31_1
        | PCI_DEVICE_BMG_G31_2 => 32 * GIB,
        PCI_DEVICE_ARC_PRO_B60 | PCI_DEVICE_ARC_PRO_B60_DUAL | PCI_DEVICE_ARC_PRO_B60_ALT => {
            24 * GIB
        }
        PCI_DEVICE_ARC_PRO_B50 => 16 * GIB,
        PCI_DEVICE_ARC_B580 => 12 * GIB,
        PCI_DEVICE_ARC_B570 => 10 * GIB,
        _ => {
            if let Some(b2) = bar2_lmem
                && b2.size >= 8 * GIB
            {
                return b2.size;
            }
            16 * GIB
        }
    }
}

/// Discovered GDDR6 VRAM geometry separating GPU-addressable memory from the CPU BAR2 window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramGeometry {
    /// Nominal installed GDDR6 capacity in bytes (e.g. 24 GiB on B60, 32 GiB on B70).
    pub total_bytes: u64,
    /// Safe 2 MiB-aligned GPU-addressable VRAM ceiling (below Flat CCS + GSM + DSM).
    pub usable_bytes: u64,
    /// CPU-visible BAR2 (`LMEMBAR`) aperture clamped to `usable_bytes` (256 MiB without ReBAR).
    pub cpu_visible_bytes: u64,
    /// Raw `GSMBASE` (`0x108100`) register value read from BAR0 (0 if unavailable/invalid).
    pub gsm_base: u64,
    /// True when BAR2 covers all usable VRAM (Resizable BAR active).
    pub has_rebar: bool,
}

/// Read the 64-bit `GSMBASE` (`0x108100`) register from BAR0 (`lo | (hi << 32)`).
pub fn read_gsm_base(bar0: &MmioRegion) -> u64 {
    if bar0.len() < GSMBASE_REG + 8 {
        return 0;
    }
    let lo = bar0.read32(GSMBASE_REG) as u64;
    let hi = bar0.read32(GSMBASE_REG + 4) as u64;
    let raw = lo | (hi << 32);
    if raw == u64::MAX || raw == 0 {
        0
    } else {
        raw
    }
}

/// Compute safe GPU-addressable VRAM bounds and CPU-visible BAR2 aperture from SKU, BAR2,
/// and hardware `GSMBASE` (`0x108100`).
pub fn compute_vram_geometry(
    device_id: u16,
    bar2_lmem: Option<PciBar>,
    gsm_base: u64,
) -> VramGeometry {
    let inferred = infer_vram_bytes(device_id, bar2_lmem);
    let gsm_valid = (512 * MIB..=128 * GIB).contains(&gsm_base) && (gsm_base & 0xFFF) == 0;

    let (total_bytes, usable_bytes, valid_gsm) = if gsm_valid {
        // Xe2 Flat CCS metadata (`1/512` of GDDR6, min 64 MiB reserve) sits directly below GSMBASE.
        // Round reserve up to 2 MiB and round usable ceiling down to 2 MiB (matches drm/xe fix).
        let flat_ccs_reserve = gsm_base
            .div_ceil(512)
            .max(64 * MIB)
            .next_multiple_of(HUGE_PAGE_2M);
        let usable = gsm_base.saturating_sub(flat_ccs_reserve) & !(HUGE_PAGE_2M - 1);
        let total = inferred.max(gsm_base.next_multiple_of(GIB));
        (total, usable, gsm_base)
    } else {
        // Conservative 256 MiB top-of-VRAM guard covering WOPCM + DSM + GSM + Flat CCS.
        let usable = inferred.saturating_sub(256 * MIB) & !(HUGE_PAGE_2M - 1);
        (inferred, usable, 0)
    };

    let bar2_raw = bar2_lmem.map_or(0, |b| b.size);
    let cpu_visible_bytes = bar2_raw.min(usable_bytes);
    let has_rebar = bar2_raw >= usable_bytes && usable_bytes > 0;

    VramGeometry {
        total_bytes,
        usable_bytes,
        cpu_visible_bytes,
        gsm_base: valid_gsm,
        has_rebar,
    }
}

/// Probe hardware VRAM geometry from BAR0 `GSMBASE`, PCI device ID, and BAR2 `LMEMBAR`.
pub fn probe_vram_geometry(
    bar0: &MmioRegion,
    device_id: u16,
    bar2_lmem: Option<PciBar>,
) -> VramGeometry {
    let gsm_base = read_gsm_base(bar0);
    compute_vram_geometry(device_id, bar2_lmem, gsm_base)
}

#[derive(Debug, Clone, Copy)]
pub struct ProbedGpu {
    pub pci: PciDevice,
    /// BAR0 = GTTMMADR (16 MiB: 8 MiB MMIO + 8 MiB GGTT).
    pub bar0: PciBar,
    /// BAR2 = LMEMBAR (VRAM aperture: 256 MiB without ReBAR, or 16–32 GiB with ReBAR).
    pub bar2: Option<PciBar>,
    pub gmd: GmdId,
    pub media_gmd: Option<GmdId>,
    /// Hardware-probed VRAM bounds and ReBAR state.
    pub vram: VramGeometry,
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

    let vram = probe_vram_geometry(&mmio, pci.device_id, bar2);

    Ok(ProbedGpu {
        pci,
        bar0,
        bar2,
        gmd,
        media_gmd,
        vram,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_bar(size: u64) -> PciBar {
        PciBar {
            index: 2,
            addr: 0x0000_0040_0000_0000,
            size,
            is_64bit: true,
            prefetchable: true,
            is_io: false,
        }
    }

    #[test]
    fn decode_xe2_hpg_gmd_id_and_vram_geometry() {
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
            assert_eq!(infer_vram_bytes(dev_id, None), 32 * GIB);
        }

        // Non-ReBAR Intel Arc Pro B60 (256 MiB BAR2, 24 GiB GDDR6, GSMBASE ~23.9 GiB).
        let b60_small = compute_vram_geometry(
            PCI_DEVICE_ARC_PRO_B60,
            Some(fake_bar(256 * MIB)),
            24 * GIB - 80 * MIB,
        );
        assert_eq!(b60_small.total_bytes, 24 * GIB);
        assert_eq!(b60_small.cpu_visible_bytes, 256 * MIB);
        assert!(!b60_small.has_rebar);
        assert!(b60_small.usable_bytes >= 23 * GIB + 512 * MIB);
        assert!(b60_small.usable_bytes < 24 * GIB - 80 * MIB);
        assert_eq!(b60_small.usable_bytes % HUGE_PAGE_2M, 0);

        // ReBAR Intel Arc Pro B60 (32 GiB power-of-two BAR2 on 24 GiB card) must not claim 32 GiB.
        let b60_rebar = compute_vram_geometry(
            PCI_DEVICE_ARC_PRO_B60,
            Some(fake_bar(32 * GIB)),
            24 * GIB - 80 * MIB,
        );
        assert_eq!(b60_rebar.total_bytes, 24 * GIB);
        assert!(b60_rebar.has_rebar);
        assert_eq!(b60_rebar.cpu_visible_bytes, b60_rebar.usable_bytes);
        assert!(b60_rebar.usable_bytes < 24 * GIB);

        // Fallback when GSMBASE is unavailable (0): still reserves 256 MiB at top of VRAM.
        let b60_nogsm = compute_vram_geometry(PCI_DEVICE_ARC_PRO_B60, Some(fake_bar(256 * MIB)), 0);
        assert_eq!(b60_nogsm.total_bytes, 24 * GIB);
        assert_eq!(b60_nogsm.usable_bytes, 24 * GIB - 256 * MIB);
        assert_eq!(b60_nogsm.cpu_visible_bytes, 256 * MIB);
        assert!(!b60_nogsm.has_rebar);
    }
}
