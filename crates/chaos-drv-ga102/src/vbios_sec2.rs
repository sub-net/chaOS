//! NVIDIA Ampere (`GA102`) VBIOS PROM reader, FWSEC-FRTS/SB (`FALCON_UCODE_DESC_V3`),
//! WPR2 framebuffer carveout planner, and SEC2 BROM Heavy-Secure (`booter_load` /
//! `booter_unload`) execution engine.
//!
//! Clean-room MITNC-1.1 implementation derived from NVIDIA `open-gpu-kernel-modules`
//! (`kernel_gsp_fwsec.c`, `kernel_gsp_booter.c`, `gsp_fw_wpr_meta.h`) and
//! MIT-licensed `nvdriver` (`ga10x_gsp.rs`).

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;
use chaos_pci::pci::{Ecam, PciAddr};

use crate::gpu::{
    NV_PFB_PRI_MMU_WPR2_ADDR_HI, NV_PFB_PRI_MMU_WPR2_ADDR_LO, NV_PGSP_BASE, NV_PSEC_BASE,
};

/// BAR0 PROM aperture base (`NV_PROM_DATA`, 1 MiB window).
pub const NV_PROM_DATA: usize = 0x0030_0000;
/// Maximum VBIOS PROM image size copied during boot (`1 MiB`).
pub const VBIOS_MAX_BYTES: usize = 0x0010_0000;
/// `NV_PBUS_VBIOS_SCRATCH(0xE)` — FWSEC-FRTS completion error code in bits `[31:16]`.
pub const NV_PBUS_VBIOS_SCRATCH_FRTS: usize = 0x0000_1438;
/// `NV_PDISP_VGA_WORKSPACE_BASE` (`0x0062_5F04`).
pub const NV_PDISP_VGA_WORKSPACE_BASE: usize = 0x0062_5F04;
/// `NV_FUSE_STATUS_OPT_DISPLAY` on GA10x (`bit 0` = display fused off).
pub const NV_FUSE_STATUS_OPT_DISPLAY: usize = 0x0082_0C04;
/// `NV_FUSE_OPT_FPF_GSP_UCODE1_VERSION` / SEC2 fuse base on GA10x.
pub const NV_FUSE_OPT_FPF_SEC2_UCODE1_VERSION: usize = 0x0082_4140;
pub const NV_FUSE_OPT_FPF_GSP_UCODE1_VERSION: usize = 0x0082_41C0;

/// Falcon register offsets relative to engine base (`NV_PGSP_BASE` or `NV_PSEC_BASE`).
const FLCN_MAILBOX0: usize = 0x0040;
const FLCN_MAILBOX1: usize = 0x0044;
const FLCN_CPUCTL: usize = 0x0100;
const FLCN_BOOTVEC: usize = 0x0104;
const FLCN_DMACTL: usize = 0x010C;
const FLCN_DMATRFBASE: usize = 0x0110;
const FLCN_DMATRFMOFFS: usize = 0x0114;
const FLCN_DMATRFCMD: usize = 0x0118;
const FLCN_DMATRFFBOFFS: usize = 0x011C;
const FLCN_DMATRFBASE1: usize = 0x0128;
const FLCN_HWCFG2: usize = 0x00F4;
const FLCN_ENGINE: usize = 0x03C0;
const FLCN_FBIF_CTL: usize = 0x0624;
const FLCN_FBIF_TRANSCFG0: usize = 0x0600;

/// RISC-V / BROM register block offset from Falcon base (`+0x1000`).
const RV_OFF: usize = 0x1000;
const RV_BROM_MOD_SEL: usize = RV_OFF + 0x0180;
const RV_BROM_CURR_UCODE_ID: usize = RV_OFF + 0x0198;
const RV_BROM_ENGIDMASK: usize = RV_OFF + 0x019C;
const RV_BROM_PARAADDR0: usize = RV_OFF + 0x0210;

/// FWSEC commands patched into the DMEM application interface (`DMEMMAPPER`).
pub const FWSEC_CMD_FRTS: u32 = 0x15;
pub const FWSEC_CMD_SB: u32 = 0x19;
pub const FWSEC_SIG_BYTES: u32 = 96 * 4;
const FWSEC_FRTS_REGION_SIZE_4K: u32 = 0x100; // 1 MiB in 4 KiB pages
const ROM_SIG: u16 = 0xAA55;
const NPDE_SIG: u32 = 0x4544_504E;

pub use chaos_drv_nvgsp::gsp_abi::Sec2BootError;

#[inline]
const fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

#[inline]
const fn align_down(v: u64, a: u64) -> u64 {
    v & !(a - 1)
}

#[inline]
fn rd8(b: &[u8], off: usize) -> Result<u8, Sec2BootError> {
    b.get(off).copied().ok_or(Sec2BootError::Truncated)
}

#[inline]
fn rd16(b: &[u8], off: usize) -> Result<u16, Sec2BootError> {
    let s = b.get(off..off + 2).ok_or(Sec2BootError::Truncated)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn rd32(b: &[u8], off: usize) -> Result<u32, Sec2BootError> {
    let s = b.get(off..off + 4).ok_or(Sec2BootError::Truncated)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn wr32(b: &mut [u8], off: usize, v: u32) -> Result<(), Sec2BootError> {
    let s = b.get_mut(off..off + 4).ok_or(Sec2BootError::Truncated)?;
    s.copy_from_slice(&v.to_le_bytes());
    Ok(())
}

#[inline]
fn wr64(b: &mut [u8], off: usize, v: u64) -> Result<(), Sec2BootError> {
    let s = b.get_mut(off..off + 8).ok_or(Sec2BootError::Truncated)?;
    s.copy_from_slice(&v.to_le_bytes());
    Ok(())
}

/// Heavy-Secure Falcon ucode descriptor (shared by VBIOS FWSEC V3 and SEC2 Booters).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsUcode {
    pub image_len: u32,
    pub imem_base_img: u32,
    pub imem_base: u32,
    pub imem_size: u32,
    pub dmem_base_img: u32,
    pub dmem_base: u32,
    pub dmem_size: u32,
    pub dmem_sign: u32,
    pub boot_addr: u32,
    pub fuse_ver: u32,
    pub engine_id: u32,
    pub ucode_id: u32,
    pub sig_count: u32,
    pub sig_size: u32,
    pub sig_base_img: u32,
}

impl HsUcode {
    pub fn check(&self) -> Result<(), Sec2BootError> {
        if self.imem_size == 0
            || self.dmem_size == 0
            || (self.imem_size & 0xFF) != 0
            || (self.dmem_size & 0xFF) != 0
            || self.sig_count == 0
            || self.sig_size == 0
        {
            return Err(Sec2BootError::BadLayout);
        }
        let imem_end = (self.imem_base_img as u64) + (self.imem_size as u64);
        let dmem_end = (self.dmem_base_img as u64) + (self.dmem_size as u64);
        let sig_end = (self.sig_base_img as u64) + (self.sig_size as u64);
        if imem_end > self.image_len as u64
            || dmem_end > self.image_len as u64
            || sig_end > self.image_len as u64
        {
            return Err(Sec2BootError::BadLayout);
        }
        Ok(())
    }

    /// Select RSA/PKC signature slot matching GPU fuse version.
    ///
    /// FWSEC (`engine_id & 0x400`): `fuse_ver` (`SignatureVersions`) is a bitmask and
    /// `1 << fls(fuse_reg_val)` selects the matching slot (`kernel_gsp_frts_tu102.c`).
    /// Booters: `fuse == 0 -> sig_count - 1`, otherwise `fuse_ver - fls(fuse)` (`s_patchBooterUcodeSignature`).
    pub fn select_signature(&self, fuse_reg_val: u32) -> Result<u32, Sec2BootError> {
        if self.sig_count <= 1 {
            return Ok(0);
        }
        let fls = |x: u32| -> u32 { 32 - x.leading_zeros() };
        if (self.engine_id & 0x400) != 0 {
            let mut regv = 1u32.checked_shl(fls(fuse_reg_val)).unwrap_or(0);
            let mut sigv = self.fuse_ver;
            if (regv & sigv) == 0 {
                return Err(Sec2BootError::NotFound);
            }
            let mut idx = 0u32;
            while (regv & sigv & 1) == 0 {
                idx += sigv & 1;
                regv >>= 1;
                sigv >>= 1;
            }
            if idx < self.sig_count {
                return Ok(idx);
            }
            return Err(Sec2BootError::NotFound);
        }
        let idx = if fuse_reg_val != 0 {
            self.fuse_ver
                .checked_sub(fls(fuse_reg_val))
                .ok_or(Sec2BootError::NotFound)?
        } else {
            self.sig_count - 1
        };
        if idx < self.sig_count {
            Ok(idx)
        } else {
            Err(Sec2BootError::NotFound)
        }
    }

    /// `NV_FUSE_OPT_FPF_{GSP,SEC2}_UCODE<ucode_id>_VERSION` BAR0 offset.
    pub fn fuse_register(&self) -> Result<usize, Sec2BootError> {
        let id = self.ucode_id.checked_sub(1).ok_or(Sec2BootError::NotFound)? as usize;
        if id >= 16 {
            return Err(Sec2BootError::NotFound);
        }
        if (self.engine_id & 0x400) != 0 {
            Ok(NV_FUSE_OPT_FPF_GSP_UCODE1_VERSION + id * 4)
        } else if (self.engine_id & 0x1) != 0 {
            Ok(NV_FUSE_OPT_FPF_SEC2_UCODE1_VERSION + id * 4)
        } else {
            Err(Sec2BootError::NotFound)
        }
    }
}

/// Parsed VBIOS FWSEC V3 location inside the PROM image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VbiosFwsec {
    pub image0_size: u32,
    pub imaged_addr: u32,
    pub desc: u32,
}

impl VbiosFwsec {
    /// Translate a VBIOS-internal offset across the `0xE0` expansion image boundary.
    pub const fn translate(&self, a: u32) -> u32 {
        if a < self.image0_size {
            a
        } else {
            self.imaged_addr.wrapping_add(a - self.image0_size)
        }
    }
}

/// Parsed `FALCON_UCODE_DESC_V3` FWSEC image inside the VBIOS ROM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FwsecV3 {
    pub ucode: HsUcode,
    pub rom_image: u32,
    pub rom_image_len: u32,
    pub rom_sigs: u32,
    pub interface: u32,
}

/// Parsed SEC2 `booter_load` or `booter_unload` HS firmware blob.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BooterUcode {
    pub ucode: HsUcode,
    pub data_off: u32,
    pub sigs_off: u32,
}

/// GA102 top-of-VRAM WPR2 carveout layout (`FRTS`, `Bootloader`, `GSP-RM ELF`, `Heap`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ga102FbLayout {
    pub fb_size: u64,
    pub vga_addr: u64,
    pub vga_size: u64,
    pub frts_addr: u64,
    pub frts_size: u64,
    pub boot_addr: u64,
    pub boot_size: u64,
    pub elf_addr: u64,
    pub elf_size: u64,
    pub heap_addr: u64,
    pub heap_size: u64,
    pub wpr2_addr: u64,
    pub wpr2_size: u64,
    pub nonwpr_addr: u64,
    pub nonwpr_size: u64,
}

impl Ga102FbLayout {
    /// Compute GA102 VRAM top-down layout from `NV_USABLE_FB_SIZE_IN_MB` and `NV_PDISP_VGA_WORKSPACE_BASE`.
    pub fn compute(usable_fb_mb: u32, vga_workspace: u32) -> Result<Self, Sec2BootError> {
        if usable_fb_mb == 0 || usable_fb_mb == u32::MAX || (usable_fb_mb & 0xBAD0_0000) == 0xBAD0_0000
        {
            return Err(Sec2BootError::BadLayout);
        }
        let fb_size = (usable_fb_mb as u64) << 20;
        if fb_size < (256 << 20) {
            return Err(Sec2BootError::BadLayout);
        }
        let base = fb_size - 0x10_0000;
        let vga_addr = if (vga_workspace & 8) == 0 {
            base
        } else {
            let a = ((vga_workspace & 0xFFFF_FF00) as u64) << 8;
            if a < base {
                fb_size - 0x2_0000
            } else if a < fb_size {
                a
            } else {
                return Err(Sec2BootError::BadLayout);
            }
        };
        let frts_size = 0x10_0000; // 1 MiB FRTS region on GA10x
        let frts_addr = align_down(vga_addr, 0x2_0000) - frts_size;
        Ok(Self {
            fb_size,
            vga_addr,
            vga_size: fb_size - vga_addr,
            frts_addr,
            frts_size,
            ..Self::default()
        })
    }

    pub const fn wpr2_end(&self) -> u64 {
        self.frts_addr + self.frts_size
    }

    /// Place `bootloader`, `gsp_ga10x.bin` ELF, and LibOS3 firmware heap inside WPR2 below FRTS.
    pub fn place_wpr2(&mut self, boot_size: u64, elf_size: u64) -> Result<(), Sec2BootError> {
        let gb = self.fb_size.div_ceil(1 << 30);
        // LibOS3 (GA102): 22 MiB carveout + 8 MiB base + 96 KiB/GiB + 96 MiB client allocs (>= 88 MiB).
        let heap = ((22u64 << 20)
            + (8u64 << 20)
            + align_up((96u64 << 10) * gb, 1 << 20)
            + align_up((48u64 << 10) * 2048, 1 << 20))
        .max(88u64 << 20);
        self.boot_size = boot_size;
        self.boot_addr = align_down(
            self.frts_addr
                .checked_sub(boot_size)
                .ok_or(Sec2BootError::BadLayout)?,
            0x1000,
        );
        self.elf_size = elf_size;
        self.elf_addr = align_down(
            self.boot_addr
                .checked_sub(elf_size)
                .ok_or(Sec2BootError::BadLayout)?,
            0x1_0000,
        );
        let scrubbed = (256u64 << 20)
            .checked_sub((2 << 20) + align_up(self.fb_size - self.elf_addr, 1 << 20))
            .ok_or(Sec2BootError::BadLayout)?;
        let heap = heap.min(align_down(scrubbed, 1 << 20));
        self.heap_addr = align_down(
            self.elf_addr
                .checked_sub(heap)
                .ok_or(Sec2BootError::BadLayout)?,
            0x10_0000,
        );
        self.heap_size = align_down(self.elf_addr - self.heap_addr, 0x10_0000);
        self.wpr2_addr = align_down(
            self.heap_addr
                .checked_sub(0x100)
                .ok_or(Sec2BootError::BadLayout)?,
            0x10_0000,
        );
        self.wpr2_size = self.wpr2_end() - self.wpr2_addr;
        self.nonwpr_size = 0x10_0000;
        self.nonwpr_addr = self
            .wpr2_addr
            .checked_sub(self.nonwpr_size)
            .ok_or(Sec2BootError::BadLayout)?;
        Ok(())
    }

    /// Populate the 256-byte `GspFwWprMeta` descriptor passed to SEC2 `booter_load`.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_wpr_meta(
        &self,
        meta: &mut [u8; 256],
        radix3_lvl0_dma: u64,
        boot_bin_dma: u64,
        boot_bin_size: u64,
        boot_bin_offset: u64,
        sig_dma: u64,
        sig_size: u64,
    ) -> Result<(), Sec2BootError> {
        meta.fill(0);
        // `GspFwWprMeta` (open-gpu-kernel-modules `gsp_fw_wpr_meta.h`, rev 1)
        wr64(meta, 0x00, 0xDC3A_AE21_371A_60B3)?; // magic (GSP_FW_WPR_META_MAGIC)
        wr64(meta, 0x08, 1)?; // revision
        wr64(meta, 0x10, radix3_lvl0_dma)?; // sysmemAddrOfRadix3Elf
        wr64(meta, 0x18, self.elf_size)?; // sizeOfRadix3Elf
        wr64(meta, 0x20, boot_bin_dma)?; // sysmemAddrOfBootloader
        wr64(meta, 0x28, boot_bin_size)?; // sizeOfBootloader
        wr64(meta, 0x30, boot_bin_offset)?; // bootloaderCodeOffset
        wr64(meta, 0x38, 0)?; // bootloaderDataOffset
        wr64(meta, 0x40, 0)?; // bootloaderManifestOffset
        wr64(meta, 0x48, sig_dma)?; // sysmemAddrOfSignature
        wr64(meta, 0x50, sig_size)?; // sizeOfSignature
        wr64(meta, 0x58, self.nonwpr_addr)?; // gspFwRsvdStart
        wr64(meta, 0x60, self.nonwpr_addr)?; // nonWprHeapOffset
        wr64(meta, 0x68, self.nonwpr_size)?; // nonWprHeapSize
        wr64(meta, 0x70, self.wpr2_addr)?; // gspFwWprStart
        wr64(meta, 0x78, self.heap_addr)?; // gspFwHeapOffset
        wr64(meta, 0x80, self.heap_size)?; // gspFwHeapSize
        wr64(meta, 0x88, self.elf_addr)?; // gspFwOffset
        wr64(meta, 0x90, self.boot_addr)?; // bootBinOffset
        wr64(meta, 0x98, self.frts_addr)?; // frtsOffset
        wr64(meta, 0xA0, self.frts_size)?; // frtsSize
        wr64(meta, 0xA8, self.wpr2_end())?; // gspFwWprEnd
        wr64(meta, 0xB0, self.fb_size)?; // fbSize
        wr64(meta, 0xB8, self.vga_addr)?; // vgaWorkspaceOffset
        wr64(meta, 0xC0, self.vga_size)?; // vgaWorkspaceSize
        // `bootCount` MUST be 0 on cold boot (`gsp_fw_wpr_meta.h`: "Used to determine whether to
        // load the firmware image"; `kernel_gsp_tu102.c` initializes `pWprMeta->bootCount = 0`).
        wr64(meta, 0xC8, 0)?; // bootCount
        Ok(())
    }
}

/// Read up to `out.len()` bytes of VBIOS from `NV_PROM_DATA` (`0x30_0000`),
/// temporarily disabling PCI config `0x50` ROM shadow if set.
pub fn read_vbios_prom(ecam: &Ecam, pci_addr: PciAddr, bar0: &MmioRegion, out: &mut [u8]) {
    let c50 = ecam.read32(pci_addr, 0x50);
    if (c50 & 1) != 0 {
        ecam.write32(pci_addr, 0x50, c50 & !1);
    }
    let n = out.len() & !3;
    let mut off = 0usize;
    while off < n {
        let w = bar0.read32(NV_PROM_DATA + off).to_le_bytes();
        out[off] = w[0];
        out[off + 1] = w[1];
        out[off + 2] = w[2];
        out[off + 3] = w[3];
        off += 4;
    }
    if (c50 & 1) != 0 {
        ecam.write32(pci_addr, 0x50, c50);
    }
}

/// Walk PCI ROM images and BIT (`'p'` v2 falcon-ucode table) to locate GA102 V3 FWSEC.
pub fn find_fwsec_v3(rom: &[u8]) -> Result<VbiosFwsec, Sec2BootError> {
    if rd16(rom, 0)? != ROM_SIG {
        return Err(Sec2BootError::BadMagic);
    }
    let mut v = VbiosFwsec::default();
    let mut b = 0usize;
    for i in 0..16 {
        let Ok(sig) = rd16(rom, b) else { break };
        if sig != 0xAA55 && sig != 0xBB77 && sig != 0x4E56 {
            break;
        }
        let p = b + rd16(rom, b + 0x18)? as usize;
        let mut size = (rd16(rom, p + 0x10)? as u32) * 512;
        let kind = rd8(rom, p + 0x14)?;
        let mut last = (rd8(rom, p + 0x15)? & 0x80) != 0;
        let n = (p + rd16(rom, p + 0x0A)? as usize + 0xF) & !0xF;
        if kind != 0x70 && rd32(rom, n).ok() == Some(NPDE_SIG) {
            size = (rd16(rom, n + 8)? as u32) * 512;
            last = (rd8(rom, n + 0xA)? & 0x80) != 0;
        }
        if i == 0 {
            v.image0_size = size;
        } else if kind == 0xE0 && v.imaged_addr == 0 {
            v.imaged_addr = b as u32;
        }
        if last || size == 0 {
            break;
        }
        b = b.saturating_add(size as usize);
        if b >= rom.len() {
            break;
        }
    }

    // Locate BIT header: 0xFF 0xB8 "BIT"
    let bit = rom
        .windows(5)
        .position(|w| w == [0xFF, 0xB8, b'B', b'I', b'T'])
        .ok_or(Sec2BootError::NotFound)?;
    let entry_len = rd8(rom, bit + 9)? as usize;
    let entries = rd8(rom, bit + 10)? as usize;
    let hdr_len = rd8(rom, bit + 8)? as usize;
    if entry_len < 6 {
        return Err(Sec2BootError::BadLayout);
    }

    for idx in 0..entries {
        let e = bit + hdr_len + idx * entry_len;
        let id = rd8(rom, e)?;
        let ver = rd8(rom, e + 1)?;
        if id != b'p' || ver != 2 {
            continue;
        }
        let tbl_ptr = rd16(rom, e + 4)? as usize;
        // Official `BIT_FALCON_DATA` (v2) stores `FalconUcodeTablePtr` at +0 (translated via
        // PCI ROM image offset); keep legacy +0x28 offset as fallback.
        let tbl_official = v.translate(rd32(rom, tbl_ptr)?) as usize;
        let tbl_legacy = rd32(rom, tbl_ptr + 0x28)? as usize;
        let plausible = |off: usize| -> bool {
            off + 8 <= rom.len()
                && rd8(rom, off) == Ok(1)
                && rd8(rom, off + 1).is_ok_and(|x| x >= 6)
                && rd8(rom, off + 2).is_ok_and(|x| x >= 6)
                && rd8(rom, off + 3).is_ok_and(|x| x > 0)
        };
        let flcn_tbl_off = if plausible(tbl_official) {
            tbl_official
        } else {
            tbl_legacy
        };
        let ft_hdr_sz = rd8(rom, flcn_tbl_off + 1)? as usize;
        let ft_ent_sz = rd8(rom, flcn_tbl_off + 2)? as usize;
        let ft_cnt = rd8(rom, flcn_tbl_off + 3)? as usize;
        if ft_ent_sz < 6 {
            return Err(Sec2BootError::BadLayout);
        }
        for fi in 0..ft_cnt {
            let fe = flcn_tbl_off + ft_hdr_sz + fi * ft_ent_sz;
            let app_id = rd8(rom, fe)?;
            if app_id != 0x05 && app_id != 0x85 {
                continue;
            }
            let desc_raw = rd32(rom, fe + 2)?;
            let desc = v.translate(desc_raw);
            let dhdr = rd32(rom, desc as usize)?;
            // Require V3 descriptor (`bit0 == 1 && ((dhdr >> 8) & 0xFF) == 3`) for GA102.
            if (dhdr & 1) != 0 && ((dhdr >> 8) & 0xFF) == 3 {
                v.desc = desc;
                return Ok(v);
            }
        }
    }
    Err(Sec2BootError::NotFound)
}

/// Parse `FALCON_UCODE_DESC_V3` at `v.desc` into [`FwsecV3`].
pub fn parse_fwsec_v3(rom: &[u8], v: &VbiosFwsec) -> Result<FwsecV3, Sec2BootError> {
    let d = v.desc as usize;
    let hdr = rd32(rom, d)?;
    let size = hdr >> 16;
    if (hdr & 1) == 0 || ((hdr >> 8) & 0xFF) != 3 || size < 0x2C {
        return Err(Sec2BootError::Unsupported);
    }
    let pkc = rd32(rom, d + 8)?;
    let interface = rd32(rom, d + 12)?;
    let imem_phys = rd32(rom, d + 16)?;
    let imem_load = rd32(rom, d + 20)?;
    let dmem_phys = rd32(rom, d + 28)?;
    let dmem_load = rd32(rom, d + 32)?;
    let engine_id = rd16(rom, d + 36)? as u32;
    let ucode_id = rd8(rom, d + 38)? as u32;
    let sig_count = rd8(rom, d + 39)? as u32;
    let fuse_ver = rd16(rom, d + 40)? as u32;

    let rom_sigs = v.desc.checked_add(0x2C).ok_or(Sec2BootError::Truncated)?;
    let sigs_end = rom_sigs as usize + (sig_count * FWSEC_SIG_BYTES) as usize;
    if sigs_end > rom.len() {
        return Err(Sec2BootError::Truncated);
    }
    let rom_image = v.desc.checked_add(size).ok_or(Sec2BootError::Truncated)?;
    let rom_image_len = imem_load.checked_add(dmem_load).ok_or(Sec2BootError::Truncated)?;
    if (rom_image as usize) + (rom_image_len as usize) > rom.len() {
        return Err(Sec2BootError::Truncated);
    }
    let dmem_size = align_up(dmem_load as u64, 256) as u32;
    let ucode = HsUcode {
        image_len: imem_load.checked_add(dmem_size).ok_or(Sec2BootError::BadLayout)?,
        imem_base_img: 0,
        imem_base: imem_phys,
        imem_size: imem_load,
        dmem_base_img: imem_load,
        dmem_base: dmem_phys,
        dmem_size,
        dmem_sign: pkc,
        boot_addr: 0,
        fuse_ver,
        engine_id,
        ucode_id,
        sig_count,
        sig_size: FWSEC_SIG_BYTES,
        sig_base_img: imem_load.checked_add(pkc).ok_or(Sec2BootError::BadLayout)?,
    };
    ucode.check()?;
    if interface >= dmem_load {
        return Err(Sec2BootError::BadLayout);
    }
    Ok(FwsecV3 {
        ucode,
        rom_image,
        rom_image_len,
        rom_sigs,
        interface,
    })
}

/// Patch the FWSEC DMEMMAPPER table to execute `FWSEC_CMD_FRTS` (`0x15`) or `FWSEC_CMD_SB` (`0x19`).
pub fn patch_fwsec_dmem(
    dmem: &mut [u8],
    interface_off: u32,
    cmd: u32,
    frts_addr: u64,
) -> Result<(), Sec2BootError> {
    let iface = interface_off as usize;
    // Official `FALCON_APPLICATION_INTERFACE_HEADER_V1` + `DMEM_MAPPER_V3` (`kernel_gsp_frts_tu102.c`).
    if iface + 4 <= dmem.len() {
        let (ver, hdr_sz, ent_sz, cnt) = (
            dmem[iface],
            dmem[iface + 1] as usize,
            dmem[iface + 2] as usize,
            dmem[iface + 3] as usize,
        );
        if ver == 1 && hdr_sz >= 4 && ent_sz >= 8 && cnt >= 1 {
            let mut dmap_off: Option<usize> = None;
            for i in 0..cnt {
                let e = iface + hdr_sz + i * ent_sz;
                if e + 8 > dmem.len() {
                    break;
                }
                if rd32(dmem, e)? == 0x4 {
                    dmap_off = Some(rd32(dmem, e + 4)? as usize);
                    break;
                }
            }
            if let Some(dm) = dmap_off
                && dm + 0x40 <= dmem.len()
                && rd32(dmem, dm)? == u32::from_le_bytes(*b"DMAP")
            {
                wr32(dmem, dm + 0x2C, cmd)?; // init_cmd
                if cmd == FWSEC_CMD_FRTS {
                    let cmd_in = rd32(dmem, dm + 0x08)? as usize;
                    let cmd_in_sz = rd32(dmem, dm + 0x0C)? as usize;
                    if cmd_in + 0x2C > dmem.len() || cmd_in_sz < 0x2C {
                        return Err(Sec2BootError::BadLayout);
                    }
                    // FWSECLIC_FRTS_CMD { readVbiosDesc, frtsRegionDesc }
                    wr32(dmem, cmd_in, 1)?; // readVbiosDesc.version = 1
                    wr32(dmem, cmd_in + 0x04, 0x18)?; // readVbiosDesc.size = 24
                    wr64(dmem, cmd_in + 0x08, 0)?; // gfwImageOffset = 0
                    wr32(dmem, cmd_in + 0x10, 0)?; // gfwImageSize = 0
                    wr32(dmem, cmd_in + 0x14, 2)?; // flags = 2 (ROM)
                    wr32(dmem, cmd_in + 0x18, 1)?; // frtsRegionDesc.version = 1
                    wr32(dmem, cmd_in + 0x1C, 0x14)?; // frtsRegionDesc.size = 20
                    wr32(dmem, cmd_in + 0x20, (frts_addr >> 12) as u32)?; // frtsRegionOffset4K
                    wr32(dmem, cmd_in + 0x24, FWSEC_FRTS_REGION_SIZE_4K)?; // frtsRegionSize (4K)
                    wr32(dmem, cmd_in + 0x28, 2)?; // frtsRegionMediaType = FB (2)
                }
                return Ok(());
            }
        }
    }

    // Legacy DMEM interface layout fallback.
    let cnt = rd8(dmem, iface + 2)? as usize;
    let mut dmap_off: Option<usize> = None;
    let mut frts_off: Option<usize> = None;
    for i in 0..cnt {
        let e = iface + 4 + i * 8;
        let id = rd32(dmem, e)?;
        let ptr = rd32(dmem, e + 4)? as usize;
        if id == 0x4 {
            dmap_off = Some(ptr); // DMEMMAPPER
        } else if id == 0x1 {
            frts_off = Some(ptr); // MULTI_FALCON / FRTS_CMD
        }
    }
    let dm = dmap_off.ok_or(Sec2BootError::NotFound)?;
    if rd32(dmem, dm)? != u32::from_le_bytes(*b"DMAP") {
        return Err(Sec2BootError::BadMagic);
    }
    wr32(dmem, dm + 0x18, cmd)?; // init_cmd
    if cmd == FWSEC_CMD_FRTS {
        let fc = frts_off.ok_or(Sec2BootError::NotFound)?;
        // `fwsec_frts_cmd` (`kernel_gsp_fwsec.c`)
        wr32(dmem, fc, 1)?; // read_vbios.ver = 1
        wr32(dmem, fc + 0x04, 0x18)?; // read_vbios.hdr = 24
        wr64(dmem, fc + 0x08, 0)?; // addr = 0 (ROM)
        wr32(dmem, fc + 0x10, 0)?; // size = 0
        wr32(dmem, fc + 0x14, 2)?; // flags = 2 (NV_FWSEC_READ_VBIOS_FLAGS_SYSMEM=0 / ROM=2)
        wr32(dmem, fc + 0x18, 1)?; // frts_region.ver = 1
        wr32(dmem, fc + 0x1C, 0x18)?; // frts_region.hdr = 24
        wr32(dmem, fc + 0x20, (frts_addr >> 12) as u32)?; // addr (4K)
        wr32(dmem, fc + 0x24, FWSEC_FRTS_REGION_SIZE_4K)?; // size (4K)
        wr32(dmem, fc + 0x28, 2)?; // media_type = FB (2)
    }
    Ok(())
}

/// Parse an NVIDIA SEC2 `booter_load` / `booter_unload` HS firmware binary (`magic = 0x10DE`).
pub fn parse_booter(blob: &[u8]) -> Result<BooterUcode, Sec2BootError> {
    if rd32(blob, 0)? != 0x10DE {
        return Err(Sec2BootError::BadMagic);
    }
    let hs = rd32(blob, 12)? as usize;
    let data_off = rd32(blob, 16)?;
    let data_size = rd32(blob, 20)?;
    if (data_off as usize) + (data_size as usize) > blob.len() {
        return Err(Sec2BootError::Truncated);
    }
    let sig_prod_off = rd32(blob, hs)?;
    let sig_prod_size = rd32(blob, hs + 4)?;
    let patch_loc = rd32(blob, rd32(blob, hs + 8)? as usize)?;
    let patch_sig = rd32(blob, rd32(blob, hs + 12)? as usize)?;
    let meta = rd32(blob, hs + 16)? as usize;
    let count = rd32(blob, rd32(blob, hs + 24)? as usize)?;
    let lh = rd32(blob, hs + 28)? as usize;
    if count == 0 || count > 16 || (sig_prod_size % count) != 0 {
        return Err(Sec2BootError::BadLayout);
    }
    let sigs_off = sig_prod_off
        .checked_add(patch_sig)
        .ok_or(Sec2BootError::Truncated)?;
    if (sigs_off as usize) + (sig_prod_size as usize) > blob.len() {
        return Err(Sec2BootError::Truncated);
    }
    let dmem_base_img = rd32(blob, lh + 8)?;
    let ucode = HsUcode {
        image_len: data_size,
        imem_base_img: rd32(blob, lh + 20)?,
        imem_base: 0,
        imem_size: rd32(blob, lh + 24)?,
        dmem_base_img,
        dmem_base: 0,
        dmem_size: rd32(blob, lh + 12)?,
        dmem_sign: patch_loc
            .checked_sub(dmem_base_img)
            .ok_or(Sec2BootError::BadLayout)?,
        boot_addr: rd32(blob, lh + 20)?,
        fuse_ver: rd32(blob, meta)?,
        engine_id: rd32(blob, meta + 4)?,
        ucode_id: rd32(blob, meta + 8)?,
        sig_count: count,
        sig_size: sig_prod_size / count,
        sig_base_img: patch_loc,
    };
    ucode.check()?;
    Ok(BooterUcode {
        ucode,
        data_off,
        sigs_off,
    })
}

/// `kflcnSelectCore` on GA102 (`NV_PFALCON2 + 0x668`): switch to Falcon core before touching registers.
fn falcon_select(bar0: &MmioRegion, base: usize) -> Result<(), Sec2BootError> {
    if (bar0.read32(base + RV_OFF + 0x668) & 0x10) != 0 {
        bar0.write32(base + RV_OFF + 0x668, 0);
        for _ in 0..200_000 {
            if (bar0.read32(base + RV_OFF + 0x668) & 1) != 0 {
                return Ok(());
            }
            core::hint::spin_loop();
        }
        return Err(Sec2BootError::FalconResetTimeout);
    }
    Ok(())
}

fn falcon_wait_scrub(bar0: &MmioRegion, base: usize) -> Result<(), Sec2BootError> {
    let _ = bar0.read32(base + 0x040);
    for _ in 0..500_000 {
        // Wait for IMEM/DMEM scrub completion (`NV_PFALCON_FALCON_HWCFG2_MEM_SCRUBBING` bit 12 == 0).
        if (bar0.read32(base + FLCN_HWCFG2) & (1 << 12)) == 0 {
            return Ok(());
        }
        core::hint::spin_loop();
    }
    Err(Sec2BootError::FalconResetTimeout)
}

fn falcon_reset_eng(bar0: &MmioRegion, base: usize) -> Result<(), Sec2BootError> {
    let _ = bar0.read32(base + FLCN_HWCFG2);
    for _ in 0..150_000 {
        if (bar0.read32(base + FLCN_HWCFG2) & 0x8000_0000) != 0 {
            break;
        }
        core::hint::spin_loop();
    }
    let v = bar0.read32(base + FLCN_ENGINE);
    bar0.write32(base + FLCN_ENGINE, v | 1);
    for _ in 0..2_000 {
        core::hint::spin_loop();
    }
    bar0.write32(base + FLCN_ENGINE, v & !1);
    for _ in 0..2_000 {
        core::hint::spin_loop();
    }
    falcon_wait_scrub(bar0, base)
}

/// `kflcnReset_HAL` on GA102 (`kernel_falcon_ga102.c`): core select, IRQ/status masks,
/// double engine reset with scrub, and `FALCON_RM` set to `NV_PMC_BOOT_0`.
fn falcon_reset(bar0: &MmioRegion, base: usize) -> Result<(), Sec2BootError> {
    falcon_select(bar0, base)?;
    let v = bar0.read32(base + 0x048);
    bar0.write32(base + 0x048, v & !3);
    bar0.write32(base + 0x014, 0xFFFF_FFFF);
    falcon_reset_eng(bar0, base)?;
    falcon_reset_eng(bar0, base)?;
    falcon_select(bar0, base)?;
    falcon_wait_scrub(bar0, base)?;
    let boot0 = bar0.read32(0);
    bar0.write32(base + 0x084, boot0);
    Ok(())
}

struct FalconDmaSegment {
    img_off: u32,
    dst_base: u32,
    size: u32,
    is_imem: bool,
    secure: bool,
}

fn falcon_dma_load(
    bar0: &MmioRegion,
    base: usize,
    dma_phys: u64,
    seg: FalconDmaSegment,
) -> Result<(), Sec2BootError> {
    // Match `nvdriver` `flcn_dma_wr` 1:1: for DMEM, rebase `DMATRFBASE` by `img_off` so
    // `DMATRFFBOFFS` starts at 0; for IMEM, keep `DMATRFFBOFFS = img_off + off` so hardware
    // IMEM tags match `boot_addr >> 8`.
    let (addr, fb_start) = if seg.is_imem {
        (dma_phys, seg.img_off)
    } else {
        (dma_phys.wrapping_add(seg.img_off as u64), 0u32)
    };
    bar0.write32(base + FLCN_DMATRFBASE, (addr >> 8) as u32);
    bar0.write32(base + FLCN_DMATRFBASE1, ((addr >> 40) as u32) & 0x1FF);

    let mut cmd = 6u32 << 8; // 256-byte transfer size
    if seg.is_imem {
        cmd |= 1 << 4; // IMEM
    }
    if seg.secure {
        cmd |= 1 << 2; // SEC
    }

    let mut off = 0u32;
    while off < seg.size {
        bar0.write32(base + FLCN_DMATRFMOFFS, seg.dst_base + off);
        bar0.write32(base + FLCN_DMATRFFBOFFS, fb_start + off);
        bar0.write32(base + FLCN_DMATRFCMD, cmd);
        let mut done = false;
        for _ in 0..200_000 {
            if (bar0.read32(base + FLCN_DMATRFCMD) & (1 << 1)) != 0 {
                done = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !done {
            return Err(Sec2BootError::FalconDmaTimeout);
        }
        off += 256;
    }
    Ok(())
}

/// Execute a Heavy-Secure ucode via GA102 BROM on `base` (`NV_PGSP_BASE` or `NV_PSEC_BASE`).
pub fn execute_hs_falcon(
    bar0: &MmioRegion,
    base: usize,
    ucode: &HsUcode,
    dma_phys: u64,
    mbox0: u32,
    mbox1: Option<u32>,
) -> Result<(u32, u32), Sec2BootError> {
    falcon_reset(bar0, base)?;
    let fbif = bar0.read32(base + FLCN_FBIF_CTL);
    bar0.write32(base + FLCN_FBIF_CTL, fbif | 0x80); // ALLOW_PHYS_NO_CTX
    bar0.write32(base + FLCN_DMACTL, 0);
    let tc = bar0.read32(base + FLCN_FBIF_TRANSCFG0);
    bar0.write32(base + FLCN_FBIF_TRANSCFG0, (tc & !0x1_0007) | (1 << 2) | 1); // COHERENT_SYSMEM

    falcon_dma_load(
        bar0,
        base,
        dma_phys,
        FalconDmaSegment {
            img_off: ucode.imem_base_img,
            dst_base: ucode.imem_base,
            size: ucode.imem_size,
            is_imem: true,
            secure: true,
        },
    )?;
    falcon_dma_load(
        bar0,
        base,
        dma_phys,
        FalconDmaSegment {
            img_off: ucode.dmem_base_img,
            dst_base: ucode.dmem_base,
            size: ucode.dmem_size,
            is_imem: false,
            secure: false,
        },
    )?;

    bar0.write32(base + RV_BROM_PARAADDR0, ucode.dmem_sign);
    bar0.write32(base + RV_BROM_ENGIDMASK, ucode.engine_id);
    bar0.write32(base + RV_BROM_CURR_UCODE_ID, ucode.ucode_id);
    bar0.write32(base + RV_BROM_MOD_SEL, 1); // RSA3K
    bar0.write32(base + FLCN_MAILBOX0, mbox0);
    if let Some(m1) = mbox1 {
        bar0.write32(base + FLCN_MAILBOX1, m1);
    }
    bar0.write32(base + FLCN_BOOTVEC, ucode.boot_addr);
    bar0.write32(base + FLCN_CPUCTL, 2); // STARTCPU

    let mut halted = false;
    for _ in 0..5_000_000 {
        if (bar0.read32(base + FLCN_CPUCTL) & 0x10) != 0 {
            halted = true;
            break;
        }
        core::hint::spin_loop();
    }
    let m0 = bar0.read32(base + FLCN_MAILBOX0);
    let m1 = bar0.read32(base + FLCN_MAILBOX1);
    if !halted {
        return Err(Sec2BootError::FalconHaltTimeout);
    }
    Ok((m0, m1))
}

/// Stage and run `FWSEC-FRTS` (`0x15`) on GSP Falcon (`0x11_0000`) to carve WPR2.
pub fn run_fwsec_frts(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    rom: &[u8],
    fwsec: &FwsecV3,
    layout: &Ga102FbLayout,
) -> Result<(), Sec2BootError> {
    if (bar0.read32(NV_PFB_PRI_MMU_WPR2_ADDR_HI) >> 4) != 0 {
        return Err(Sec2BootError::Wpr2AlreadyActive);
    }
    let mut buf: DmaBuf = dma
        .alloc_zeroed(fwsec.ucode.image_len as usize, PAGE_SIZE)
        .map_err(|_| Sec2BootError::DmaOutOfMemory)?;
    let img = buf.as_mut_slice();
    let rom_src = &rom[fwsec.rom_image as usize..(fwsec.rom_image + fwsec.rom_image_len) as usize];
    img[..rom_src.len()].copy_from_slice(rom_src);

    // Patch RSA3K signature matching GSP fuse version
    let fuse_reg = fwsec.ucode.fuse_register()?;
    let fuse = bar0.read32(fuse_reg);
    let sig_idx = fwsec.ucode.select_signature(fuse)?;
    let sig_src_off = (fwsec.rom_sigs + sig_idx * fwsec.ucode.sig_size) as usize;
    let sig_dst_off = fwsec.ucode.sig_base_img as usize;
    img[sig_dst_off..sig_dst_off + fwsec.ucode.sig_size as usize]
        .copy_from_slice(&rom[sig_src_off..sig_src_off + fwsec.ucode.sig_size as usize]);

    // Patch DMEMMAPPER for FWSEC_CMD_FRTS
    let dmem_start = fwsec.ucode.dmem_base_img as usize;
    patch_fwsec_dmem(
        &mut img[dmem_start..dmem_start + fwsec.ucode.dmem_size as usize],
        fwsec.interface,
        FWSEC_CMD_FRTS,
        layout.frts_addr,
    )?;

    let (m0, _) = execute_hs_falcon(bar0, NV_PGSP_BASE, &fwsec.ucode, buf.phys(), 0, None)?;
    let frts_err = bar0.read32(NV_PBUS_VBIOS_SCRATCH_FRTS) >> 16;
    let wpr2_lo = bar0.read32(NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    let wpr2_hi = bar0.read32(NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    if m0 != 0 || frts_err != 0 {
        return Err(Sec2BootError::FwsecFailed { mbox0: m0, frts_err });
    }
    if (wpr2_hi >> 4) == 0 || ((wpr2_lo >> 4) as u64) != (layout.frts_addr >> 12) {
        return Err(Sec2BootError::FwsecWpr2 {
            lo: wpr2_lo,
            hi: wpr2_hi,
            mbox0: m0,
            frts_err,
        });
    }
    Ok(())
}

/// Stage the booter image (stock signature for the fuse version patched in at
/// `sig_base_img`) and run one Heavy-Secure launch with `wpr_meta_dma` in
/// `MAILBOX0`/`MAILBOX1`. Returns `(mailbox0, mailbox1)` after the Falcon halts.
///
/// No mailbox-value check: the Tensor-Core unlock payload exits through the HS
/// clean-exit path, whose mailbox contents are not part of its completion predicate.
pub fn launch_sec2_booter(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    blob: &[u8],
    booter: &BooterUcode,
    wpr_meta_dma: u64,
) -> Result<(u32, u32), Sec2BootError> {
    let mut buf: DmaBuf = dma
        .alloc_zeroed(booter.ucode.image_len as usize, PAGE_SIZE)
        .map_err(|_| Sec2BootError::DmaOutOfMemory)?;
    let img = buf.as_mut_slice();
    let src = &blob[booter.data_off as usize..(booter.data_off + booter.ucode.image_len) as usize];
    img[..src.len()].copy_from_slice(src);

    let fuse_reg = booter.ucode.fuse_register()?;
    let fuse = bar0.read32(fuse_reg);
    let sig_idx = booter.ucode.select_signature(fuse)?;
    let sig_src = (booter.sigs_off + sig_idx * booter.ucode.sig_size) as usize;
    let sig_dst = booter.ucode.sig_base_img as usize;
    img[sig_dst..sig_dst + booter.ucode.sig_size as usize]
        .copy_from_slice(&blob[sig_src..sig_src + booter.ucode.sig_size as usize]);

    execute_hs_falcon(
        bar0,
        NV_PSEC_BASE,
        &booter.ucode,
        buf.phys(),
        wpr_meta_dma as u32,
        Some((wpr_meta_dma >> 32) as u32),
    )
}

/// Stage and run SEC2 `booter_load` (`wpr_meta_dma` split across `MAILBOX0`/`MAILBOX1`).
pub fn run_sec2_booter(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    blob: &[u8],
    booter: &BooterUcode,
    wpr_meta_dma: u64,
) -> Result<(), Sec2BootError> {
    let (m0, m1) = launch_sec2_booter(bar0, dma, blob, booter, wpr_meta_dma)?;
    if m0 != 0 {
        return Err(Sec2BootError::BooterFailed { mbox0: m0, mbox1: m1 });
    }
    Ok(())
}

/// `GspLoadExecHsBinaryParams` (`rmgspseq.h`, 80 bytes = `0x50`) sent by R620 GSP-RM via
/// `GMCAPI_CMD_EXEC_HS_BINARY` (`0x0001_0003`) during `GSP_INIT` and runtime HS ucode loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsBinaryParams {
    pub imem_phys_addr: u64,
    pub dmem_phys_addr: u64,
    pub ucode_imem_va: u32,
    pub ucode_imem_pa: u32,
    pub ucode_imem_size: u32,
    pub ucode_dmem_va: u32,
    pub ucode_dmem_pa: u32,
    pub ucode_dmem_size: u32,
    pub hs_sig_dmem_addr: u32,
    pub engine_id_mask: u32,
    pub ucode_id: u32,
}

impl HsBinaryParams {
    pub const WIRE_BYTES: usize = 0x50;

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_BYTES {
            return None;
        }
        let r32 = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let r64 = |o: usize| (r32(o) as u64) | ((r32(o + 4) as u64) << 32);
        Some(Self {
            imem_phys_addr: r64(0x00),
            dmem_phys_addr: r64(0x08),
            ucode_imem_va: r32(0x20),
            ucode_imem_pa: r32(0x24),
            ucode_imem_size: r32(0x28),
            ucode_dmem_va: r32(0x2C),
            ucode_dmem_pa: r32(0x30),
            ucode_dmem_size: r32(0x34),
            hs_sig_dmem_addr: r32(0x38),
            engine_id_mask: r32(0x3C),
            ucode_id: r32(0x40),
        })
    }
}

fn hs_fb_dma_transfer(
    bar0: &MmioRegion,
    base: usize,
    mut dest: u32,
    mut mem_off: u32,
    src_fb: u64,
    size: u32,
    cmd: u32,
) -> Result<(), Sec2BootError> {
    const HS_DMA_MAX: u32 = 16 << 20;
    if size > HS_DMA_MAX {
        return Err(Sec2BootError::BadLayout);
    }
    let wait_not_full = || -> Result<(), Sec2BootError> {
        for _ in 0..500_000 {
            if (bar0.read32(base + FLCN_DMATRFCMD) & 1) == 0 {
                return Ok(());
            }
            core::hint::spin_loop();
        }
        Err(Sec2BootError::FalconDmaTimeout)
    };
    wait_not_full()?;
    bar0.write32(base + FLCN_DMATRFBASE, (src_fb >> 8) as u32);
    bar0.write32(base + FLCN_DMATRFBASE1, ((src_fb >> 40) as u32) & 0x1FF);
    let mut done = 0u32;
    while done < size {
        wait_not_full()?;
        bar0.write32(base + FLCN_DMATRFMOFFS, dest & 0x00FF_FFFF);
        bar0.write32(base + FLCN_DMATRFFBOFFS, mem_off);
        bar0.write32(base + FLCN_DMATRFCMD, cmd);
        done = done.wrapping_add(256);
        dest = dest.wrapping_add(256);
        mem_off = mem_off.wrapping_add(256);
    }
    for _ in 0..500_000 {
        if (bar0.read32(base + FLCN_DMATRFCMD) & (1 << 1)) != 0 {
            return Ok(());
        }
        core::hint::spin_loop();
    }
    Err(Sec2BootError::FalconDmaTimeout)
}

/// Execute one R620 `GMCAPI_CMD_EXEC_HS_BINARY` (`0x0001_0003`) request on GA102 GSP Falcon
/// (`kgspLoadAndExecuteHsBinary_GA102`), then resume GSP-RM via `core_resume_ga102`.
pub fn exec_hs_binary_ga102(
    bar0: &MmioRegion,
    p: &HsBinaryParams,
    libos_dma: u64,
) -> Result<(), crate::gsp_abi::GspBootError> {
    const HS_DMA_MAX: u32 = 16 << 20;
    const FLCN_CPUCTL_ALIAS: usize = 0x0130;
    const FLCN_ERR_BINARY_NOT_STARTED: u32 = 0xFE;

    if p.ucode_imem_size > HS_DMA_MAX || p.ucode_dmem_size > HS_DMA_MAX {
        return Err(crate::gsp_abi::GspBootError::Sec2(Sec2BootError::BadLayout));
    }

    // 1. Wait for GSP RISC-V to enter processor suspend (`MAILBOX0` bit 31 = `0x8000_0000`).
    let mut suspended = false;
    for _ in 0..5_000_000u32 {
        let mb0 = bar0.read32(NV_PGSP_BASE + FLCN_MAILBOX0);
        if mb0 != u32::MAX && (mb0 & 0x8000_0000) != 0 {
            suspended = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !suspended {
        return Err(crate::gsp_abi::GspBootError::Sec2(
            Sec2BootError::FalconHaltTimeout,
        ));
    }

    // 2. Full GA102 `kflcnReset_HAL` (switches GSP out of RISC-V back to Falcon core).
    falcon_reset(bar0, NV_PGSP_BASE)?;

    // 3. Configure FBIF for physical LOCAL_FB DMA (`TARGET = LOCAL_FB (0)`, `MEM_TYPE = PHYSICAL (1 << 2)`).
    let ctl = bar0.read32(NV_PGSP_BASE + FLCN_FBIF_CTL);
    bar0.write32(NV_PGSP_BASE + FLCN_FBIF_CTL, ctl | (1 << 7));
    bar0.write32(NV_PGSP_BASE + FLCN_DMACTL, 0);
    let cfg = bar0.read32(NV_PGSP_BASE + FLCN_FBIF_TRANSCFG0);
    bar0.write32(NV_PGSP_BASE + FLCN_FBIF_TRANSCFG0, (cfg & !0x0001_0007) | (1 << 2));

    // 4. DMA secure IMEM and DMEM from FB addresses supplied by GSP-RM.
    let imem_cmd = (6u32 << 8) | (1u32 << 4) | (1u32 << 2);
    hs_fb_dma_transfer(
        bar0,
        NV_PGSP_BASE,
        p.ucode_imem_pa,
        p.ucode_imem_va,
        p.imem_phys_addr,
        p.ucode_imem_size,
        imem_cmd,
    )?;

    let mut dmem_cmd = 6u32 << 8;
    let mut dmem_off = 0u32;
    if p.ucode_dmem_va != u32::MAX {
        dmem_cmd |= 1 << 16; // SET_DMTAG
        dmem_off = p.ucode_dmem_va;
    }
    hs_fb_dma_transfer(
        bar0,
        NV_PGSP_BASE,
        p.ucode_dmem_pa,
        dmem_off,
        p.dmem_phys_addr,
        p.ucode_dmem_size,
        dmem_cmd,
    )?;

    // 5. Program BROM PKC parameters, set MAILBOX0 sentinel, start Falcon, and wait for halt.
    bar0.write32(NV_PGSP_BASE + RV_BROM_PARAADDR0, p.hs_sig_dmem_addr);
    bar0.write32(NV_PGSP_BASE + RV_BROM_ENGIDMASK, p.engine_id_mask);
    bar0.write32(NV_PGSP_BASE + RV_BROM_CURR_UCODE_ID, p.ucode_id & 0xFF);
    bar0.write32(NV_PGSP_BASE + RV_BROM_MOD_SEL, 1); // RSA3K
    bar0.write32(NV_PGSP_BASE + FLCN_MAILBOX0, FLCN_ERR_BINARY_NOT_STARTED);
    bar0.write32(NV_PGSP_BASE + FLCN_BOOTVEC, p.ucode_imem_va);
    if (bar0.read32(NV_PGSP_BASE + FLCN_CPUCTL) & 0x40) != 0 {
        bar0.write32(NV_PGSP_BASE + FLCN_CPUCTL_ALIAS, 2);
    } else {
        bar0.write32(NV_PGSP_BASE + FLCN_CPUCTL, 2);
    }

    let mut halted = false;
    for _ in 0..5_000_000u32 {
        if (bar0.read32(NV_PGSP_BASE + FLCN_CPUCTL) & 0x10) != 0 {
            halted = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !halted {
        return Err(crate::gsp_abi::GspBootError::Sec2(
            Sec2BootError::FalconHaltTimeout,
        ));
    }

    // 6. Resume GSP RISC-V via SEC2 reloader (`kgspExecuteCoreResume_TU102`).
    let mut seq_bus = crate::sequencer::Bar0SeqBus { bar0 };
    crate::sequencer::core_resume_ga102(&mut seq_bus, libos_dma)?;
    Ok(())
}

/// Clean GA102 WPR2 teardown (`FWSEC-SB` -> `booter_unload` -> falcon resets -> verify WPR2_HI == 0).
pub fn teardown_wpr2_clean(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    rom: &[u8],
    fwsec: &FwsecV3,
    unload_blob: &[u8],
    unload_booter: &BooterUcode,
    wpr_meta_dma: u64,
) -> Result<(), Sec2BootError> {
    // 1. Run FWSEC-SB on GSP Falcon
    let mut sb_buf = dma
        .alloc_zeroed(fwsec.ucode.image_len as usize, PAGE_SIZE)
        .map_err(|_| Sec2BootError::DmaOutOfMemory)?;
    let img = sb_buf.as_mut_slice();
    let rom_src = &rom[fwsec.rom_image as usize..(fwsec.rom_image + fwsec.rom_image_len) as usize];
    img[..rom_src.len()].copy_from_slice(rom_src);
    let fuse_reg = fwsec.ucode.fuse_register()?;
    let fuse = bar0.read32(fuse_reg);
    let sig_idx = fwsec.ucode.select_signature(fuse)?;
    let sig_src_off = (fwsec.rom_sigs + sig_idx * fwsec.ucode.sig_size) as usize;
    let sig_dst_off = fwsec.ucode.sig_base_img as usize;
    img[sig_dst_off..sig_dst_off + fwsec.ucode.sig_size as usize]
        .copy_from_slice(&rom[sig_src_off..sig_src_off + fwsec.ucode.sig_size as usize]);
    let dmem_start = fwsec.ucode.dmem_base_img as usize;
    patch_fwsec_dmem(
        &mut img[dmem_start..dmem_start + fwsec.ucode.dmem_size as usize],
        fwsec.interface,
        FWSEC_CMD_SB,
        0,
    )?;
    let _ = execute_hs_falcon(bar0, NV_PGSP_BASE, &fwsec.ucode, sb_buf.phys(), 0, None)?;

    // 2. Run SEC2 booter_unload
    run_sec2_booter(bar0, dma, unload_blob, unload_booter, wpr_meta_dma)?;

    // 3. Reset both falcons and verify WPR2 cleared
    let _ = falcon_reset(bar0, NV_PGSP_BASE);
    let _ = falcon_reset(bar0, NV_PSEC_BASE);
    if (bar0.read32(NV_PFB_PRI_MMU_WPR2_ADDR_HI) >> 4) != 0 {
        return Err(Sec2BootError::Wpr2NotCleared);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ga102_wpr2_layout_rtx_3090_and_3080() {
        // RTX 3090: 24,576 MiB, ~72 MiB gsp_ga10x.bin, 64 KiB bootloader
        let mut l3090 = Ga102FbLayout::compute(24_576, 0).unwrap();
        l3090.place_wpr2(0x1_0000, 0x480_0000).unwrap();
        assert!(l3090.wpr2_addr < l3090.heap_addr);
        assert!(l3090.heap_addr + l3090.heap_size <= l3090.elf_addr);
        assert!(l3090.elf_addr + l3090.elf_size <= l3090.boot_addr);
        assert!(l3090.boot_addr + l3090.boot_size <= l3090.frts_addr);
        assert_eq!(l3090.wpr2_end(), l3090.frts_addr + 0x10_0000);

        let mut meta = [0u8; 256];
        l3090
            .fill_wpr_meta(&mut meta, 0x1000_0000, 0x2000_0000, 0x1_0000, 0, 0x3000_0000, 0x1000)
            .unwrap();
        assert_eq!(u64::from_le_bytes(meta[0..8].try_into().unwrap()), 0xDC3A_AE21_371A_60B3);
        assert_eq!(u64::from_le_bytes(meta[0x58..0x60].try_into().unwrap()), l3090.nonwpr_addr);
        assert_eq!(u64::from_le_bytes(meta[0xB0..0xB8].try_into().unwrap()), 24u64 << 30);
        assert_eq!(u64::from_le_bytes(meta[0xC8..0xD0].try_into().unwrap()), 0);

        // RTX 3080: 10,240 MiB
        let mut l3080 = Ga102FbLayout::compute(10_240, 0).unwrap();
        l3080.place_wpr2(0x1_0000, 0x480_0000).unwrap();
        assert!(l3080.nonwpr_addr > (9u64 << 30));
    }

    #[test]
    fn booter_and_fwsec_signature_selection_matches_ga102_fuses() {
        // SEC2 booter: engine_id=0x1, ucode_id=3 -> 0x824148, sig_count=2, fuse_ver=1
        let booter = HsUcode {
            engine_id: 0x1,
            ucode_id: 3,
            sig_count: 2,
            fuse_ver: 1,
            ..HsUcode::default()
        };
        assert_eq!(booter.fuse_register().unwrap(), 0x0082_4148);
        assert_eq!(booter.select_signature(0x0).unwrap(), 1);
        assert_eq!(booter.select_signature(0x1).unwrap(), 0);
        assert_eq!(booter.select_signature(0x3), Err(Sec2BootError::NotFound));

        // FWSEC: engine_id=0x400, ucode_id=9 -> 0x8241e0, sig_count=3, sig_vers=0x7
        let fwsec = HsUcode {
            engine_id: 0x400,
            ucode_id: 9,
            sig_count: 3,
            fuse_ver: 0x7,
            ..HsUcode::default()
        };
        assert_eq!(fwsec.fuse_register().unwrap(), 0x0082_41E0);
        assert_eq!(fwsec.select_signature(0x0).unwrap(), 0);
        assert_eq!(fwsec.select_signature(0x1).unwrap(), 1);
        assert_eq!(fwsec.select_signature(0x3).unwrap(), 2);
        assert_eq!(fwsec.select_signature(0xFF), Err(Sec2BootError::NotFound));
    }

    #[test]
    fn hs_binary_params_decode_matches_r620_wire_layout() {
        let mut raw = [0u8; HsBinaryParams::WIRE_BYTES];
        raw[0x00..0x08].copy_from_slice(&0x5F80_0000u64.to_le_bytes());
        raw[0x08..0x10].copy_from_slice(&0x5F81_0000u64.to_le_bytes());
        raw[0x20..0x24].copy_from_slice(&0x0000_0100u32.to_le_bytes());
        raw[0x24..0x28].copy_from_slice(&0x0000_0000u32.to_le_bytes());
        raw[0x28..0x2C].copy_from_slice(&0x0000_4000u32.to_le_bytes());
        raw[0x2C..0x30].copy_from_slice(&u32::MAX.to_le_bytes());
        raw[0x30..0x34].copy_from_slice(&0x0000_0000u32.to_le_bytes());
        raw[0x34..0x38].copy_from_slice(&0x0000_2000u32.to_le_bytes());
        raw[0x38..0x3C].copy_from_slice(&0x0000_0010u32.to_le_bytes());
        raw[0x3C..0x40].copy_from_slice(&0x0000_0400u32.to_le_bytes());
        raw[0x40..0x44].copy_from_slice(&0x0000_0005u32.to_le_bytes());
        let p = HsBinaryParams::decode(&raw).unwrap();
        assert_eq!(p.imem_phys_addr, 0x5F80_0000);
        assert_eq!(p.dmem_phys_addr, 0x5F81_0000);
        assert_eq!(p.ucode_imem_va, 0x100);
        assert_eq!(p.ucode_imem_size, 0x4000);
        assert_eq!(p.ucode_dmem_va, u32::MAX);
        assert_eq!(p.ucode_dmem_size, 0x2000);
        assert_eq!(p.hs_sig_dmem_addr, 0x10);
        assert_eq!(p.engine_id_mask, 0x400);
        assert_eq!(p.ucode_id, 5);
    }
}
