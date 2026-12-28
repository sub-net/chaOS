//! Ampere (`GA102`) Tensor-Core rate unlock: the SEC2 `booter_load` signature-image
//! transaction that opens `FEAT_OVR_PLM` / `WPR_CFG_PLM` from a Heavy-Secure launch and
//! then sets `SS0`/`SS1` to full FP32-accumulate rate.
//!
//! Register offsets, value tables and payload word tables are hardware facts taken from
//! the public `gpu-unlock` 2.0.0 recipe (`ga102-v67`, `ga10x` write tables). The payload
//! image is a fixed `0xfa00`-byte frame: fill word `0x19c`, 19 patch words and 6 write
//! slots (`value` + `address` dwords). The SEC2 booter copies that image as its
//! "signature"; the frame's gadget chain writes one register per slot through the
//! `0x1110` `reg_write_indirect` gadget, then halts and leaves `RESET_PLM & 0xff == 0xff`.
//!
//! The offsets are pinned to the GA102 `610.43.03` booter image geometry
//! (image 60416 bytes, 2 signatures of 384 bytes, `patch_loc` 35344, `ucode_id` 3).
//! [FEAT_OVR_PLM]: speed_select::NV_FUSE_FEAT_OVR_PLM

use crate::speed_select::{
    NV_FUSE_FEAT_OVR_PLM, NV_FUSE_SM_SPEED_SELECT_0, NV_FUSE_SM_SPEED_SELECT_1, SS0_FULL_RATE,
    SS1_FULL_RATE,
};

/// Payload image size (`ga102-v67.size`).
pub const PAYLOAD_SIZE: usize = 0xFA00;
/// Dword the payload image is filled with before the word table is applied.
pub const PAYLOAD_FILL: u32 = 0x0000_019C;
/// Write slots per payload launch (`ga102-v67.writes`).
pub const SLOTS: usize = 6;

/// `WPR_CFG_PLM` BAR0 offset (`NV_PMMU_WPR_CFG_PLM`) and its open value.
pub const NV_WPR_CFG_PLM: usize = 0x001F_A7CC;
pub const WPR_CFG_PLM_OPEN: u32 = 0xFFFF_F0FF;
/// `FEAT_PLM` BAR0 offset and its fully open value.
pub const NV_FEAT_PLM: usize = NV_FUSE_FEAT_OVR_PLM;
pub const FEAT_PLM_OPEN: u32 = 0xFFFF_FFFF;
/// SEC2 `FALCON_RESET_PLM` (`NV_PSEC_BASE + 0x3c4`).
pub const NV_SEC2_RESET_PLM: usize = 0x0084_03C4;

/// Static words patched into the `ga102-v67` payload image (offset, value).
pub const V67_WORDS: [(u32, u32); 19] = [
    (0x1100, 0x0000_0007),
    (0xF93C, 0x0000_6140),
    (0xF950, 0x0000_1110),
    (0xF954, 0x0000_6140),
    (0xF968, 0x0000_1110),
    (0xF96C, 0x0000_6140),
    (0xF980, 0x0000_1110),
    (0xF984, 0x0000_6140),
    (0xF998, 0x0000_1110),
    (0xF99C, 0x0000_6140),
    (0xF9B0, 0x0000_1110),
    (0xF9B4, 0x0000_6140),
    (0xF9C8, 0x0000_1110),
    (0xF9CC, 0x0000_6140),
    (0xF9D8, 0x0000_0003),
    (0xF9E0, 0x0000_576B),
    (0xF9E4, 0x0000_84C8),
    (0xF9F0, 0x0000_0D52),
    (0xF9F4, 0x0000_81EE),
];

/// Per-slot offsets in the payload image: `(value_off, address_off)`.
pub const V67_SLOTS: [(u32, u32); SLOTS] = [
    (0xF944, 0xF948),
    (0xF95C, 0xF960),
    (0xF974, 0xF978),
    (0xF98C, 0xF990),
    (0xF9A4, 0xF9A8),
    (0xF9BC, 0xF9C0),
];

/// One privileged (payload-driven) register write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegWrite {
    pub addr: u32,
    pub value: u32,
}

/// GA10x privileged table: `WPR_CFG_PLM` then `FEAT_PLM`.
pub const GA10X_PRIVILEGED: [RegWrite; 2] = [
    RegWrite { addr: NV_WPR_CFG_PLM as u32, value: WPR_CFG_PLM_OPEN },
    RegWrite { addr: NV_FEAT_PLM as u32, value: FEAT_PLM_OPEN },
];

/// GA10x host table: `SS0`, `SS1` full-rate overrides.
pub const GA10X_HOST: [RegWrite; 2] = [
    RegWrite { addr: NV_FUSE_SM_SPEED_SELECT_0 as u32, value: SS0_FULL_RATE },
    RegWrite { addr: NV_FUSE_SM_SPEED_SELECT_1 as u32, value: SS1_FULL_RATE },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnlockError {
    /// Destination buffer is smaller than [`PAYLOAD_SIZE`].
    ImageTooSmall,
    /// More writes than the payload has slots (per launch).
    TooManyWrites,
    /// A payload word or slot lies outside the image.
    OutOfRange,
    /// Fuse version has no matching booter signature slot.
    NoSignatureSlot,
    /// Booter image geometry does not match the pinned GA102 `610.43.03` booter.
    BooterGeometry,
}

/// Booter image geometry the `ga102-v67` payload offsets are pinned to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BooterGeometry {
    /// Unpacked booter image length (booter blob `data_size` / `HsUcode::image_len`).
    pub image_len: u32,
    /// Number of signature slots in the booter (`HsUcode::sig_count`).
    pub sig_count: u32,
    /// Bytes per signature slot (`HsUcode::sig_size`).
    pub sig_size: u32,
    /// Where the booter loads its signature inside the image (`HsUcode::sig_base_img`).
    pub patch_loc: u32,
    /// `HsUcode::ucode_id`.
    pub ucode_id: u32,
}

/// GA102 `610.43.03` `booter_load` geometry that [`V67_WORDS`] targets.
pub const GA102_610_GEOMETRY: BooterGeometry = BooterGeometry {
    image_len: 60416,
    sig_count: 2,
    sig_size: 384,
    patch_loc: 35344,
    ucode_id: 3,
};

impl BooterGeometry {
    /// Fail closed unless the staged booter is the pinned GA102 `610.43.03` image.
    pub fn check_pinned(&self) -> Result<(), UnlockError> {
        if *self == GA102_610_GEOMETRY {
            Ok(())
        } else {
            Err(UnlockError::BooterGeometry)
        }
    }
}

/// `gpu_unlock_fuse_version`: 1-based `fls` of the low 16 bits (`0` stays `0`).
pub const fn fuse_version(raw: u32) -> u32 {
    let v = raw & 0xFFFF;
    if v == 0 {
        0
    } else {
        32 - v.leading_zeros()
    }
}

/// Signature slot the booter selects for a fuse version: `num_sigs - 1 - fuse_ver`.
pub fn signature_index(num_sigs: u32, fuse_ver: u32) -> Result<u32, UnlockError> {
    if num_sigs == 0 || fuse_ver >= num_sigs {
        return Err(UnlockError::NoSignatureSlot);
    }
    Ok(num_sigs - 1 - fuse_ver)
}

/// Number of payload launches needed for `writes` entries.
pub const fn launch_count(writes: usize) -> usize {
    if writes == 0 {
        0
    } else {
        writes.div_ceil(SLOTS)
    }
}

/// Fill one launch's six slots from `writes`, repeating the chunk's last entry.
///
/// Returns `false` when `launch` is past the end of `writes`.
pub fn pad_batch(writes: &[RegWrite], launch: usize, out: &mut [RegWrite; SLOTS]) -> bool {
    let start = launch * SLOTS;
    if start >= writes.len() {
        return false;
    }
    let chunk = &writes[start..writes.len().min(start + SLOTS)];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = chunk[i.min(chunk.len() - 1)];
    }
    true
}

#[inline]
fn put32(image: &mut [u8], off: u32, value: u32) -> Result<(), UnlockError> {
    let s = image
        .get_mut(off as usize..off as usize + 4)
        .ok_or(UnlockError::OutOfRange)?;
    s.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

/// Build one `ga102-v67` payload image for up to [`SLOTS`] register writes.
///
/// `image` must be at least [`PAYLOAD_SIZE`] bytes; only the first [`PAYLOAD_SIZE`]
/// bytes are written.
pub fn build_payload(image: &mut [u8], writes: &[RegWrite]) -> Result<(), UnlockError> {
    if image.len() < PAYLOAD_SIZE {
        return Err(UnlockError::ImageTooSmall);
    }
    if writes.len() > SLOTS {
        return Err(UnlockError::TooManyWrites);
    }
    let img = &mut image[..PAYLOAD_SIZE];
    for dword in img.as_chunks_mut::<4>().0 {
        *dword = PAYLOAD_FILL.to_le_bytes();
    }
    for &(off, value) in V67_WORDS.iter() {
        put32(img, off, value)?;
    }
    for (slot, w) in writes.iter().enumerate() {
        let (value_off, addr_off) = V67_SLOTS[slot];
        put32(img, value_off, w.value)?;
        put32(img, addr_off, w.addr)?;
    }
    Ok(())
}

/// `GU_PAYLOAD_HALT_RESET_PLM` completion: the engine halted and `RESET_PLM` low byte
/// reads `0xff`.
#[inline]
pub const fn payload_completed(halted: bool, reset_plm: u32) -> bool {
    halted && (reset_plm & 0xFF) == 0xFF
}

// ## Device transaction
//
// [`unlock_ga102`] runs the whole sequence against a cold card: FWSEC-FRTS carves
// WPR2, one `booter_load` Heavy-Secure launch per write batch performs the two
// privileged writes, then the host writes `SS0`/`SS1` and verifies the readback.
// The published signature descriptor always points back at the stock GSP signature
// before returning, including on error paths.

use core::fmt::Write;
use core::sync::atomic::{fence, Ordering};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;
use chaos_pci::pci::{Ecam, PciAddr};

use crate::gpu::{NV_PFB_PRI_MMU_WPR2_ADDR_HI, NV_PFB_PRI_MMU_WPR2_ADDR_LO};
use crate::gsp::StagedFirmware;
use crate::gsp_abi::GspFwWprMeta;
use crate::speed_select::{self, SpeedSelectStatus};
use crate::vbios_sec2::{self, BooterUcode, Ga102FbLayout, Sec2BootError};

/// Failure of the device-side Tensor-Core unlock transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnlockFailure {
    Sec2(Sec2BootError),
    Payload(UnlockError),
    /// One launch did not reach the `GU_PAYLOAD_HALT_RESET_PLM` completion state.
    NotCompleted {
        launch: usize,
        reset_plm: u32,
        mbox0: u32,
        mbox1: u32,
    },
    /// A privileged write did not read back as written.
    Readback {
        launch: usize,
        addr: u32,
        want: u32,
        got: u32,
    },
    /// `WPR2_ADDR_LO/HI` did not return to the FRTS carve.
    FrtsRestore {
        want_lo: u32,
        want_hi: u32,
        got_lo: u32,
        got_hi: u32,
    },
    /// The host `SS0`/`SS1` write did not leave the card at full rate.
    SpeedSelect(SpeedSelectStatus),
}

impl From<Sec2BootError> for UnlockFailure {
    fn from(e: Sec2BootError) -> Self {
        UnlockFailure::Sec2(e)
    }
}

/// Republish the `GspFwWprMeta` signature descriptor on the SEC2 booter mailbox.
#[allow(clippy::too_many_arguments)]
fn write_meta(
    layout: &Ga102FbLayout,
    meta_buf: &mut DmaBuf,
    fw: &StagedFirmware<'_>,
    radix3_root: u64,
    boot_phys: u64,
    boot_len: u64,
    sig_phys: u64,
    sig_len: u64,
) -> Result<(), Sec2BootError> {
    let mut raw = [0u8; 256];
    layout.fill_wpr_meta(
        &mut raw,
        radix3_root,
        boot_phys,
        boot_len,
        fw.bootloader.code_offset,
        sig_phys,
        sig_len,
    )?;
    meta_buf.as_mut_slice()[..256].copy_from_slice(&raw);
    let wpr = unsafe { meta_buf.as_mut::<GspFwWprMeta>() }.ok_or(Sec2BootError::BadLayout)?;
    wpr.bootloader_data_offset = fw.bootloader.data_offset;
    wpr.bootloader_manifest_offset = fw.bootloader.manifest_offset;
    fence(Ordering::Release);
    Ok(())
}

/// Put `WPR2_ADDR_LO/HI` back to the FRTS carve and verify the readback.
fn restore_frts(bar0: &MmioRegion, lo: u32, hi: u32) -> Result<(), UnlockFailure> {
    bar0.write32(NV_PFB_PRI_MMU_WPR2_ADDR_LO, lo);
    bar0.write32(NV_PFB_PRI_MMU_WPR2_ADDR_HI, hi);
    let got_lo = bar0.read32(NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    let got_hi = bar0.read32(NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    if got_lo == lo && got_hi == hi {
        Ok(())
    } else {
        Err(UnlockFailure::FrtsRestore {
            want_lo: lo,
            want_hi: hi,
            got_lo,
            got_hi,
        })
    }
}

/// Verify every slot of one launch's write batch reads back as written.
fn check_readback(
    batch: &[RegWrite; SLOTS],
    launch: usize,
    bar0: &MmioRegion,
) -> Result<(), UnlockFailure> {
    for w in batch.iter() {
        let got = bar0.read32(w.addr as usize);
        if got != w.value {
            return Err(UnlockFailure::Readback {
                launch,
                addr: w.addr,
                want: w.value,
                got,
            });
        }
    }
    Ok(())
}

/// Open `WPR_CFG_PLM`/`FEAT_PLM` from the SEC2 `booter_load` signature image.
///
/// Fails closed unless the staged booter is the pinned GA102 `610.43.03` image, so a
/// payload is never driven into a booter whose DMEM layout it was not built for.
pub fn unlock_ga102(
    ecam: &Ecam,
    pci_addr: PciAddr,
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    fw: &StagedFirmware<'_>,
    log_sink: &mut impl Write,
) -> Result<(), UnlockFailure> {
    // 1. VBIOS FWSEC-FRTS descriptor and the staged `booter_load`.
    let vbios_dma: Option<DmaBuf> = if fw.vbios_override.is_none() {
        let mut buf = dma
            .alloc_zeroed(vbios_sec2::VBIOS_MAX_BYTES, PAGE_SIZE)
            .map_err(|_| UnlockFailure::Sec2(Sec2BootError::DmaOutOfMemory))?;
        vbios_sec2::read_vbios_prom(ecam, pci_addr, bar0, buf.as_mut_slice());
        Some(buf)
    } else {
        None
    };
    let rom: &[u8] = fw
        .vbios_override
        .unwrap_or_else(|| vbios_dma.as_ref().expect("vbios buffer").as_slice());
    let fwsec_loc = vbios_sec2::find_fwsec_v3(rom)?;
    let fwsec = vbios_sec2::parse_fwsec_v3(rom, &fwsec_loc)?;
    let booter: BooterUcode = vbios_sec2::parse_booter(fw.booter_load)?;
    BooterGeometry {
        image_len: booter.ucode.image_len,
        sig_count: booter.ucode.sig_count,
        sig_size: booter.ucode.sig_size,
        patch_loc: booter.ucode.sig_base_img,
        ucode_id: booter.ucode.ucode_id,
    }
    .check_pinned()
    .map_err(UnlockFailure::Payload)?;

    // 2. Same WPR2 layout the normal GSP boot computes for this card.
    let fb_size = crate::gpu::read_usable_vram_bytes(bar0).unwrap_or(fw.fb_size_bytes);
    let vga_reg = bar0.read32(vbios_sec2::NV_PDISP_VGA_WORKSPACE_BASE);
    let mut layout = Ga102FbLayout::compute((fb_size >> 20) as u32, vga_reg)?;
    layout.place_wpr2(fw.bootloader.image.len() as u64, fw.gsp_elf_image.len() as u64)?;

    // 3. Stage the ELF radix, stock signature, bootloader and the payload frame.
    let elf_buf = dma
        .alloc_copy(fw.gsp_elf_image, PAGE_SIZE)
        .map_err(|_| UnlockFailure::Sec2(Sec2BootError::DmaOutOfMemory))?;
    let sig_len_aligned = (fw.gsp_signature.len() + 255) & !255;
    let mut sig_buf = dma
        .alloc_zeroed(sig_len_aligned.max(256), PAGE_SIZE)
        .map_err(|_| UnlockFailure::Sec2(Sec2BootError::DmaOutOfMemory))?;
    sig_buf.as_mut_slice()[..fw.gsp_signature.len()].copy_from_slice(fw.gsp_signature);
    let boot_buf = dma
        .alloc_copy(fw.bootloader.image, PAGE_SIZE)
        .map_err(|_| UnlockFailure::Sec2(Sec2BootError::DmaOutOfMemory))?;
    let radix3_root = dma
        .build_radix3(elf_buf.phys(), elf_buf.len())
        .map_err(|_| UnlockFailure::Sec2(Sec2BootError::DmaOutOfMemory))?;
    let mut meta_buf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| UnlockFailure::Sec2(Sec2BootError::DmaOutOfMemory))?;
    let mut payload_buf = dma
        .alloc_zeroed(PAYLOAD_SIZE, PAGE_SIZE)
        .map_err(|_| UnlockFailure::Sec2(Sec2BootError::DmaOutOfMemory))?;

    // 4. FWSEC-FRTS carves WPR2; remember the carve for later launches.
    vbios_sec2::run_fwsec_frts(bar0, dma, rom, &fwsec, &layout)?;
    let frts_lo = bar0.read32(NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    let frts_hi = bar0.read32(NV_PFB_PRI_MMU_WPR2_ADDR_HI);

    // 5. Publish the payload frame as the booter's "signature".
    write_meta(
        &layout,
        &mut meta_buf,
        fw,
        radix3_root,
        boot_buf.phys(),
        boot_buf.len() as u64,
        payload_buf.phys(),
        PAYLOAD_SIZE as u64,
    )?;

    // 6. One launch per write batch.
    let launches = launch_count(GA10X_PRIVILEGED.len());
    let launch_result = (|| -> Result<(), UnlockFailure> {
        for launch in 0..launches {
            let mut batch = [GA10X_PRIVILEGED[0]; SLOTS];
            pad_batch(&GA10X_PRIVILEGED, launch, &mut batch);
            build_payload(payload_buf.as_mut_slice(), &batch).map_err(UnlockFailure::Payload)?;
            fence(Ordering::SeqCst);
            if launch > 0 {
                restore_frts(bar0, frts_lo, frts_hi)?;
            }
            let (m0, m1) =
                vbios_sec2::launch_sec2_booter(bar0, dma, fw.booter_load, &booter, meta_buf.phys())?;
            let reset_plm = bar0.read32(NV_SEC2_RESET_PLM);
            let _ = writeln!(
                log_sink,
                "[unlock] launch {}/{} mbox0={:#x} mbox1={:#x} reset_plm={:#x}",
                launch + 1,
                launches,
                m0,
                m1,
                reset_plm
            );
            if !payload_completed(true, reset_plm) {
                return Err(UnlockFailure::NotCompleted {
                    launch,
                    reset_plm,
                    mbox0: m0,
                    mbox1: m1,
                });
            }
            check_readback(&batch, launch, bar0)?;
        }
        Ok(())
    })();

    // 7. Always republish the stock GSP signature and the FRTS carve, even on error.
    let meta_restore = write_meta(
        &layout,
        &mut meta_buf,
        fw,
        radix3_root,
        boot_buf.phys(),
        boot_buf.len() as u64,
        sig_buf.phys(),
        sig_buf.len() as u64,
    );
    let frts_restore = restore_frts(bar0, frts_lo, frts_hi);
    launch_result?;
    meta_restore?;
    frts_restore?;

    // 8. Host `SS0`/`SS1` override, then verify the card runs at full rate.
    match speed_select::try_unlock(bar0) {
        SpeedSelectStatus::Unlocked | SpeedSelectStatus::AlreadyFullRate => Ok(()),
        other => Err(UnlockFailure::SpeedSelect(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    #[test]
    fn v67_tables_are_inside_the_image() {
        for &(off, _) in V67_WORDS.iter() {
            assert!((off as usize) + 4 <= PAYLOAD_SIZE);
            assert_eq!(off % 4, 0);
        }
        for &(v, a) in V67_SLOTS.iter() {
            assert!((v as usize) + 4 <= PAYLOAD_SIZE && (a as usize) + 4 <= PAYLOAD_SIZE);
            assert_eq!((v % 4, a % 4), (0, 0));
        }
    }

    /// Byte-exact against the upstream C `gu_payload_build(&payload, img,
    /// ga10x_priviledged_batch_padded_to_6)` (same FNV-1a 64 of the `0xfa00` image).
    #[test]
    fn payload_matches_upstream_c_image() {
        let mut img = [0u8; PAYLOAD_SIZE];
        let mut batch = [GA10X_PRIVILEGED[0]; SLOTS];
        assert!(pad_batch(&GA10X_PRIVILEGED, 0, &mut batch));
        build_payload(&mut img, &batch).unwrap();
        assert_eq!(fnv1a64(&img), 0x2CE2_2352_8E8A_04F6);
    }

    #[test]
    fn payload_slots_carry_value_then_address() {
        let mut img = [0u8; PAYLOAD_SIZE];
        let mut batch = [GA10X_PRIVILEGED[0]; SLOTS];
        assert!(pad_batch(&GA10X_PRIVILEGED, 0, &mut batch));
        build_payload(&mut img, &batch).unwrap();
        let read = |off: u32| {
            u32::from_le_bytes(img[off as usize..off as usize + 4].try_into().unwrap())
        };
        assert_eq!(read(V67_SLOTS[0].0), WPR_CFG_PLM_OPEN);
        assert_eq!(read(V67_SLOTS[0].1), NV_WPR_CFG_PLM as u32);
        for slot in 1..SLOTS {
            assert_eq!(read(V67_SLOTS[slot].0), FEAT_PLM_OPEN);
            assert_eq!(read(V67_SLOTS[slot].1), NV_FEAT_PLM as u32);
        }
    }

    #[test]
    fn payload_rejects_bad_inputs() {
        let mut small = [0u8; PAYLOAD_SIZE - 4];
        assert_eq!(
            build_payload(&mut small, &[]),
            Err(UnlockError::ImageTooSmall)
        );
        let mut img = [0u8; PAYLOAD_SIZE];
        assert_eq!(
            build_payload(&mut img, &[GA10X_PRIVILEGED[0]; SLOTS + 1]),
            Err(UnlockError::TooManyWrites)
        );
    }

    #[test]
    fn payload_fill_word_is_uniform() {
        let mut img = [0xFFu8; PAYLOAD_SIZE + 16];
        build_payload(&mut img, &[]).unwrap();
        assert_eq!(img[PAYLOAD_SIZE], 0xFF, "bytes past PAYLOAD_SIZE stay untouched");
        assert_eq!(
            u32::from_le_bytes(img[4..8].try_into().unwrap()),
            PAYLOAD_FILL
        );
    }

    #[test]
    fn fuse_version_is_fls_of_low_half() {
        assert_eq!(fuse_version(0), 0);
        assert_eq!(fuse_version(1), 1);
        assert_eq!(fuse_version(2), 2);
        assert_eq!(fuse_version(3), 2);
        assert_eq!(fuse_version(4), 3);
        assert_eq!(fuse_version(0x8000), 16);
        assert_eq!(fuse_version(0x0001_0001), 1);
    }

    #[test]
    fn signature_index_matches_booter_slot_order() {
        assert_eq!(signature_index(2, 0), Ok(1));
        assert_eq!(signature_index(2, 1), Ok(0));
        assert_eq!(signature_index(2, 2), Err(UnlockError::NoSignatureSlot));
        assert_eq!(signature_index(0, 0), Err(UnlockError::NoSignatureSlot));
    }

    #[test]
    fn batching_pads_with_the_last_entry_of_the_chunk() {
        assert_eq!(launch_count(0), 0);
        assert_eq!(launch_count(1), 1);
        assert_eq!(launch_count(6), 1);
        assert_eq!(launch_count(7), 2);

        let mut out = [GA10X_PRIVILEGED[0]; SLOTS];
        assert!(pad_batch(&GA10X_PRIVILEGED, 0, &mut out));
        assert_eq!(out[0], GA10X_PRIVILEGED[0]);
        for slot in out.iter().skip(1) {
            assert_eq!(*slot, GA10X_PRIVILEGED[1]);
        }
        assert!(!pad_batch(&GA10X_PRIVILEGED, 1, &mut out));

        let seven = [GA10X_PRIVILEGED[0]; 7];
        assert!(pad_batch(&seven, 1, &mut out));
        assert_eq!(out[0], GA10X_PRIVILEGED[0]);
        assert_eq!(out[5], GA10X_PRIVILEGED[0]);
    }

    #[test]
    fn host_table_targets_the_speed_select_overrides() {
        assert_eq!(GA10X_HOST[0].addr as usize, NV_FUSE_SM_SPEED_SELECT_0);
        assert_eq!(GA10X_HOST[1].addr as usize, NV_FUSE_SM_SPEED_SELECT_1);
        assert_eq!(GA10X_HOST[0].value, SS0_FULL_RATE);
        assert_eq!(GA10X_HOST[1].value, SS1_FULL_RATE);
    }

    #[test]
    fn pinned_booter_geometry_is_exact() {
        assert_eq!(GA102_610_GEOMETRY.check_pinned(), Ok(()));
        let mut other = GA102_610_GEOMETRY;
        other.image_len += 4;
        assert_eq!(other.check_pinned(), Err(UnlockError::BooterGeometry));
    }

    #[test]
    fn completion_requires_halt_and_reset_plm_ff() {
        assert!(payload_completed(true, 0x0000_00FF));
        assert!(payload_completed(true, 0xABCD_00FF));
        assert!(!payload_completed(true, 0x0000_00FE));
        assert!(!payload_completed(false, 0x0000_00FF));
    }
}
