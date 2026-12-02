//! Clean-room Intel Battlemage (Xe2-HPG) GuC WOPCM, DMA upload, and CTB ring scaffold.
//!
//! Register offsets follow Intel's MIT-licensed Linux `drm/xe` `xe_guc_regs.h`.

use core::fmt::Write;

use chaos_dma::{DmaAllocator, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::firmware::UcCssView;
use crate::forcewake::{self, ForcewakeDomain, ForcewakeError};

/// GuC operational status register (`GUC_STATUS`).
pub const GUC_STATUS: usize = 0x0000_C000;
/// GuC WOPCM size configuration (`GUC_WOPCM_SIZE`).
pub const GUC_WOPCM_SIZE: usize = 0x0000_C050;
/// GuC shim control (`GUC_SHIM_CONTROL`).
pub const GUC_SHIM_CONTROL: usize = 0x0000_C064;
/// RSA signature scratch registers (`UOS_RSA_SCRATCH_0`, 64 dwords = 256 bytes).
pub const UOS_RSA_SCRATCH_0: usize = 0x0000_C200;
/// GuC DMA source physical address low/high (`DMA_ADDR_0_LOW` / `DMA_ADDR_0_HIGH`).
pub const DMA_ADDR_0_LOW: usize = 0x0000_C300;
pub const DMA_ADDR_0_HIGH: usize = 0x0000_C304;
/// GuC DMA destination WOPCM offset low/high (`DMA_ADDR_1_LOW` / `DMA_ADDR_1_HIGH`).
pub const DMA_ADDR_1_LOW: usize = 0x0000_C308;
pub const DMA_ADDR_1_HIGH: usize = 0x0000_C30C;
/// GuC DMA transfer byte count (`DMA_COPY_SIZE`).
pub const DMA_COPY_SIZE: usize = 0x0000_C310;
/// GuC DMA control/start register (`DMA_CTRL`).
pub const DMA_CTRL: usize = 0x0000_C314;
/// GuC WOPCM base offset (`DMA_GUC_WOPCM_OFFSET`).
pub const DMA_GUC_WOPCM_OFFSET: usize = 0x0000_C340;

/// `GUC_STATUS` microkernel status value indicating GuC reached READY.
pub const GS_UKERNEL_READY: u8 = 0x0F;
/// `DMA_CTRL` start + UOS microkernel DMA transfer bits.
const DMA_CTRL_START: u32 = 1 << 0;
const DMA_CTRL_UOS_COPY: u32 = (1 << 16) | DMA_CTRL_START;
/// Default 2 MiB WOPCM partition for GuC on discrete Xe2-HPG.
const DEFAULT_GUC_WOPCM_SIZE: u32 = 2 * 1024 * 1024;
const DEFAULT_GUC_WOPCM_OFFSET: u32 = 0x0008_0000;

/// Decoded snapshot of `GUC_STATUS` (`0xC000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GucDiagnostics {
    pub raw_status: u32,
    pub bootrom_status: u8,
    pub ukernel_status: u8,
    pub mia_core_state: u8,
    pub authenticated: bool,
    pub wopcm_size_reg: u32,
    pub wopcm_offset_reg: u32,
}

impl GucDiagnostics {
    pub fn decode(raw_status: u32, wopcm_size_reg: u32, wopcm_offset_reg: u32) -> Self {
        Self {
            raw_status,
            bootrom_status: ((raw_status >> 1) & 0x7F) as u8,
            ukernel_status: ((raw_status >> 12) & 0x0F) as u8,
            mia_core_state: ((raw_status >> 16) & 0x07) as u8,
            authenticated: (raw_status & (1 << 30)) != 0,
            wopcm_size_reg,
            wopcm_offset_reg,
        }
    }

    pub fn is_ready(&self) -> bool {
        self.ukernel_status == GS_UKERNEL_READY
    }
}

/// GuC Command Transport Buffer (CTB) descriptor header (`guc_ct_buffer_desc`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct CtbDesc {
    pub head: u32,
    pub tail: u32,
    pub status: u32,
    pub _reserved: [u32; 13],
}

impl CtbDesc {
    pub const ZERO: Self = Self {
        head: 0,
        tail: 0,
        status: 0,
        _reserved: [0; 13],
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GucBootError {
    Forcewake(ForcewakeError),
    Dma(DmaError),
    DmaTimeout,
    ReadyTimeout(GucDiagnostics),
}

/// Active Battlemage GuC session after firmware upload and authentication.
#[derive(Debug, Clone, Copy)]
pub struct GucSession {
    pub fw_dma_phys: u64,
    pub fw_bytes: usize,
    pub ctb_h2g_phys: u64,
    pub ctb_g2h_phys: u64,
    pub vram_bytes: u64,
    pub status: GucDiagnostics,
}

/// Read raw GuC status and WOPCM registers (caller holds GT Forcewake).
fn read_diagnostics_raw(bar0: &MmioRegion) -> GucDiagnostics {
    let raw_status = bar0.read32(GUC_STATUS);
    let wopcm_size = bar0.read32(GUC_WOPCM_SIZE);
    let wopcm_offset = bar0.read32(DMA_GUC_WOPCM_OFFSET);
    GucDiagnostics::decode(raw_status, wopcm_size, wopcm_offset)
}

/// Read non-destructive GuC status and WOPCM diagnostics from BAR0.
/// Acquires GT Forcewake temporarily so GT registers do not read back as zero.
pub fn read_diagnostics(bar0: &MmioRegion) -> GucDiagnostics {
    let fw_ok = forcewake::acquire(bar0, ForcewakeDomain::Gt, 100_000).is_ok();
    let diag = read_diagnostics_raw(bar0);
    if fw_ok {
        let _ = forcewake::release(bar0, ForcewakeDomain::Gt, 100_000);
    }
    diag
}

/// Bring up Intel Battlemage GuC using a locally staged CSS firmware image.
pub fn boot_guc(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    fw: &UcCssView<'_>,
    vram_bytes: u64,
    log: &mut impl Write,
    max_polls: u32,
) -> Result<GucSession, GucBootError> {
    forcewake::acquire(bar0, ForcewakeDomain::Gt, 100_000).map_err(GucBootError::Forcewake)?;

    let _ = writeln!(
        log,
        "[guc]  staging bmg GuC v{}.{}.{} ({} bytes ucode, {} bytes RSA sig)",
        fw.sw_major,
        fw.sw_minor,
        fw.sw_patch,
        fw.ucode_size,
        fw.rsa_bytes
    );

    let fw_buf = dma
        .alloc_copy(fw.raw, PAGE_SIZE)
        .map_err(GucBootError::Dma)?;
    let ctb_h2g = dma.alloc_zeroed(PAGE_SIZE * 2, PAGE_SIZE).map_err(GucBootError::Dma)?;
    let ctb_g2h = dma.alloc_zeroed(PAGE_SIZE * 2, PAGE_SIZE).map_err(GucBootError::Dma)?;

    // Upload RSA signature (up to 64 dwords = 256 bytes) to UOS_RSA_SCRATCH.
    let sig = fw.rsa_signature();
    for (idx, chunk) in sig.chunks_exact(4).take(64).enumerate() {
        let word = u32::from_le_bytes(chunk.try_into().unwrap());
        bar0.write32(UOS_RSA_SCRATCH_0 + idx * 4, word);
    }

    // Program WOPCM partition if unlocked (zero).
    if (bar0.read32(GUC_WOPCM_SIZE) & 1) == 0 {
        bar0.write32(GUC_WOPCM_SIZE, DEFAULT_GUC_WOPCM_SIZE | 1);
    }
    if (bar0.read32(DMA_GUC_WOPCM_OFFSET) & 1) == 0 {
        bar0.write32(DMA_GUC_WOPCM_OFFSET, DEFAULT_GUC_WOPCM_OFFSET | 1);
    }

    // Trigger GuC DMA transfer of the firmware image into WOPCM.
    bar0.write32(DMA_ADDR_0_LOW, fw_buf.phys as u32);
    bar0.write32(DMA_ADDR_0_HIGH, (fw_buf.phys >> 32) as u32);
    bar0.write32(DMA_ADDR_1_LOW, 0);
    bar0.write32(DMA_ADDR_1_HIGH, 0);
    bar0.write32(DMA_COPY_SIZE, fw.raw.len() as u32);
    bar0.write32(DMA_CTRL, DMA_CTRL_UOS_COPY);

    let mut dma_done = false;
    for _ in 0..max_polls {
        if (bar0.read32(DMA_CTRL) & DMA_CTRL_START) == 0 {
            dma_done = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !dma_done {
        let _ = forcewake::release(bar0, ForcewakeDomain::Gt, 10_000);
        return Err(GucBootError::DmaTimeout);
    }

    let mut last_diag = read_diagnostics_raw(bar0);
    for _ in 0..max_polls {
        last_diag = read_diagnostics_raw(bar0);
        if last_diag.is_ready() {
            let _ = writeln!(
                log,
                "[guc]  GuC READY (status={:#010x}, auth={}, ctb_h2g={:#018x}, ctb_g2h={:#018x})",
                last_diag.raw_status, last_diag.authenticated, ctb_h2g.phys, ctb_g2h.phys
            );
            return Ok(GucSession {
                fw_dma_phys: fw_buf.phys,
                fw_bytes: fw.raw.len(),
                ctb_h2g_phys: ctb_h2g.phys,
                ctb_g2h_phys: ctb_g2h.phys,
                vram_bytes,
                status: last_diag,
            });
        }
        core::hint::spin_loop();
    }

    let _ = forcewake::release(bar0, ForcewakeDomain::Gt, 10_000);
    Err(GucBootError::ReadyTimeout(last_diag))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_guc_status_ready_and_ctb_layout() {
        assert_eq!(core::mem::size_of::<CtbDesc>(), 64);
        assert_eq!(core::mem::align_of::<CtbDesc>(), 64);

        // ukernel=0xF (READY), bootrom=0x58, auth=1
        let raw = (1u32 << 30) | (0x0Fu32 << 12) | (0x58u32 << 1);
        let d = GucDiagnostics::decode(raw, DEFAULT_GUC_WOPCM_SIZE | 1, DEFAULT_GUC_WOPCM_OFFSET | 1);
        assert!(d.is_ready());
        assert!(d.authenticated);
        assert_eq!(d.bootrom_status, 0x58);
        assert_eq!(d.ukernel_status, GS_UKERNEL_READY);
    }
}
