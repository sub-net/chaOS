//! Clean-room Intel Battlemage (Xe2-HPG) Logical Ring Context (LRC) and ring buffer builder.
//!
//! Constructs Xe2-HPG LRCs with Indirect Ring State (`CTX_CTRL_INDIRECT_RING_STATE_ENABLE`)
//! for BCS0 (Blitter/Copy) and CCS (Compute) engines.
//!
//! Context image dword indices and register offsets follow Intel's MIT-licensed Linux `drm/xe`
//! headers (`regs/xe_lrc_layout.h`, `xe_lrc.c`, `instructions/xe_mi_commands.h`).

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::ggtt::{GgttAllocator, GgttError, PAT_IDX_SYSMEM_UC_COH1, clflush_range};
use crate::guc::{
    BLT_RING_BASE, EngineTopology, GUC_BLITTER_CLASS, GUC_COMPUTE_CLASS, STOP_RING,
    masked_bit_enable,
};

/// Ring buffer size (4 KiB = 1024 dwords).
pub const LRC_RING_BYTES: usize = PAGE_SIZE;
/// Per-Process Hardware Status Page size (4 KiB).
pub const LRC_PPHWSP_BYTES: usize = PAGE_SIZE;
/// Indirect Ring State page size (4 KiB, required on Xe2 / `has_indirect_ring_state = 1`).
pub const LRC_INDIRECT_RING_BYTES: usize = PAGE_SIZE;

/// LRC context descriptor bits (`xe_lrc.c`).
pub const LRC_VALID: u64 = 1 << 0;
pub const LRC_ADDRESSING_MODE_SHIFT: u32 = 3;
pub const LRC_LEGACY_64B_CONTEXT: u64 = 3;
/// PPGTT mode indicator bit (`LRC_PRIVILEGE` in `xe_lrc.c`).
pub const LRC_PRIVILEGE: u64 = 1 << 8;

/// `CTX_CONTEXT_CONTROL` (`CTXT_SR_CTL`) masked bits (`xe_engine_regs.h`).
pub const CTX_CTRL_ENGINE_CTX_RESTORE_INHIBIT: u32 = 1 << 0;
pub const CTX_CTRL_INHIBIT_SYN_CTX_SWITCH: u32 = 1 << 3;
pub const CTX_CTRL_INDIRECT_RING_STATE_ENABLE: u32 = 1 << 4;

/// `RING_CTL` valid bit (`RING_CTL_SIZE(4096) | RING_VALID`).
pub const RING_VALID: u32 = 1 << 0;

/// MI commands used inside the LRC register state image.
pub const MI_NOOP: u32 = 0x0000_0000;
pub const MI_ARB_ON_OFF_ENABLE: u32 = (0x08 << 23) | 1;
pub const MI_BATCH_BUFFER_END: u32 = 0x0A << 23;
pub const MI_LOAD_REGISTER_IMM: u32 = 0x22 << 23;
pub const MI_LRI_LRM_CS_MMIO: u32 = 1 << 19;
pub const MI_LRI_FORCE_POSTED: u32 = 1 << 12;

/// Dword indices inside the HWCTX page (`+0x1000` in LRC, `regs/xe_lrc_layout.h`).
pub const CTX_CONTEXT_CONTROL: usize = 0x02 + 1;
pub const CTX_RING_HEAD: usize = 0x04 + 1;
pub const CTX_RING_TAIL: usize = 0x06 + 1;
pub const CTX_RING_START: usize = 0x08 + 1;
pub const CTX_RING_CTL: usize = 0x0A + 1;
pub const CTX_TIMESTAMP: usize = 0x22 + 1;
pub const CTX_INDIRECT_RING_STATE: usize = 0x26 + 1;
pub const CTX_ASID: usize = 0x2E + 1;
pub const CTX_PDP0_UDW: usize = 0x30 + 1;
pub const CTX_PDP0_LDW: usize = 0x32 + 1;
pub const CTX_RING_MI_MODE_VAL: usize = 0x70 + 1;

/// Dword indices inside the Indirect Ring State page (`regs/xe_lrc_layout.h`).
pub const INDIRECT_CTX_RING_HEAD: usize = 0x02 + 1;
pub const INDIRECT_CTX_RING_TAIL: usize = 0x04 + 1;
pub const INDIRECT_CTX_RING_START: usize = 0x06 + 1;
pub const INDIRECT_CTX_RING_START_UDW: usize = 0x08 + 1;
pub const INDIRECT_CTX_RING_CTL: usize = 0x0A + 1;

#[inline]
const fn mi_lri_header(num_regs: u32, posted: bool) -> u32 {
    let len_field = 2 * num_regs + 1 - 2;
    let mut h = MI_LOAD_REGISTER_IMM | MI_LRI_LRM_CS_MMIO | len_field;
    if posted {
        h |= MI_LRI_FORCE_POSTED;
    }
    h
}

/// Target hardware engine for an Xe2 LRC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    /// Blitter / Copy engine `BCS0` (`GUC_BLITTER_CLASS = 3`, MMIO base `0x22000`).
    Bcs0,
    /// Compute engine `CCS<instance>` (`GUC_COMPUTE_CLASS = 4`, MMIO base `0x1A000 + ...`).
    Ccs(u8),
}

impl EngineKind {
    pub const fn guc_class(self) -> u8 {
        match self {
            Self::Bcs0 => GUC_BLITTER_CLASS,
            Self::Ccs(_) => GUC_COMPUTE_CLASS,
        }
    }

    pub const fn instance(self) -> u8 {
        match self {
            Self::Bcs0 => 0,
            Self::Ccs(i) => i,
        }
    }

    pub const fn mmio_base(self) -> usize {
        match self {
            Self::Bcs0 => BLT_RING_BASE,
            Self::Ccs(i) => EngineTopology::ccs_mmio_base(i),
        }
    }

    /// Total Xe2 LRC size in bytes (PPHWSP + HWCTX state + Indirect Ring State page).
    pub const fn lrc_total_bytes(self) -> usize {
        match self {
            Self::Bcs0 => (2 + 1) * PAGE_SIZE,    // 12 KiB
            Self::Ccs(_) => (3 + 1) * PAGE_SIZE,  // 16 KiB
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LrcError {
    Dma(DmaError),
    Ggtt(GgttError),
    RingFull,
}

/// Bare-metal Xe2 Logical Ring Context + GGTT-mapped ring buffer + engine HWSP.
pub struct Xe2Lrc {
    pub engine: EngineKind,
    pub guc_id: u16,
    _hwsp_buf: DmaBuf,
    ring_buf: DmaBuf,
    lrc_buf: DmaBuf,
    hwsp_ggtt: u64,
    ring_ggtt: u64,
    lrc_ggtt: u64,
    indirect_ring_off: usize,
    ring_tail_bytes: u32,
    last_sync_tail: u32,
    pub registered: bool,
    pub sched_enabled: bool,
}

impl Xe2Lrc {
    /// Allocate and initialize an Xe2 LRC, 4 KiB ring buffer, and 4 KiB engine HWSP in
    /// coherent system memory mapped into GGTT (`PAT_IDX_SYSMEM_UC_COH1`).
    pub fn create(
        bar0: &MmioRegion,
        dma: &mut DmaAllocator,
        ggtt: &mut GgttAllocator,
        engine: EngineKind,
        guc_id: u16,
        pdp4_desc: u64,
        asid: u32,
    ) -> Result<Self, LrcError> {
        let lrc_bytes = engine.lrc_total_bytes();
        let hwsp_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(LrcError::Dma)?;
        let ring_buf = dma
            .alloc_zeroed(LRC_RING_BYTES, PAGE_SIZE)
            .map_err(LrcError::Dma)?;
        let mut lrc_buf = dma
            .alloc_zeroed(lrc_bytes, PAGE_SIZE)
            .map_err(LrcError::Dma)?;

        let hwsp_ggtt = ggtt
            .map_sysmem(bar0, hwsp_buf.phys(), hwsp_buf.len(), PAT_IDX_SYSMEM_UC_COH1)
            .map_err(LrcError::Ggtt)?;
        let ring_ggtt = ggtt
            .map_sysmem(bar0, ring_buf.phys(), ring_buf.len(), PAT_IDX_SYSMEM_UC_COH1)
            .map_err(LrcError::Ggtt)?;
        let lrc_ggtt = ggtt
            .map_sysmem(bar0, lrc_buf.phys(), lrc_buf.len(), PAT_IDX_SYSMEM_UC_COH1)
            .map_err(LrcError::Ggtt)?;

        let indirect_ring_off = lrc_bytes - LRC_INDIRECT_RING_BYTES;
        let indirect_ring_ggtt = lrc_ggtt + indirect_ring_off as u64;
        let base = engine.mmio_base() as u32;

        // Populate HWCTX page (+0x1000) and Indirect Ring State page (`+indirect_ring_off`).
        {
            let slice = lrc_buf.as_mut_slice();
            let hwctx = unsafe {
                core::slice::from_raw_parts_mut(
                    slice.as_mut_ptr().add(LRC_PPHWSP_BYTES) as *mut u32,
                    PAGE_SIZE / 4,
                )
            };
            populate_xe2_hwctx(hwctx, engine, base, ring_ggtt as u32, indirect_ring_ggtt as u32, pdp4_desc, asid);

            let ind = unsafe {
                core::slice::from_raw_parts_mut(
                    slice.as_mut_ptr().add(indirect_ring_off) as *mut u32,
                    PAGE_SIZE / 4,
                )
            };
            populate_xe2_indirect_ring_state(ind, base, ring_ggtt as u32);
        }

        clflush_range(hwsp_buf.ptr(), hwsp_buf.len());
        clflush_range(ring_buf.ptr(), ring_buf.len());
        clflush_range(lrc_buf.ptr(), lrc_buf.len());

        let mut lrc = Self {
            engine,
            guc_id,
            _hwsp_buf: hwsp_buf,
            ring_buf,
            lrc_buf,
            hwsp_ggtt,
            ring_ggtt,
            lrc_ggtt,
            indirect_ring_off,
            ring_tail_bytes: 0,
            last_sync_tail: 0,
            registered: false,
            sched_enabled: false,
        };

        // Match `xe_lrc_init`: emit initial `MI_ARB_ON_OFF | MI_ARB_ENABLE` + `MI_NOOP` (8-byte aligned).
        lrc.emit_dwords(&[MI_ARB_ON_OFF_ENABLE, MI_NOOP])?;
        lrc.sync_ring_tail();
        Ok(lrc)
    }

    pub const fn hwsp_ggtt(&self) -> u64 {
        self.hwsp_ggtt
    }

    pub const fn ring_ggtt(&self) -> u64 {
        self.ring_ggtt
    }

    pub const fn lrc_ggtt(&self) -> u64 {
        self.lrc_ggtt
    }

    pub const fn ring_tail_bytes(&self) -> u32 {
        self.ring_tail_bytes
    }

    /// 64-bit Hardware LRC descriptor (`hwlrca_lo`/`hwlrca_hi`) passed to GuC `REGISTER_CONTEXT`.
    pub const fn descriptor(&self) -> u64 {
        self.lrc_ggtt
            | LRC_VALID
            | (LRC_LEGACY_64B_CONTEXT << LRC_ADDRESSING_MODE_SHIFT)
            | LRC_PRIVILEGE
    }

    /// Append command dwords to the 4 KiB circular ring buffer without splitting a command
    /// across the end-of-ring wrap boundary (`MI_NOOP`-pads to offset 0 when needed).
    pub fn emit_dwords(&mut self, dwords: &[u32]) -> Result<(), LrcError> {
        let bytes = dwords.len().checked_mul(4).ok_or(LrcError::RingFull)?;
        if bytes >= LRC_RING_BYTES {
            return Err(LrcError::RingFull);
        }
        let ring_ptr = self.ring_buf.ptr() as *mut u32;
        let ring_dwords = (LRC_RING_BYTES / 4) as u32;
        let mut dw_idx = (self.ring_tail_bytes / 4) % ring_dwords;
        // Pad with MI_NOOP to ring end so multi-dword commands never straddle the wrap boundary.
        if (dw_idx as usize) + dwords.len() > ring_dwords as usize {
            while dw_idx < ring_dwords {
                unsafe {
                    core::ptr::write_volatile(ring_ptr.add(dw_idx as usize), MI_NOOP);
                }
                dw_idx += 1;
            }
            dw_idx = 0;
        }
        for &w in dwords {
            unsafe {
                core::ptr::write_volatile(ring_ptr.add(dw_idx as usize), w);
            }
            dw_idx = (dw_idx + 1) % ring_dwords;
        }
        self.ring_tail_bytes = dw_idx * 4;
        Ok(())
    }

    /// Pad ring tail to an 8-byte boundary (hardware command streamer requirement).
    pub fn align_ring_qword(&mut self) -> Result<(), LrcError> {
        if (self.ring_tail_bytes & 7) != 0 {
            self.emit_dwords(&[MI_NOOP])?;
        }
        Ok(())
    }

    /// Flush newly written ring bytes and update `RING_TAIL` in both the Indirect Ring State
    /// page and HWCTX page.
    pub fn sync_ring_tail(&mut self) {
        let tail = self.ring_tail_bytes;
        let prev = self.last_sync_tail;
        if tail != prev {
            if tail > prev {
                unsafe {
                    clflush_range(self.ring_buf.ptr().add(prev as usize), (tail - prev) as usize);
                }
            } else {
                // Wrapped around end of 4 KiB circular ring buffer.
                unsafe {
                    clflush_range(
                        self.ring_buf.ptr().add(prev as usize),
                        LRC_RING_BYTES - (prev as usize),
                    );
                }
                if tail > 0 {
                    clflush_range(self.ring_buf.ptr(), tail as usize);
                }
            }
            self.last_sync_tail = tail;
        }
        unsafe {
            let hwctx = self.lrc_buf.ptr().add(LRC_PPHWSP_BYTES) as *mut u32;
            core::ptr::write_volatile(hwctx.add(CTX_RING_TAIL), tail);
            clflush_range(hwctx.add(CTX_RING_TAIL) as *const u8, 64);
            let ind = self.lrc_buf.ptr().add(self.indirect_ring_off) as *mut u32;
            core::ptr::write_volatile(ind.add(INDIRECT_CTX_RING_TAIL), tail);
            clflush_range(ind.add(INDIRECT_CTX_RING_TAIL) as *const u8, 64);
        }
    }

    /// Read saved `RING_HEAD` from the Indirect Ring State page.
    pub fn read_saved_ring_head(&self) -> u32 {
        clflush_range(
            unsafe { self.lrc_buf.ptr().add(self.indirect_ring_off) },
            64,
        );
        unsafe {
            let ind = self.lrc_buf.ptr().add(self.indirect_ring_off) as *const u32;
            core::ptr::read_volatile(ind.add(INDIRECT_CTX_RING_HEAD))
        }
    }
}

fn populate_xe2_hwctx(
    regs: &mut [u32],
    engine: EngineKind,
    base: u32,
    ring_ggtt: u32,
    indirect_ring_ggtt: u32,
    pdp4_desc: u64,
    asid: u32,
) {
    // Block 1: XE2_CTX_COMMON LRI(15, POSTED) at dword [0x01].
    const COMMON_1: [u32; 15] = [
        0x244, // CTXT_SR_CTL
        0x034, // RING_BUFFER_HEAD
        0x030, // RING_BUFFER_TAIL
        0x038, // RING_BUFFER_START
        0x03C, // RING_BUFFER_CONTROL
        0x168, // BB_ADDR_UDW
        0x140, // BB_ADDR
        0x110, // BB_STATE
        0x1C0, // BB_PER_CTX_PTR
        0x1C4, // RCS_INDIRECT_CTX
        0x1C8, // RCS_INDIRECT_CTX_OFFSET
        0x180, // CCID
        0x2B4, // SEMAPHORE_TOKEN
        0x120, // PRT_BB_STATE
        0x124, // PRT_BB_STATE_UDW
    ];
    regs[0x00] = MI_NOOP;
    regs[0x01] = mi_lri_header(15, true);
    for (i, &off) in COMMON_1.iter().enumerate() {
        regs[0x02 + i * 2] = base + off;
    }

    // Block 2: XE2_CTX_COMMON LRI(9, POSTED) at dword [0x21].
    const COMMON_2: [u32; 9] = [
        0x3A8, // CTX_TIMESTAMP
        0x3AC, // CTX_TIMESTAMP_UDW
        0x108, // INDIRECT_RING_STATE
        0x284, // dummy
        0x280, // CS_ACC_CTR_THOLD
        0x27C, // CS_CTX_SYS_PASID
        0x278, // CS_CTX_ASID
        0x274, // PTBP_UDW
        0x270, // PTBP_LDW
    ];
    regs[0x20] = MI_NOOP;
    regs[0x21] = mi_lri_header(9, true);
    for (i, &off) in COMMON_2.iter().enumerate() {
        regs[0x22 + i * 2] = base + off;
    }

    // Engine-specific suffix + MI_BATCH_BUFFER_END | 1 (`xe_lrc.c` `set_offsets`).
    match engine {
        EngineKind::Bcs0 => {
            regs[0x41] = mi_lri_header(2, true);
            regs[0x42] = base + 0x200; // BCS_SWCTRL
            regs[0x44] = base + 0x204; // BLIT_CCTL
            regs[0x46] = MI_BATCH_BUFFER_END | 1;
        }
        EngineKind::Ccs(_) => {
            regs[0x34] = MI_BATCH_BUFFER_END | 1;
        }
    }

    // Populate register values (`set_context_control`, `xe_lrc_set_ppgtt`, `reset_stop_ring`).
    regs[CTX_CONTEXT_CONTROL] = masked_bit_enable(
        CTX_CTRL_INHIBIT_SYN_CTX_SWITCH
            | CTX_CTRL_ENGINE_CTX_RESTORE_INHIBIT
            | CTX_CTRL_INDIRECT_RING_STATE_ENABLE,
    );
    regs[CTX_RING_HEAD] = 0;
    regs[CTX_RING_TAIL] = 0;
    regs[CTX_RING_START] = ring_ggtt;
    regs[CTX_RING_CTL] = ((LRC_RING_BYTES - PAGE_SIZE) as u32) | RING_VALID;
    regs[CTX_TIMESTAMP] = 0;
    regs[CTX_INDIRECT_RING_STATE] = indirect_ring_ggtt;
    regs[CTX_ASID] = asid;
    regs[CTX_PDP0_UDW] = (pdp4_desc >> 32) as u32;
    regs[CTX_PDP0_LDW] = pdp4_desc as u32;
    // Clear STOP_RING bit (`reset_stop_ring` at dword `0x70 + 1`).
    regs[CTX_RING_MI_MODE_VAL] = STOP_RING << 16;
}

fn populate_xe2_indirect_ring_state(regs: &mut [u32], base: u32, ring_ggtt: u32) {
    // Mirrors `xe2_indirect_ring_state_offsets` in `xe_lrc.c`.
    const RING_REGS: [u32; 5] = [
        0x034, // RING_BUFFER_HEAD
        0x030, // RING_BUFFER_TAIL
        0x038, // RING_BUFFER_START
        0x048, // RING_BUFFER_START_UDW
        0x03C, // RING_BUFFER_CONTROL
    ];
    regs[0x00] = MI_NOOP;
    regs[0x01] = mi_lri_header(5, true);
    for (i, &off) in RING_REGS.iter().enumerate() {
        regs[0x02 + i * 2] = base + off;
    }

    const BB_REGS: [u32; 9] = [
        0x168, // BB_ADDR_UDW
        0x140, // BB_ADDR
        0x110, // BB_STATE
        0x588, // BB_STACK_WRITE_PORT x6
        0x588,
        0x588,
        0x588,
        0x588,
        0x588,
    ];
    regs[0x11] = mi_lri_header(9, true);
    for (i, &off) in BB_REGS.iter().enumerate() {
        regs[0x12 + i * 2] = base + off;
    }
    // 12 NOPs (`0x24..0x30`), then `MI_BATCH_BUFFER_END | 1` at `0x30`.
    regs[0x30] = MI_BATCH_BUFFER_END | 1;

    regs[INDIRECT_CTX_RING_HEAD] = 0;
    regs[INDIRECT_CTX_RING_TAIL] = 0;
    regs[INDIRECT_CTX_RING_START] = ring_ggtt;
    regs[INDIRECT_CTX_RING_START_UDW] = 0;
    regs[INDIRECT_CTX_RING_CTL] = ((LRC_RING_BYTES - PAGE_SIZE) as u32) | RING_VALID;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xe2_lrc_hwctx_and_indirect_state_encoding() {
        let mut hwctx = [0u32; 1024];
        populate_xe2_hwctx(
            &mut hwctx,
            EngineKind::Bcs0,
            BLT_RING_BASE as u32,
            0x0400_1000,
            0x0400_4000,
            0x0000_0001_2345_601B,
            1,
        );
        assert_eq!(hwctx[0x01], 0x1108_101D);
        assert_eq!(hwctx[0x02], 0x22244);
        assert_eq!(hwctx[CTX_CONTEXT_CONTROL], 0x0019_0019);
        assert_eq!(hwctx[0x21], 0x1108_1011);
        assert_eq!(hwctx[CTX_INDIRECT_RING_STATE], 0x0400_4000);
        assert_eq!(hwctx[CTX_PDP0_UDW], 0x0000_0001);
        assert_eq!(hwctx[CTX_PDP0_LDW], 0x2345_601B);
        assert_eq!(hwctx[0x46], MI_BATCH_BUFFER_END | 1);
        assert_eq!(hwctx[CTX_RING_MI_MODE_VAL], STOP_RING << 16);

        let mut ind = [0u32; 1024];
        populate_xe2_indirect_ring_state(&mut ind, BLT_RING_BASE as u32, 0x0400_1000);
        assert_eq!(ind[0x01], 0x1108_1009);
        assert_eq!(ind[INDIRECT_CTX_RING_START], 0x0400_1000);
        assert_eq!(ind[INDIRECT_CTX_RING_CTL], RING_VALID);
        assert_eq!(ind[0x30], MI_BATCH_BUFFER_END | 1);
    }

    #[test]
    fn xe2_lrc_ring_wraparound_no_straddle() {
        extern crate alloc;
        use alloc::alloc::{Layout, alloc_zeroed, dealloc};
        let layout = Layout::from_size_align(LRC_RING_BYTES, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let ring = unsafe { core::slice::from_raw_parts_mut(raw as *mut u32, LRC_RING_BYTES / 4) };
        let ring_dwords = (LRC_RING_BYTES / 4) as u32;
        let mut tail_bytes: u32 = 8; // after initial MI_ARB_ON_OFF + MI_NOOP
        let cmd = [0x1880_0101u32, 0x1000, 0x4, MI_NOOP];

        let mut wraps = 0u32;
        for _ in 0..300 {
            let prev = tail_bytes;
            let mut dw_idx = (tail_bytes / 4) % ring_dwords;
            if (dw_idx as usize) + cmd.len() > ring_dwords as usize {
                while dw_idx < ring_dwords {
                    ring[dw_idx as usize] = MI_NOOP;
                    dw_idx += 1;
                }
                dw_idx = 0;
            }
            for &w in &cmd {
                ring[dw_idx as usize] = w;
                dw_idx = (dw_idx + 1) % ring_dwords;
            }
            tail_bytes = dw_idx * 4;
            assert!(tail_bytes < LRC_RING_BYTES as u32);
            assert_eq!(tail_bytes & 7, 0);
            if tail_bytes < prev {
                wraps += 1;
                // When wrapping from 0xFF8, last 2 dwords must be MI_NOOP and cmd starts at 0.
                assert_eq!(ring[ring_dwords as usize - 2], MI_NOOP);
                assert_eq!(ring[ring_dwords as usize - 1], MI_NOOP);
                assert_eq!(ring[0], cmd[0]);
            }
        }
        assert!(wraps >= 1);
        unsafe { dealloc(raw, layout) };
    }
}
