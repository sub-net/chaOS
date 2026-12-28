//! Clean-room Intel Battlemage (Xe2-HPG) GuC context registration, scheduling,
//! MI / BLT command submission, and live hardware execution selftests.
//!
//! Action IDs and command encodings follow Intel's MIT-licensed Linux `drm/xe` headers
//! (`abi/guc_actions_abi.h`, `xe_guc_submit.c`, `instructions/xe_mi_commands.h`,
//! `instructions/xe_gpu_commands.h`).

use core::fmt::Write;

use chaos_dma::{DmaAllocator, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::ctb::{CtbError, GucCtb};
use crate::forcewake::{ForcewakeDomain, ForcewakeGuard};
use crate::ggtt::{PAT_IDX_SYSMEM_UC_COH1, PAT_IDX_VRAM_UC, XE2_MOCS_UC_IDX, clflush_range};
use crate::guc::{RING_ACTHD_OFF, RING_HEAD_OFF, RING_TAIL_OFF};
use crate::lrc::{LrcError, MI_NOOP, Xe2Lrc};
use crate::ppgtt::{Ppgtt, PpgttError};

/// GuC submission H2G/G2H action IDs (`abi/guc_actions_abi.h`).
pub const XE_GUC_ACTION_SCHED_CONTEXT: u32 = 0x1000;
pub const XE_GUC_ACTION_SCHED_CONTEXT_MODE_SET: u32 = 0x1001;
pub const XE_GUC_ACTION_SCHED_CONTEXT_MODE_DONE: u32 = 0x1002;
pub const XE_GUC_ACTION_REGISTER_CONTEXT: u32 = 0x4502;
pub const XE_GUC_ACTION_DEREGISTER_CONTEXT: u32 = 0x4503;

/// `guc_ctxt_registration_info.flags`: kernel-mode driver context (`BIT(0)`).
pub const CONTEXT_REGISTRATION_FLAG_KMD: u32 = 1 << 0;
pub const GUC_CONTEXT_DISABLE: u32 = 0;
pub const GUC_CONTEXT_ENABLE: u32 = 1;

/// `MI_STORE_DATA_IMM` (`opcode = 0x20`, bits `[28:23]`).
pub const MI_STORE_DATA_IMM: u32 = 0x20 << 23;
pub const MI_SDI_GGTT: u32 = 1 << 22;
pub const MI_SDI_QWORD: u32 = 1 << 21;

/// `MI_FLUSH_DW` (`opcode = 0x26`, bits `[28:23]`).
pub const MI_FLUSH_DW: u32 = 0x26 << 23;
pub const MI_FLUSH_DW_INVALIDATE_TLB: u32 = 1 << 18;
pub const MI_FLUSH_DW_OP_STOREDW: u32 = 1 << 14;
pub const MI_FLUSH_DW_USE_GTT: u32 = 1 << 2;

/// `MI_BATCH_BUFFER_START` (`opcode = 0x31`, bits `[28:23]`, 3 dwords = len 1, PPGTT bit 8 = 1).
pub const MI_BATCH_BUFFER_START_PPGTT: u32 = (0x31 << 23) | (1 << 8) | 1;

/// `XY_FAST_COPY_BLT` (`client = 2`, `opcode = 0x42`, 10 dwords -> len = 8).
pub const XY_FAST_COPY_BLT_CMD: u32 = (2 << 29) | (0x42 << 22) | 8;
pub const XY_FAST_COPY_BLT_DEPTH_32: u32 = 3 << 24;
pub const XE2_XY_FAST_COPY_BLT_MOCS_SHIFT: u32 = 20;

/// `GFX_OP_PIPE_CONTROL` (6 dwords -> len = 4, `xe2.xml`).
pub const PIPE_CONTROL_DW0: u32 = (3 << 29) | (3 << 27) | (2 << 24) | (6 - 2);
pub const PIPE_CONTROL_HDC_PIPELINE_FLUSH: u32 = 1 << 9;
pub const PIPE_CONTROL_L3_RO_CACHE_INVALIDATE: u32 = 1 << 10;
pub const PIPE_CONTROL_UNTYPED_DATAPORT_FLUSH: u32 = 1 << 11;
pub const PIPE_CONTROL_FLUSH_LLC: u32 = 1 << 26;
pub const PIPE_CONTROL_CS_STALL: u32 = 1 << 20;
pub const PIPE_CONTROL_TLB_INVALIDATE: u32 = 1 << 18;
pub const PIPE_CONTROL_QW_WRITE: u32 = 1 << 14;
pub const PIPE_CONTROL_RENDER_TARGET_CACHE_FLUSH: u32 = 1 << 12;
pub const PIPE_CONTROL_INSTRUCTION_CACHE_INVALIDATE: u32 = 1 << 11;
pub const PIPE_CONTROL_TEXTURE_CACHE_INVALIDATE: u32 = 1 << 10;
pub const PIPE_CONTROL_FLUSH_ENABLE: u32 = 1 << 7;
pub const PIPE_CONTROL_DC_FLUSH_ENABLE: u32 = 1 << 5;
pub const PIPE_CONTROL_STATE_CACHE_INVALIDATE: u32 = 1 << 2;

/// Magic 64-bit completion token written by real Xe2 GPU command streamers.
pub const GPU_STORE_MAGIC: u64 = 0xB70C_0DE0_CAFE_BABE;
pub const GPU_BLT_FENCE_MAGIC: u64 = 0xB70C_0DE0_B170_C097;

/// Fixed PPGTT GPU virtual addresses used by the bare-metal selftest arena.
pub const GPU_VA_FENCE_PAGE: u64 = 0x0000_0001_0000_0000;
pub const GPU_VA_VRAM_SRC: u64 = 0x0000_0002_0000_0000;
pub const GPU_VA_VRAM_DST: u64 = 0x0000_0002_0010_0000;

/// BAR2 VRAM offsets reserved for BCS0 DMA copy selftest (above existing 0x20_0000..0x22_FFFF arenas).
pub const VRAM_BLT_SRC_OFF: u64 = 0x0030_0000;
pub const VRAM_BLT_DST_OFF: u64 = 0x0031_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    Ctb(CtbError),
    Lrc(LrcError),
    Ppgtt(PpgttError),
    Dma(DmaError),
    FenceTimeout {
        observed: u64,
        ring_head: u32,
        ring_tail: u32,
        ring_acthd: u32,
    },
    DataMismatch {
        index: usize,
        expected: u64,
        observed: u64,
    },
    RingNotDrained {
        head: u32,
        tail: u32,
    },
}

/// Summary of the M4B live hardware execution selftests.
#[derive(Debug, Clone, Copy, Default)]
pub struct SubmitSelftestReport {
    pub gpu_store_ok: bool,
    pub gpu_store_val: u64,
    pub blt_copy_ok: bool,
    pub blt_bytes: usize,
    pub ring_head: u32,
    pub ring_tail: u32,
}

/// Register a single-LRC context with GuC via CTB `XE_GUC_ACTION_REGISTER_CONTEXT` (`0x4502`).
pub fn register_context(
    bar0: &MmioRegion,
    ctb: &mut GucCtb,
    lrc: &mut Xe2Lrc,
    max_polls: u32,
) -> Result<(), SubmitError> {
    if lrc.registered {
        return Ok(());
    }
    let desc = lrc.descriptor();
    let action: [u32; 12] = [
        XE_GUC_ACTION_REGISTER_CONTEXT,
        CONTEXT_REGISTRATION_FLAG_KMD,
        lrc.guc_id as u32,
        lrc.engine.guc_class() as u32,
        1u32 << 0, // logical instance 0 submit mask
        0,         // wq_desc_lo
        0,         // wq_desc_hi
        0,         // wq_base_lo
        0,         // wq_base_hi
        0,         // wq_size
        desc as u32,
        (desc >> 32) as u32,
    ];
    ctb.send_request(bar0, &action, max_polls)
        .map_err(SubmitError::Ctb)?;
    lrc.registered = true;
    Ok(())
}

/// Kick GuC to schedule `lrc` (`SCHED_CONTEXT_MODE_SET(ENABLE)` on first submit,
/// `SCHED_CONTEXT` on subsequent submits).
pub fn schedule_context(
    bar0: &MmioRegion,
    ctb: &mut GucCtb,
    lrc: &mut Xe2Lrc,
    max_polls: u32,
) -> Result<(), SubmitError> {
    lrc.align_ring_qword().map_err(SubmitError::Lrc)?;
    lrc.sync_ring_tail();

    if !lrc.sched_enabled {
        let action = [
            XE_GUC_ACTION_SCHED_CONTEXT_MODE_SET,
            lrc.guc_id as u32,
            GUC_CONTEXT_ENABLE,
        ];
        ctb.send_fast(bar0, &action).map_err(SubmitError::Ctb)?;
        // Wait for GuC G2H `SCHED_CONTEXT_MODE_DONE` event (non-fatal if already completed).
        let _ = ctb.wait_event(XE_GUC_ACTION_SCHED_CONTEXT_MODE_DONE, max_polls);
        lrc.sched_enabled = true;
    } else {
        let action = [XE_GUC_ACTION_SCHED_CONTEXT, lrc.guc_id as u32];
        ctb.send_fast(bar0, &action).map_err(SubmitError::Ctb)?;
    }
    Ok(())
}

/// Emit `MI_STORE_DATA_IMM` writing a 64-bit qword `val` to a PPGTT or GGTT GPU address.
pub fn emit_mi_store_data_imm_qw(
    lrc: &mut Xe2Lrc,
    gpu_addr: u64,
    val: u64,
    use_ggtt: bool,
) -> Result<(), LrcError> {
    // Qword store = 5 dwords total -> length field = 5 - 2 = 3.
    let mut dw0 = MI_STORE_DATA_IMM | MI_SDI_QWORD | 3;
    if use_ggtt {
        dw0 |= MI_SDI_GGTT;
    }
    lrc.emit_dwords(&[
        dw0,
        gpu_addr as u32,
        (gpu_addr >> 32) as u32,
        val as u32,
        (val >> 32) as u32,
    ])
}

/// Emit `MI_FLUSH_DW` (for BCS0) flushing pending blitter writes and writing a 64-bit fence qword.
pub fn emit_mi_flush_dw_qw(
    lrc: &mut Xe2Lrc,
    gpu_addr: u64,
    val: u64,
    use_ggtt: bool,
) -> Result<(), LrcError> {
    // 5 dwords total -> length field = 5 - 2 = 3.
    let dw0 = MI_FLUSH_DW | MI_FLUSH_DW_OP_STOREDW | MI_FLUSH_DW_INVALIDATE_TLB | 3;
    let addr_lo = (gpu_addr as u32 & !0x7) | if use_ggtt { MI_FLUSH_DW_USE_GTT } else { 0 };
    lrc.emit_dwords(&[
        dw0,
        addr_lo,
        (gpu_addr >> 32) as u32,
        val as u32,
        (val >> 32) as u32,
    ])
}

/// Emit `PIPE_CONTROL` (for CCS0/RCS0) with CS stall + HDC/DC flush + 64-bit post-sync write.
pub fn emit_pipe_control_qw(
    lrc: &mut Xe2Lrc,
    gpu_addr: u64,
    val: u64,
    use_ggtt: bool,
) -> Result<(), LrcError> {
    let dw0 = PIPE_CONTROL_DW0 | PIPE_CONTROL_HDC_PIPELINE_FLUSH;
    let mut dw1 = PIPE_CONTROL_CS_STALL
        | PIPE_CONTROL_QW_WRITE
        | PIPE_CONTROL_FLUSH_ENABLE
        | PIPE_CONTROL_DC_FLUSH_ENABLE
        | PIPE_CONTROL_RENDER_TARGET_CACHE_FLUSH
        | PIPE_CONTROL_STATE_CACHE_INVALIDATE
        | PIPE_CONTROL_TEXTURE_CACHE_INVALIDATE
        | PIPE_CONTROL_INSTRUCTION_CACHE_INVALIDATE
        | PIPE_CONTROL_TLB_INVALIDATE;
    if use_ggtt {
        dw1 |= 1 << 24; // PIPE_CONTROL_GLOBAL_GTT_IVB
    }
    lrc.emit_dwords(&[
        dw0,
        dw1,
        gpu_addr as u32,
        (gpu_addr >> 32) as u32,
        val as u32,
        (val >> 32) as u32,
    ])
}

/// Emit a linear 32-bpp `XY_FAST_COPY_BLT` (10 dwords) on BCS0 copying `width_dwords * height * 4` bytes.
pub fn emit_xy_fast_copy_blt_linear(
    lrc: &mut Xe2Lrc,
    src_gpu_va: u64,
    dst_gpu_va: u64,
    pitch_bytes: u16,
    height_rows: u16,
) -> Result<(), LrcError> {
    let mocs = (XE2_MOCS_UC_IDX as u32) << XE2_XY_FAST_COPY_BLT_MOCS_SHIFT;
    let width_pixels = (pitch_bytes / 4) as u32;
    let dw0 = XY_FAST_COPY_BLT_CMD;
    let dw1 = XY_FAST_COPY_BLT_DEPTH_32 | (pitch_bytes as u32) | mocs;
    let dw2 = 0u32; // dst top-left (0, 0)
    let dw3 = ((height_rows as u32) << 16) | width_pixels;
    let dw4 = dst_gpu_va as u32;
    let dw5 = (dst_gpu_va >> 32) as u32;
    let dw6 = 0u32; // src top-left (0, 0)
    let dw7 = (pitch_bytes as u32) | mocs;
    let dw8 = src_gpu_va as u32;
    let dw9 = (src_gpu_va >> 32) as u32;
    lrc.emit_dwords(&[dw0, dw1, dw2, dw3, dw4, dw5, dw6, dw7, dw8, dw9])
}

/// Emit `MI_BATCH_BUFFER_START` (PPGTT 64-bit batch address).
pub fn emit_mi_batch_buffer_start(lrc: &mut Xe2Lrc, batch_gpu_va: u64) -> Result<(), LrcError> {
    lrc.emit_dwords(&[
        MI_BATCH_BUFFER_START_PPGTT,
        batch_gpu_va as u32,
        (batch_gpu_va >> 32) as u32,
        MI_NOOP,
    ])
}

/// Read live hardware `(RING_HEAD, RING_TAIL, RING_ACTHD)` from an engine's MMIO registers.
pub fn read_engine_ring_regs(bar0: &MmioRegion, mmio_base: usize) -> (u32, u32, u32) {
    let _fw_gt = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, 100_000).ok();
    let _fw_ren = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Render, 100_000).ok();
    let head = bar0.read32(mmio_base + RING_HEAD_OFF) & 0x001F_FFFC;
    let tail = bar0.read32(mmio_base + RING_TAIL_OFF) & 0x001F_FFFC;
    let acthd = bar0.read32(mmio_base + RING_ACTHD_OFF);
    (head, tail, acthd)
}

/// Poll a coherent sysmem 64-bit fence pointer until it equals `expected`, or fail with engine
/// diagnostics after `timeout_us` elapsed microseconds (measured by `now_us`).
///
/// Unlike [`wait_fence_eq`], this timeout is CPU-speed independent (immune to Haswell/Broadwell
/// ~10-cycle `PAUSE` vs Skylake+/Zen ~140-cycle `PAUSE` variance). Checks `now_us` every 1,024
/// spins so hot-path latency stays minimal.
pub fn wait_fence_eq_timeout_us(
    bar0: &MmioRegion,
    mmio_base: usize,
    fence_ptr: *const u64,
    expected: u64,
    timeout_us: u64,
    now_us: impl Fn() -> u64,
) -> Result<(), SubmitError> {
    let t0 = now_us();
    let mut poll: u32 = 0;
    loop {
        let observed = unsafe { core::ptr::read_volatile(fence_ptr) };
        if observed == expected {
            return Ok(());
        }
        if timeout_us == 0 {
            break;
        }
        // Fence page uses `PAT_IDX_SYSMEM_UC_COH1` (hardware-coherent snoop); issue a
        // defensive `clflush` only every 64 spins instead of every loop iteration.
        if (poll & 0x3F) == 0x3F {
            clflush_range(fence_ptr as *const u8, 8);
        }
        if (poll & 0x3FF) == 0x3FF && now_us().saturating_sub(t0) >= timeout_us {
            break;
        }
        poll = poll.wrapping_add(1);
        core::hint::spin_loop();
    }
    clflush_range(fence_ptr as *const u8, 8);
    let observed = unsafe { core::ptr::read_volatile(fence_ptr) };
    if observed == expected {
        return Ok(());
    }
    let (ring_head, ring_tail, ring_acthd) = read_engine_ring_regs(bar0, mmio_base);
    Err(SubmitError::FenceTimeout {
        observed,
        ring_head,
        ring_tail,
        ring_acthd,
    })
}

/// Poll a coherent sysmem 64-bit fence pointer until it equals `expected`, or fail with engine diagnostics.
pub fn wait_fence_eq(
    bar0: &MmioRegion,
    mmio_base: usize,
    fence_ptr: *const u64,
    expected: u64,
    max_polls: u32,
) -> Result<(), SubmitError> {
    for poll in 0..max_polls {
        let observed = unsafe { core::ptr::read_volatile(fence_ptr) };
        if observed == expected {
            return Ok(());
        }
        // Fence page uses `PAT_IDX_SYSMEM_UC_COH1` (hardware-coherent snoop); issue a
        // defensive `clflush` only every 64 spins instead of every loop iteration.
        if (poll & 0x3F) == 0x3F {
            clflush_range(fence_ptr as *const u8, 8);
        }
        core::hint::spin_loop();
    }
    clflush_range(fence_ptr as *const u8, 8);
    let observed = unsafe { core::ptr::read_volatile(fence_ptr) };
    if observed == expected {
        return Ok(());
    }
    let (ring_head, ring_tail, ring_acthd) = read_engine_ring_regs(bar0, mmio_base);
    Err(SubmitError::FenceTimeout {
        observed,
        ring_head,
        ring_tail,
        ring_acthd,
    })
}

/// Execute the Gate M4B hardware proof on BCS0:
/// 1. `MI_STORE_DATA_IMM` + `MI_FLUSH_DW` writing `GPU_STORE_MAGIC` (`0xB70C_0DE0_CAFE_BABE`)
///    through PPGTT into coherent system memory, verifying exact CPU readback & `RING_HEAD == RING_TAIL`.
/// 2. `XY_FAST_COPY_BLT` copying 4 KiB inside BAR2 GDDR6 VRAM (`VRAM_BLT_SRC_OFF` -> `VRAM_BLT_DST_OFF`),
///    verifying byte-exact CPU readback from BAR2 VRAM.
///
/// # Safety
/// Caller must ensure `bar2_addr` + `[VRAM_BLT_SRC_OFF, VRAM_BLT_DST_OFF + 4096)` is valid identity-mapped BAR2 VRAM.
pub unsafe fn selftest_bcs_gpu_exec(
    bar0: &MmioRegion,
    bar2_addr: u64,
    bar2_size: u64,
    dma: &mut DmaAllocator,
    ctb: &mut GucCtb,
    ppgtt: &mut Ppgtt,
    bcs_lrc: &mut Xe2Lrc,
    log: &mut impl Write,
    max_polls: u32,
) -> Result<SubmitSelftestReport, SubmitError> {
    let mut report = SubmitSelftestReport::default();

    // 1. Allocate coherent sysmem fence page and map it at `GPU_VA_FENCE_PAGE` in PPGTT.
    let fence_buf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(SubmitError::Dma)?;
    clflush_range(fence_buf.ptr(), fence_buf.len());
    ppgtt
        .map_sysmem_4k(
            GPU_VA_FENCE_PAGE,
            fence_buf.phys(),
            PAGE_SIZE,
            PAT_IDX_SYSMEM_UC_COH1,
        )
        .map_err(SubmitError::Ppgtt)?;

    let fence0_ptr = fence_buf.ptr() as *mut u64;
    let fence1_ptr = unsafe { fence0_ptr.add(1) };

    // 2. Register BCS0 LRC with GuC via CTB.
    register_context(bar0, ctb, bcs_lrc, max_polls)?;
    let _ = writeln!(
        log,
        "[bmg]  registered BCS0 LRC guc_id={} desc={:#018x}",
        bcs_lrc.guc_id,
        bcs_lrc.descriptor()
    );

    // 3. Submit MI_STORE_DATA_IMM + MI_FLUSH_DW writing GPU_STORE_MAGIC via PPGTT.
    emit_mi_store_data_imm_qw(bcs_lrc, GPU_VA_FENCE_PAGE, GPU_STORE_MAGIC, false)
        .map_err(SubmitError::Lrc)?;
    emit_mi_flush_dw_qw(bcs_lrc, GPU_VA_FENCE_PAGE + 8, GPU_STORE_MAGIC, false)
        .map_err(SubmitError::Lrc)?;
    schedule_context(bar0, ctb, bcs_lrc, max_polls)?;

    wait_fence_eq(
        bar0,
        bcs_lrc.engine.mmio_base(),
        fence1_ptr,
        GPU_STORE_MAGIC,
        max_polls,
    )?;
    clflush_range(fence0_ptr as *const u8, 16);
    let store_got = unsafe { core::ptr::read_volatile(fence0_ptr) };
    if store_got != GPU_STORE_MAGIC {
        return Err(SubmitError::DataMismatch {
            index: 0,
            expected: GPU_STORE_MAGIC,
            observed: store_got,
        });
    }
    let (rh, rt, _acthd) = read_engine_ring_regs(bar0, bcs_lrc.engine.mmio_base());
    report.gpu_store_ok = true;
    report.gpu_store_val = store_got;
    report.ring_head = rh;
    report.ring_tail = rt;
    let _ = writeln!(
        log,
        "[bmg]  gpu_store=OK magic={:#018x} ring_head={:#x} ring_tail={:#x}",
        store_got, rh, rt
    );

    // 4. If BAR2 VRAM is available and covers VRAM_BLT_DST_OFF + 4096, run XY_FAST_COPY_BLT!
    if bar2_addr != 0 && VRAM_BLT_DST_OFF + PAGE_SIZE as u64 <= bar2_size {
        ppgtt
            .map_vram_4k(GPU_VA_VRAM_SRC, VRAM_BLT_SRC_OFF, PAGE_SIZE, PAT_IDX_VRAM_UC)
            .map_err(SubmitError::Ppgtt)?;
        ppgtt
            .map_vram_4k(GPU_VA_VRAM_DST, VRAM_BLT_DST_OFF, PAGE_SIZE, PAT_IDX_VRAM_UC)
            .map_err(SubmitError::Ppgtt)?;

        let src_cpu = (bar2_addr + VRAM_BLT_SRC_OFF) as usize as *mut u64;
        let dst_cpu = (bar2_addr + VRAM_BLT_DST_OFF) as usize as *mut u64;
        let qwords = PAGE_SIZE / 8;
        for i in 0..qwords {
            let pat = 0xB70B_1700_0000_0000u64 ^ ((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            unsafe {
                core::ptr::write_volatile(src_cpu.add(i), pat);
                core::ptr::write_volatile(dst_cpu.add(i), 0);
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);

        // Copy 4 KiB as 16 rows x 256 bytes/row (64 pixels/row @ 32bpp).
        let fence2_ptr = unsafe { fence0_ptr.add(2) };
        emit_xy_fast_copy_blt_linear(bcs_lrc, GPU_VA_VRAM_SRC, GPU_VA_VRAM_DST, 256, 16)
            .map_err(SubmitError::Lrc)?;
        emit_mi_flush_dw_qw(bcs_lrc, GPU_VA_FENCE_PAGE + 16, GPU_BLT_FENCE_MAGIC, false)
            .map_err(SubmitError::Lrc)?;
        schedule_context(bar0, ctb, bcs_lrc, max_polls)?;

        wait_fence_eq(
            bar0,
            bcs_lrc.engine.mmio_base(),
            fence2_ptr,
            GPU_BLT_FENCE_MAGIC,
            max_polls,
        )?;
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);

        for i in 0..qwords {
            let expected =
                0xB70B_1700_0000_0000u64 ^ ((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let observed = unsafe { core::ptr::read_volatile(dst_cpu.add(i)) };
            if observed != expected {
                return Err(SubmitError::DataMismatch {
                    index: i,
                    expected,
                    observed,
                });
            }
        }
        let (rh2, rt2, _) = read_engine_ring_regs(bar0, bcs_lrc.engine.mmio_base());
        report.blt_copy_ok = true;
        report.blt_bytes = PAGE_SIZE;
        report.ring_head = rh2;
        report.ring_tail = rt2;
        let _ = writeln!(
            log,
            "[bmg]  blt_copy=OK bytes={} vram_src={:#x} vram_dst={:#x} ring_head={:#x} ring_tail={:#x}",
            PAGE_SIZE, VRAM_BLT_SRC_OFF, VRAM_BLT_DST_OFF, rh2, rt2
        );
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};

    extern crate alloc;
    use alloc::vec;

    #[test]
    fn verify_mi_and_blt_command_opcodes() {
        assert_eq!(MI_STORE_DATA_IMM, 0x1000_0000);
        assert_eq!(MI_FLUSH_DW, 0x1300_0000);
        assert_eq!(XY_FAST_COPY_BLT_CMD, 0x5080_0008);
        assert_eq!(PIPE_CONTROL_DW0, 0x7A00_0004);
        assert_eq!(MI_BATCH_BUFFER_START_PPGTT, 0x1880_0101);
    }

    #[test]
    fn wait_fence_eq_timeout_us_succeeds_and_times_out_by_clock() {
        let mut regs = vec![0u32; 0x20000 / 4];
        // Pre-ack Forcewake domains so timeout diagnostic read returns immediately.
        regs[crate::forcewake::FORCEWAKE_ACK_GT_MTL / 4] = 1;
        regs[crate::forcewake::FORCEWAKE_ACK_RENDER / 4] = 1;
        let mmio_base = 0x1A000usize;
        regs[(mmio_base + RING_HEAD_OFF) / 4] = 188;
        regs[(mmio_base + RING_TAIL_OFF) / 4] = 192;
        regs[(mmio_base + RING_ACTHD_OFF) / 4] = 114_608;
        let bar0 = unsafe { MmioRegion::new(regs.as_mut_ptr() as usize, regs.len() * 4) };

        let mut fence = 0xB70C_CC51_0000_090Au64;
        let expected = 0xB70C_CC51_0000_090Bu64;

        // Clock advances by 500 us per check -> expires once >= 1_000 us elapsed.
        let fake_us = AtomicU64::new(10_000);
        let err = wait_fence_eq_timeout_us(&bar0, mmio_base, &fence, expected, 1_000, || {
            fake_us.fetch_add(500, Ordering::Relaxed)
        })
        .unwrap_err();
        assert_eq!(
            err,
            SubmitError::FenceTimeout {
                observed: 0xB70C_CC51_0000_090A,
                ring_head: 188,
                ring_tail: 192,
                ring_acthd: 114_608,
            }
        );

        // Once fence matches, returns Ok immediately even with timeout_us == 0.
        fence = expected;
        wait_fence_eq_timeout_us(&bar0, mmio_base, &fence, expected, 0, || 0).unwrap();
    }
}
