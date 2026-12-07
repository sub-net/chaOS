//! Clean-room Intel Battlemage (Xe2-HPG) Compute Command Streamer (CCS0) dispatch pipeline
//! and ZEBin ELF64 kernel loader (`PIPELINE_SELECT`, `STATE_BASE_ADDRESS`, `STATE_COMPUTE_MODE`,
//! `CFE_STATE`, `COMPUTE_WALKER`, `INTERFACE_DESCRIPTOR_DATA`, `PIPE_CONTROL`).
//!
//! Command bit layouts follow Mesa's MIT-licensed `src/intel/genxml/xe2.xml` and `gen125.xml`.

use core::fmt::Write;

use chaos_dma::{DmaAllocator, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::ctb::GucCtb;
use crate::ggtt::{PAT_IDX_SYSMEM_UC_COH1, clflush_range};
use crate::lrc::{LrcError, MI_BATCH_BUFFER_END, MI_NOOP, Xe2Lrc};
use crate::ppgtt::{Ppgtt, PpgttError};
use crate::submit::{
    PIPE_CONTROL_CS_STALL, PIPE_CONTROL_DC_FLUSH_ENABLE, PIPE_CONTROL_DW0,
    PIPE_CONTROL_FLUSH_ENABLE, PIPE_CONTROL_HDC_PIPELINE_FLUSH,
    PIPE_CONTROL_INSTRUCTION_CACHE_INVALIDATE, PIPE_CONTROL_QW_WRITE,
    PIPE_CONTROL_RENDER_TARGET_CACHE_FLUSH, PIPE_CONTROL_STATE_CACHE_INVALIDATE,
    PIPE_CONTROL_TEXTURE_CACHE_INVALIDATE, PIPE_CONTROL_TLB_INVALIDATE, SubmitError,
    emit_mi_batch_buffer_start, read_engine_ring_regs, register_context, schedule_context,
    wait_fence_eq,
};

/// Intel Graphics ZEBin ELF `e_machine` identifier (`0xCD` = 205).
pub const EM_INTELGT: u16 = 0x00CD;

/// Xe2 CCS compute command headers (`xe2.xml` / `gen125.xml`).
pub const PIPELINE_SELECT_GPGPU: u32 = (3 << 29) | (1 << 27) | (1 << 24) | (4 << 16) | (3 << 8) | 2;
pub const STATE_BASE_ADDRESS_DW0: u32 = (3 << 29) | (0 << 27) | (1 << 24) | (1 << 16) | (22 - 2);
pub const STATE_COMPUTE_MODE_DW0: u32 = (3 << 29) | (0 << 27) | (1 << 24) | (5 << 16) | (3 - 2);
pub const CFE_STATE_DW0: u32 = (3 << 29) | (2 << 27) | (2 << 24) | (0 << 18) | (6 - 2);
pub const COMPUTE_WALKER_DW0: u32 = (3 << 29) | (2 << 27) | (2 << 24) | (2 << 18) | (40 - 2);

/// Fixed PPGTT GPU virtual addresses for the CCS0 compute selftest arena.
pub const GPU_VA_CCS_BATCH: u64 = 0x0000_0003_0000_0000;
pub const GPU_VA_CCS_ISA: u64 = 0x0000_0003_0010_0000;
pub const GPU_VA_CCS_INDIRECT: u64 = 0x0000_0003_0020_0000;
pub const GPU_VA_CCS_DATA_A: u64 = 0x0000_0003_0030_0000;
pub const GPU_VA_CCS_DATA_B: u64 = 0x0000_0003_0040_0000;
pub const GPU_VA_CCS_DATA_OUT: u64 = 0x0000_0003_0050_0000;
pub const GPU_VA_CCS_FENCE: u64 = 0x0000_0003_0060_0000;

/// Completion fence magic written by CCS0 `PIPE_CONTROL` after `COMPUTE_WALKER` finishes.
pub const CCS_VECADD_FENCE_MAGIC: u64 = 0xB70C_CC50_C0DE_0001;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CcsError {
    InvalidZebin,
    KernelTooLarge,
    Dma(DmaError),
    Ppgtt(PpgttError),
    Lrc(LrcError),
    Submit(SubmitError),
    ResultMismatch {
        index: usize,
        expected: u32,
        observed: u32,
    },
}

/// Extracted `.text.<kernel>` Xe2 ISA slice from an `ocloc`-compiled ZEBin ELF64 blob.
#[derive(Debug, Clone, Copy)]
pub struct ZebinKernel<'a> {
    pub isa: &'a [u8],
}

/// Minimal clean-room ELF64 parser extracting the first `.text.*` section from an Intel ZEBin.
pub fn parse_zebin_kernel(blob: &[u8]) -> Result<ZebinKernel<'_>, CcsError> {
    if blob.len() < 64 {
        return Err(CcsError::InvalidZebin);
    }
    if &blob[0..4] != b"\x7FELF" || blob[4] != 2 || blob[5] != 1 {
        return Err(CcsError::InvalidZebin);
    }
    let rd16 = |off: usize| u16::from_le_bytes([blob[off], blob[off + 1]]);
    let rd32 = |off: usize| {
        u32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]])
    };
    let rd64 = |off: usize| {
        u64::from_le_bytes([
            blob[off],
            blob[off + 1],
            blob[off + 2],
            blob[off + 3],
            blob[off + 4],
            blob[off + 5],
            blob[off + 6],
            blob[off + 7],
        ])
    };

    let e_machine = rd16(18);
    if e_machine != EM_INTELGT {
        return Err(CcsError::InvalidZebin);
    }
    let e_shoff = rd64(40) as usize;
    let e_shentsize = rd16(58) as usize;
    let e_shnum = rd16(60) as usize;
    let e_shstrndx = rd16(62) as usize;

    if e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum {
        return Err(CcsError::InvalidZebin);
    }
    let sh_table_end = e_shoff
        .checked_add(e_shnum.checked_mul(e_shentsize).ok_or(CcsError::InvalidZebin)?)
        .ok_or(CcsError::InvalidZebin)?;
    if sh_table_end > blob.len() {
        return Err(CcsError::InvalidZebin);
    }

    let str_sh_off = e_shoff + e_shstrndx * e_shentsize;
    let str_off = rd64(str_sh_off + 24) as usize;
    let str_size = rd64(str_sh_off + 32) as usize;
    if str_off.checked_add(str_size).is_none_or(|e| e > blob.len()) {
        return Err(CcsError::InvalidZebin);
    }
    let shstrtab = &blob[str_off..str_off + str_size];

    for idx in 0..e_shnum {
        let sh = e_shoff + idx * e_shentsize;
        let name_off = rd32(sh) as usize;
        let sh_offset = rd64(sh + 24) as usize;
        let sh_size = rd64(sh + 32) as usize;
        if name_off >= shstrtab.len() || sh_size == 0 {
            continue;
        }
        let name_tail = &shstrtab[name_off..];
        if name_tail.starts_with(b".text.") {
            let end = sh_offset.checked_add(sh_size).ok_or(CcsError::InvalidZebin)?;
            if end > blob.len() {
                return Err(CcsError::InvalidZebin);
            }
            return Ok(ZebinKernel {
                isa: &blob[sh_offset..end],
            });
        }
    }

    Err(CcsError::InvalidZebin)
}

/// Parameters for building a minimal Xe2 CCS0 `COMPUTE_WALKER` dispatch batch buffer.
#[derive(Debug, Clone, Copy)]
pub struct ComputeDispatchDesc {
    pub instruction_base_va: u64,
    pub indirect_base_va: u64,
    pub kernel_start_offset: u32,
    pub indirect_data_len: u32,
    pub num_groups_x: u32,
    pub local_x_size: u32,
    pub inline_data: [u32; 8],
    pub fence_va: u64,
    pub fence_magic: u64,
}

/// Write a complete Xe2 CCS0 compute dispatch batch into `dst` (returns dword count written).
///
/// Emits:
/// 1. `PIPELINE_SELECT` (`GPGPU`)
/// 2. `STATE_BASE_ADDRESS` (Instruction + General/Indirect/Surface/Dynamic bases, L1 UC, MOCS=0/PAT)
/// 3. `STATE_COMPUTE_MODE` (128 GRF mode)
/// 4. `CFE_STATE` (max threads = 63)
/// 5. `COMPUTE_WALKER` (SIMD32, inline parameter enabled, 1 thread/group)
/// 6. `PIPE_CONTROL` (CS stall + HDC/DC/cache/TLB flush + 64-bit post-sync fence write)
/// 7. `MI_BATCH_BUFFER_END`
pub fn encode_compute_batch(dst: &mut [u32], desc: &ComputeDispatchDesc) -> usize {
    let mut n = 0usize;
    let mut push = |w: u32| {
        dst[n] = w;
        n += 1;
    };

    // 1. PIPELINE_SELECT (GPGPU)
    push(PIPELINE_SELECT_GPGPU);
    push(MI_NOOP);

    // 2. STATE_BASE_ADDRESS (22 dwords) — MOCS=0 defers to PAT; L1 Cache Control = 1 (UC).
    let ind_lo = (desc.indirect_base_va as u32 & !0xFFF) | 1;
    let ind_hi = (desc.indirect_base_va >> 32) as u32;
    let isa_lo = (desc.instruction_base_va as u32 & !0xFFF) | 1;
    let isa_hi = (desc.instruction_base_va >> 32) as u32;

    push(STATE_BASE_ADDRESS_DW0); // dw0
    push(ind_lo); // dw1: General State Base lo + modify
    push(ind_hi); // dw2: General State Base hi
    push(1 << 23); // dw3: Stateless Data Port Access MOCS=0, L1=UC(1)
    push(ind_lo); // dw4: Surface State Base lo + modify
    push(ind_hi); // dw5: Surface State Base hi
    push(ind_lo); // dw6: Dynamic State Base lo + modify
    push(ind_hi); // dw7: Dynamic State Base hi
    push(ind_lo); // dw8: Indirect Object Base lo + modify
    push(ind_hi); // dw9: Indirect Object Base hi
    push(isa_lo); // dw10: Instruction Base lo + modify
    push(isa_hi); // dw11: Instruction Base hi
    push(0xFFFF_F001); // dw12: General State Buffer Size + modify
    push(0xFFFF_F001); // dw13: Dynamic State Buffer Size + modify
    push(0xFFFF_F001); // dw14: Indirect Object Buffer Size + modify
    push(0xFFFF_F001); // dw15: Instruction Buffer Size + modify
    push(ind_lo); // dw16: Bindless Surface Base lo + modify
    push(ind_hi); // dw17: Bindless Surface Base hi
    push(0); // dw18: Bindless Surface Size
    push(ind_lo); // dw19: Bindless Sampler Base lo + modify
    push(ind_hi); // dw20: Bindless Sampler Base hi
    push(0); // dw21: Bindless Sampler Size

    // 3. STATE_COMPUTE_MODE (3 dwords): Large GRF Mode = 0 (128 GRFs), mask bit 31 = 1.
    push(STATE_COMPUTE_MODE_DW0);
    push(1 << 31);
    push(0);

    // 4. CFE_STATE (6 dwords): Maximum Number of Threads = 63 (bits [31:16] of dw3).
    push(CFE_STATE_DW0);
    push(0); // dw1: scratch space buffer
    push(0); // dw2
    push(63 << 16); // dw3: max threads
    push(0); // dw4
    push(0); // dw5

    // 5. COMPUTE_WALKER (40 dwords: dw0 + 39-dword COMPUTE_WALKER_BODY).
    push(COMPUTE_WALKER_DW0); // cmd[0]
    push(0); // cmd[1] = body.dw0 (reserved)
    push(desc.indirect_data_len & 0x1FFFF); // cmd[2] = body.dw1 (Indirect Data Length)
    push(0); // cmd[3] = body.dw2 (Indirect Data Start Address = 0)
    // cmd[4] = body.dw3: SIMD Size=SIMT32(2) [31:30], Emit Inline=1 [25], Message SIMD=SIMT32(2) [18:17]
    push((2 << 30) | (1 << 25) | (2 << 17));
    push(0xFFFF_FFFF); // cmd[5] = body.dw4 (Execution Mask = all 32 lanes)
    push(desc.local_x_size.saturating_sub(1) & 0x3FF); // cmd[6] = body.dw5 (Local X Max)
    push(desc.num_groups_x); // cmd[7] = body.dw6 (TG X dim)
    push(1); // cmd[8] = body.dw7 (TG Y dim)
    push(1); // cmd[9] = body.dw8 (TG Z dim)
    for _ in 0..9 {
        push(0); // cmd[10..18] = body.dw9..17 (start X/Y/Z, partition, preempt, walker id)
    }
    // cmd[19..26] = body.dw18..25: INTERFACE_DESCRIPTOR_DATA (8 dwords)
    push(desc.kernel_start_offset & !0x3F); // idd[0]: Kernel Start Pointer [31:6]
    push(0); // idd[1]
    push(0); // idd[2]
    push(0); // idd[3]
    push(0); // idd[4]
    push((3 << 26) | 1); // idd[5]: TG Dispatch Size = 1 (3<<26), 1 thread per TG
    push(0); // idd[6]
    push(0); // idd[7]
    // cmd[27..31] = body.dw26..30: POSTSYNC_DATA (5 dwords, No Write — fence via PIPE_CONTROL)
    for _ in 0..5 {
        push(0);
    }
    // cmd[32..39] = body.dw31..38: Inline Data (8 dwords = 32 bytes)
    for &w in &desc.inline_data {
        push(w);
    }

    // 6. PIPE_CONTROL (6 dwords): CS stall + HDC/DC/cache flush + 64-bit post-sync fence write.
    push(PIPE_CONTROL_DW0 | PIPE_CONTROL_HDC_PIPELINE_FLUSH);
    push(
        PIPE_CONTROL_CS_STALL
            | PIPE_CONTROL_QW_WRITE
            | PIPE_CONTROL_FLUSH_ENABLE
            | PIPE_CONTROL_DC_FLUSH_ENABLE
            | PIPE_CONTROL_RENDER_TARGET_CACHE_FLUSH
            | PIPE_CONTROL_STATE_CACHE_INVALIDATE
            | PIPE_CONTROL_TEXTURE_CACHE_INVALIDATE
            | PIPE_CONTROL_INSTRUCTION_CACHE_INVALIDATE
            | PIPE_CONTROL_TLB_INVALIDATE,
    );
    push(desc.fence_va as u32);
    push((desc.fence_va >> 32) as u32);
    push(desc.fence_magic as u32);
    push((desc.fence_magic >> 32) as u32);

    // 7. MI_BATCH_BUFFER_END
    push(MI_BATCH_BUFFER_END);
    push(MI_NOOP);
    n
}

/// Summary of a live CCS0 `vecadd` compute shader selftest.
#[derive(Debug, Clone, Copy, Default)]
pub struct CcsSelftestReport {
    pub elements_verified: usize,
    pub isa_bytes: usize,
    pub ring_head: u32,
    pub ring_tail: u32,
}

/// Run the Gate M4C real Xe2-HPG shader proof (`vecadd(a, b, out)`) on CCS0 using a staged
/// `ocloc`-compiled ZEBin (`\EFI\INTEL\vecadd.bin`).
pub fn selftest_ccs_vecadd(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    ctb: &mut GucCtb,
    ppgtt: &mut Ppgtt,
    ccs_lrc: &mut Xe2Lrc,
    zebin_blob: &[u8],
    log: &mut impl Write,
    max_polls: u32,
) -> Result<CcsSelftestReport, CcsError> {
    const NUM_ELEMS: usize = 64; // 2 workgroups x 32 SIMD32 lanes
    let kernel = parse_zebin_kernel(zebin_blob)?;
    if kernel.isa.len() > PAGE_SIZE {
        return Err(CcsError::KernelTooLarge);
    }

    // Allocate 4 KiB coherent pages for batch, ISA, indirect payload, A, B, OUT, and fence.
    let batch_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;
    let mut isa_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;
    let mut indirect_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;
    let a_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;
    let b_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;
    let out_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;
    let fence_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;

    // Copy Xe2 ISA into instruction page.
    isa_buf.as_mut_slice()[..kernel.isa.len()].copy_from_slice(kernel.isa);

    // Populate input vectors A and B.
    {
        let a_u32 = unsafe { core::slice::from_raw_parts_mut(a_buf.ptr() as *mut u32, NUM_ELEMS) };
        let b_u32 = unsafe { core::slice::from_raw_parts_mut(b_buf.ptr() as *mut u32, NUM_ELEMS) };
        for i in 0..NUM_ELEMS {
            a_u32[i] = 0x1000_0000u32.wrapping_add((i as u32).wrapping_mul(17));
            b_u32[i] = 0x0002_0000u32.wrapping_add((i as u32).wrapping_mul(31));
        }
    }

    // Populate Indirect Data buffer matching `ocloc -device bmg` `vecadd(a, b, out)` ABI:
    //   +0x00..0x08: arg2 (`out` 64-bit GPU VA, loaded into r3.0:q)
    //   +0x20..0x60: per-thread `local_id` (`[0u16, 1, ..., 31]`, loaded into r1.0..r1.31:uw)
    {
        let ind = indirect_buf.as_mut_slice();
        ind[0..8].copy_from_slice(&GPU_VA_CCS_DATA_OUT.to_le_bytes());
        for lane in 0..32u16 {
            let off = 0x20 + (lane as usize) * 2;
            ind[off..off + 2].copy_from_slice(&lane.to_le_bytes());
        }
    }

    // Inline Data (32 bytes loaded into r1 -> moved to r2 by kernel prologue):
    //   +0..12: global_id_offset = (0, 0, 0)
    //   +16..24: arg0 (`a` GPU VA)
    //   +24..32: arg1 (`b` GPU VA)
    let inline_data: [u32; 8] = [
        0,
        0,
        0,
        0,
        GPU_VA_CCS_DATA_A as u32,
        (GPU_VA_CCS_DATA_A >> 32) as u32,
        GPU_VA_CCS_DATA_B as u32,
        (GPU_VA_CCS_DATA_B >> 32) as u32,
    ];

    // Encode compute dispatch batch buffer.
    let batch_dwords = {
        let slice = unsafe {
            core::slice::from_raw_parts_mut(batch_buf.ptr() as *mut u32, PAGE_SIZE / 4)
        };
        encode_compute_batch(
            slice,
            &ComputeDispatchDesc {
                instruction_base_va: GPU_VA_CCS_ISA,
                indirect_base_va: GPU_VA_CCS_INDIRECT,
                kernel_start_offset: 0,
                indirect_data_len: 0x80,
                num_groups_x: (NUM_ELEMS / 32) as u32,
                local_x_size: 32,
                inline_data,
                fence_va: GPU_VA_CCS_FENCE,
                fence_magic: CCS_VECADD_FENCE_MAGIC,
            },
        )
    };
    let _ = batch_dwords;

    // Flush all buffers and map into PPGTT with UC 1-way CPU coherent PAT.
    for (va, buf) in [
        (GPU_VA_CCS_BATCH, &batch_buf),
        (GPU_VA_CCS_ISA, &isa_buf),
        (GPU_VA_CCS_INDIRECT, &indirect_buf),
        (GPU_VA_CCS_DATA_A, &a_buf),
        (GPU_VA_CCS_DATA_B, &b_buf),
        (GPU_VA_CCS_DATA_OUT, &out_buf),
        (GPU_VA_CCS_FENCE, &fence_buf),
    ] {
        clflush_range(buf.ptr(), buf.len());
        ppgtt
            .map_sysmem_4k(dma, va, buf.phys(), PAGE_SIZE, PAT_IDX_SYSMEM_UC_COH1)
            .map_err(CcsError::Ppgtt)?;
    }

    // Register CCS0 LRC and submit batch buffer.
    register_context(bar0, ctb, ccs_lrc, max_polls).map_err(CcsError::Submit)?;
    let _ = writeln!(
        log,
        "[bmg]  registered CCS{} LRC guc_id={} desc={:#018x} isa={}B",
        ccs_lrc.engine.instance(),
        ccs_lrc.guc_id,
        ccs_lrc.descriptor(),
        kernel.isa.len()
    );

    emit_mi_batch_buffer_start(ccs_lrc, GPU_VA_CCS_BATCH).map_err(CcsError::Lrc)?;
    schedule_context(bar0, ctb, ccs_lrc, max_polls).map_err(CcsError::Submit)?;

    wait_fence_eq(
        bar0,
        ccs_lrc.engine.mmio_base(),
        fence_buf.ptr() as *const u64,
        CCS_VECADD_FENCE_MAGIC,
        max_polls,
    )
    .map_err(CcsError::Submit)?;

    // Verify all NUM_ELEMS outputs written by the Xe2 EU threads!
    clflush_range(out_buf.ptr(), NUM_ELEMS * 4);
    let out_ptr = out_buf.ptr() as *const u32;
    for i in 0..NUM_ELEMS {
        let a = 0x1000_0000u32.wrapping_add((i as u32).wrapping_mul(17));
        let b = 0x0002_0000u32.wrapping_add((i as u32).wrapping_mul(31));
        let expected = a.wrapping_add(b);
        let observed = unsafe { core::ptr::read_volatile(out_ptr.add(i)) };
        if observed != expected {
            return Err(CcsError::ResultMismatch {
                index: i,
                expected,
                observed,
            });
        }
    }

    let (ring_head, ring_tail, _) = read_engine_ring_regs(bar0, ccs_lrc.engine.mmio_base());
    let _ = writeln!(
        log,
        "[bmg]  ccs_vecadd=OK elems={} isa={}B ring_head={:#x} ring_tail={:#x}",
        NUM_ELEMS,
        kernel.isa.len(),
        ring_head,
        ring_tail
    );

    Ok(CcsSelftestReport {
        elements_verified: NUM_ELEMS,
        isa_bytes: kernel.isa.len(),
        ring_head,
        ring_tail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_xe2_compute_batch_structure() {
        let mut buf = [0u32; 128];
        let count = encode_compute_batch(
            &mut buf,
            &ComputeDispatchDesc {
                instruction_base_va: GPU_VA_CCS_ISA,
                indirect_base_va: GPU_VA_CCS_INDIRECT,
                kernel_start_offset: 0,
                indirect_data_len: 0x80,
                num_groups_x: 2,
                local_x_size: 32,
                inline_data: [0, 0, 0, 0, 0x1000, 0, 0x2000, 0],
                fence_va: GPU_VA_CCS_FENCE,
                fence_magic: CCS_VECADD_FENCE_MAGIC,
            },
        );
        // 2 (PIPELINE_SELECT+NOOP) + 22 (SBA) + 3 (SCM) + 6 (CFE) + 40 (WALKER) + 6 (PC) + 2 (BBE+NOOP) = 81 dwords
        assert_eq!(count, 81);
        assert_eq!(buf[0], PIPELINE_SELECT_GPGPU);
        assert_eq!(buf[2], STATE_BASE_ADDRESS_DW0);
        assert_eq!(buf[24], STATE_COMPUTE_MODE_DW0);
        assert_eq!(buf[27], CFE_STATE_DW0);
        assert_eq!(buf[33], COMPUTE_WALKER_DW0);
        assert_eq!(buf[33 + 36], 0x1000);
        assert_eq!(buf[33 + 38], 0x2000);
        assert_eq!(buf[79], MI_BATCH_BUFFER_END);
    }
}
