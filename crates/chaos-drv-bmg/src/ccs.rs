//! Clean-room Intel Battlemage (Xe2-HPG) Compute Command Streamer (CCS0) dispatch pipeline,
//! ZEBin ELF64 kernel loader, and reusable multi-kernel VRAM compute runtime (`PIPELINE_SELECT`,
//! `STATE_BASE_ADDRESS`, `STATE_COMPUTE_MODE`, `CFE_STATE`, `COMPUTE_WALKER`,
//! `INTERFACE_DESCRIPTOR_DATA`, `PIPE_CONTROL`).
//!
//! Command bit layouts follow Mesa's MIT-licensed `src/intel/genxml/xe2.xml` and `gen125.xml`.

use core::fmt::Write;

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::ctb::GucCtb;
use crate::ggtt::{PAT_IDX_SYSMEM_UC_COH1, PAT_IDX_VRAM_UC, PAT_IDX_VRAM_WB, clflush_range};
use crate::lrc::{LrcError, MI_BATCH_BUFFER_END, MI_NOOP, Xe2Lrc};
use crate::ppgtt::{HUGE_PAGE_2M, Ppgtt, PpgttError};
use crate::submit::{
    PIPE_CONTROL_CS_STALL, PIPE_CONTROL_DC_FLUSH_ENABLE, PIPE_CONTROL_DW0,
    PIPE_CONTROL_FLUSH_ENABLE, PIPE_CONTROL_FLUSH_LLC, PIPE_CONTROL_HDC_PIPELINE_FLUSH,
    PIPE_CONTROL_INSTRUCTION_CACHE_INVALIDATE, PIPE_CONTROL_L3_RO_CACHE_INVALIDATE,
    PIPE_CONTROL_QW_WRITE, PIPE_CONTROL_RENDER_TARGET_CACHE_FLUSH,
    PIPE_CONTROL_STATE_CACHE_INVALIDATE, PIPE_CONTROL_TEXTURE_CACHE_INVALIDATE,
    PIPE_CONTROL_TLB_INVALIDATE, PIPE_CONTROL_UNTYPED_DATAPORT_FLUSH, SubmitError,
    emit_mi_batch_buffer_start, emit_mi_flush_dw_qw, emit_xy_fast_copy_blt_linear,
    read_engine_ring_regs, register_context, schedule_context, wait_fence_eq,
    wait_fence_eq_timeout_us,
};

/// Intel Graphics ZEBin ELF `e_machine` identifier (`0xCD` = 205).
pub const EM_INTELGT: u16 = 0x00CD;

/// Xe2 CCS compute command headers (`xe2.xml` / `gen125.xml`).
pub const PIPELINE_SELECT_GPGPU: u32 = (3 << 29) | (1 << 27) | (1 << 24) | (4 << 16) | (3 << 8) | 2;
pub const STATE_BASE_ADDRESS_DW0: u32 = (3 << 29) | (0 << 27) | (1 << 24) | (1 << 16) | (22 - 2);
pub const STATE_COMPUTE_MODE_DW0: u32 = (3 << 29) | (0 << 27) | (1 << 24) | (5 << 16) | (3 - 2);
pub const CFE_STATE_DW0: u32 = (3 << 29) | (2 << 27) | (2 << 24) | (0 << 18) | (6 - 2);
pub const COMPUTE_WALKER_DW0: u32 = (3 << 29) | (2 << 27) | (2 << 24) | (2 << 18) | (40 - 2);
/// `COMPUTE_WALKER` DW0 bit 14: `Systolic Mode Enable` (required for Xe2 XMX `dpas`).
pub const COMPUTE_WALKER_SYSTOLIC_ENABLE: u32 = 1 << 14;

/// Fixed PPGTT GPU virtual addresses for the standalone `selftest_ccs_vecadd` arena.
pub const GPU_VA_CCS_BATCH: u64 = 0x0000_0003_0000_0000;
pub const GPU_VA_CCS_ISA: u64 = 0x0000_0003_0010_0000;
pub const GPU_VA_CCS_INDIRECT: u64 = 0x0000_0003_0020_0000;
pub const GPU_VA_CCS_DATA_A: u64 = 0x0000_0003_0030_0000;
pub const GPU_VA_CCS_DATA_B: u64 = 0x0000_0003_0040_0000;
pub const GPU_VA_CCS_DATA_OUT: u64 = 0x0000_0003_0050_0000;
pub const GPU_VA_CCS_FENCE: u64 = 0x0000_0003_0060_0000;

/// Fixed PPGTT GPU virtual addresses for the reusable multi-kernel `CcsRuntime`.
pub const GPU_VA_CCS_RT_BATCH: u64 = 0x0000_0004_0000_0000;
pub const GPU_VA_CCS_RT_INDIRECT: u64 = 0x0000_0004_0004_0000;
pub const GPU_VA_CCS_RT_FENCE: u64 = 0x0000_0004_0010_0000;
pub const GPU_VA_CCS_RT_ISA_BASE: u64 = 0x0000_0004_0020_0000;
pub const GPU_VA_CCS_RT_ARENA_BASE: u64 = 0x0000_0004_0100_0000;
/// Fixed PPGTT VAs for double-buffered BCS0 non-ReBAR DMA staging buffers (2 x 4 MiB coherent
/// sysmem) and the BCS0 completion fence page.
pub const GPU_VA_BCS_STAGING: u64 = 0x0000_0005_0000_0000;
pub const GPU_VA_BCS_STAGING_1: u64 = 0x0000_0005_0040_0000;
pub const GPU_VA_BCS_FENCE: u64 = 0x0000_0005_0080_0000;
/// Linear 2 MiB-page PPGTT mirror of `[0 .. usable_vram_size)` used by BCS0 DMA (`PAT_IDX_VRAM_UC`).
pub const GPU_VA_VRAM_LINEAR_BASE: u64 = 0x0000_0100_0000_0000;

/// BAR2 VRAM layout for the reusable `CcsRuntime` (starts at 16 MiB into GDDR6).
pub const VRAM_CCS_ISA_BASE: u64 = 0x0100_0000;
pub const VRAM_CCS_ARENA_BASE: u64 = 0x0120_0000;
/// Number of distinct kernel ISA slots in `CcsRuntime` (32 x 64 KiB = 2 MiB total).
/// Maximum kernel slots in [`CcsRuntime`] (`96 * 64 KiB = 6 MiB`, well inside the `16 MiB` ISA window before `0x0200_0000`).
pub const MAX_KERNEL_SLOTS: usize = 96;
pub const KERNEL_SLOT_STRIDE: usize = 64 * 1024;
/// Size of the CCS0 batch buffer (128 KiB = 32,768 dwords, ~700 chained walkers per submission).
pub const CCS_BATCH_BYTES: usize = 128 * 1024;
/// Size of the CCS0 indirect payload buffer (`512 KiB`, supports up to ~880 ESIMD `simd=1` walkers per chain).
pub const CCS_INDIRECT_BYTES: usize = 512 * 1024;
/// Size of the reusable coherent sysmem compute RPC arena (256 KiB: covers 0x00000..0x40000).
pub const CCS_ARENA_BYTES: usize = 256 * 1024;
/// Size of each coherent sysmem BCS0 DMA staging buffer (4 MiB; double-buffered = 8 MiB total).
pub const BCS_STAGING_BYTES: usize = 4 * 1024 * 1024;
/// Row pitch for bulk `XY_FAST_COPY_BLT` transfers (16 KiB = 4096 dwords/row; 4 MiB = 256 rows).
const BCS_BLT_ROW_BYTES: usize = 16 * 1024;
/// Maximum payload bytes per single BCS0 staging pass (reserves 32 B for 16-byte head/tail RMW).
const BCS_MAX_CHUNK_BYTES: usize = BCS_STAGING_BYTES - 32;

/// Default wall-clock timeout for a single CCS0 dispatch/chain submission (`30 s`).
pub const DEFAULT_DISPATCH_TIMEOUT_US: u64 = 30_000_000;
/// Default wall-clock timeout for a single BCS0 DMA chunk (`15 s`, when `set_clock_us` is configured).
pub const DEFAULT_BCS_TIMEOUT_US: u64 = 15_000_000;

/// Completion fence magic written by CCS0 `PIPE_CONTROL` after `COMPUTE_WALKER` finishes.
pub const CCS_VECADD_FENCE_MAGIC: u64 = 0xB70C_CC50_C0DE_0001;
const CCS_RT_FENCE_PREFIX: u64 = 0xB70C_CC51_0000_0000;
const BCS_DMA_FENCE_PREFIX: u64 = 0xB70B_C5D0_0000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CcsError {
    InvalidZebin,
    KernelTooLarge,
    /// Kernel `.ze_info` reported non-zero register spill (`spill_mem_size > 0`), which is
    /// rejected because `CFE_STATE` has no scratch buffer bound (zero-spill build gate).
    RegisterSpill(u32),
    InvalidSlot,
    KernelNotLoaded,
    InvalidVramRange,
    /// Attempted to transfer VRAM outside the CPU-visible BAR2 window without a BCS0 mover.
    BcsNotConfigured,
    IndirectTooLarge,
    BatchFull,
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

/// Xe2 execution SIMD width (`xe2.xml` `COMPUTE_WALKER_BODY.SIMD Size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdWidth {
    /// Xe2 ESIMD scalar-thread mode (`simd_size: 1`, `SingleProgramFlow = 1`, encoded as SIMD32).
    Simd1,
    Simd16,
    Simd32,
}

impl SimdWidth {
    #[inline]
    pub const fn encode(self) -> u32 {
        match self {
            Self::Simd1 => 2,
            Self::Simd16 => 1,
            Self::Simd32 => 2,
        }
    }

    #[inline]
    pub const fn exec_mask(self) -> u32 {
        match self {
            Self::Simd1 => 0xFFFF_FFFF,
            Self::Simd16 => 0x0000_FFFF,
            Self::Simd32 => 0xFFFF_FFFF,
        }
    }

    #[inline]
    pub const fn is_esimd(self) -> bool {
        matches!(self, Self::Simd1)
    }
}

/// Encode SLM byte size to Xe2 `INTERFACE_DESCRIPTOR_DATA.Shared Local Memory Size` (`[20:16]`).
#[inline]
pub const fn encode_xe2_slm_size(bytes: u32) -> u8 {
    if bytes == 0 {
        0
    } else if bytes <= 1024 {
        1
    } else if bytes <= 2048 {
        2
    } else if bytes <= 4096 {
        3
    } else if bytes <= 8192 {
        4
    } else if bytes <= 16384 {
        5
    } else if bytes <= 32768 {
        6
    } else if bytes <= 65536 {
        7
    } else if bytes <= 98304 {
        10
    } else {
        11
    }
}

/// Encode SLM byte size to Xe2 `INTERFACE_DESCRIPTOR_DATA.Preferred SLM Allocation Size` (`dw7[3:0]`).
/// Required on Xe2 (`xe2.xml` `PREF_SLM_ALLOCATION_SIZE`): must be >= requested SLM size whenever
/// `Shared Local Memory Size > 0`, otherwise the thread dispatcher stalls waiting for 0 KiB SLM.
#[inline]
pub const fn encode_xe2_pref_slm_size(bytes: u32) -> u8 {
    if bytes == 0 {
        0 // SLM_ENCODES_0K
    } else if bytes <= 16_384 {
        1 // SLM_ENCODES_16K
    } else if bytes <= 32_768 {
        2 // SLM_ENCODES_32K
    } else if bytes <= 65_536 {
        3 // SLM_ENCODES_64K
    } else if bytes <= 98_304 {
        4 // SLM_ENCODES_96K
    } else {
        5 // SLM_ENCODES_128K
    }
}

/// Parsed subset of Intel ZEBin `.ze_info` YAML `execution_env` metadata.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZeInfoMeta {
    pub found: bool,
    pub grf_count: u16,
    pub simd_size: u8,
    pub slm_size: u32,
    pub spill_mem_size: u32,
    pub barrier_count: u8,
    pub has_dpas: bool,
    pub inline_data_payload_size: u16,
    pub req_wg_size: [u32; 3],
    /// Cross-thread payload byte offset of `arg_bypointer` (`arg_index == 0`), used for ESIMD indirect packing.
    pub arg0_offset: u16,
    /// Total cross-thread payload byte size across all `payload_arguments` (rounded up to 32 B for ESIMD).
    pub ct_size: u16,
}

/// Extracted `.text.<kernel>` Xe2 ISA slice and `.ze_info` metadata from an `ocloc` ZEBin ELF64 blob.
#[derive(Debug, Clone, Copy)]
pub struct ZebinKernel<'a> {
    pub isa: &'a [u8],
    pub ze_info: ZeInfoMeta,
}

fn parse_ascii_u32(bytes: &[u8]) -> Option<u32> {
    let mut i = 0;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    let start = i;
    let mut val = 0u32;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val
            .checked_mul(10)?
            .checked_add((bytes[i] - b'0') as u32)?;
        i += 1;
    }
    if i > start { Some(val) } else { None }
}

fn parse_yaml_u32_triple(bytes: &[u8]) -> Option<[u32; 3]> {
    let mut out = [0u32; 3];
    let mut idx = 0usize;
    let mut i = 0usize;
    while i < bytes.len() && idx < 3 {
        if bytes[i].is_ascii_digit() {
            let mut v = 0u32;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                v = v.saturating_mul(10).saturating_add((bytes[i] - b'0') as u32);
                i += 1;
            }
            out[idx] = v;
            idx += 1;
        } else {
            i += 1;
        }
    }
    if idx == 3 { Some(out) } else { None }
}

/// Minimal `#![no_std]` parser for Intel ZEBin `.ze_info` YAML `execution_env` and
/// `per_thread_memory_buffers` fields (catches both `spill_size` and legacy `spill_mem_size`,
/// plus `type: scratch` per-thread scratch buffers emitted by `ocloc` ZEBin v1.73+).
pub fn parse_ze_info(yaml: &[u8]) -> ZeInfoMeta {
    let mut meta = ZeInfoMeta {
        found: true,
        ..ZeInfoMeta::default()
    };
    let mut in_ptmb = false;
    let mut ptmb_is_scratch = false;
    let mut in_payload_args = false;
    let mut cur_arg_is_ptr = false;
    let mut cur_arg_off = 0u32;
    let mut has_arg0 = false;
    for raw_line in yaml.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let mut s = 0usize;
        while s < line.len() && (line[s] == b' ' || line[s] == b'\t' || line[s] == b'-') {
            s += 1;
        }
        let trimmed = &line[s..];
        let Some(colon) = trimmed.iter().position(|&b| b == b':') else {
            continue;
        };
        let key = &trimmed[..colon];
        let val = &trimmed[colon + 1..];
        match key {
            b"per_thread_memory_buffers" => {
                in_ptmb = true;
                ptmb_is_scratch = false;
                in_payload_args = false;
                cur_arg_is_ptr = false;
            }
            b"payload_arguments" => {
                in_ptmb = false;
                ptmb_is_scratch = false;
                in_payload_args = true;
                cur_arg_is_ptr = false;
            }
            b"execution_env"
            | b"per_thread_payload_arguments"
            | b"user_attributes"
            | b"kernels_misc_info"
            | b"name" => {
                in_ptmb = false;
                ptmb_is_scratch = false;
                in_payload_args = false;
                cur_arg_is_ptr = false;
            }
            b"arg_type" if in_payload_args => {
                let mut i = 0;
                while i < val.len() && (val[i] == b' ' || val[i] == b'\t') {
                    i += 1;
                }
                cur_arg_is_ptr = val[i..].starts_with(b"arg_bypointer");
                cur_arg_off = 0;
            }
            b"offset" if in_payload_args => {
                if let Some(v) = parse_ascii_u32(val) {
                    cur_arg_off = v;
                    if cur_arg_is_ptr && !has_arg0 {
                        meta.arg0_offset = v as u16;
                        has_arg0 = true;
                    }
                }
            }
            b"size" if in_payload_args => {
                if let Some(v) = parse_ascii_u32(val) {
                    let end = cur_arg_off.saturating_add(v) as u16;
                    meta.ct_size = meta.ct_size.max(end);
                }
            }
            b"type" if in_ptmb => {
                let mut i = 0;
                while i < val.len() && (val[i] == b' ' || val[i] == b'\t') {
                    i += 1;
                }
                ptmb_is_scratch = val[i..].starts_with(b"scratch");
            }
            b"size" if in_ptmb && ptmb_is_scratch => {
                if let Some(v) = parse_ascii_u32(val) {
                    meta.spill_mem_size = meta.spill_mem_size.max(v);
                }
            }
            b"grf_count" => {
                if let Some(v) = parse_ascii_u32(val) {
                    meta.grf_count = v as u16;
                }
            }
            b"simd_size" => {
                if let Some(v) = parse_ascii_u32(val) {
                    meta.simd_size = v as u8;
                }
            }
            b"slm_size" => {
                if let Some(v) = parse_ascii_u32(val) {
                    meta.slm_size = v;
                }
            }
            b"spill_size" | b"spill_mem_size" => {
                if let Some(v) = parse_ascii_u32(val) {
                    meta.spill_mem_size = meta.spill_mem_size.max(v);
                }
            }
            b"barrier_count" => {
                if let Some(v) = parse_ascii_u32(val) {
                    meta.barrier_count = v as u8;
                }
            }
            b"inline_data_payload_size" => {
                if let Some(v) = parse_ascii_u32(val) {
                    meta.inline_data_payload_size = v as u16;
                }
            }
            b"has_dpas" => {
                let mut i = 0;
                while i < val.len() && (val[i] == b' ' || val[i] == b'\t') {
                    i += 1;
                }
                let t = &val[i..];
                meta.has_dpas = t.starts_with(b"true") || t.starts_with(b"1");
            }
            b"required_work_group_size" => {
                if let Some(triple) = parse_yaml_u32_triple(val) {
                    meta.req_wg_size = triple;
                }
            }
            _ => {}
        }
    }
    meta
}

/// Minimal clean-room ELF64 parser extracting the first `.text.*` section and `.ze_info`
/// metadata from an Intel ZEBin.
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
        .checked_add(
            e_shnum
                .checked_mul(e_shentsize)
                .ok_or(CcsError::InvalidZebin)?,
        )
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

    let mut isa: Option<&[u8]> = None;
    let mut ze_info = ZeInfoMeta::default();

    for idx in 0..e_shnum {
        let sh = e_shoff + idx * e_shentsize;
        let name_off = rd32(sh) as usize;
        let sh_offset = rd64(sh + 24) as usize;
        let sh_size = rd64(sh + 32) as usize;
        if name_off >= shstrtab.len() || sh_size == 0 {
            continue;
        }
        let name_tail = &shstrtab[name_off..];
        let name_len = name_tail
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_tail.len());
        let name = &name_tail[..name_len];

        let end = sh_offset
            .checked_add(sh_size)
            .ok_or(CcsError::InvalidZebin)?;
        if end > blob.len() {
            return Err(CcsError::InvalidZebin);
        }

        if isa.is_none() && name.starts_with(b".text.") {
            isa = Some(&blob[sh_offset..end]);
        } else if !ze_info.found && name == b".ze_info" {
            ze_info = parse_ze_info(&blob[sh_offset..end]);
        }
    }

    let isa = isa.ok_or(CcsError::InvalidZebin)?;
    Ok(ZebinKernel { isa, ze_info })
}

/// Static execution profile of a loaded Xe2 compute kernel (matches `.ze_info` `execution_env`).
#[derive(Debug, Clone, Copy)]
pub struct KernelConfig {
    pub simd: SimdWidth,
    pub large_grf: bool,
    pub systolic: bool,
    pub l1_uncached: bool,
    pub slm_bytes: u32,
    pub num_barriers_enc: u8,
    pub threads_per_tg: u16,
    pub max_threads: u16,
    pub local_size: [u32; 3],
}

impl KernelConfig {
    /// Standard 1-thread SIMD32 kernel (128 GRFs, no SLM/barriers, L1 UC for coherent RPC).
    pub const fn simd32_rpc(slm_bytes: u32) -> Self {
        Self {
            simd: SimdWidth::Simd32,
            large_grf: false,
            systolic: false,
            l1_uncached: true,
            slm_bytes,
            num_barriers_enc: 0,
            threads_per_tg: 1,
            max_threads: 511,
            local_size: [32, 1, 1],
        }
    }

    /// Xe2 XMX systolic SIMD16 kernel (128 GRFs, L1 WBP cached, full GT thread concurrency).
    pub const fn simd16_xmx() -> Self {
        Self {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: true,
            l1_uncached: false,
            slm_bytes: 0,
            num_barriers_enc: 0,
            threads_per_tg: 1,
            max_threads: 2047,
            local_size: [16, 1, 1],
        }
    }
}

/// Parameters for building a complete Xe2 CCS0 `COMPUTE_WALKER` dispatch batch buffer.
#[derive(Debug, Clone, Copy)]
pub struct ComputeDispatchDesc {
    pub instruction_base_va: u64,
    pub indirect_base_va: u64,
    pub kernel_start_offset: u32,
    pub indirect_data_len: u32,
    pub simd: SimdWidth,
    pub large_grf: bool,
    pub systolic: bool,
    pub l1_uncached: bool,
    pub slm_size_enc: u8,
    pub pref_slm_size_enc: u8,
    pub num_barriers_enc: u8,
    pub threads_per_tg: u16,
    pub max_threads: u16,
    pub num_groups_x: u32,
    pub num_groups_y: u32,
    pub num_groups_z: u32,
    pub local_x_size: u32,
    pub local_y_size: u32,
    pub local_z_size: u32,
    pub inline_data: [u32; 8],
    pub fence_va: u64,
    pub fence_magic: u64,
}

/// Controls which optional pipeline state & invalidation commands are emitted in a CCS0 batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchFlags {
    /// Emit `PIPELINE_SELECT`, `STATE_BASE_ADDRESS`, `STATE_COMPUTE_MODE`, and `CFE_STATE`.
    /// Only needed on the first dispatch or when `l1_uncached`/`large_grf`/`max_threads` change.
    pub emit_pipeline_state: bool,
    /// Invalidate EU instruction & state caches in `PIPE_CONTROL` (needed after loading a kernel).
    pub invalidate_icache: bool,
    /// Invalidate GPU PPGTT TLB in `PIPE_CONTROL` (needed after mapping new VRAM/sysmem pages).
    pub invalidate_tlb: bool,
    /// Invalidate L3/data caches before dispatch (needed after CPU BAR2 or BCS0 DMA writes to VRAM).
    pub invalidate_vram_cache: bool,
}

impl BatchFlags {
    pub const FULL: Self = Self {
        emit_pipeline_state: true,
        invalidate_icache: true,
        invalidate_tlb: true,
        invalidate_vram_cache: true,
    };

    pub const SLIM: Self = Self {
        emit_pipeline_state: false,
        invalidate_icache: false,
        invalidate_tlb: false,
        invalidate_vram_cache: false,
    };
}

fn push_pipeline_state(dst: &mut [u32], n: &mut usize, desc: &ComputeDispatchDesc) {
    let mut push = |w: u32| {
        dst[*n] = w;
        *n += 1;
    };

    // 1. PIPELINE_SELECT (GPGPU)
    push(PIPELINE_SELECT_GPGPU);
    push(MI_NOOP);

    // 2. STATE_BASE_ADDRESS (22 dwords) — MOCS=0 defers to PAT; L1 Cache Control: 1=UC, 0=WBP.
    let ind_lo = (desc.indirect_base_va as u32 & !0xFFF) | 1;
    let ind_hi = (desc.indirect_base_va >> 32) as u32;
    let isa_lo = (desc.instruction_base_va as u32 & !0xFFF) | 1;
    let isa_hi = (desc.instruction_base_va >> 32) as u32;
    let sba_dw3 = if desc.l1_uncached { 1u32 << 23 } else { 0u32 };

    push(STATE_BASE_ADDRESS_DW0); // dw0
    push(ind_lo); // dw1: General State Base lo + modify
    push(ind_hi); // dw2: General State Base hi
    push(sba_dw3); // dw3: Stateless Data Port Access MOCS=0, L1=UC(1) or WBP(0)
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

    // 3. STATE_COMPUTE_MODE (3 dwords): Large GRF Mode [15], mask bit [31] = 1.
    push(STATE_COMPUTE_MODE_DW0);
    push((1u32 << 31) | if desc.large_grf { 1u32 << 15 } else { 0u32 });
    push(0);

    // 4. CFE_STATE (6 dwords): Maximum Number of Threads in bits [31:16] of dw3.
    let max_threads = (desc.max_threads.max(1) as u32) << 16;
    push(CFE_STATE_DW0);
    push(0); // dw1: scratch space buffer
    push(0); // dw2
    push(max_threads); // dw3: max threads
    push(0); // dw4
    push(0); // dw5
}

fn push_compute_walker(
    dst: &mut [u32],
    n: &mut usize,
    desc: &ComputeDispatchDesc,
    indirect_start_offset: u32,
) {
    let mut push = |w: u32| {
        dst[*n] = w;
        *n += 1;
    };

    // COMPUTE_WALKER (40 dwords: dw0 + 39-dword COMPUTE_WALKER_BODY).
    let walker_dw0 = COMPUTE_WALKER_DW0
        | if desc.systolic {
            COMPUTE_WALKER_SYSTOLIC_ENABLE
        } else {
            0
        };
    let simd_enc = desc.simd.encode();
    let local_dims = (desc.local_x_size.saturating_sub(1) & 0x3FF)
        | ((desc.local_y_size.saturating_sub(1) & 0x3FF) << 10)
        | ((desc.local_z_size.saturating_sub(1) & 0x3FF) << 20);
    let threads = desc.threads_per_tg.max(1) as u32;
    let tg_disp: u32 = if threads <= 1 {
        3 // TG size 1
    } else if threads <= 2 {
        2 // TG size 2
    } else if threads <= 4 {
        1 // TG size 4
    } else {
        0 // TG size 8
    };
    let idd_dw5 = ((desc.num_barriers_enc as u32 & 0x7) << 28)
        | ((tg_disp & 0x3) << 26)
        | ((desc.slm_size_enc as u32 & 0x1F) << 16)
        | (threads & 0x3FF);

    push(walker_dw0); // cmd[0]
    push(0); // cmd[1] = body.dw0 (reserved)
    push(desc.indirect_data_len & 0x1FFFF); // cmd[2] = body.dw1 (Indirect Data Length)
    push(indirect_start_offset & !0x3F); // cmd[3] = body.dw2 (Indirect Data Start Address, 64B aligned)
    // cmd[4] = body.dw3: SIMD Size [31:30], Emit Inline [25] (0 for ESIMD indirect), Message SIMD [18:17]
    let emit_inline = if desc.simd.is_esimd() { 0u32 } else { 1u32 << 25 };
    push((simd_enc << 30) | emit_inline | (simd_enc << 17));
    push(desc.simd.exec_mask()); // cmd[5] = body.dw4 (Execution Mask)
    push(local_dims); // cmd[6] = body.dw5 (Local X/Y/Z Max)
    push(desc.num_groups_x.max(1)); // cmd[7] = body.dw6 (TG X dim)
    push(desc.num_groups_y.max(1)); // cmd[8] = body.dw7 (TG Y dim)
    push(desc.num_groups_z.max(1)); // cmd[9] = body.dw8 (TG Z dim)
    for _ in 0..9 {
        push(0); // cmd[10..18] = body.dw9..17 (start X/Y/Z, partition, preempt, walker id)
    }
    // cmd[19..26] = body.dw18..25: INTERFACE_DESCRIPTOR_DATA (8 dwords)
    push(desc.kernel_start_offset & !0x3F); // idd[0]: Kernel Start Pointer [31:6]
    push(0); // idd[1]
    // idd[2] bit 18 (IDD bit 82): SingleProgramFlow = 1 required for Xe2 ESIMD (`simd_size: 1`).
    push(if desc.simd.is_esimd() { 1u32 << 18 } else { 0 }); // idd[2]
    push(0); // idd[3]
    push(0); // idd[4]
    push(idd_dw5); // idd[5]: Barriers, TG Dispatch Size, SLM Size, Threads/TG
    push(0); // idd[6]
    push(desc.pref_slm_size_enc as u32 & 0xF); // idd[7]: Preferred SLM Allocation Size [3:0]
    // cmd[27..31] = body.dw26..30: POSTSYNC_DATA (5 dwords, No Write — fence via PIPE_CONTROL)
    for _ in 0..5 {
        push(0);
    }
    // cmd[32..39] = body.dw31..38: Inline Data (8 dwords = 32 bytes)
    for &w in &desc.inline_data {
        push(w);
    }
}

fn push_pipe_control(
    dst: &mut [u32],
    n: &mut usize,
    fence: Option<(u64, u64)>,
    invalidate_icache: bool,
    invalidate_tlb: bool,
) {
    let mut push = |w: u32| {
        dst[*n] = w;
        *n += 1;
    };

    let mut dw1 = PIPE_CONTROL_CS_STALL | PIPE_CONTROL_DC_FLUSH_ENABLE;
    // Inter-walker CCS compute barriers only need compute dataport/L1->L2 visibility (CS_STALL +
    // DC_FLUSH + HDC_PIPELINE_FLUSH + UNTYPED_DATAPORT_FLUSH + L3_RO_CACHE_INVALIDATE), skipping
    // 3D render-target/tile cache flushes and LLC drain until fenced batch completion.
    if fence.is_some() || invalidate_icache || invalidate_tlb {
        dw1 |= PIPE_CONTROL_FLUSH_ENABLE
            | PIPE_CONTROL_RENDER_TARGET_CACHE_FLUSH
            | PIPE_CONTROL_FLUSH_LLC;
    }
    if fence.is_some() {
        dw1 |= PIPE_CONTROL_QW_WRITE;
    }
    if invalidate_icache {
        dw1 |= PIPE_CONTROL_STATE_CACHE_INVALIDATE
            | PIPE_CONTROL_TEXTURE_CACHE_INVALIDATE
            | PIPE_CONTROL_INSTRUCTION_CACHE_INVALIDATE;
    }
    if invalidate_tlb {
        dw1 |= PIPE_CONTROL_TLB_INVALIDATE;
    }

    push(
        PIPE_CONTROL_DW0
            | PIPE_CONTROL_HDC_PIPELINE_FLUSH
            | PIPE_CONTROL_L3_RO_CACHE_INVALIDATE
            | PIPE_CONTROL_UNTYPED_DATAPORT_FLUSH,
    );
    push(dw1);
    if let Some((fence_va, fence_magic)) = fence {
        push(fence_va as u32);
        push((fence_va >> 32) as u32);
        push(fence_magic as u32);
        push((fence_magic >> 32) as u32);
    } else {
        push(0);
        push(0);
        push(0);
        push(0);
    }
}

/// Write an Xe2 CCS0 compute dispatch batch into `dst` with explicit state/invalidation control.
pub fn encode_compute_batch_ex(
    dst: &mut [u32],
    desc: &ComputeDispatchDesc,
    flags: BatchFlags,
) -> usize {
    let mut n = 0usize;
    if flags.emit_pipeline_state {
        push_pipeline_state(dst, &mut n, desc);
    }
    if flags.invalidate_icache || flags.invalidate_tlb || flags.invalidate_vram_cache {
        push_pipe_control(
            dst,
            &mut n,
            None,
            flags.invalidate_icache || flags.invalidate_vram_cache,
            flags.invalidate_tlb,
        );
    }
    push_compute_walker(dst, &mut n, desc, 0);
    push_pipe_control(
        dst,
        &mut n,
        Some((desc.fence_va, desc.fence_magic)),
        false,
        false,
    );
    dst[n] = MI_BATCH_BUFFER_END;
    dst[n + 1] = MI_NOOP;
    n + 2
}

/// Write a complete Xe2 CCS0 compute dispatch batch into `dst` (full pipeline state + cache/TLB invalidation).
pub fn encode_compute_batch(dst: &mut [u32], desc: &ComputeDispatchDesc) -> usize {
    encode_compute_batch_ex(dst, desc, BatchFlags::FULL)
}

/// Pack an Xe2 ESIMD (`simd_size: 1`) indirect data record containing:
/// - `ct_pad = align_up(ct_size, 32)` cross-thread bytes with `desc` (`inline_data[0..2]`) at `arg0_offset`
/// - `lx * ly * lz * 64` per-thread `packed_local_ids` (`[tx, ty, tz]` u16)
/// Returns the 64-byte-aligned total record byte length, or `None` if `dst` is too small.
fn pack_esimd_indirect(
    dst: &mut [u8],
    local_size: [u32; 3],
    inline_data: &[u32; 8],
    ze_info: &ZeInfoMeta,
) -> Option<usize> {
    let ct_pad = (ze_info.ct_size.max(16) as usize).div_ceil(32) * 32;
    let lx = local_size[0].max(1) as usize;
    let ly = local_size[1].max(1) as usize;
    let lz = local_size[2].max(1) as usize;
    let items = lx.checked_mul(ly)?.checked_mul(lz)?;
    let raw_len = ct_pad.checked_add(items.checked_mul(64)?)?;
    let aligned = raw_len.div_ceil(64) * 64;
    if aligned > dst.len() {
        return None;
    }
    dst[..aligned].fill(0);
    let arg_off = ze_info.arg0_offset as usize;
    if arg_off + 8 <= ct_pad {
        dst[arg_off..arg_off + 4].copy_from_slice(&inline_data[0].to_le_bytes());
        dst[arg_off + 4..arg_off + 8].copy_from_slice(&inline_data[1].to_le_bytes());
    }
    let mut ti = 0usize;
    for tz in 0..lz {
        for ty in 0..ly {
            for tx in 0..lx {
                let off = ct_pad + ti * 64;
                dst[off..off + 2].copy_from_slice(&(tx as u16).to_le_bytes());
                dst[off + 2..off + 4].copy_from_slice(&(ty as u16).to_le_bytes());
                dst[off + 4..off + 6].copy_from_slice(&(tz as u16).to_le_bytes());
                ti += 1;
            }
        }
    }
    Some(aligned)
}

#[derive(Debug, Clone, Copy)]
struct LoadedKernel {
    isa_offset: u32,
    isa_bytes: usize,
    cfg: KernelConfig,
    ze_info: ZeInfoMeta,
}

/// One walker entry in a multi-walker [`CcsRuntime::dispatch_chain`] submission.
#[derive(Debug, Clone, Copy)]
pub struct ChainStep<'a> {
    pub slot: usize,
    pub num_groups: [u32; 3],
    pub inline_data: [u32; 8],
    pub indirect_data: &'a [u8],
    /// Skip the inter-walker `PIPE_CONTROL` barrier before the next step when safe,
    /// allowing independent walkers with identical pipeline state to run concurrently.
    pub no_barrier: bool,
}

/// Per-dispatch parameters passed to [`CcsRuntime::dispatch`].
#[derive(Debug, Clone, Copy)]
pub struct DispatchParams<'a> {
    pub num_groups: [u32; 3],
    pub inline_data: [u32; 8],
    pub indirect_data: &'a [u8],
    pub max_polls: u32,
}

/// Live execution metrics returned by [`CcsRuntime::dispatch`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DispatchMetrics {
    pub gpu_us: u32,
    pub ring_head: u32,
    pub ring_tail: u32,
    pub dispatch_count: u64,
}

/// Reusable bare-metal Xe2 CCS0 multi-kernel compute runtime with optional BCS0 GPU DMA mover.
///
/// Manages:
/// - Up to [`MAX_KERNEL_SLOTS`] compiled ZEBin `.text.*` shaders staged in BAR2 GDDR6 VRAM
///   at [`VRAM_CCS_ISA_BASE`] (64 KiB per slot, mapped at [`GPU_VA_CCS_RT_ISA_BASE`]).
/// - A reusable 256 KiB coherent sysmem RPC arena mapped at [`GPU_VA_CCS_RT_ARENA_BASE`].
/// - Dynamic 5-level PPGTT mapping across the full GPU-addressable VRAM (`vram_size`, e.g. 24 GiB
///   on Arc Pro B60 or 32 GiB on Arc Pro B70) independent of the CPU-visible BAR2 aperture.
/// - Transparent BCS0 `XY_FAST_COPY_BLT` GPU DMA staging whenever transfers touch VRAM above
///   `bar2_size` (enabling full 24/32 GiB VRAM without Resizable BAR).
/// - Fast repeated `COMPUTE_WALKER` dispatches with ring-buffer wraparound safety and
///   live microsecond timing (`last_gpu_us`).
pub struct CcsRuntime {
    bar0: MmioRegion,
    bar2_addr: u64,
    bar2_size: u64,
    vram_size: u64,
    ctb: GucCtb,
    ppgtt: Ppgtt,
    ccs_lrc: Xe2Lrc,
    bcs_lrc: Option<Xe2Lrc>,
    bcs_staging_bufs: Option<[DmaBuf; 2]>,
    bcs_fence_buf: Option<DmaBuf>,
    bcs_fence_seq: u64,
    bcs_max_polls: u32,
    bcs_timeout_us: u64,
    bcs_in_flight_fence: Option<u64>,
    clock_us: Option<fn() -> u64>,
    bcs_dma_bytes: u64,
    bcs_dma_ops: u64,
    batch_buf: DmaBuf,
    indirect_buf: DmaBuf,
    fence_buf: DmaBuf,
    arena_buf: DmaBuf,
    fence_seq: u64,
    dispatch_timeout_us: u64,
    in_flight_fence: Option<u64>,
    kernels: [Option<LoadedKernel>; MAX_KERNEL_SLOTS],
    cached_pipeline: Option<(bool, bool, u16)>,
    icache_dirty: bool,
    tlb_dirty: bool,
    vram_cache_dirty: bool,
    hw_xe_cores: u32,
    hw_max_threads: u16,
    dispatch_count: u64,
    last_gpu_us: u32,
}

/// Pure alignment helper for 16-byte-aligned BCS0 `XY_FAST_COPY_BLT` transfers.
#[inline]
pub(crate) fn bcs_align_16(offset: u64, len: usize) -> (u64, usize, usize, usize) {
    let aligned_off = offset & !15u64;
    let head_pad = (offset - aligned_off) as usize;
    let end = offset + len as u64;
    let aligned_end = end.next_multiple_of(16);
    let aligned_len = (aligned_end - aligned_off) as usize;
    let tail_pad = (aligned_end - end) as usize;
    (aligned_off, head_pad, aligned_len, tail_pad)
}

impl CcsRuntime {
    /// Initialize a reusable multi-kernel CCS0 compute runtime over an existing GuC CTB,
    /// 5-level VRAM-backed PPGTT, CCS0 LRC, and optional BCS0 LRC (required to access VRAM
    /// above `bar2_size` when Resizable BAR is disabled).
    ///
    /// # Safety
    /// `bar0` and `bar2_addr..bar2_addr + bar2_size` must remain valid identity-mapped MMIO/VRAM
    /// regions for the entire lifetime of the runtime.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        bar0: MmioRegion,
        bar2_addr: u64,
        bar2_size: u64,
        vram_size: u64,
        dma: &mut DmaAllocator,
        mut ctb: GucCtb,
        mut ppgtt: Ppgtt,
        mut ccs_lrc: Xe2Lrc,
        mut bcs_lrc: Option<Xe2Lrc>,
        max_polls: u32,
    ) -> Result<Self, CcsError> {
        let isa_total = (MAX_KERNEL_SLOTS * KERNEL_SLOT_STRIDE) as u64;
        if bar2_addr == 0 || VRAM_CCS_ISA_BASE + isa_total > bar2_size {
            return Err(CcsError::InvalidVramRange);
        }
        // Align GPU-usable VRAM ceiling down to 2 MiB so every 16-byte BCS0 RMW and 2 MiB
        // linear mirror PDE stays strictly inside usable GDDR6.
        let effective_vram_size = vram_size.max(bar2_size) & !(HUGE_PAGE_2M - 1);
        if effective_vram_size < VRAM_CCS_ISA_BASE + isa_total {
            return Err(CcsError::InvalidVramRange);
        }

        let batch_buf = dma
            .alloc_zeroed(CCS_BATCH_BYTES, PAGE_SIZE)
            .map_err(CcsError::Dma)?;
        let indirect_buf = dma
            .alloc_zeroed(CCS_INDIRECT_BYTES, PAGE_SIZE)
            .map_err(CcsError::Dma)?;
        let fence_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;
        let arena_buf = dma
            .alloc_zeroed(CCS_ARENA_BYTES, PAGE_SIZE)
            .map_err(CcsError::Dma)?;

        for (va, buf) in [
            (GPU_VA_CCS_RT_BATCH, &batch_buf),
            (GPU_VA_CCS_RT_INDIRECT, &indirect_buf),
            (GPU_VA_CCS_RT_FENCE, &fence_buf),
        ] {
            clflush_range(buf.ptr(), buf.len());
            ppgtt
                .map_sysmem_4k(va, buf.phys(), buf.len(), PAT_IDX_SYSMEM_UC_COH1)
                .map_err(CcsError::Ppgtt)?;
        }

        // Map all 32 shader ISA slots (2 MiB) in BAR2 VRAM (L3 cached WB for fast instruction fetch).
        ppgtt
            .map_vram_auto(
                GPU_VA_CCS_RT_ISA_BASE,
                VRAM_CCS_ISA_BASE,
                MAX_KERNEL_SLOTS * KERNEL_SLOT_STRIDE,
                PAT_IDX_VRAM_WB,
            )
            .map_err(CcsError::Ppgtt)?;

        // Map the 256 KiB reusable RPC scratch arena in coherent host sysmem (`PAT_IDX_SYSMEM_UC_COH1`)
        // so CPU input writes and output reads run at host RAM speed instead of 4-byte PCIe BAR2 stalls.
        clflush_range(arena_buf.ptr(), arena_buf.len());
        ppgtt
            .map_sysmem_4k(
                GPU_VA_CCS_RT_ARENA_BASE,
                arena_buf.phys(),
                CCS_ARENA_BYTES,
                PAT_IDX_SYSMEM_UC_COH1,
            )
            .map_err(CcsError::Ppgtt)?;

        // Optional double-buffered BCS0 GPU DMA mover for full VRAM access without ReBAR
        // (2 x 4 MiB coherent sysmem staging buffers + linear 2 MiB-page VRAM mirror).
        let (bcs_staging_bufs, bcs_fence_buf) = if let Some(bcs) = bcs_lrc.as_mut() {
            let staging0 = dma
                .alloc_zeroed(BCS_STAGING_BYTES, PAGE_SIZE)
                .map_err(CcsError::Dma)?;
            let staging1 = dma
                .alloc_zeroed(BCS_STAGING_BYTES, PAGE_SIZE)
                .map_err(CcsError::Dma)?;
            let bfence = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(CcsError::Dma)?;
            clflush_range(staging0.ptr(), staging0.len());
            clflush_range(staging1.ptr(), staging1.len());
            clflush_range(bfence.ptr(), bfence.len());
            ppgtt
                .map_sysmem_4k(
                    GPU_VA_BCS_STAGING,
                    staging0.phys(),
                    staging0.len(),
                    PAT_IDX_SYSMEM_UC_COH1,
                )
                .map_err(CcsError::Ppgtt)?;
            ppgtt
                .map_sysmem_4k(
                    GPU_VA_BCS_STAGING_1,
                    staging1.phys(),
                    staging1.len(),
                    PAT_IDX_SYSMEM_UC_COH1,
                )
                .map_err(CcsError::Ppgtt)?;
            ppgtt
                .map_sysmem_4k(
                    GPU_VA_BCS_FENCE,
                    bfence.phys(),
                    bfence.len(),
                    PAT_IDX_SYSMEM_UC_COH1,
                )
                .map_err(CcsError::Ppgtt)?;
            // Map `[0 .. effective_vram_size)` via 2 MiB leaf PDEs at `GPU_VA_VRAM_LINEAR_BASE`
            // (24 GiB = 26 PT pages, 32 GiB = 34 PT pages — well inside `MAX_PT_PAGES = 256`).
            let linear_len = usize::try_from(effective_vram_size)
                .map_err(|_| CcsError::InvalidVramRange)?;
            ppgtt
                .map_vram_2m(GPU_VA_VRAM_LINEAR_BASE, 0, linear_len, PAT_IDX_VRAM_UC)
                .map_err(CcsError::Ppgtt)?;
            register_context(&bar0, &mut ctb, bcs, max_polls).map_err(CcsError::Submit)?;
            (Some([staging0, staging1]), Some(bfence))
        } else {
            (None, None)
        };

        register_context(&bar0, &mut ctb, &mut ccs_lrc, max_polls).map_err(CcsError::Submit)?;

        Ok(Self {
            bar0,
            bar2_addr,
            bar2_size,
            vram_size: effective_vram_size,
            ctb,
            ppgtt,
            ccs_lrc,
            bcs_lrc,
            bcs_staging_bufs,
            bcs_fence_buf,
            bcs_fence_seq: 1,
            bcs_max_polls: max_polls.max(100_000_000),
            bcs_timeout_us: DEFAULT_BCS_TIMEOUT_US,
            bcs_in_flight_fence: None,
            clock_us: None,
            bcs_dma_bytes: 0,
            bcs_dma_ops: 0,
            batch_buf,
            indirect_buf,
            fence_buf,
            arena_buf,
            fence_seq: 1,
            dispatch_timeout_us: DEFAULT_DISPATCH_TIMEOUT_US,
            in_flight_fence: None,
            kernels: [None; MAX_KERNEL_SLOTS],
            cached_pipeline: None,
            icache_dirty: true,
            tlb_dirty: true,
            vram_cache_dirty: true,
            hw_xe_cores: 32,
            hw_max_threads: 2047,
            dispatch_count: 0,
            last_gpu_us: 0,
        })
    }

    /// Set the hardware Xe2-core count (`20` on Arc Pro B60, `32` on Arc Pro B70) and
    /// `CFE_STATE.Maximum Number of Threads` ceiling (`1279` on B60, `2047` on B70).
    pub fn set_hw_geometry(&mut self, xe_cores: u32, max_threads: u16) {
        self.hw_xe_cores = xe_cores.max(1);
        self.hw_max_threads = max_threads.max(63);
        self.cached_pipeline = None;
    }

    /// Set the hardware `CFE_STATE.Maximum Number of Threads` ceiling (e.g. `1279` on 20-core
    /// `BMG-G21` Arc Pro B60, `2047` on 32-core `BMG-G31` Arc Pro B70). Every dispatched kernel's
    /// `KernelConfig::max_threads` is clamped to this ceiling.
    pub fn set_hw_max_threads(&mut self, max_threads: u16) {
        self.hw_max_threads = max_threads.max(63);
        self.cached_pipeline = None;
    }

    pub const fn xe_cores(&self) -> u32 {
        self.hw_xe_cores
    }

    /// Set the wall-clock timeout (in microseconds) for CCS0 `dispatch` / `dispatch_chain` fences.
    pub fn set_dispatch_timeout_us(&mut self, timeout_us: u64) {
        self.dispatch_timeout_us = timeout_us.max(1_000);
    }

    /// Current wall-clock timeout (in microseconds) for CCS0 dispatches.
    pub const fn dispatch_timeout_us(&self) -> u64 {
        self.dispatch_timeout_us
    }

    /// Register a monotonic microsecond clock so BCS0 DMA transfers also use CPU-speed-independent
    /// wall-clock timeouts (`bcs_timeout_us`) instead of spin-count polls.
    pub fn set_clock_us(&mut self, clock_us: fn() -> u64) {
        self.clock_us = Some(clock_us);
    }

    /// Set the wall-clock timeout (in microseconds) for BCS0 DMA fences (active once `set_clock_us` is set).
    pub fn set_bcs_timeout_us(&mut self, timeout_us: u64) {
        self.bcs_timeout_us = timeout_us.max(1_000);
    }

    /// Returns `true` if a previously timed-out BCS0 DMA fence has not yet completed.
    pub const fn has_bcs_in_flight_fence(&self) -> bool {
        self.bcs_in_flight_fence.is_some()
    }

    /// Drain any previously timed-out BCS0 DMA fence before reusing the shared `bcs_staging_bufs`.
    pub fn drain_bcs_in_flight(&mut self) -> Result<(), CcsError> {
        let Some(prev_fence) = self.bcs_in_flight_fence else {
            return Ok(());
        };
        self.bcs_wait_fence(prev_fence)
    }

    /// Returns `true` if a previously timed-out CCS0 batch has not yet completed its fence.
    pub const fn has_in_flight_fence(&self) -> bool {
        self.in_flight_fence.is_some()
    }

    /// Wait for any previously timed-out CCS0 batch to finish before reusing the shared
    /// `batch_buf` / `indirect_buf`.
    ///
    /// If the late batch has since landed, clears `in_flight_fence` and marks pipeline/cache state
    /// dirty so the next submission cleanly re-emits full state; if it still has not landed,
    /// returns `Err(CcsError::Submit(SubmitError::FenceTimeout { .. }))` without touching
    /// `batch_buf`, preventing live command-stream corruption.
    pub fn drain_in_flight(
        &mut self,
        timeout_us: u64,
        now_us: impl Fn() -> u64,
    ) -> Result<(), CcsError> {
        let Some(prev_fence) = self.in_flight_fence else {
            return Ok(());
        };
        wait_fence_eq_timeout_us(
            &self.bar0,
            self.ccs_lrc.engine.mmio_base(),
            self.fence_buf.ptr() as *const u64,
            prev_fence,
            timeout_us,
            now_us,
        )
        .map_err(CcsError::Submit)?;
        self.in_flight_fence = None;
        self.cached_pipeline = None;
        self.icache_dirty = true;
        self.tlb_dirty = true;
        self.vram_cache_dirty = true;
        Ok(())
    }

    pub const fn hw_max_threads(&self) -> u16 {
        self.hw_max_threads
    }

    pub const fn bar2_addr(&self) -> u64 {
        self.bar2_addr
    }

    pub const fn bar2_size(&self) -> u64 {
        self.bar2_size
    }

    pub const fn vram_size(&self) -> u64 {
        self.vram_size
    }

    pub const fn has_rebar(&self) -> bool {
        self.bar2_size >= self.vram_size
    }

    pub const fn has_bcs_dma(&self) -> bool {
        self.bcs_lrc.is_some()
    }

    pub const fn bcs_dma_bytes(&self) -> u64 {
        self.bcs_dma_bytes
    }

    pub const fn bcs_dma_ops(&self) -> u64 {
        self.bcs_dma_ops
    }

    pub const fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub const fn last_gpu_us(&self) -> u32 {
        self.last_gpu_us
    }

    pub const fn ring_tail_bytes(&self) -> u32 {
        self.ccs_lrc.ring_tail_bytes()
    }

    pub fn has_kernel(&self, slot: usize) -> bool {
        slot < MAX_KERNEL_SLOTS && self.kernels[slot].is_some()
    }

    pub fn pt_pages_used(&self) -> usize {
        self.ppgtt.pt_pages_used()
    }

    /// Read live hardware `(RING_HEAD, RING_TAIL, RING_ACTHD)` via Forcewake MMIO (diagnostic only).
    pub fn read_ring_regs(&self) -> (u32, u32, u32) {
        read_engine_ring_regs(&self.bar0, self.ccs_lrc.engine.mmio_base())
    }

    /// Map an arbitrary GDDR6 VRAM region (up to `vram_size`, including non-CPU-visible VRAM
    /// above `bar2_size` when ReBAR is off) into the runtime's 5-level PPGTT.
    pub fn map_vram_region(
        &mut self,
        gpu_va: u64,
        vram_off: u64,
        byte_len: usize,
        l3_cached: bool,
    ) -> Result<(), CcsError> {
        if vram_off
            .checked_add(byte_len as u64)
            .is_none_or(|e| e > self.vram_size)
        {
            return Err(CcsError::InvalidVramRange);
        }
        let pat = if l3_cached {
            PAT_IDX_VRAM_WB
        } else {
            PAT_IDX_VRAM_UC
        };
        self.ppgtt
            .map_vram_auto(gpu_va, vram_off, byte_len, pat)
            .map_err(CcsError::Ppgtt)?;
        self.tlb_dirty = true;
        Ok(())
    }

    /// Parse an `ocloc`-compiled ZEBin ELF64 blob, reject any kernel with register spills
    /// (`spill_mem_size > 0`), harmonize `KernelConfig` with `.ze_info`, and stage its `.text.*`
    /// Xe2 ISA into VRAM slot `slot` (`0..MAX_KERNEL_SLOTS`). Returns the staged ISA length in bytes.
    pub fn load_kernel(
        &mut self,
        slot: usize,
        zebin_blob: &[u8],
        mut cfg: KernelConfig,
    ) -> Result<usize, CcsError> {
        if slot >= MAX_KERNEL_SLOTS {
            return Err(CcsError::InvalidSlot);
        }
        let kernel = parse_zebin_kernel(zebin_blob)?;
        if kernel.ze_info.spill_mem_size > 0 {
            return Err(CcsError::RegisterSpill(kernel.ze_info.spill_mem_size));
        }
        if kernel.isa.len() > KERNEL_SLOT_STRIDE {
            return Err(CcsError::KernelTooLarge);
        }
        if kernel.ze_info.found {
            if kernel.ze_info.simd_size == 1 {
                cfg.simd = SimdWidth::Simd1;
                if cfg.local_size[0] != cfg.threads_per_tg as u32
                    && cfg.local_size[1] == 1
                    && cfg.local_size[2] == 1
                {
                    cfg.local_size[0] = cfg.threads_per_tg.max(1) as u32;
                }
            }
            cfg.slm_bytes = cfg.slm_bytes.max(kernel.ze_info.slm_size);
            if kernel.ze_info.grf_count > 128 {
                cfg.large_grf = true;
            }
            if kernel.ze_info.has_dpas {
                cfg.systolic = true;
            }
            if kernel.ze_info.barrier_count > cfg.num_barriers_enc {
                cfg.num_barriers_enc = kernel.ze_info.barrier_count;
            }
        }

        let isa_offset = (slot * KERNEL_SLOT_STRIDE) as u32;
        let dst = (self.bar2_addr + VRAM_CCS_ISA_BASE + isa_offset as u64) as usize as *mut u8;
        unsafe {
            for (i, &b) in kernel.isa.iter().enumerate() {
                core::ptr::write_volatile(dst.add(i), b);
            }
            // Zero-pad 64 bytes past ISA end for clean EU instruction prefetch.
            let pad_end = (kernel.isa.len() + 64).min(KERNEL_SLOT_STRIDE);
            for i in kernel.isa.len()..pad_end {
                core::ptr::write_volatile(dst.add(i), 0);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            let _ = core::ptr::read_volatile(dst);
        }

        self.kernels[slot] = Some(LoadedKernel {
            isa_offset,
            isa_bytes: kernel.isa.len(),
            cfg,
            ze_info: kernel.ze_info,
        });
        self.icache_dirty = true;
        Ok(kernel.isa.len())
    }

    /// Write a slice of `u32` words into the coherent host sysmem RPC arena at `arena_off`
    /// (`GPU_VA_CCS_RT_ARENA_BASE + arena_off`) and flush touched cache lines.
    pub fn write_arena_u32(&mut self, arena_off: u64, src: &[u32]) -> Result<(), CcsError> {
        let byte_len = core::mem::size_of_val(src);
        let off = arena_off as usize;
        if (off & 3) != 0 || off.checked_add(byte_len).is_none_or(|e| e > CCS_ARENA_BYTES) {
            return Err(CcsError::InvalidVramRange);
        }
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            let dst = self.arena_buf.ptr().add(off) as *mut u32;
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            clflush_range(self.arena_buf.ptr().add(off), byte_len);
        }
        Ok(())
    }

    /// Read a slice of `u32` words from the coherent host sysmem RPC arena at `arena_off`
    /// (`GPU_VA_CCS_RT_ARENA_BASE + arena_off`) after GPU fence completion.
    pub fn read_arena_u32(&self, arena_off: u64, dst: &mut [u32]) -> Result<(), CcsError> {
        let byte_len = core::mem::size_of_val(dst);
        let off = arena_off as usize;
        if (off & 3) != 0 || off.checked_add(byte_len).is_none_or(|e| e > CCS_ARENA_BYTES) {
            return Err(CcsError::InvalidVramRange);
        }
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            clflush_range(self.arena_buf.ptr().add(off), byte_len);
            let src = self.arena_buf.ptr().add(off) as *const u32;
            core::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    #[inline]
    const fn bcs_staging_va(slot: usize) -> u64 {
        if slot == 0 {
            GPU_VA_BCS_STAGING
        } else {
            GPU_VA_BCS_STAGING_1
        }
    }

    /// Enqueue an asynchronous 16-byte-aligned BCS0 `XY_FAST_COPY_BLT` transfer using 16 KiB
    /// bulk rows (`4096` dwords/row) and return the completion fence token for [`Self::bcs_wait_fence`].
    fn bcs_enqueue_copy_16b(
        &mut self,
        src_va: u64,
        dst_va: u64,
        byte_len: usize,
    ) -> Result<u64, CcsError> {
        let Some(bcs) = self.bcs_lrc.as_mut() else {
            return Err(CcsError::BcsNotConfigured);
        };
        if self.bcs_fence_buf.is_none() {
            return Err(CcsError::BcsNotConfigured);
        }
        debug_assert!(byte_len > 0 && (byte_len & 15) == 0 && byte_len <= BCS_STAGING_BYTES);
        debug_assert!((src_va & 15) == 0 && (dst_va & 15) == 0);

        let _ = self.ctb.drain_g2h();
        let mut off = 0usize;
        let bulk_rows = byte_len / BCS_BLT_ROW_BYTES;
        if bulk_rows > 0 {
            emit_xy_fast_copy_blt_linear(
                bcs,
                src_va,
                dst_va,
                BCS_BLT_ROW_BYTES as u16,
                bulk_rows as u16,
            )
            .map_err(CcsError::Lrc)?;
            off = bulk_rows * BCS_BLT_ROW_BYTES;
        }
        let rem_after_bulk = byte_len - off;
        let full_pages = rem_after_bulk / PAGE_SIZE;
        if full_pages > 0 {
            emit_xy_fast_copy_blt_linear(
                bcs,
                src_va + off as u64,
                dst_va + off as u64,
                PAGE_SIZE as u16,
                full_pages as u16,
            )
            .map_err(CcsError::Lrc)?;
            off += full_pages * PAGE_SIZE;
        }
        let rem_bytes = byte_len - off;
        if rem_bytes > 0 {
            emit_xy_fast_copy_blt_linear(
                bcs,
                src_va + off as u64,
                dst_va + off as u64,
                rem_bytes as u16,
                1,
            )
            .map_err(CcsError::Lrc)?;
        }

        let fence_val = BCS_DMA_FENCE_PREFIX | self.bcs_fence_seq;
        self.bcs_fence_seq = self.bcs_fence_seq.wrapping_add(1).max(1);
        emit_mi_flush_dw_qw(bcs, GPU_VA_BCS_FENCE, fence_val, false).map_err(CcsError::Lrc)?;
        schedule_context(&self.bar0, &mut self.ctb, bcs, self.bcs_max_polls)
            .map_err(CcsError::Submit)?;
        self.bcs_in_flight_fence = Some(fence_val);

        self.bcs_dma_ops = self.bcs_dma_ops.saturating_add(1);
        self.bcs_dma_bytes = self.bcs_dma_bytes.saturating_add(byte_len as u64);
        Ok(fence_val)
    }

    /// Wait for a previously enqueued BCS0 completion fence.
    fn bcs_wait_fence(&mut self, fence_val: u64) -> Result<(), CcsError> {
        let Some(bcs) = self.bcs_lrc.as_ref() else {
            return Err(CcsError::BcsNotConfigured);
        };
        let Some(fence_buf) = self.bcs_fence_buf.as_ref() else {
            return Err(CcsError::BcsNotConfigured);
        };
        let mmio_base = bcs.engine.mmio_base();
        let fence_ptr = fence_buf.ptr() as *const u64;
        let res = if let Some(now_us) = self.clock_us {
            wait_fence_eq_timeout_us(
                &self.bar0,
                mmio_base,
                fence_ptr,
                fence_val,
                self.bcs_timeout_us,
                now_us,
            )
        } else {
            wait_fence_eq(&self.bar0, mmio_base, fence_ptr, fence_val, self.bcs_max_polls)
        };
        res.map_err(CcsError::Submit)?;
        if self.bcs_in_flight_fence == Some(fence_val) {
            self.bcs_in_flight_fence = None;
        }
        Ok(())
    }

    /// Execute a single synchronous 16-byte-aligned BCS0 `XY_FAST_COPY_BLT` transfer
    /// (`byte_len` must be a non-zero multiple of 16, `<= BCS_STAGING_BYTES`).
    fn bcs_submit_copy_16b(
        &mut self,
        src_va: u64,
        dst_va: u64,
        byte_len: usize,
    ) -> Result<(), CcsError> {
        let fence_val = self.bcs_enqueue_copy_16b(src_va, dst_va, byte_len)?;
        self.bcs_wait_fence(fence_val)
    }

    /// Copy `src` into GDDR6 VRAM at any `vram_off` (`< vram_size`) via double-buffered pipelined
    /// BCS0 GPU DMA (overlapping CPU copy + `clflush` into buffer B with PCIe DMA from buffer A),
    /// handling arbitrary byte offsets and lengths via 16-byte RMW edge preservation.
    pub fn write_vram_dma(&mut self, vram_off: u64, src: &[u8]) -> Result<(), CcsError> {
        let byte_len = src.len() as u64;
        if vram_off
            .checked_add(byte_len)
            .is_none_or(|e| e > self.vram_size)
        {
            return Err(CcsError::InvalidVramRange);
        }
        if src.is_empty() {
            return Ok(());
        }
        if self.bcs_lrc.is_none() || self.bcs_staging_bufs.is_none() {
            return Err(CcsError::BcsNotConfigured);
        }
        self.drain_bcs_in_flight()?;

        let mut pos = 0usize;
        let mut slot = 0usize;
        let mut pending_fence: Option<u64> = None;

        while pos < src.len() {
            let chunk_len = (src.len() - pos).min(BCS_MAX_CHUNK_BYTES);
            let cur_off = vram_off + pos as u64;
            let (aligned_off, head_pad, aligned_len, tail_pad) = bcs_align_16(cur_off, chunk_len);
            let vram_va = GPU_VA_VRAM_LINEAR_BASE + aligned_off;
            let stage_va = Self::bcs_staging_va(slot);

            // Edge chunks that require read-modify-write drain any in-flight DMA first so edge
            // bytes cannot race with an earlier adjacent transfer.
            if head_pad != 0 || tail_pad != 0 {
                if let Some(f) = pending_fence.take() {
                    self.bcs_wait_fence(f)?;
                }
                if head_pad != 0 {
                    self.bcs_submit_copy_16b(vram_va, stage_va, 16)?;
                    if let Some(bufs) = self.bcs_staging_bufs.as_ref() {
                        clflush_range(bufs[slot].ptr(), 16);
                    }
                }
                if tail_pad != 0 {
                    let last_16_off = aligned_off + (aligned_len - 16) as u64;
                    if head_pad == 0 || last_16_off != aligned_off {
                        let dst_va = stage_va + (aligned_len - 16) as u64;
                        self.bcs_submit_copy_16b(GPU_VA_VRAM_LINEAR_BASE + last_16_off, dst_va, 16)?;
                        if let Some(bufs) = self.bcs_staging_bufs.as_ref() {
                            unsafe {
                                clflush_range(bufs[slot].ptr().add(aligned_len - 16), 16);
                            }
                        }
                    }
                }
            }

            // Stage + flush into `bufs[slot]` while BCS0 is still DMA-ing `bufs[1 - slot]`.
            if let Some(bufs) = self.bcs_staging_bufs.as_mut() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src.as_ptr().add(pos),
                        bufs[slot].ptr().add(head_pad),
                        chunk_len,
                    );
                }
                clflush_range(bufs[slot].ptr(), aligned_len);
            }

            // Wait for the previous staging buffer to finish before submitting the next BLT so
            // GuC/BCS0 never exceeds one in-flight ring slot and `bufs[1 - slot]` is immediately
            // reusable on the next iteration.
            if let Some(f) = pending_fence.take() {
                self.bcs_wait_fence(f)?;
            }
            let f = self.bcs_enqueue_copy_16b(stage_va, vram_va, aligned_len)?;
            pending_fence = Some(f);
            slot ^= 1;
            pos += chunk_len;
        }
        if let Some(f) = pending_fence.take() {
            self.bcs_wait_fence(f)?;
        }
        self.vram_cache_dirty = true;
        Ok(())
    }

    /// Copy GDDR6 VRAM from any `vram_off` (`< vram_size`) into `dst` via double-buffered
    /// pipelined BCS0 GPU DMA (overlapping PCIe read of chunk N+1 with CPU readback of chunk N).
    pub fn read_vram_dma(&mut self, vram_off: u64, dst: &mut [u8]) -> Result<(), CcsError> {
        let byte_len = dst.len() as u64;
        if vram_off
            .checked_add(byte_len)
            .is_none_or(|e| e > self.vram_size)
        {
            return Err(CcsError::InvalidVramRange);
        }
        if dst.is_empty() {
            return Ok(());
        }
        if self.bcs_lrc.is_none() || self.bcs_staging_bufs.is_none() {
            return Err(CcsError::BcsNotConfigured);
        }
        self.drain_bcs_in_flight()?;

        let mut pos = 0usize;
        let mut cur_slot = 0usize;
        let first_len = dst.len().min(BCS_MAX_CHUNK_BYTES);
        let (first_off, mut cur_head_pad, mut cur_aligned_len, _) =
            bcs_align_16(vram_off, first_len);
        let mut cur_chunk_len = first_len;
        let mut cur_fence = self.bcs_enqueue_copy_16b(
            GPU_VA_VRAM_LINEAR_BASE + first_off,
            Self::bcs_staging_va(cur_slot),
            cur_aligned_len,
        )?;

        loop {
            self.bcs_wait_fence(cur_fence)?;
            let next_pos = pos + cur_chunk_len;
            let next_slot = cur_slot ^ 1;
            let next_info = if next_pos < dst.len() {
                let next_len = (dst.len() - next_pos).min(BCS_MAX_CHUNK_BYTES);
                let (next_off, next_head_pad, next_aligned_len, _) =
                    bcs_align_16(vram_off + next_pos as u64, next_len);
                let nf = self.bcs_enqueue_copy_16b(
                    GPU_VA_VRAM_LINEAR_BASE + next_off,
                    Self::bcs_staging_va(next_slot),
                    next_aligned_len,
                )?;
                Some((next_len, next_head_pad, next_aligned_len, nf))
            } else {
                None
            };

            if let Some(bufs) = self.bcs_staging_bufs.as_ref() {
                clflush_range(bufs[cur_slot].ptr(), cur_aligned_len);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        bufs[cur_slot].ptr().add(cur_head_pad),
                        dst.as_mut_ptr().add(pos),
                        cur_chunk_len,
                    );
                }
            }

            pos = next_pos;
            match next_info {
                Some((nl, nhp, nal, nf)) => {
                    cur_slot = next_slot;
                    cur_chunk_len = nl;
                    cur_head_pad = nhp;
                    cur_aligned_len = nal;
                    cur_fence = nf;
                }
                None => break,
            }
        }
        Ok(())
    }

    /// Zero-copy BCS0 DMA directly from any already-PPGTT-mapped GPU VA (`src_gpu_va`, 16-byte
    /// aligned, e.g. a mapped `ivshmem` bulk window) into GDDR6 VRAM at `vram_off`.
    pub fn write_vram_dma_from_va(
        &mut self,
        src_gpu_va: u64,
        vram_off: u64,
        byte_len: usize,
    ) -> Result<(), CcsError> {
        if ((src_gpu_va | vram_off) & 15) != 0 || (byte_len & 15) != 0 {
            return Err(CcsError::InvalidVramRange);
        }
        if vram_off
            .checked_add(byte_len as u64)
            .is_none_or(|e| e > self.vram_size)
        {
            return Err(CcsError::InvalidVramRange);
        }
        if byte_len == 0 {
            return Ok(());
        }
        self.drain_bcs_in_flight()?;
        let mut pos = 0usize;
        while pos < byte_len {
            let chunk = (byte_len - pos).min(BCS_STAGING_BYTES);
            self.bcs_submit_copy_16b(
                src_gpu_va + pos as u64,
                GPU_VA_VRAM_LINEAR_BASE + vram_off + pos as u64,
                chunk,
            )?;
            pos += chunk;
        }
        self.vram_cache_dirty = true;
        Ok(())
    }

    /// Copy a 16-byte-aligned VRAM range `[src_off, src_off + byte_len)` to `dst_off` purely on
    /// the GPU via BCS0 DMA (works anywhere in `[0 .. vram_size)` without CPU involvement).
    pub fn copy_vram_to_vram(
        &mut self,
        src_off: u64,
        dst_off: u64,
        byte_len: usize,
    ) -> Result<(), CcsError> {
        if ((src_off | dst_off) & 15) != 0 || (byte_len & 15) != 0 {
            return Err(CcsError::InvalidVramRange);
        }
        if src_off
            .checked_add(byte_len as u64)
            .is_none_or(|e| e > self.vram_size)
            || dst_off
                .checked_add(byte_len as u64)
                .is_none_or(|e| e > self.vram_size)
        {
            return Err(CcsError::InvalidVramRange);
        }
        if byte_len == 0 {
            return Ok(());
        }
        self.drain_bcs_in_flight()?;
        let mut pos = 0usize;
        while pos < byte_len {
            let chunk = (byte_len - pos).min(BCS_STAGING_BYTES);
            self.bcs_submit_copy_16b(
                GPU_VA_VRAM_LINEAR_BASE + src_off + pos as u64,
                GPU_VA_VRAM_LINEAR_BASE + dst_off + pos as u64,
                chunk,
            )?;
            pos += chunk;
        }
        self.vram_cache_dirty = true;
        Ok(())
    }

    /// Prove BCS0 GPU DMA round-trip at `test_vram_off` (typically `>= 256 MiB`, above non-ReBAR BAR2):
    /// 1. Unaligned RMW write/read (`+3`, 73 bytes) verifying untouched sentinel guard bytes.
    /// 2. Multi-page + sub-page tail write/read (`+4096`, `8,448` bytes = 2 pages + 256 B tail).
    /// Returns the FNV-1a checksum of the verified multi-page payload.
    pub fn selftest_bcs_high_vram_dma(&mut self, test_vram_off: u64) -> Result<u64, CcsError> {
        if (test_vram_off & 0xFFF) != 0
            || test_vram_off
                .checked_add(16 * 1024)
                .is_none_or(|e| e > self.vram_size)
        {
            return Err(CcsError::InvalidVramRange);
        }

        // 1. Unaligned RMW edge preservation test (`+3`, 73 bytes inside 96-byte sentinel block).
        let sentinel = [0xA5u8; 96];
        self.write_vram_dma(test_vram_off, &sentinel)?;
        let mut unaligned_in = [0u8; 73];
        for (i, b) in unaligned_in.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(37)) ^ 0x5C;
        }
        self.write_vram_dma(test_vram_off + 3, &unaligned_in)?;
        let mut unaligned_out = [0u8; 96];
        self.read_vram_dma(test_vram_off, &mut unaligned_out)?;
        for (i, &got) in unaligned_out.iter().enumerate() {
            let exp = if (3..76).contains(&i) {
                unaligned_in[i - 3]
            } else {
                0xA5
            };
            if got != exp {
                return Err(CcsError::ResultMismatch {
                    index: i,
                    expected: exp as u32,
                    observed: got as u32,
                });
            }
        }

        // 2. Multi-page + tail transfer (`2 * 4096 + 256 = 8,448` bytes) via BCS0 DMA.
        const BULK_LEN: usize = 2 * PAGE_SIZE + 256;
        let mut bulk_in = [0u8; BULK_LEN];
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for (i, b) in bulk_in.iter_mut().enumerate() {
            let v = ((i as u32).wrapping_mul(0x9E37_79B9) >> 24) as u8 ^ (i as u8);
            *b = v;
            hash ^= v as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.write_vram_dma(test_vram_off + PAGE_SIZE as u64, &bulk_in)?;
        let mut bulk_out = [0u8; BULK_LEN];
        self.read_vram_dma(test_vram_off + PAGE_SIZE as u64, &mut bulk_out)?;
        for (i, (&exp, &got)) in bulk_in.iter().zip(bulk_out.iter()).enumerate() {
            if got != exp {
                return Err(CcsError::ResultMismatch {
                    index: i,
                    expected: exp as u32,
                    observed: got as u32,
                });
            }
        }
        Ok(hash)
    }

    /// Write a slice of `u32` words into GDDR6 VRAM at `vram_off` (direct BAR2 when visible,
    /// transparent BCS0 GPU DMA above `bar2_size`).
    pub fn write_vram_u32(&mut self, vram_off: u64, src: &[u32]) -> Result<(), CcsError> {
        let byte_len = core::mem::size_of_val(src) as u64;
        let Some(end) = vram_off.checked_add(byte_len) else {
            return Err(CcsError::InvalidVramRange);
        };
        if end > self.vram_size {
            return Err(CcsError::InvalidVramRange);
        }
        if src.is_empty() {
            return Ok(());
        }
        if end > self.bar2_size {
            let bytes = unsafe {
                core::slice::from_raw_parts(src.as_ptr() as *const u8, core::mem::size_of_val(src))
            };
            return self.write_vram_dma(vram_off, bytes);
        }
        let dst = (self.bar2_addr + vram_off) as usize as *mut u32;
        unsafe {
            for (i, &w) in src.iter().enumerate() {
                core::ptr::write_volatile(dst.add(i), w);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            let _ = core::ptr::read_volatile(dst);
        }
        self.vram_cache_dirty = true;
        Ok(())
    }

    /// Read a slice of `u32` words from GDDR6 VRAM at `vram_off` (direct BAR2 when visible,
    /// transparent BCS0 GPU DMA above `bar2_size`).
    pub fn read_vram_u32(&mut self, vram_off: u64, dst: &mut [u32]) -> Result<(), CcsError> {
        let byte_len = core::mem::size_of_val(dst) as u64;
        let Some(end) = vram_off.checked_add(byte_len) else {
            return Err(CcsError::InvalidVramRange);
        };
        if end > self.vram_size {
            return Err(CcsError::InvalidVramRange);
        }
        if dst.is_empty() {
            return Ok(());
        }
        if end > self.bar2_size {
            let bytes = unsafe {
                core::slice::from_raw_parts_mut(
                    dst.as_mut_ptr() as *mut u8,
                    core::mem::size_of_val(dst),
                )
            };
            return self.read_vram_dma(vram_off, bytes);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let src = (self.bar2_addr + vram_off) as usize as *const u32;
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = unsafe { core::ptr::read_volatile(src.add(i)) };
        }
        Ok(())
    }

    /// Copy an arbitrary byte slice into GDDR6 VRAM at `vram_off` (direct 64-bit BAR2 stores
    /// when within `bar2_size`, transparent BCS0 GPU DMA when above `bar2_size`).
    pub fn write_vram_bytes(&mut self, vram_off: u64, src: &[u8]) -> Result<(), CcsError> {
        let byte_len = src.len() as u64;
        let Some(end) = vram_off.checked_add(byte_len) else {
            return Err(CcsError::InvalidVramRange);
        };
        if end > self.vram_size {
            return Err(CcsError::InvalidVramRange);
        }
        if src.is_empty() {
            return Ok(());
        }
        // Use pipelined hardware BCS0 DMA for anything above BAR2 OR bulk uploads >= 64 KiB
        // (even with full ReBAR, uncached CPU BAR2 writes are ~0.07 GiB/s vs BCS0 DMA ~0.38+ GiB/s).
        if end > self.bar2_size || (src.len() >= 65_536 && self.bcs_lrc.is_some()) {
            return self.write_vram_dma(vram_off, src);
        }
        let dst = (self.bar2_addr + vram_off) as usize as *mut u8;
        let qwords = src.len() / 8;
        unsafe {
            let dst_q = dst as *mut u64;
            for i in 0..qwords {
                let v = core::ptr::read_unaligned(src.as_ptr().add(i * 8) as *const u64);
                core::ptr::write_volatile(dst_q.add(i), v);
            }
            for i in (qwords * 8)..src.len() {
                core::ptr::write_volatile(dst.add(i), src[i]);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            let _ = core::ptr::read_volatile(dst);
        }
        self.vram_cache_dirty = true;
        Ok(())
    }

    /// Copy an arbitrary byte slice from GDDR6 VRAM at `vram_off` into `dst` (direct BAR2 loads
    /// when within `bar2_size`, transparent BCS0 GPU DMA when above `bar2_size`).
    pub fn read_vram_bytes(&mut self, vram_off: u64, dst: &mut [u8]) -> Result<(), CcsError> {
        let byte_len = dst.len() as u64;
        let Some(end) = vram_off.checked_add(byte_len) else {
            return Err(CcsError::InvalidVramRange);
        };
        if end > self.vram_size {
            return Err(CcsError::InvalidVramRange);
        }
        if dst.is_empty() {
            return Ok(());
        }
        if end > self.bar2_size {
            return self.read_vram_dma(vram_off, dst);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let src = (self.bar2_addr + vram_off) as usize as *const u8;
        let qwords = dst.len() / 8;
        unsafe {
            let src_q = src as *const u64;
            for i in 0..qwords {
                let v = core::ptr::read_volatile(src_q.add(i));
                core::ptr::write_unaligned(dst.as_mut_ptr().add(i * 8) as *mut u64, v);
            }
            for i in (qwords * 8)..dst.len() {
                dst[i] = core::ptr::read_volatile(src.add(i));
            }
        }
        Ok(())
    }

    /// Dispatch a loaded kernel synchronously on CCS0, measuring GPU execution duration
    /// in microseconds via `now_us`.
    pub fn dispatch(
        &mut self,
        slot: usize,
        params: &DispatchParams<'_>,
        now_us: impl Fn() -> u64,
    ) -> Result<DispatchMetrics, CcsError> {
        if slot >= MAX_KERNEL_SLOTS {
            return Err(CcsError::InvalidSlot);
        }
        let loaded = self.kernels[slot].ok_or(CcsError::KernelNotLoaded)?;
        if params.indirect_data.len() > CCS_INDIRECT_BYTES {
            return Err(CcsError::IndirectTooLarge);
        }

        // Never overwrite `batch_buf` / `indirect_buf` while a previously timed-out batch is
        // still executing on CCS0; drain it cleanly first.
        self.drain_in_flight(self.dispatch_timeout_us, &now_us)?;

        // Populate Indirect Data page (auto-pack ESIMD cross-thread + packed_local_ids for `Simd1`).
        let ind_len = if loaded.cfg.simd.is_esimd() && params.indirect_data.is_empty() {
            let ind = self.indirect_buf.as_mut_slice();
            let len = pack_esimd_indirect(
                ind,
                loaded.cfg.local_size,
                &params.inline_data,
                &loaded.ze_info,
            )
            .ok_or(CcsError::IndirectTooLarge)?;
            clflush_range(self.indirect_buf.ptr(), len);
            len as u32
        } else if params.indirect_data.is_empty() {
            0x40u32
        } else {
            let ind = self.indirect_buf.as_mut_slice();
            let aligned = params.indirect_data.len().div_ceil(64) * 64;
            let clear_len = aligned.min(CCS_INDIRECT_BYTES);
            ind[..params.indirect_data.len()].copy_from_slice(params.indirect_data);
            for b in &mut ind[params.indirect_data.len()..clear_len] {
                *b = 0;
            }
            clflush_range(self.indirect_buf.ptr(), clear_len);
            clear_len as u32
        };

        let fence_magic = CCS_RT_FENCE_PREFIX | self.fence_seq;
        self.fence_seq = self.fence_seq.wrapping_add(1).max(1);

        let eff_max_threads = loaded.cfg.max_threads.min(self.hw_max_threads);
        let pipe_key = (
            loaded.cfg.l1_uncached,
            loaded.cfg.large_grf,
            eff_max_threads,
        );
        let emit_pipeline_state = self.cached_pipeline != Some(pipe_key);
        let flags = BatchFlags {
            emit_pipeline_state,
            invalidate_icache: self.icache_dirty || emit_pipeline_state,
            invalidate_tlb: self.tlb_dirty,
            invalidate_vram_cache: self.vram_cache_dirty,
        };

        // Encode slim or full COMPUTE_WALKER + PIPE_CONTROL batch buffer.
        let batch_slice = unsafe {
            core::slice::from_raw_parts_mut(self.batch_buf.ptr() as *mut u32, CCS_BATCH_BYTES / 4)
        };
        let dwords = encode_compute_batch_ex(
            batch_slice,
            &ComputeDispatchDesc {
                instruction_base_va: GPU_VA_CCS_RT_ISA_BASE,
                indirect_base_va: GPU_VA_CCS_RT_INDIRECT,
                kernel_start_offset: loaded.isa_offset,
                indirect_data_len: ind_len,
                simd: loaded.cfg.simd,
                large_grf: loaded.cfg.large_grf,
                systolic: loaded.cfg.systolic,
                l1_uncached: loaded.cfg.l1_uncached,
                slm_size_enc: encode_xe2_slm_size(loaded.cfg.slm_bytes),
                pref_slm_size_enc: encode_xe2_pref_slm_size(loaded.cfg.slm_bytes),
                num_barriers_enc: loaded.cfg.num_barriers_enc,
                threads_per_tg: loaded.cfg.threads_per_tg,
                max_threads: eff_max_threads,
                num_groups_x: params.num_groups[0],
                num_groups_y: params.num_groups[1],
                num_groups_z: params.num_groups[2],
                local_x_size: loaded.cfg.local_size[0],
                local_y_size: loaded.cfg.local_size[1],
                local_z_size: loaded.cfg.local_size[2],
                inline_data: params.inline_data,
                fence_va: GPU_VA_CCS_RT_FENCE,
                fence_magic,
            },
            flags,
        );
        clflush_range(self.batch_buf.ptr(), dwords * 4);

        // Drain any stale async G2H events before submitting.
        let _ = self.ctb.drain_g2h();

        let t0 = now_us();
        emit_mi_batch_buffer_start(&mut self.ccs_lrc, GPU_VA_CCS_RT_BATCH)
            .map_err(CcsError::Lrc)?;
        schedule_context(&self.bar0, &mut self.ctb, &mut self.ccs_lrc, params.max_polls)
            .map_err(CcsError::Submit)?;
        self.in_flight_fence = Some(fence_magic);

        wait_fence_eq_timeout_us(
            &self.bar0,
            self.ccs_lrc.engine.mmio_base(),
            self.fence_buf.ptr() as *const u64,
            fence_magic,
            self.dispatch_timeout_us,
            &now_us,
        )
        .map_err(CcsError::Submit)?;
        self.in_flight_fence = None;
        let gpu_us = now_us().saturating_sub(t0) as u32;

        self.cached_pipeline = Some(pipe_key);
        self.icache_dirty = false;
        self.tlb_dirty = false;
        self.vram_cache_dirty = false;
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        self.last_gpu_us = gpu_us;

        // Avoid double Forcewake MMIO reads on the hot path: post-sync PIPE_CONTROL fence
        // already proved CCS0 completed the batch up to `ring_tail_bytes()`.
        let ring_tail = self.ccs_lrc.ring_tail_bytes();

        Ok(DispatchMetrics {
            gpu_us,
            ring_head: ring_tail,
            ring_tail,
            dispatch_count: self.dispatch_count,
        })
    }

    /// Submit a chained sequence of `COMPUTE_WALKER` dispatches inside a single CCS0 batch buffer
    /// with inter-walker `PIPE_CONTROL` data barriers and a single completion fence at the end.
    pub fn dispatch_chain(
        &mut self,
        steps: &[ChainStep<'_>],
        max_polls: u32,
        now_us: impl Fn() -> u64,
    ) -> Result<DispatchMetrics, CcsError> {
        if steps.is_empty() {
            return Ok(DispatchMetrics {
                gpu_us: 0,
                ring_head: self.ccs_lrc.ring_tail_bytes(),
                ring_tail: self.ccs_lrc.ring_tail_bytes(),
                dispatch_count: self.dispatch_count,
            });
        }

        // Never overwrite `batch_buf` / `indirect_buf` while a previously timed-out batch is
        // still executing on CCS0; drain it cleanly first.
        self.drain_in_flight(self.dispatch_timeout_us, &now_us)?;

        let batch_cap = CCS_BATCH_BYTES / 4;
        let batch_slice = unsafe {
            core::slice::from_raw_parts_mut(self.batch_buf.ptr() as *mut u32, batch_cap)
        };
        let ind_slice = self.indirect_buf.as_mut_slice();

        let mut n = 0usize;
        // Reserve bytes 0..64 as a shared zero indirect record for inline-only walkers.
        let mut ind_cursor = 64usize;
        let mut ind_dirty = false;
        let mut cur_pipe = self.cached_pipeline;
        let mut icache_dirty = self.icache_dirty;
        let mut tlb_dirty = self.tlb_dirty;

        let fence_magic = CCS_RT_FENCE_PREFIX | self.fence_seq;
        self.fence_seq = self.fence_seq.wrapping_add(1).max(1);

        if icache_dirty || tlb_dirty || self.vram_cache_dirty {
            if n + 6 > batch_cap {
                return Err(CcsError::BatchFull);
            }
            push_pipe_control(
                batch_slice,
                &mut n,
                None,
                icache_dirty || self.vram_cache_dirty,
                tlb_dirty,
            );
            icache_dirty = false;
            tlb_dirty = false;
        }

        for (idx, step) in steps.iter().enumerate() {
            if step.slot >= MAX_KERNEL_SLOTS {
                return Err(CcsError::InvalidSlot);
            }
            let loaded = self.kernels[step.slot].ok_or(CcsError::KernelNotLoaded)?;

            let (ind_start, ind_len) = if loaded.cfg.simd.is_esimd()
                && step.indirect_data.is_empty()
            {
                let start = ind_cursor;
                let len = pack_esimd_indirect(
                    &mut ind_slice[start..],
                    loaded.cfg.local_size,
                    &step.inline_data,
                    &loaded.ze_info,
                )
                .ok_or(CcsError::IndirectTooLarge)?;
                ind_cursor += len;
                ind_dirty = true;
                (start, len)
            } else if step.indirect_data.is_empty() {
                (0usize, 64usize)
            } else {
                let start = ind_cursor;
                let len = step.indirect_data.len().div_ceil(64) * 64;
                if start + len > CCS_INDIRECT_BYTES {
                    return Err(CcsError::IndirectTooLarge);
                }
                ind_slice[start..start + step.indirect_data.len()]
                    .copy_from_slice(step.indirect_data);
                for b in &mut ind_slice[start + step.indirect_data.len()..start + len] {
                    *b = 0;
                }
                ind_cursor += len;
                ind_dirty = true;
                (start, len)
            };

            let eff_max_threads = loaded.cfg.max_threads.min(self.hw_max_threads);
            let pipe_key = (
                loaded.cfg.l1_uncached,
                loaded.cfg.large_grf,
                eff_max_threads,
            );
            let (need_full_pipe, need_grf_only) = match cur_pipe {
                None => (true, false),
                Some((prev_l1, prev_grf, prev_mt))
                    if prev_l1 == loaded.cfg.l1_uncached && prev_mt == eff_max_threads =>
                {
                    (false, prev_grf != loaded.cfg.large_grf)
                }
                Some(_) => (true, false),
            };
            let state_dw = if need_full_pipe {
                33
            } else if need_grf_only {
                3
            } else {
                0
            };
            let needed_dw = state_dw + 40 + 6 + 2;
            if n + needed_dw > batch_cap {
                return Err(CcsError::BatchFull);
            }

            let desc = ComputeDispatchDesc {
                instruction_base_va: GPU_VA_CCS_RT_ISA_BASE,
                indirect_base_va: GPU_VA_CCS_RT_INDIRECT,
                kernel_start_offset: loaded.isa_offset,
                indirect_data_len: ind_len as u32,
                simd: loaded.cfg.simd,
                large_grf: loaded.cfg.large_grf,
                systolic: loaded.cfg.systolic,
                l1_uncached: loaded.cfg.l1_uncached,
                slm_size_enc: encode_xe2_slm_size(loaded.cfg.slm_bytes),
                pref_slm_size_enc: encode_xe2_pref_slm_size(loaded.cfg.slm_bytes),
                num_barriers_enc: loaded.cfg.num_barriers_enc,
                threads_per_tg: loaded.cfg.threads_per_tg,
                max_threads: eff_max_threads,
                num_groups_x: step.num_groups[0],
                num_groups_y: step.num_groups[1],
                num_groups_z: step.num_groups[2],
                local_x_size: loaded.cfg.local_size[0],
                local_y_size: loaded.cfg.local_size[1],
                local_z_size: loaded.cfg.local_size[2],
                inline_data: step.inline_data,
                fence_va: GPU_VA_CCS_RT_FENCE,
                fence_magic,
            };

            if need_full_pipe {
                push_pipeline_state(batch_slice, &mut n, &desc);
                if cur_pipe.is_none() {
                    icache_dirty = true;
                }
                cur_pipe = Some(pipe_key);
            } else if need_grf_only {
                // Fast 3-dword STATE_COMPUTE_MODE update: avoids 33-dword SBA/CFE re-emit
                // and avoids LLC flush + I-cache invalidation on 128-GRF <-> 256-GRF switches!
                batch_slice[n] = STATE_COMPUTE_MODE_DW0;
                batch_slice[n + 1] =
                    (1u32 << 31) | if desc.large_grf { 1u32 << 15 } else { 0u32 };
                batch_slice[n + 2] = 0;
                n += 3;
                cur_pipe = Some(pipe_key);
            }
            push_compute_walker(batch_slice, &mut n, &desc, ind_start as u32);
            let is_last = idx + 1 == steps.len();
            let next_changes_pipe = if !is_last {
                let next_step = &steps[idx + 1];
                if next_step.slot < MAX_KERNEL_SLOTS {
                    if let Some(next_loaded) = self.kernels[next_step.slot] {
                        let next_mt = next_loaded.cfg.max_threads.min(self.hw_max_threads);
                        let next_key = (
                            next_loaded.cfg.l1_uncached,
                            next_loaded.cfg.large_grf,
                            next_mt,
                        );
                        Some(next_key) != cur_pipe
                    } else {
                        true
                    }
                } else {
                    true
                }
            } else {
                true
            };
            if is_last || !step.no_barrier || next_changes_pipe || icache_dirty || tlb_dirty {
                push_pipe_control(
                    batch_slice,
                    &mut n,
                    if is_last {
                        Some((GPU_VA_CCS_RT_FENCE, fence_magic))
                    } else {
                        None
                    },
                    icache_dirty,
                    tlb_dirty,
                );
                icache_dirty = false;
                tlb_dirty = false;
            }
        }

        batch_slice[n] = MI_BATCH_BUFFER_END;
        batch_slice[n + 1] = MI_NOOP;
        n += 2;

        if ind_dirty {
            clflush_range(self.indirect_buf.ptr(), ind_cursor);
        }
        clflush_range(self.batch_buf.ptr(), n * 4);
        let _ = self.ctb.drain_g2h();

        let t0 = now_us();
        emit_mi_batch_buffer_start(&mut self.ccs_lrc, GPU_VA_CCS_RT_BATCH)
            .map_err(CcsError::Lrc)?;
        schedule_context(&self.bar0, &mut self.ctb, &mut self.ccs_lrc, max_polls)
            .map_err(CcsError::Submit)?;
        self.in_flight_fence = Some(fence_magic);
        wait_fence_eq_timeout_us(
            &self.bar0,
            self.ccs_lrc.engine.mmio_base(),
            self.fence_buf.ptr() as *const u64,
            fence_magic,
            self.dispatch_timeout_us,
            &now_us,
        )
        .map_err(CcsError::Submit)?;
        self.in_flight_fence = None;
        let gpu_us = now_us().saturating_sub(t0) as u32;

        self.cached_pipeline = cur_pipe;
        self.icache_dirty = false;
        self.tlb_dirty = false;
        self.vram_cache_dirty = false;
        self.dispatch_count = self.dispatch_count.saturating_add(steps.len() as u64);
        self.last_gpu_us = gpu_us;

        let ring_tail = self.ccs_lrc.ring_tail_bytes();
        Ok(DispatchMetrics {
            gpu_us,
            ring_head: ring_tail,
            ring_tail,
            dispatch_count: self.dispatch_count,
        })
    }

    /// Return the ISA size (in bytes) of a loaded kernel slot.
    pub fn kernel_isa_bytes(&self, slot: usize) -> Option<usize> {
        self.kernels.get(slot).and_then(|k| k.map(|m| m.isa_bytes))
    }

    /// Return the parsed `.ze_info` metadata of a loaded kernel slot.
    pub fn kernel_ze_info(&self, slot: usize) -> Option<ZeInfoMeta> {
        self.kernels.get(slot).and_then(|k| k.map(|m| m.ze_info))
    }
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
                simd: SimdWidth::Simd32,
                large_grf: false,
                systolic: false,
                l1_uncached: true,
                slm_size_enc: 0,
                pref_slm_size_enc: 0,
                num_barriers_enc: 0,
                threads_per_tg: 1,
                max_threads: 63,
                num_groups_x: (NUM_ELEMS / 32) as u32,
                num_groups_y: 1,
                num_groups_z: 1,
                local_x_size: 32,
                local_y_size: 1,
                local_z_size: 1,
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
            .map_sysmem_4k(va, buf.phys(), PAGE_SIZE, PAT_IDX_SYSMEM_UC_COH1)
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
                kernel_start_offset: 0x1_0000,
                indirect_data_len: 0x80,
                simd: SimdWidth::Simd16,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_size_enc: encode_xe2_slm_size(2304),
                pref_slm_size_enc: encode_xe2_pref_slm_size(2304),
                num_barriers_enc: 1,
                threads_per_tg: 2,
                max_threads: 2047,
                num_groups_x: 32,
                num_groups_y: 16,
                num_groups_z: 1,
                local_x_size: 16,
                local_y_size: 1,
                local_z_size: 1,
                inline_data: [0, 0, 0, 0, 0x1000, 0, 0x2000, 0],
                fence_va: GPU_VA_CCS_FENCE,
                fence_magic: CCS_VECADD_FENCE_MAGIC,
            },
        );
        // 2 (PIPELINE_SELECT+NOOP) + 22 (SBA) + 3 (SCM) + 6 (CFE) + 6 (leading PC) + 40 (WALKER) + 6 (fence PC) + 2 (BBE+NOOP) = 87 dwords
        assert_eq!(count, 87);
        assert_eq!(buf[0], PIPELINE_SELECT_GPGPU);
        assert_eq!(buf[2], STATE_BASE_ADDRESS_DW0);
        assert_eq!(buf[5], 0); // L1 WBP
        assert_eq!(buf[24], STATE_COMPUTE_MODE_DW0);
        assert_eq!(buf[25], (1 << 31) | (1 << 15)); // Large GRF enabled
        assert_eq!(buf[27], CFE_STATE_DW0);
        assert_eq!(buf[30], 2047 << 16);
        // Leading PIPE_CONTROL invalidates icache + TLB before COMPUTE_WALKER runs.
        assert_ne!(buf[34] & PIPE_CONTROL_INSTRUCTION_CACHE_INVALIDATE, 0);
        assert_ne!(buf[34] & PIPE_CONTROL_TLB_INVALIDATE, 0);
        assert_eq!(buf[39], COMPUTE_WALKER_DW0 | COMPUTE_WALKER_SYSTOLIC_ENABLE);
        assert_eq!(buf[39 + 4], (1 << 30) | (1 << 25) | (1 << 17)); // SIMD16 + inline
        assert_eq!(buf[39 + 5], 0x0000_FFFF);
        assert_eq!(buf[39 + 7], 32);
        assert_eq!(buf[39 + 8], 16);
        assert_eq!(buf[39 + 19], 0x1_0000); // Kernel Start Pointer
        assert_eq!(buf[39 + 24], (1 << 28) | (2 << 26) | (3 << 16) | 2); // B1, TG2, 4K SLM, 2 threads
        assert_eq!(buf[39 + 26], 1); // Preferred SLM Allocation Size = 16K
        assert_eq!(buf[39 + 36], 0x1000);
        assert_eq!(buf[39 + 38], 0x2000);
        assert_eq!(buf[85], MI_BATCH_BUFFER_END);

        // Slim steady-state batch omits 33 dwords of PIPELINE_SELECT/SBA/SCM/CFE -> 48 dwords.
        let slim = encode_compute_batch_ex(
            &mut buf,
            &ComputeDispatchDesc {
                instruction_base_va: GPU_VA_CCS_ISA,
                indirect_base_va: GPU_VA_CCS_INDIRECT,
                kernel_start_offset: 0x1_0000,
                indirect_data_len: 0x80,
                simd: SimdWidth::Simd32,
                large_grf: false,
                systolic: false,
                l1_uncached: true,
                slm_size_enc: 0,
                pref_slm_size_enc: 0,
                num_barriers_enc: 0,
                threads_per_tg: 1,
                max_threads: 511,
                num_groups_x: 1,
                num_groups_y: 1,
                num_groups_z: 1,
                local_x_size: 32,
                local_y_size: 1,
                local_z_size: 1,
                inline_data: [0; 8],
                fence_va: GPU_VA_CCS_FENCE,
                fence_magic: CCS_VECADD_FENCE_MAGIC,
            },
            BatchFlags::SLIM,
        );
        assert_eq!(slim, 48);
        assert_eq!(buf[0], COMPUTE_WALKER_DW0);
        assert_eq!(buf[41] & PIPE_CONTROL_INSTRUCTION_CACHE_INVALIDATE, 0);
        assert_eq!(buf[41] & PIPE_CONTROL_TLB_INVALIDATE, 0);
        assert_eq!(buf[46], MI_BATCH_BUFFER_END);
    }

    #[test]
    fn parse_ze_info_extracts_spill_slm_dpas_and_grf() {
        // Real ocloc ZEBin v1.73 format emits `spill_size:` + `per_thread_memory_buffers` scratch
        // (while `payload_arguments` also has `size: 8` which must NOT be confused with scratch).
        let sample = b"version: '1.73'\nkernels:\n  - name: xmx_gemm\n    execution_env:\n      grf_count: 128\n      simd_size: 16\n      slm_size: 4096\n      has_dpas: true\n      spill_size: 3584\n      barrier_count: 1\n      required_work_group_size: [ 16, 4, 2 ]\n    payload_arguments:\n      - arg_type: arg_bypointer\n        size: 8\n    per_thread_memory_buffers:\n      - type: scratch\n        usage: single_space\n        size: 4096\n";
        let m = parse_ze_info(sample);
        assert!(m.found);
        assert_eq!(m.grf_count, 128);
        assert_eq!(m.simd_size, 16);
        assert_eq!(m.slm_size, 4096);
        assert!(m.has_dpas);
        assert_eq!(m.spill_mem_size, 4096);
        assert_eq!(m.barrier_count, 1);
        assert_eq!(m.req_wg_size, [16, 4, 2]);

        // Clean kernel with payload_arguments `size: 8` must report 0 spill.
        let clean = b"version: '1.73'\nkernels:\n  - name: xmx_gemm\n    execution_env:\n      grf_count: 256\n      simd_size: 16\n      has_dpas: true\n    payload_arguments:\n      - arg_type: arg_bypointer\n        size: 8\n";
        let mc = parse_ze_info(clean);
        assert_eq!(mc.spill_mem_size, 0);
        assert_eq!(mc.grf_count, 256);
    }

    #[test]
    fn bcs_align_16_handles_aligned_and_unaligned_edges() {
        assert_eq!(bcs_align_16(0x1000_0000, 4096), (0x1000_0000, 0, 4096, 0));
        assert_eq!(bcs_align_16(0x1000_0003, 73), (0x1000_0000, 3, 80, 4));
        assert_eq!(bcs_align_16(0x1000_000F, 1), (0x1000_0000, 15, 16, 0));
        assert_eq!(bcs_align_16(0x1000_000F, 2), (0x1000_0000, 15, 32, 15));
    }

    #[test]
    fn esimd_simd1_sets_single_program_flow_and_packs_indirect() {
        let esimd_ze = b"version: '1.73'\nkernels:\n  - name: _ZTS10ProbeEsimd\n    execution_env:\n      grf_count: 128\n      simd_size: 1\n    payload_arguments:\n      - arg_type: arg_bypointer\n        offset: 8\n        size: 8\n      - arg_type: private_base_stateless\n        offset: 0\n        size: 8\n";
        let meta = parse_ze_info(esimd_ze);
        assert_eq!(meta.simd_size, 1);
        assert_eq!(meta.arg0_offset, 8);
        assert_eq!(meta.ct_size, 16);

        let mut ind = [0u8; 1024];
        let va: u64 = 0x0000_0006_0000_1280;
        let inl = [va as u32, (va >> 32) as u32, 0, 0, 0, 0, 0, 0];
        let len = pack_esimd_indirect(&mut ind, [8, 1, 1], &inl, &meta).unwrap();
        assert_eq!(len, 576); // align64(32 + 8*64)
        assert_eq!(u64::from_le_bytes(ind[8..16].try_into().unwrap()), va);
        assert_eq!(u16::from_le_bytes(ind[32 + 7 * 64..32 + 7 * 64 + 2].try_into().unwrap()), 7);

        let mut buf = [0u32; 64];
        let n = encode_compute_batch_ex(
            &mut buf,
            &ComputeDispatchDesc {
                instruction_base_va: GPU_VA_CCS_ISA,
                indirect_base_va: GPU_VA_CCS_INDIRECT,
                kernel_start_offset: 0x2_0000,
                indirect_data_len: len as u32,
                simd: SimdWidth::Simd1,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_size_enc: 0,
                pref_slm_size_enc: 0,
                num_barriers_enc: 0,
                threads_per_tg: 8,
                max_threads: 511,
                num_groups_x: 16,
                num_groups_y: 1,
                num_groups_z: 1,
                local_x_size: 8,
                local_y_size: 1,
                local_z_size: 1,
                inline_data: inl,
                fence_va: GPU_VA_CCS_FENCE,
                fence_magic: CCS_VECADD_FENCE_MAGIC,
            },
            BatchFlags::SLIM,
        );
        assert_eq!(n, 48);
        // Emit Inline [25] must be 0, SIMD Size [31:30] = 2, Message SIMD [18:17] = 2
        assert_eq!(buf[4], (2 << 30) | (2 << 17));
        assert_eq!(buf[5], 0xFFFF_FFFF);
        // idd[2] bit 18 = SingleProgramFlow = 1
        assert_eq!(buf[19 + 2], 1 << 18);
    }
}
