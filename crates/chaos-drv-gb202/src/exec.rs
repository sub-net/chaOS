//! Blackwell (`GB202`) Ring-0 hardware channel bring-up and Copy Engine (`0xCAB5`)
//! DMA execution over GSP-RM R620.
//!
//! Uses `XAL_EP_BAR0_WINDOW` (`0x10_FD40`) + `PRAMIN` (`0x70_0000`) for direct VRAM
//! page-table, instance-block, and `USERD` writes, MMU V3 6-level 57-bit page tables
//! (`PD4 -> PD3 -> PD2 -> PD1 -> PD0 -> PT4K`), and `HOPPER_USERMODE_A` doorbell
//! ringing with GB202 bit 30 (`RUNLIST_DOORBELL_GB202`).

use core::fmt::Write;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::channel::{
    PushBuffer, SUBCH_COMPUTE, SUBCH_COPY_ENGINE, encode_gp_entry, read_gpu_time_ns,
    ring_channel_doorbell, work_submit_token_gb202,
};
use crate::gpu::classes;
use crate::gsp::{GspBootError, GspSession};
use crate::mmu_v3::{
    self, PTE_KIND_PITCH, PTE_KIND_SMSKED_MESSAGE, make_dual_pde, make_rm_pte, make_single_pde,
    va_indices_4k,
};
use crate::qmd::QmdV5;

/// Hopper/Blackwell BAR0 VRAM window register (64 KiB granularity).
pub const NV_XAL_EP_BAR0_WINDOW: usize = 0x0010_FD40;
/// 1 MiB BAR0 PRAMIN aperture mapped through `NV_XAL_EP_BAR0_WINDOW`.
pub const NV_PRAMIN_BASE: usize = 0x0070_0000;
/// `NV_UFLUSH_FB_FLUSH` (write `1`, poll bits `[1:0] == 0`).
pub const NV_UFLUSH_FB_FLUSH: usize = 0x0007_0000;

/// GSP-RM split-VAS server-reserved VA range (`SPLIT_VAS_SERVER_RM_MANAGED_VA_*`).
pub const SPLIT_VAS_START: u64 = 0x0000_0001_0000_0000;
pub const SPLIT_VAS_SIZE: u64 = 0x0000_0000_2000_0000;

/// Client-owned GPU virtual address base for Ring-0 channels (disjoint from `SPLIT_VAS_START`).
pub const CLIENT_VA_BASE: u64 = 0x0000_0002_0000_0000;

/// Base physical VRAM offset for kernel-side page tables, instance blocks, and bounce buffers
/// (64 MiB into VRAM, well below GSP-RM's top-of-VRAM WPR2 carveout).
pub const KERNEL_VRAM_BASE: u64 = 0x0400_0000;
/// Disjoint VRAM pool base for GR global/context buffers and compute pipelines (80 MiB into VRAM).
pub const COMPUTE_VRAM_BASE: u64 = 0x0500_0000;
/// Reserved 40-bit VA region for kernel-mapped GR global and per-TSG context buffers.
pub const KERNEL_CTX_VA_START: u64 = 0x0000_00F0_0000_0000;
pub const KERNEL_CTX_TSG_VA_BASE: u64 = 0x0000_00F1_0000_0000;
/// 4 GiB-aligned SM virtual windows for Hopper/Blackwell compute channels.
pub const SHADER_SMEM_WINDOW_VA: u64 = 0x0000_0004_0000_0000;
pub const SHADER_LMEM_WINDOW_VA: u64 = 0x0000_0008_0000_0000;

/// RM class & control command constants.
pub mod rm {
    pub const NV01_ROOT: u32 = 0x0000_0000;
    pub const NV01_DEVICE_0: u32 = 0x0000_0080;
    pub const NV20_SUBDEVICE_0: u32 = 0x0000_2080;
    pub const FERMI_VASPACE_A: u32 = 0x0000_90F1;
    pub const KEPLER_CHANNEL_GROUP_A: u32 = 0x0000_A06C;

    pub const NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY: u32 = 0x0080_1813;
    pub const NV2080_CTRL_CMD_GPU_PROMOTE_CTX: u32 = 0x2080_012B;
    pub const NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO: u32 = 0x2080_0A2A;
    pub const NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0A32;
    pub const NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_PDB_PROPERTIES: u32 = 0x2080_0A48;
    pub const NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
    pub const NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB: u32 = 0x2080_2A06;
    pub const NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE: u32 = 0x2080_2A08;
    pub const NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 0x90F1_0106;
    pub const NVA06C_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06C_0101;
    pub const NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS: u32 = 0xA06C_010A;
    pub const NVA06F_CTRL_CMD_BIND: u32 = 0xA06F_0102;
    pub const NVA06F_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06F_0103;
    pub const NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xC36F_0108;

    /// `NV2080_ENGINE_TYPE_GR0`.
    pub const ENGINE_GR0: u32 = 0x01;
    /// `NV2080_ENGINE_TYPE_COPY0..COPY9` (`0x09..=0x12`), identical to `RM_ENGINE_TYPE`.
    pub const ENGINE_COPY0: u32 = 0x09;
    pub const ENGINE_COPY2: u32 = 0x0B;
    pub const ENGINE_COPY_MAX: u32 = 0x12;

    /// `USERD.GP_PUT` offset inside the 512-byte USERD struct.
    pub const USERD_GP_PUT_OFFSET: u64 = 0x8C;
}

/// Errors returned during Ring-0 channel creation or hardware DMA verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecError {
    MissingStaticInfo,
    NoCopyEngineRunlist,
    RmAllocFailed { class_id: u32, status: u32 },
    RmControlFailed { cmd: u32, status: u32 },
    Gsp(GspBootError),
    DmaOutOfMemory,
    FbFlushTimeout,
    TlbInvalidateTimeout,
    SemaphoreTimeout { got: u64, want: u64 },
    DataMismatch { word_index: usize, got: u32, want: u32 },
}

impl From<GspBootError> for ExecError {
    fn from(e: GspBootError) -> Self {
        Self::Gsp(e)
    }
}

/// Direct BAR0-window (`XAL_EP_BAR0_WINDOW` + `PRAMIN`) VRAM accessor for Blackwell.
pub struct Bar0Vram<'a> {
    bar0: &'a MmioRegion,
}

impl<'a> Bar0Vram<'a> {
    pub const fn new(bar0: &'a MmioRegion) -> Self {
        Self { bar0 }
    }

    #[inline]
    fn select_window(&self, fb_addr: u64) -> usize {
        let want = (fb_addr >> 16) as u32;
        if self.bar0.read32(NV_XAL_EP_BAR0_WINDOW) != want {
            self.bar0.write32(NV_XAL_EP_BAR0_WINDOW, want);
            let _ = self.bar0.read32(NV_XAL_EP_BAR0_WINDOW);
        }
        NV_PRAMIN_BASE + ((fb_addr & 0xFFFF) as usize)
    }

    #[inline]
    pub fn rd32(&self, fb_addr: u64) -> u32 {
        let off = self.select_window(fb_addr);
        self.bar0.read32(off)
    }

    #[inline]
    pub fn wr32(&self, fb_addr: u64, val: u32) {
        let off = self.select_window(fb_addr);
        self.bar0.write32(off, val);
    }

    #[inline]
    pub fn rd64(&self, fb_addr: u64) -> u64 {
        let off = self.select_window(fb_addr);
        let lo = self.bar0.read32(off) as u64;
        let hi = self.bar0.read32(off + 4) as u64;
        lo | (hi << 32)
    }

    #[inline]
    pub fn wr64(&self, fb_addr: u64, val: u64) {
        let off = self.select_window(fb_addr);
        self.bar0.write32(off, val as u32);
        self.bar0.write32(off + 4, (val >> 32) as u32);
    }

    pub fn zero_4k(&self, fb_addr: u64) {
        let base_off = self.select_window(fb_addr);
        for i in (0..4096).step_by(4) {
            self.bar0.write32(base_off + i, 0);
        }
    }

    pub fn zero_range(&self, fb_addr: u64, size: u64) {
        let mut off = 0u64;
        while off < size {
            let addr = fb_addr + off;
            let base_off = self.select_window(addr);
            let win_rem = 0x1_0000 - (addr & 0xFFFF);
            let chunk = (size - off).min(win_rem) as usize;
            for i in (0..chunk).step_by(4) {
                self.bar0.write32(base_off + i, 0);
            }
            off += chunk as u64;
        }
    }

    pub fn write_words(&self, fb_addr: u64, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            self.wr32(fb_addr + (i as u64) * 4, w);
        }
    }

    pub fn write_bytes(&self, fb_addr: u64, bytes: &[u8]) {
        let mut off = 0usize;
        while off + 4 <= bytes.len() {
            let w = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            self.wr32(fb_addr + off as u64, w);
            off += 4;
        }
        if off < bytes.len() {
            let mut tail = [0u8; 4];
            let rem = bytes.len() - off;
            tail[..rem].copy_from_slice(&bytes[off..]);
            self.wr32(fb_addr + off as u64, u32::from_le_bytes(tail));
        }
    }

    pub fn fb_flush(&self) -> Result<(), ExecError> {
        self.bar0.write32(NV_UFLUSH_FB_FLUSH, 1);
        for _ in 0..10_000 {
            if (self.bar0.read32(NV_UFLUSH_FB_FLUSH) & 3) == 0 {
                return Ok(());
            }
            core::hint::spin_loop();
        }
        Err(ExecError::FbFlushTimeout)
    }
}

/// Simple 4 KiB-aligned bump allocator inside client VRAM.
pub struct VramBumpAlloc {
    next: u64,
    limit: u64,
}

impl VramBumpAlloc {
    pub const fn new(base: u64, size: u64) -> Self {
        Self {
            next: base,
            limit: base + size,
        }
    }

    pub const fn remaining_bytes(&self) -> u64 {
        self.limit.saturating_sub(self.next)
    }

    pub fn alloc_zeroed_4k(&mut self, vram: &Bar0Vram<'_>) -> Result<u64, ExecError> {
        let aligned = (self.next + 0xFFF) & !0xFFF;
        if aligned + 0x1000 > self.limit {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.next = aligned + 0x1000;
        vram.zero_4k(aligned);
        Ok(aligned)
    }

    /// Allocate `size` bytes aligned to `align` (must be power of two) without BAR0 zeroing.
    pub fn alloc_aligned(&mut self, size: u64, align: u64) -> Result<u64, ExecError> {
        let a = align.max(0x1000);
        let mask = a - 1;
        let aligned = (self.next + mask) & !mask;
        let end = aligned.checked_add(size).ok_or(ExecError::DmaOutOfMemory)?;
        if end > self.limit {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.next = end;
        Ok(aligned)
    }
}

/// Minimal 6-level Blackwell MMU V3 page-table tree rooted in VRAM.
pub struct MmuV3Space {
    pub pd4: u64,
    pub pd3: u64,
    pub pd2: u64,
    pub pd1: u64,
    pub split_pd0: u64,
    pub client_pd0: u64,
    pub client_pt4k: u64,
}

impl MmuV3Space {
    /// Allocate the 5 split-VAS page directories (`PD4..PD0`) covering `SPLIT_VAS_START`
    /// plus a dedicated `PD0` + `PT4K` subtree for `[CLIENT_VA_BASE, CLIENT_VA_BASE + 2 MiB)`.
    pub fn alloc_and_encode_split_vas(
        vram: &Bar0Vram<'_>,
        alloc: &mut VramBumpAlloc,
        copy_pdes_params: &mut [u8; 0xB8],
    ) -> Result<Self, ExecError> {
        let pd4 = alloc.alloc_zeroed_4k(vram)?;
        let pd3 = alloc.alloc_zeroed_4k(vram)?;
        let pd2 = alloc.alloc_zeroed_4k(vram)?;
        let pd1 = alloc.alloc_zeroed_4k(vram)?;
        let split_pd0 = alloc.alloc_zeroed_4k(vram)?;
        let client_pd0 = alloc.alloc_zeroed_4k(vram)?;
        let client_pt4k = alloc.alloc_zeroed_4k(vram)?;

        let (s4, s3, s2, s1, _, _) = va_indices_4k(SPLIT_VAS_START);
        let (c4, c3, c2, c1, c0, _) = va_indices_4k(CLIENT_VA_BASE);
        debug_assert_eq!((s4, s3, s2), (c4, c3, c2));
        debug_assert_ne!(s1, c1);

        vram.wr64(pd4 + (s4 as u64) * 8, make_single_pde(Some((pd3, true)), false));
        vram.wr64(pd3 + (s3 as u64) * 8, make_single_pde(Some((pd2, true)), false));
        vram.wr64(pd2 + (s2 as u64) * 8, make_single_pde(Some((pd1, true)), false));
        vram.wr64(pd1 + (s1 as u64) * 8, make_single_pde(Some((split_pd0, true)), false));

        vram.wr64(pd1 + (c1 as u64) * 8, make_single_pde(Some((client_pd0, true)), false));
        let [big, small] = make_dual_pde(None, Some((client_pt4k, true)), false);
        vram.wr64(client_pd0 + (c0 as u64) * 16, big);
        vram.wr64(client_pd0 + (c0 as u64) * 16 + 8, small);

        vram.fb_flush()?;

        encode_copy_server_reserved_pdes([pd4, pd3, pd2, pd1, split_pd0], copy_pdes_params);

        Ok(Self {
            pd4,
            pd3,
            pd2,
            pd1,
            split_pd0,
            client_pd0,
            client_pt4k,
        })
    }

    /// Map one 4 KiB page inside `[CLIENT_VA_BASE, CLIENT_VA_BASE + 2 MiB)`.
    pub fn map_client_4k(
        &self,
        vram: &Bar0Vram<'_>,
        gpu_va: u64,
        phys_addr: u64,
        is_vram: bool,
    ) {
        let (_, _, _, _, _, pte_idx) = va_indices_4k(gpu_va);
        let pte = make_rm_pte(phys_addr, !is_vram, PTE_KIND_PITCH as u8, false, false);
        vram.wr64(self.client_pt4k + (pte_idx as u64) * 8, pte);
    }
}

/// Allocate the 5 split-VAS page directories (`PD4..PD0`) covering `SPLIT_VAS_START`
/// and encode `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS`. Returns `pd4`.
pub fn alloc_split_vas_root(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    copy_pdes_params: &mut [u8; 0xB8],
) -> Result<u64, ExecError> {
    let pd4 = alloc.alloc_zeroed_4k(vram)?;
    let pd3 = alloc.alloc_zeroed_4k(vram)?;
    let pd2 = alloc.alloc_zeroed_4k(vram)?;
    let pd1 = alloc.alloc_zeroed_4k(vram)?;
    let split_pd0 = alloc.alloc_zeroed_4k(vram)?;

    let (s4, s3, s2, s1, _, _) = va_indices_4k(SPLIT_VAS_START);
    vram.wr64(pd4 + (s4 as u64) * 8, make_single_pde(Some((pd3, true)), false));
    vram.wr64(pd3 + (s3 as u64) * 8, make_single_pde(Some((pd2, true)), false));
    vram.wr64(pd2 + (s2 as u64) * 8, make_single_pde(Some((pd1, true)), false));
    vram.wr64(pd1 + (s1 as u64) * 8, make_single_pde(Some((split_pd0, true)), false));
    vram.fb_flush()?;

    encode_copy_server_reserved_pdes([pd4, pd3, pd2, pd1, split_pd0], copy_pdes_params);
    Ok(pd4)
}

#[inline]
fn ensure_single_pde_child(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    table_phys: u64,
    idx: u16,
) -> Result<u64, ExecError> {
    let entry_addr = table_phys + (idx as u64) * 8;
    let cur = vram.rd64(entry_addr);
    if (cur & 0x6) != 0 {
        return Ok(cur & 0x000F_FFFF_FFFF_F000);
    }
    let child = alloc.alloc_zeroed_4k(vram)?;
    vram.wr64(entry_addr, make_single_pde(Some((child, true)), false));
    Ok(child)
}

/// Walk (and lazily allocate) the 6-level Blackwell MMU V3 tree from `pd4` down to `PT4K`
/// for `gpu_va` and return the physical address of the 4 KiB `PT4K` table.
pub fn ensure_pt4k_for_va(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    pd4: u64,
    gpu_va: u64,
) -> Result<u64, ExecError> {
    let (i4, i3, i2, i1, i0, _) = va_indices_4k(gpu_va);
    let pd3 = ensure_single_pde_child(vram, alloc, pd4, i4)?;
    let pd2 = ensure_single_pde_child(vram, alloc, pd3, i3)?;
    let pd1 = ensure_single_pde_child(vram, alloc, pd2, i2)?;
    let pd0 = ensure_single_pde_child(vram, alloc, pd1, i1)?;

    let dual_addr = pd0 + (i0 as u64) * 16;
    let small = vram.rd64(dual_addr + 8);
    if (small & 0x6) != 0 {
        return Ok(small & 0x000F_FFFF_FFFF_F000);
    }
    let pt4k = alloc.alloc_zeroed_4k(vram)?;
    let [_big_inv, small_val] = make_dual_pde(None, Some((pt4k, true)), false);
    vram.wr64(dual_addr + 8, small_val);
    Ok(pt4k)
}

/// Map `[gpu_va .. gpu_va + size)` -> `[phys .. phys + size)` in 4 KiB MMU V3 pages.
#[allow(clippy::too_many_arguments)]
pub fn map_range_4k(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    pd4: u64,
    gpu_va: u64,
    phys: u64,
    size: u64,
    is_vram: bool,
    priv_only: bool,
    read_only: bool,
) -> Result<(), ExecError> {
    let mut cached_2m = u64::MAX;
    let mut cached_pt4k = 0u64;
    let mut off = 0u64;
    while off < size {
        let va = gpu_va + off;
        let bucket_2m = va >> 21;
        if bucket_2m != cached_2m {
            cached_pt4k = ensure_pt4k_for_va(vram, alloc, pd4, va)?;
            cached_2m = bucket_2m;
        }
        let pte_idx = ((va >> 12) & 0x1FF) as u64;
        let kind = if is_vram {
            mmu_v3::PTE_KIND_GENERIC_MEMORY as u8
        } else {
            PTE_KIND_PITCH as u8
        };
        let pte = make_rm_pte(phys + off, !is_vram, kind, priv_only, read_only);
        vram.wr64(cached_pt4k + pte_idx * 8, pte);
        off += 0x1000;
    }
    Ok(())
}

/// Map `[gpu_va .. gpu_va + size)` -> `[phys .. phys + size)` in 2 MiB MMU V3 huge pages
/// (written directly into `PD0[i0].low` with `PD0[i0].high = 0`). Both `gpu_va`, `phys`,
/// and `size` must be 2 MiB-aligned.
#[allow(clippy::too_many_arguments)]
pub fn map_range_2m(
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    pd4: u64,
    gpu_va: u64,
    phys: u64,
    size: u64,
    is_vram: bool,
    priv_only: bool,
    read_only: bool,
) -> Result<(), ExecError> {
    const PAGE_2M: u64 = mmu_v3::PAGE_2M;
    debug_assert_eq!(gpu_va & (PAGE_2M - 1), 0);
    debug_assert_eq!(phys & (PAGE_2M - 1), 0);
    debug_assert_eq!(size & (PAGE_2M - 1), 0);

    let kind = if is_vram {
        mmu_v3::PTE_KIND_GENERIC_MEMORY as u8
    } else {
        PTE_KIND_PITCH as u8
    };
    let mut cached_512m = u64::MAX;
    let mut cached_pd0 = 0u64;
    let mut off = 0u64;
    while off < size {
        let va = gpu_va + off;
        let bucket_512m = va >> 29;
        if bucket_512m != cached_512m {
            let (i4, i3, i2, i1, _, _) = va_indices_4k(va);
            let pd3 = ensure_single_pde_child(vram, alloc, pd4, i4)?;
            let pd2 = ensure_single_pde_child(vram, alloc, pd3, i3)?;
            let pd1 = ensure_single_pde_child(vram, alloc, pd2, i2)?;
            cached_pd0 = ensure_single_pde_child(vram, alloc, pd1, i1)?;
            cached_512m = bucket_512m;
        }
        let i0 = ((va >> 21) & 0xFF) as u64;
        let dual_addr = cached_pd0 + i0 * 16;
        let pte = make_rm_pte(phys + off, !is_vram, kind, priv_only, read_only);
        vram.wr64(dual_addr, pte);
        vram.wr64(dual_addr + 8, 0);
        off += PAGE_2M;
    }
    Ok(())
}

/// Map the 64 KiB Blackwell/Hopper VF doorbell page (`0x0003_0000`, `PTE_KIND_SMSKED_MESSAGE`)
/// at `BAR1 + 0x0` under GSP-RM's `bar1_pde` (`PD4` root), matching `kfifoConstructUsermodeMemdescs_GH100`.
pub fn map_bar1_doorbell_at_zero(
    bar0: &MmioRegion,
    vram: &Bar0Vram<'_>,
    alloc: &mut VramBumpAlloc,
    bar1_pd4: u64,
) -> Result<(), ExecError> {
    const VF_DOORBELL_PAGE: u64 = 0x3_0000;
    let pd3 = alloc.alloc_zeroed_4k(vram)?;
    let pd2 = alloc.alloc_zeroed_4k(vram)?;
    let pd1 = alloc.alloc_zeroed_4k(vram)?;
    let pd0 = alloc.alloc_zeroed_4k(vram)?;
    let pt = alloc.alloc_zeroed_4k(vram)?;

    for i in 0..16u64 {
        let reg = VF_DOORBELL_PAGE + (i << 12);
        vram.wr64(
            pt + i * 8,
            make_rm_pte(reg, true, PTE_KIND_SMSKED_MESSAGE as u8, false, false),
        );
    }
    let [big, small] = make_dual_pde(None, Some((pt, true)), false);
    vram.wr64(pd0, big);
    vram.wr64(pd0 + 8, small);
    vram.wr64(pd1, make_single_pde(Some((pd0, true)), false));
    vram.wr64(pd2, make_single_pde(Some((pd1, true)), false));
    vram.wr64(pd3, make_single_pde(Some((pd2, true)), false));
    vram.wr64(bar1_pd4, make_single_pde(Some((pd3, true)), false));
    let _ = vram.rd32(bar1_pd4);
    vram.fb_flush()?;
    if !mmu_v3::invalidate_tlb(bar0, 0, false, 100_000) {
        return Err(ExecError::TlbInvalidateTimeout);
    }
    Ok(())
}

/// Encode `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` (`0xB8` bytes) for Blackwell MMU V3.
pub fn encode_copy_server_reserved_pdes(pds: [u64; 5], out: &mut [u8; 0xB8]) {
    const SHIFTS: [u32; 5] = [56, 47, 38, 29, 21];
    out.fill(0);
    out[0x08..0x10].copy_from_slice(&0x0020_0000u64.to_le_bytes()); // pageSize = 2 MiB
    out[0x10..0x18].copy_from_slice(&SPLIT_VAS_START.to_le_bytes());
    out[0x18..0x20].copy_from_slice(&(SPLIT_VAS_START + SPLIT_VAS_SIZE - 1).to_le_bytes());
    out[0x20..0x24].copy_from_slice(&5u32.to_le_bytes()); // numLevelsToCopy = 5 (PD4..PD0)
    for (i, (&pd, &shift)) in pds.iter().zip(SHIFTS.iter()).enumerate() {
        let base = 0x28 + i * 24;
        let size: u64 = if i == 0 { 0x10 } else { 0x1000 };
        out[base..base + 8].copy_from_slice(&pd.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&size.to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&1u32.to_le_bytes()); // aperture = VIDMEM
        out[base + 20..base + 24].copy_from_slice(&shift.to_le_bytes());
    }
}

pub(crate) fn put_memdesc(buf: &mut [u8], off: usize, base: u64, size: u64, aperture: u32, cache: u32) {
    buf[off..off + 8].copy_from_slice(&base.to_le_bytes());
    buf[off + 8..off + 16].copy_from_slice(&size.to_le_bytes());
    buf[off + 16..off + 20].copy_from_slice(&aperture.to_le_bytes());
    buf[off + 20..off + 24].copy_from_slice(&cache.to_le_bytes());
}

/// Discover the runlist ID of a non-stubbed async Copy Engine (`COPY4`/`COPY5` preferred,
/// else first valid non-stubbed `COPY*`) via `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE`.
pub fn discover_copy_engine_runlist(
    bar0: &MmioRegion,
    session: &mut GspSession,
    ce_stub_mask: u32,
    max_polls: u32,
) -> Result<(u32, u16), ExecError> {
    let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let mut best: Option<(u32, u16)> = None;
    let mut base_index = 0u32;
    // R620 expanded `NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_ENGINE_DATA_TYPES` from 16 -> 18,
    // making each `NV2080_CTRL_FIFO_DEVICE_ENTRY` 108 bytes (`0xC + 32 * 108 = 3468`).
    let entry_size: usize = match session.msgq.abi {
        crate::rpc::GspAbiVersion::R620 => 108,
        crate::rpc::GspAbiVersion::R580 => 100,
    };
    let table_len = 0xC + 32 * entry_size;
    let mut params = [0u8; 0xC + 32 * 108];

    for _ in 0..4 {
        let slice = &mut params[..table_len];
        slice.fill(0);
        slice[0..4].copy_from_slice(&base_index.to_le_bytes());
        let st = session.rm_control_inout(
            bar0,
            info.internal_client,
            info.internal_subdevice,
            rm::NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE,
            slice,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE,
                status: st,
            });
        }
        let n = u32::from_le_bytes(slice[4..8].try_into().unwrap()).min(32);
        for i in 0..n as usize {
            let e = 0xC + i * entry_size;
            let rm_engine = u32::from_le_bytes(slice[e + 8..e + 12].try_into().unwrap());
            let runlist = u32::from_le_bytes(slice[e + 12..e + 16].try_into().unwrap()) as u16;
            if (rm::ENGINE_COPY0..=rm::ENGINE_COPY_MAX).contains(&rm_engine) {
                let ce_idx = rm_engine - rm::ENGINE_COPY0;
                if ce_idx < 32 && (ce_stub_mask & (1u32 << ce_idx)) != 0 {
                    continue;
                }
                // Prefer async CE (COPY2+ — COPY0 shares GR0's runlist).
                if ce_idx >= 2 {
                    return Ok((rm_engine, runlist));
                }
                if best.is_none() {
                    best = Some((rm_engine, runlist));
                }
            }
        }
        if slice[8] == 0 {
            break;
        }
        base_index = base_index.saturating_add(n);
    }

    best.ok_or(ExecError::NoCopyEngineRunlist)
}

/// Discover the runlist ID for a specific `RM_ENGINE_TYPE` (e.g. `rm::ENGINE_GR0 = 1`).
pub fn discover_engine_runlist(
    bar0: &MmioRegion,
    session: &mut GspSession,
    wanted_engine: u32,
    max_polls: u32,
) -> Result<u16, ExecError> {
    let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let mut base_index = 0u32;
    let entry_size: usize = match session.msgq.abi {
        crate::rpc::GspAbiVersion::R620 => 108,
        crate::rpc::GspAbiVersion::R580 => 100,
    };
    let table_len = 0xC + 32 * entry_size;
    let mut params = [0u8; 0xC + 32 * 108];

    for _ in 0..4 {
        let slice = &mut params[..table_len];
        slice.fill(0);
        slice[0..4].copy_from_slice(&base_index.to_le_bytes());
        let st = session.rm_control_inout(
            bar0,
            info.internal_client,
            info.internal_subdevice,
            rm::NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE,
            slice,
            max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE,
                status: st,
            });
        }
        let n = u32::from_le_bytes(slice[4..8].try_into().unwrap()).min(32);
        for i in 0..n as usize {
            let e = 0xC + i * entry_size;
            let rm_engine = u32::from_le_bytes(slice[e + 8..e + 12].try_into().unwrap());
            let runlist = u32::from_le_bytes(slice[e + 12..e + 16].try_into().unwrap()) as u16;
            if rm_engine == wanted_engine {
                return Ok(runlist);
            }
        }
        if slice[8] == 0 {
            break;
        }
        base_index = base_index.saturating_add(n);
    }

    Err(ExecError::NoCopyEngineRunlist)
}

/// Summary metrics from a successful live Copy Engine hardware DMA + semaphore proof.
#[derive(Debug, Clone, Copy)]
pub struct CeSmokeReport {
    pub engine_type: u32,
    pub runlist_id: u16,
    pub chid: u16,
    pub bytes_copied: usize,
    pub semaphore_value: u64,
    pub gpu_elapsed_ns: u64,
}

/// End-to-end Ring-0 hardware proof on Blackwell (`GB202`):
/// 1. Discover Copy Engine runlist + fault method buffer size via GSP-RM.
/// 2. Allocate RM client, device, subdevice, MMU V3 split VASpace, TSG, GPFIFO channel (`0xCA6F`),
///    and Copy Engine object (`0xCAB5`).
/// 3. Submit a pushbuffer executing Sysmem -> VRAM -> Sysmem 4 KiB DMA + 64-bit host semaphore
///    release (`0xCAFE_BABE_1234_5678`), ring `HOPPER_USERMODE_A` doorbell with GB202 bit 30,
///    and verify semaphore completion and bit-for-bit DMA payload integrity.
pub fn run_ce_dma_smoke_test(
    bar0: &MmioRegion,
    bar1: Option<&MmioRegion>,
    session: &mut GspSession,
    dma: &mut DmaAllocator,
    log_sink: &mut impl Write,
) -> Result<CeSmokeReport, ExecError> {
    const MAX_POLLS: u32 = 5_000_000;
    const H_CLIENT: u32 = 0xC1D0_0001;
    const H_DEVICE: u32 = 0xC1D0_0002;
    const H_SUBDEV: u32 = 0xC1D0_0003;
    const H_VAS: u32 = 0xC1D0_0004;
    const H_TSG: u32 = 0xC1D0_0010;
    const H_CHAN: u32 = 0xC1D0_0011;
    const H_CE: u32 = 0xC1D0_0012;
    const CHID: u16 = 8;

    let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let mut ce_stub = [0u8; 4];
    let ce_stub_st = session.rm_control_inout(
        bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB,
        &mut ce_stub,
        MAX_POLLS,
    );
    let ce_stub_mask = if ce_stub_st == Ok(0) {
        u32::from_le_bytes(ce_stub)
    } else {
        0
    };
    let (ce_engine, runlist_id) =
        discover_copy_engine_runlist(bar0, session, ce_stub_mask, MAX_POLLS)?;
    let _ = writeln!(
        log_sink,
        "[ce]   discovered CE engine={:#x} runlist={} ce_stub={:#x} (st={:?})",
        ce_engine, runlist_id, ce_stub_mask, ce_stub_st
    );

    let mut fmb_size_bytes = [0u8; 4];
    let st = session.rm_control_inout(
        bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
        &mut fmb_size_bytes,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
            status: st,
        });
    }
    let fmb_size = u32::from_le_bytes(fmb_size_bytes) as usize;
    let _ = writeln!(log_sink, "[ce]   fault method buffer size={} bytes", fmb_size);

    // 1. Allocate Client (`NV01_ROOT` = 0, `NV0000_ALLOC_PARAMETERS` = 120 B), Device (0x38 B),
    //    Subdevice (4 B), and VASpace (0x38 B).
    let mut root_p = [0u8; 120];
    root_p[0..4].copy_from_slice(&H_CLIENT.to_le_bytes());
    root_p[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        0,
        H_CLIENT,
        rm::NV01_ROOT,
        &mut root_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV01_ROOT,
            status: st,
        });
    }

    let mut dev_p = [0u8; 0x38];
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_CLIENT,
        H_DEVICE,
        rm::NV01_DEVICE_0,
        &mut dev_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV01_DEVICE_0,
            status: st,
        });
    }

    let mut sub_p = [0u8; 4];
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_DEVICE,
        H_SUBDEV,
        rm::NV20_SUBDEVICE_0,
        &mut sub_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV20_SUBDEVICE_0,
            status: st,
        });
    }

    let mut vas_p = [0u8; 0x38];
    // NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED (1 << 3): host owns MMU V3 tables
    // and binds PD4 via `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` (`0x0080_1813`).
    vas_p[4..8].copy_from_slice(&(1u32 << 3).to_le_bytes());
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_DEVICE,
        H_VAS,
        rm::FERMI_VASPACE_A,
        &mut vas_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::FERMI_VASPACE_A,
            status: st,
        });
    }

    // 2. Build 6-level MMU V3 tables in VRAM and bind PD4 via `SET_PAGE_DIRECTORY`.
    let vram = Bar0Vram::new(bar0);
    let mut valloc = VramBumpAlloc::new(KERNEL_VRAM_BASE, 16 * 1024 * 1024);
    if bar1.is_some() && info.bar1_pde != 0 {
        map_bar1_doorbell_at_zero(bar0, &vram, &mut valloc, info.bar1_pde)?;
        if let Some(b1) = bar1 {
            let b1_t0 = b1.read32(0x80);
            let _ = writeln!(log_sink, "[ce]   BAR1 SMSKED doorbell mapped @ BAR1+0 (TIME_0={:#010x})", b1_t0);
        }
    }
    let mut copy_pdes = [0u8; 0xB8];
    let mmu = MmuV3Space::alloc_and_encode_split_vas(&vram, &mut valloc, &mut copy_pdes)?;
    let mut set_pd = [0u8; 0x20];
    set_pd[0x00..0x08].copy_from_slice(&mmu.pd4.to_le_bytes());
    set_pd[0x08..0x0C].copy_from_slice(&2u32.to_le_bytes()); // 2 PDE4 entries (MMU V3)
    set_pd[0x0C..0x10].copy_from_slice(&(1u32 << 3).to_le_bytes()); // ALL_CHANNELS | VIDMEM
    set_pd[0x10..0x14].copy_from_slice(&H_VAS.to_le_bytes());
    set_pd[0x18..0x1C].copy_from_slice(&1u32.to_le_bytes()); // subDeviceId = 1
    set_pd[0x1C..0x20].copy_from_slice(&u32::MAX.to_le_bytes()); // pasid = invalid
    let st = session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_DEVICE,
        rm::NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
        &mut set_pd,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
            status: st,
        });
    }
    let _ = writeln!(log_sink, "[ce]   MMU V3 external VAS bound via SET_PAGE_DIRECTORY (pd4={:#x})", mmu.pd4);

    // 3. Allocate TSG + promote 2 sysmem fault method buffers.
    let mut tsg_p = [0u8; 0x20];
    tsg_p[0x08..0x0C].copy_from_slice(&H_VAS.to_le_bytes());
    tsg_p[0x0C..0x10].copy_from_slice(&ce_engine.to_le_bytes());
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_DEVICE,
        H_TSG,
        rm::KEPLER_CHANNEL_GROUP_A,
        &mut tsg_p,
        MAX_POLLS,
    ).inspect_err(|_| { session.log_rm.drain_to(log_sink); })?;
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        return Err(ExecError::RmAllocFailed {
            class_id: rm::KEPLER_CHANNEL_GROUP_A,
            status: st,
        });
    }
    let _ = writeln!(log_sink, "[ce]   TSG 0xA06C allocated");

    let fmb_alloc_len = fmb_size.max(PAGE_SIZE);
    let mthd0 = dma.alloc_zeroed(fmb_alloc_len, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mthd1 = dma.alloc_zeroed(fmb_alloc_len, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut promote_p = [0u8; 0x58];
    for (i, buf) in [mthd0.phys, mthd1.phys].iter().enumerate() {
        let off = 32 * i;
        promote_p[off..off + 8].copy_from_slice(&buf.to_le_bytes());
        promote_p[off + 8..off + 16].copy_from_slice(&(fmb_size as u64).to_le_bytes());
        promote_p[off + 16..off + 24].copy_from_slice(&1u64.to_le_bytes());
        promote_p[off + 24..off + 28].copy_from_slice(&1u32.to_le_bytes()); // ADDR_SYSMEM
        promote_p[off + 28..off + 32].copy_from_slice(&0u32.to_le_bytes()); // CACHED
    }
    promote_p[0x50..0x54].copy_from_slice(&2u32.to_le_bytes());
    let st = session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_TSG,
        rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
        &mut promote_p,
        MAX_POLLS,
    ).inspect_err(|_| { session.log_rm.drain_to(log_sink); })?;
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        return Err(ExecError::RmControlFailed {
            cmd: rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            status: st,
        });
    }
    let _ = writeln!(log_sink, "[ce]   fault method buffers promoted");

    // 4. Allocate GPFIFO, PushBuffer, Src, Dst, Semaphore (sysmem) + Bounce/Inst/USERD (VRAM).
    let mut gpfifo_buf: DmaBuf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut pb_buf: DmaBuf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut src_buf: DmaBuf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut dst_buf: DmaBuf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut sem_buf: DmaBuf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;

    let inst_vram = valloc.alloc_zeroed_4k(&vram)?;
    let userd_vram = valloc.alloc_zeroed_4k(&vram)?;
    let bounce_vram = valloc.alloc_zeroed_4k(&vram)?;

    let va_gpfifo = CLIENT_VA_BASE;
    let va_pb = CLIENT_VA_BASE + 0x1_0000;
    let va_src = CLIENT_VA_BASE + 0x2_0000;
    let va_dst = CLIENT_VA_BASE + 0x3_0000;
    let va_sem = CLIENT_VA_BASE + 0x4_0000;
    let va_bounce = CLIENT_VA_BASE + 0x5_0000;

    mmu.map_client_4k(&vram, va_gpfifo, gpfifo_buf.phys, false);
    mmu.map_client_4k(&vram, va_pb, pb_buf.phys, false);
    mmu.map_client_4k(&vram, va_src, src_buf.phys, false);
    mmu.map_client_4k(&vram, va_dst, dst_buf.phys, false);
    mmu.map_client_4k(&vram, va_sem, sem_buf.phys, false);
    mmu.map_client_4k(&vram, va_bounce, bounce_vram, true);
    vram.fb_flush()?;
    if !mmu_v3::invalidate_tlb(bar0, mmu.pd4, false, 100_000) {
        return Err(ExecError::TlbInvalidateTimeout);
    }

    // 5. Allocate BLACKWELL_CHANNEL_GPFIFO_B (0xCA6F) + BLACKWELL_DMA_COPY_B (0xCAB5).
    // R620 `NV_CHANNEL_ALLOC_PARAMS` (`alloc_channel.h`) added `hHandleVASpace` at +0x20
    // (shifting `userdOffset`..`ProcessID` by +8 B) and `tpcConfigID` at +0x170 -> total 0x178 B.
    let (ch_len, off_shift): (usize, usize) = match session.msgq.abi {
        crate::rpc::GspAbiVersion::R620 => (0x178, 8),
        crate::rpc::GspAbiVersion::R580 => (0x170, 0),
    };
    let mut ch_buf = [0u8; 0x178];
    let ch_p = &mut ch_buf[..ch_len];
    let chid_u32 = CHID as u32;
    let flags = (1u32 << 21) | ((chid_u32 / 8) << 12) | ((chid_u32 % 8) << 8) | (1u32 << 5);
    ch_p[0x08..0x10].copy_from_slice(&va_gpfifo.to_le_bytes());
    ch_p[0x10..0x14].copy_from_slice(&128u32.to_le_bytes()); // gpFifoEntries
    ch_p[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
    // TSG-parented channels inherit `hVASpace` from the parent TSG (`hVASpace` MUST be 0 here).
    ch_p[0x80 + off_shift..0x84 + off_shift].copy_from_slice(&ce_engine.to_le_bytes());
    put_memdesc(ch_p, 0x90 + off_shift, inst_vram, 0x1000, 2, 1); // instanceMem (VRAM, UC)
    put_memdesc(ch_p, 0xA8 + off_shift, userd_vram, 0x200, 2, 1); // userdMem (VRAM, UC)
    put_memdesc(ch_p, 0xC0 + off_shift, inst_vram, 0x200, 2, 1); // ramfcMem (VRAM, UC)
    put_memdesc(ch_p, 0xD8 + off_shift, mthd0.phys, fmb_size as u64, 1, 0); // mthdbufMem (sysmem)
    // internalFlags: PRIVILEGE_KERNEL (2) | ERR_NOTIFIER_NONE (1<<2) | ECC_NOTIFIER_NONE (1<<4)
    ch_p[0xF4 + off_shift..0xF8 + off_shift].copy_from_slice(&0x16u32.to_le_bytes());
    ch_p[0x128 + off_shift..0x12C + off_shift].copy_from_slice(&u32::MAX.to_le_bytes()); // processID

    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_TSG,
        H_CHAN,
        classes::BLACKWELL_CHANNEL_GPFIFO_B,
        ch_p,
        MAX_POLLS,
    ).inspect_err(|_| { session.log_rm.drain_to(log_sink); })?;
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        return Err(ExecError::RmAllocFailed {
            class_id: classes::BLACKWELL_CHANNEL_GPFIFO_B,
            status: st,
        });
    }
    let assigned_cid = u32::from_le_bytes(
        ch_p[0x84 + off_shift..0x88 + off_shift].try_into().unwrap(),
    );
    let inst_pdb = vram.rd64(inst_vram + 0x200);
    let _ = writeln!(
        log_sink,
        "[ce]   channel 0xCA6F allocated (assigned_cid={} inst_pdb={:#018x})",
        assigned_cid, inst_pdb
    );

    let mut ce_p = [0u8; 8];
    ce_p[0..4].copy_from_slice(&1u32.to_le_bytes()); // version = 1
    ce_p[4..8].copy_from_slice(&ce_engine.to_le_bytes());
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_CHAN,
        H_CE,
        classes::BLACKWELL_DMA_COPY_B,
        &mut ce_p,
        MAX_POLLS,
    ).inspect_err(|_| { session.log_rm.drain_to(log_sink); })?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: classes::BLACKWELL_DMA_COPY_B,
            status: st,
        });
    }

    // 6. Schedule channel (`0xA06F_0103`) and TSG (`0xA06C_0101`), and query GSP-RM's
    //    authoritative work submit token (`0xC36F_0108`).
    let mut ch_sched_p = [1u8, 0u8, 0u8];
    let _ = session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_CHAN,
        rm::NVA06F_CTRL_CMD_GPFIFO_SCHEDULE,
        &mut ch_sched_p,
        MAX_POLLS,
    );
    let mut sched_p = [1u8, 0u8, 0u8];
    let st = session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_TSG,
        rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
        &mut sched_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmControlFailed {
            cmd: rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
            status: st,
        });
    }
    let mut tok_p = [0u8; 4];
    let gsp_tok = match session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_CHAN,
        rm::NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
        &mut tok_p,
        MAX_POLLS,
    ) {
        Ok(0) => Some(u32::from_le_bytes(tok_p)),
        _ => None,
    };
    let token = gsp_tok.unwrap_or_else(|| work_submit_token_gb202(runlist_id, CHID));
    let _ = writeln!(
        log_sink,
        "[ce]   channel 0xCA6F + CE 0xCAB5 scheduled (chid={} runlist={} token={:#010x})",
        CHID, runlist_id, token
    );

    // 7. Fill source pattern, encode Sysmem -> VRAM -> Sysmem + 64-bit WFI semaphore pushbuffer.
    const TEST_SEM_VALUE: u64 = 0xCAFE_BABE_1234_5678;
    let src_slice = src_buf.as_mut_slice();
    for i in 0..(PAGE_SIZE / 4) {
        let pattern = 0xA500_0000u32 ^ ((i as u32).wrapping_mul(0x0101_0101));
        src_slice[i * 4..i * 4 + 4].copy_from_slice(&pattern.to_le_bytes());
    }
    dst_buf.as_mut_slice().fill(0);
    sem_buf.as_mut_slice().fill(0);

    let mut pb = PushBuffer::<64>::new();
    let _ = pb.push_set_object(SUBCH_COPY_ENGINE, classes::BLACKWELL_DMA_COPY_B);
    let _ = pb.push_ce_memcopy(va_bounce, va_src, PAGE_SIZE as u32);
    let _ = pb.push_ce_memcopy(va_dst, va_bounce, PAGE_SIZE as u32);
    let _ = pb.push_host_semaphore_release64(va_sem, TEST_SEM_VALUE);

    let pb_slice = pb_buf.as_mut_slice();
    for (i, &w) in pb.as_slice().iter().enumerate() {
        pb_slice[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }

    let gp = encode_gp_entry(va_pb, pb.len_bytes(), false, 0).expect("valid GP entry");
    let gp_slice = gpfifo_buf.as_mut_slice();
    gp_slice[0..4].copy_from_slice(&gp[0].to_le_bytes());
    gp_slice[4..8].copy_from_slice(&gp[1].to_le_bytes());

    fence(Ordering::Release);
    vram.wr32(userd_vram + rm::USERD_GP_PUT_OFFSET, 1);
    vram.fb_flush()?;

    let t0 = read_gpu_time_ns(bar0);
    if let Some(b1) = bar1 {
        fence(Ordering::Release);
        b1.write32(0x90, token);
    }
    ring_channel_doorbell(bar0, token);

    // 8. Poll 64-bit host semaphore in coherent sysmem.
    let sem_ptr = sem_buf.ptr as *const u64;
    let mut got_sem = 0u64;
    for _ in 0..MAX_POLLS {
        got_sem = unsafe { core::ptr::read_volatile(sem_ptr) };
        if got_sem == TEST_SEM_VALUE {
            break;
        }
        core::hint::spin_loop();
    }
    let t1 = read_gpu_time_ns(bar0);
    fence(Ordering::Acquire);

    if got_sem != TEST_SEM_VALUE {
        let gp_get = vram.rd32(userd_vram + 0x88);
        let gp_put = vram.rd32(userd_vram + 0x8C);
        let pb_put = vram.rd32(userd_vram + 0x40);
        let pb_get = vram.rd32(userd_vram + 0x44);
        let _ = writeln!(
            log_sink,
            "[ce]   timeout diag: token={:#010x} USERD GP_GET={} GP_PUT={} GET={:#x} PUT={:#x} dt={}ns",
            token,
            gp_get,
            gp_put,
            pb_get,
            pb_put,
            t1.saturating_sub(t0)
        );
        let mut ev_buf = [0u8; 512];
        for _ in 0..8 {
            match session.msgq.try_recv_msg(bar0, &mut ev_buf) {
                Some(crate::rpc::RxMessage::Rpc(h)) => {
                    let _ = writeln!(
                        log_sink,
                        "[ce]   async RPC fn={:#x} res={:#x} len={}",
                        h.function, h.result, h.payload_len
                    );
                }
                Some(crate::rpc::RxMessage::GmcApi(g)) => {
                    let _ = writeln!(
                        log_sink,
                        "[ce]   async GMCAPI cmd={:#x} st={:#x} len={}",
                        g.command, g.status, g.payload_len
                    );
                }
                None => break,
            }
        }
        session.log_rm.drain_to(log_sink);
        session.log_intr.drain_to(log_sink);
        return Err(ExecError::SemaphoreTimeout {
            got: got_sem,
            want: TEST_SEM_VALUE,
        });
    }

    // 9. Verify 4 KiB Sysmem -> GDDR7 VRAM -> Sysmem round-trip bit-for-bit.
    let dst_slice = dst_buf.as_mut_slice();
    for i in 0..(PAGE_SIZE / 4) {
        let want = 0xA500_0000u32 ^ ((i as u32).wrapping_mul(0x0101_0101));
        let got = u32::from_le_bytes(dst_slice[i * 4..i * 4 + 4].try_into().unwrap());
        if got != want {
            return Err(ExecError::DataMismatch {
                word_index: i,
                got,
                want,
            });
        }
    }

    let dt = t1.saturating_sub(t0);
    let _ = writeln!(
        log_sink,
        "[ce]   DMA+SEM PASS: {} B sys->VRAM->sys verified, sem={:#018x}, dt={} ns",
        PAGE_SIZE, got_sem, dt
    );

    // Cleanly free our RM client so GSP-RM tears down the test channel before unload.
    let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);

    Ok(CeSmokeReport {
        engine_type: ce_engine,
        runlist_id,
        chid: CHID,
        bytes_copied: PAGE_SIZE,
        semaphore_value: got_sem,
        gpu_elapsed_ns: dt,
    })
}

/// Summary metrics from a successful live `BLACKWELL_COMPUTE_B` (`0xCEC0`) + QMD v5.0
/// `sm_120a` shader execution proof on hardware.
#[derive(Debug, Clone, Copy)]
pub struct ComputeSmokeReport {
    pub runlist_id: u16,
    pub chid: u16,
    pub elements_verified: usize,
    pub qmd_semaphore: u64,
    pub host_semaphore: u64,
    pub gpu_elapsed_ns: u64,
}

/// Persistent GR0 global context buffers allocated once for the lifetime of the GSP session.
pub(crate) struct GrGlobals {
    /// Physical addresses indexed by `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_*` (`0..12`).
    pub(crate) pa: [u64; 12],
    /// Aligned byte sizes indexed by `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_*` (`0..12`).
    pub(crate) size: [u64; 12],
    /// Per-TSG `[MAIN, PM, PATCH]` sizes reported by GSP-RM `0x2080_0A32`.
    pub(crate) ctx_sizes: [u64; 3],
    /// Keep FECS event sysmem buffer alive for the session.
    pub(crate) _fecs_buf: Option<DmaBuf>,
}

/// Blackwell2 (`GB202`) per-TSG GR context buffer sizes: `[MAIN, PM, PATCH]`.
const GB202_GR_CTX_SIZES: [u64; 3] = [0x28_0000, 0x2_0000, 0x8000];

#[inline]
pub(crate) const fn align_up(v: u64, align: u64) -> u64 {
    let m = align - 1;
    (v + m) & !m
}

/// Query GR0 context buffer sizes (`0x2080_0A32`), allocate global GR buffers, and capture
/// the mandatory GR golden context image via a temporary privileged `GR0` channel +
/// `BLACKWELL_B` (`0xCE97`) allocation.
pub(crate) fn capture_gr_golden_context(
    bar0: &MmioRegion,
    vram: &Bar0Vram<'_>,
    valloc: &mut VramBumpAlloc,
    session: &mut GspSession,
    dma: &mut DmaAllocator,
    fmb_size: usize,
    max_polls: u32,
    log_sink: &mut impl Write,
) -> Result<GrGlobals, ExecError> {
    const GOLD_CLIENT: u32 = 0xC1D1_0001;
    const GOLD_DEVICE: u32 = 0xC1D1_0002;
    const GOLD_SUBDEV: u32 = 0xC1D1_0003;
    const GOLD_VAS: u32 = 0xC1D1_0004;
    const GOLD_CHAN: u32 = 0xC1D1_0010;
    const GOLD_GR: u32 = 0xC1D1_0011;
    const GOLD_GROUP: u32 = 0x5A00_0001;
    const GOLD_CHID: u32 = 0;

    let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let mut ctx_info = [0u8; 0x680];
    let st = session.rm_control_inout(
        bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO,
        &mut ctx_info,
        max_polls,
    )?;
    if st != 0 {
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO,
            status: st,
        });
    }

    let mut gr_size = [0u32; 0x1A];
    let mut gr_align = [0u32; 0x1A];
    for i in 0..0x1A {
        gr_size[i] = u32::from_le_bytes(ctx_info[8 * i..8 * i + 4].try_into().unwrap());
        gr_align[i] = u32::from_le_bytes(ctx_info[8 * i + 4..8 * i + 8].try_into().unwrap());
    }

    let mut pa = [0u64; 12];
    let mut size = [0u64; 12];
    const GLOBAL_IDS: [usize; 7] = [3, 4, 5, 6, 8, 10, 11];
    const GLOBAL_ENG: [usize; 7] = [0x11, 0x12, 0x13, 0x14, 0x16, 0x18, 0x18];
    for (&id, &eng) in GLOBAL_IDS.iter().zip(GLOBAL_ENG.iter()) {
        let sz = align_up(gr_size[eng] as u64, 0x1000);
        size[id] = sz;
        if sz != 0 {
            let align = (gr_align[eng] as u64).max(0x1000);
            pa[id] = valloc.alloc_aligned(sz, align)?;
            vram.zero_range(pa[id], sz);
        }
    }
    let fecs_sz = align_up(gr_size[0x17] as u64, 0x1000);
    size[9] = fecs_sz;
    let fecs_buf = if fecs_sz != 0 {
        let buf = dma
            .alloc_zeroed(fecs_sz as usize, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        pa[9] = buf.phys;
        Some(buf)
    } else {
        None
    };

    // Query `max_subctx` (`0x2080_0A2A` +0x164) and `bPerSubctxHeaderSupported` (`0x2080_0A48` +0x00)
    // to compute the full MAIN context buffer size (`kgraphicsGetMainCtxBufferSize`: base + max_subctx * 4 KiB).
    let mut gr_info_buf = [0u8; 0xE80];
    let max_subctx = if session.rm_control_inout(
        bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO,
        &mut gr_info_buf,
        max_polls,
    ) == Ok(0)
    {
        u32::from_le_bytes(gr_info_buf[0x164..0x168].try_into().unwrap())
    } else {
        64
    };
    let mut pdb_props = [0u8; 8];
    let per_subctx_hdr = if session.rm_control_inout(
        bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_PDB_PROPERTIES,
        &mut pdb_props,
        max_polls,
    ) == Ok(0)
    {
        pdb_props[0] != 0
    } else {
        true
    };
    let subctx_extra = if per_subctx_hdr {
        (max_subctx as u64) << 12
    } else {
        0
    };

    let ctx_sizes = [
        if gr_size[0x00] != 0 {
            align_up(gr_size[0x00] as u64, 0x1000) + subctx_extra
        } else {
            GB202_GR_CTX_SIZES[0] + subctx_extra
        },
        if gr_size[0x09] != 0 {
            align_up(gr_size[0x09] as u64, 0x1000)
        } else {
            GB202_GR_CTX_SIZES[1]
        },
        if gr_size[0x10] != 0 {
            align_up(gr_size[0x10] as u64, 0x1000)
        } else {
            GB202_GR_CTX_SIZES[2]
        },
    ];

    let _ = writeln!(
        log_sink,
        "[gr]   ctx: main={:#x} (base={:#x} + {}x4KiB subctx) pm={:#x} patch={:#x}",
        ctx_sizes[0], gr_size[0x00], if per_subctx_hdr { max_subctx } else { 0 }, ctx_sizes[1], ctx_sizes[2]
    );
    let _ = writeln!(
        log_sink,
        "[gr]   globals: bundle={:#x} pagepool={:#x} attr={:#x} rtv={:#x} fecs={:#x} priv={:#x}",
        size[3], size[4], size[5], size[6], size[9], size[11]
    );

    // Allocate & zero temporary golden channel buffers.
    let gold_main = valloc.alloc_aligned(ctx_sizes[0], 0x1000)?;
    let gold_pm = valloc.alloc_aligned(ctx_sizes[1], 0x1000)?;
    let gold_patch = valloc.alloc_aligned(ctx_sizes[2], 0x1000)?;
    vram.zero_range(gold_main, ctx_sizes[0]);
    vram.zero_range(gold_pm, ctx_sizes[1]);
    vram.zero_range(gold_patch, ctx_sizes[2]);
    let gold_inst = valloc.alloc_zeroed_4k(vram)?;
    let gold_userd = valloc.alloc_zeroed_4k(vram)?;
    let gold_mthd0 = dma
        .alloc_zeroed(fmb_size.max(PAGE_SIZE), PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;

    // Allocate temporary golden client, device, subdevice, and kernel-managed VASpace (flags = 0).
    let mut root_p = [0u8; 120];
    root_p[0..4].copy_from_slice(&GOLD_CLIENT.to_le_bytes());
    root_p[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let st = session.rm_alloc_inout(
        bar0,
        GOLD_CLIENT,
        0,
        GOLD_CLIENT,
        rm::NV01_ROOT,
        &mut root_p,
        max_polls,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV01_ROOT,
            status: st,
        });
    }

    let mut dev_p = [0u8; 0x38];
    let st = session.rm_alloc_inout(
        bar0,
        GOLD_CLIENT,
        GOLD_CLIENT,
        GOLD_DEVICE,
        rm::NV01_DEVICE_0,
        &mut dev_p,
        max_polls,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, GOLD_CLIENT, GOLD_CLIENT, max_polls);
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV01_DEVICE_0,
            status: st,
        });
    }

    let mut sub_p = [0u8; 4];
    let st = session.rm_alloc_inout(
        bar0,
        GOLD_CLIENT,
        GOLD_DEVICE,
        GOLD_SUBDEV,
        rm::NV20_SUBDEVICE_0,
        &mut sub_p,
        max_polls,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, GOLD_CLIENT, GOLD_CLIENT, max_polls);
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV20_SUBDEVICE_0,
            status: st,
        });
    }

    let mut vas_p = [0u8; 0x38];
    let st = session.rm_alloc_inout(
        bar0,
        GOLD_CLIENT,
        GOLD_DEVICE,
        GOLD_VAS,
        rm::FERMI_VASPACE_A,
        &mut vas_p,
        max_polls,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, GOLD_CLIENT, GOLD_CLIENT, max_polls);
        return Err(ExecError::RmAllocFailed {
            class_id: rm::FERMI_VASPACE_A,
            status: st,
        });
    }

    let mut copy_pdes = [0u8; 0xB8];
    let gold_pd4 = alloc_split_vas_root(vram, valloc, &mut copy_pdes)?;
    let st = session.rm_control_inout(
        bar0,
        GOLD_CLIENT,
        GOLD_VAS,
        rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
        &mut copy_pdes,
        max_polls,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, GOLD_CLIENT, GOLD_CLIENT, max_polls);
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            status: st,
        });
    }
    let _ = writeln!(log_sink, "[gr]   golden: COPY_SERVER_RESERVED_PDES ok (pd4={:#x})", gold_pd4);

    // Power-of-two aligned GPU VAs for MMU V3 (starting at 0x1_2001_0000).
    const GID: [u16; 11] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11];
    let mut gva = [1u64; 11];
    gva[9] = 0; // PRIV_ACCESS_MAP (10) unmapped on privileged golden channel
    let mut next_va = 0x1_2001_0000u64;
    for i in 0..11 {
        let sz = match GID[i] {
            0 => ctx_sizes[0],
            1 => ctx_sizes[1],
            2 => ctx_sizes[2],
            id => size[id as usize],
        };
        if gva[i] != 0 && sz != 0 {
            let pow2 = sz.next_power_of_two();
            gva[i] = align_up(next_va, pow2);
            next_va = gva[i] + pow2;
        } else {
            gva[i] = 0;
        }
    }

    for i in 0..11 {
        if gva[i] == 0 {
            continue;
        }
        let (buf_pa, buf_sz, is_vram) = match GID[i] {
            0 => (gold_main, ctx_sizes[0], true),
            1 => (gold_pm, ctx_sizes[1], true),
            2 => (gold_patch, ctx_sizes[2], true),
            id => (pa[id as usize], size[id as usize], id != 9),
        };
        if buf_pa != 0 && buf_sz != 0 {
            let read_only = matches!(GID[i], 10 | 11);
            map_range_4k(vram, valloc, gold_pd4, gva[i], buf_pa, buf_sz, is_vram, false, read_only)?;
        }
    }
    vram.fb_flush()?;
    if !mmu_v3::invalidate_tlb(bar0, 0, false, 100_000) {
        let _ = session.rm_free(bar0, GOLD_CLIENT, GOLD_CLIENT, max_polls);
        return Err(ExecError::TlbInvalidateTimeout);
    }

    // Allocate standalone golden GR0 channel directly under GOLD_DEVICE (legacy/non-subcontext mode,
    // matching kgraphicsCreateGoldenImageChannel & nvdriver) with hPhysChannelGroup = GOLD_GROUP.
    let (ch_len, off_shift): (usize, usize) = match session.msgq.abi {
        crate::rpc::GspAbiVersion::R620 => (0x178, 8),
        crate::rpc::GspAbiVersion::R580 => (0x170, 0),
    };
    let mut ch_buf = [0u8; 0x178];
    let ch_p = &mut ch_buf[..ch_len];
    let flags = (1u32 << 21) | ((GOLD_CHID / 8) << 12) | ((GOLD_CHID % 8) << 8) | (1u32 << 5);
    ch_p[0x10..0x14].copy_from_slice(&0x20u32.to_le_bytes()); // gpFifoEntries
    ch_p[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
    ch_p[0x1C..0x20].copy_from_slice(&GOLD_VAS.to_le_bytes()); // hVASpace
    ch_p[0x80 + off_shift..0x84 + off_shift].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
    put_memdesc(ch_p, 0x90 + off_shift, gold_inst, 0x1000, 2, 1);
    put_memdesc(ch_p, 0xA8 + off_shift, gold_userd, 0x200, 2, 1);
    put_memdesc(ch_p, 0xC0 + off_shift, gold_inst, 0x200, 2, 1);
    put_memdesc(ch_p, 0xD8 + off_shift, gold_mthd0.phys, fmb_size as u64, 1, 0);
    ch_p[0xF0 + off_shift..0xF4 + off_shift].copy_from_slice(&GOLD_GROUP.to_le_bytes());
    ch_p[0xF4 + off_shift..0xF8 + off_shift].copy_from_slice(&0x16u32.to_le_bytes());
    ch_p[0x128 + off_shift..0x12C + off_shift].copy_from_slice(&u32::MAX.to_le_bytes());
    let st = session
        .rm_alloc_inout(
            bar0,
            GOLD_CLIENT,
            GOLD_DEVICE,
            GOLD_CHAN,
            classes::BLACKWELL_CHANNEL_GPFIFO_B,
            ch_p,
            max_polls,
        )
        .inspect_err(|_| {
            session.log_rm.drain_to(log_sink);
        })?;
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        let _ = session.rm_free(bar0, GOLD_CLIENT, GOLD_CLIENT, max_polls);
        return Err(ExecError::RmAllocFailed {
            class_id: classes::BLACKWELL_CHANNEL_GPFIFO_B,
            status: st,
        });
    }

    // PROMOTE_CTX (0x2080_012B) for the golden channel.
    let mut prom = [0u8; 0x230];
    prom[0x00..0x04].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
    prom[0x0C..0x10].copy_from_slice(&GOLD_CLIENT.to_le_bytes());
    prom[0x10..0x14].copy_from_slice(&GOLD_CHAN.to_le_bytes());
    let mut n = 0usize;
    for i in 0..11 {
        let id = GID[i];
        let (buf_pa, buf_sz) = match id {
            0 => (gold_main, ctx_sizes[0]),
            1 => (gold_pm, ctx_sizes[1]),
            2 => (gold_patch, ctx_sizes[2]),
            _ => (pa[id as usize], size[id as usize]),
        };
        if buf_pa == 0 || buf_sz == 0 {
            continue;
        }
        let o = 0x30 + 0x20 * n;
        if matches!(id, 0 | 1 | 2 | 8 | 9 | 10 | 11) {
            prom[o..o + 8].copy_from_slice(&buf_pa.to_le_bytes());
            prom[o + 0x10..o + 0x18].copy_from_slice(&buf_sz.to_le_bytes());
            let phys_attr: u32 = if id == 9 { 5 } else { 4 };
            prom[o + 0x18..o + 0x1C].copy_from_slice(&phys_attr.to_le_bytes());
            prom[o + 0x1E] = 1; // bInitialize
        }
        prom[o + 0x08..o + 0x10].copy_from_slice(&gva[i].to_le_bytes());
        prom[o + 0x1C..o + 0x1E].copy_from_slice(&id.to_le_bytes());
        prom[o + 0x1F] = u8::from(gva[i] == 0); // bNonmapped
        n += 1;
    }
    prom[0x28..0x2C].copy_from_slice(&(n as u32).to_le_bytes());
    let st = session
        .rm_control_inout(
            bar0,
            GOLD_CLIENT,
            GOLD_SUBDEV,
            rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
            &mut prom,
            max_polls,
        )
        .inspect_err(|_| {
            session.log_rm.drain_to(log_sink);
        })?;
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        let _ = session.rm_free(bar0, GOLD_CLIENT, GOLD_CLIENT, max_polls);
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
            status: st,
        });
    }
    // Allocate 3D class BLACKWELL_B (0xCE97) with empty params so GSP-RM captures the golden GR context.
    let mut empty = [];
    let res = session.rm_alloc_inout(
        bar0,
        GOLD_CLIENT,
        GOLD_CHAN,
        GOLD_GR,
        classes::BLACKWELL_B,
        &mut empty,
        max_polls,
    );
    let _ = session.rm_free(bar0, GOLD_CLIENT, GOLD_CLIENT, max_polls);
    let st = match res {
        Ok(st) => st,
        Err(e) => {
            session.log_rm.drain_to(log_sink);
            return Err(ExecError::Gsp(e));
        }
    };
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        return Err(ExecError::RmAllocFailed {
            class_id: classes::BLACKWELL_B,
            status: st,
        });
    }
    let _ = writeln!(log_sink, "[gr]   golden context captured via BLACKWELL_B (0xCE97)");

    Ok(GrGlobals {
        pa,
        size,
        ctx_sizes,
        _fecs_buf: fecs_buf,
    })
}

/// End-to-end Ring-0 compute shader proof on Blackwell (`GB202`):
/// 1. Capture GR0 golden context (`BLACKWELL_B` `0xCE97`).
/// 2. Allocate `GR0` TSG + GPFIFO channel (`0xCA6F`), map & promote GR context buffers,
///    and allocate `BLACKWELL_COMPUTE_B` (`0xCEC0`).
/// 3. Stage the `sm_120a` `vecadd` SASS binary, constant buffer `c[0x0]`, and `QmdV5`
///    descriptor (`NVCEC0_QMDV05_00`), dispatch via `SEND_PCAS_A` + `SEND_SIGNALING_PCAS2_B`,
///    and verify QMD 64-bit semaphore release + 1024-element `out[i] == a[i] + b[i]` output.
pub fn run_compute_smoke_test(
    bar0: &MmioRegion,
    bar1: Option<&MmioRegion>,
    session: &mut GspSession,
    dma: &mut DmaAllocator,
    shader_bytes: &[u8],
    log_sink: &mut impl Write,
) -> Result<ComputeSmokeReport, ExecError> {
    const MAX_POLLS: u32 = 50_000_000;
    const H_CLIENT: u32 = 0xC1D2_0001;
    const H_DEVICE: u32 = 0xC1D2_0002;
    const H_SUBDEV: u32 = 0xC1D2_0003;
    const H_VAS: u32 = 0xC1D2_0004;
    const H_TSG: u32 = 0xC1D2_0010;
    const H_CHAN: u32 = 0xC1D2_0011;
    const H_COMP: u32 = 0xC1D2_0012;
    const CHID: u16 = 9;
    const N_ELEMS: usize = 1024;
    const BLOCK_X: u16 = 256;
    const GRID_X: u32 = (N_ELEMS as u32) / (BLOCK_X as u32);
    const QMD_SEM_VALUE: u64 = 0xB1AC_0000_5090_C0DE;
    const HOST_SEM_VALUE: u64 = 0x484F_5354_5041_5353;

    let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let gr_runlist = discover_engine_runlist(bar0, session, rm::ENGINE_GR0, MAX_POLLS)?;
    let mut fmb_size_bytes = [0u8; 4];
    let st = session.rm_control_inout(
        bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
        &mut fmb_size_bytes,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
            status: st,
        });
    }
    let fmb_size = u32::from_le_bytes(fmb_size_bytes) as usize;
    let _ = writeln!(
        log_sink,
        "[gr]   discovered GR0 runlist={} fmb_size={} shader_bytes={}",
        gr_runlist,
        fmb_size,
        shader_bytes.len(),
    );

    let vram = Bar0Vram::new(bar0);
    let mut valloc = VramBumpAlloc::new(COMPUTE_VRAM_BASE, 512 * 1024 * 1024);

    let globals = capture_gr_golden_context(
        bar0, &vram, &mut valloc, session, dma, fmb_size, MAX_POLLS, log_sink,
    )?;

    // 2. Allocate compute client, device, subdevice, and kernel-managed VASpace (flags = 0).
    let mut root_p = [0u8; 120];
    root_p[0..4].copy_from_slice(&H_CLIENT.to_le_bytes());
    root_p[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        0,
        H_CLIENT,
        rm::NV01_ROOT,
        &mut root_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV01_ROOT,
            status: st,
        });
    }

    let mut dev_p = [0u8; 0x38];
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_CLIENT,
        H_DEVICE,
        rm::NV01_DEVICE_0,
        &mut dev_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV01_DEVICE_0,
            status: st,
        });
    }

    let mut sub_p = [0u8; 4];
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_DEVICE,
        H_SUBDEV,
        rm::NV20_SUBDEVICE_0,
        &mut sub_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV20_SUBDEVICE_0,
            status: st,
        });
    }

    let mut vas_p = [0u8; 0x38];
    let st = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_DEVICE,
        H_VAS,
        rm::FERMI_VASPACE_A,
        &mut vas_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmAllocFailed {
            class_id: rm::FERMI_VASPACE_A,
            status: st,
        });
    }

    let mut copy_pdes = [0u8; 0xB8];
    let comp_pd4 = alloc_split_vas_root(&vram, &mut valloc, &mut copy_pdes)?;
    let st = session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_VAS,
        rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
        &mut copy_pdes,
        MAX_POLLS,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            status: st,
        });
    }

    // 3. Allocate GR0 TSG + promote 2 sysmem fault method buffers.
    let mut tsg_p = [0u8; 0x20];
    tsg_p[0x08..0x0C].copy_from_slice(&H_VAS.to_le_bytes());
    tsg_p[0x0C..0x10].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
    let st = session
        .rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_DEVICE,
            H_TSG,
            rm::KEPLER_CHANNEL_GROUP_A,
            &mut tsg_p,
            MAX_POLLS,
        )
        .inspect_err(|_| {
            session.log_rm.drain_to(log_sink);
        })?;
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmAllocFailed {
            class_id: rm::KEPLER_CHANNEL_GROUP_A,
            status: st,
        });
    }

    let fmb_alloc_len = fmb_size.max(PAGE_SIZE);
    let mthd0 = dma
        .alloc_zeroed(fmb_alloc_len, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mthd1 = dma
        .alloc_zeroed(fmb_alloc_len, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut promote_fmb = [0u8; 0x58];
    for (i, buf) in [mthd0.phys, mthd1.phys].iter().enumerate() {
        let off = 32 * i;
        promote_fmb[off..off + 8].copy_from_slice(&buf.to_le_bytes());
        promote_fmb[off + 8..off + 16].copy_from_slice(&(fmb_size as u64).to_le_bytes());
        promote_fmb[off + 16..off + 24].copy_from_slice(&1u64.to_le_bytes());
        promote_fmb[off + 24..off + 28].copy_from_slice(&1u32.to_le_bytes()); // ADDR_SYSMEM
        promote_fmb[off + 28..off + 32].copy_from_slice(&0u32.to_le_bytes()); // CACHED
    }
    promote_fmb[0x50..0x54].copy_from_slice(&2u32.to_le_bytes());
    let st = session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_TSG,
        rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
        &mut promote_fmb,
        MAX_POLLS,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmControlFailed {
            cmd: rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            status: st,
        });
    }

    // 4. Allocate GPFIFO, PushBuffer, A, B, Out, Sem (sysmem) + Inst/USERD/Shader/CB0/QMD (VRAM).
    let mut gpfifo_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut pb_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut a_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut b_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut out_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut sem_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE).map_err(|_| ExecError::DmaOutOfMemory)?;

    let inst_vram = valloc.alloc_zeroed_4k(&vram)?;
    let userd_vram = valloc.alloc_zeroed_4k(&vram)?;
    let shader_vram = valloc.alloc_zeroed_4k(&vram)?;
    let cb0_vram = valloc.alloc_zeroed_4k(&vram)?;
    let qmd_vram = valloc.alloc_zeroed_4k(&vram)?;

    let va_gpfifo = CLIENT_VA_BASE;
    let va_pb = CLIENT_VA_BASE + 0x1_0000;
    let va_shader = CLIENT_VA_BASE + 0x2_0000;
    let va_cb0 = CLIENT_VA_BASE + 0x3_0000;
    let va_qmd = CLIENT_VA_BASE + 0x4_0000;
    let va_a = CLIENT_VA_BASE + 0x5_0000;
    let va_b = CLIENT_VA_BASE + 0x6_0000;
    let va_out = CLIENT_VA_BASE + 0x7_0000;
    let va_sem = CLIENT_VA_BASE + 0x8_0000;

    map_range_4k(&vram, &mut valloc, comp_pd4, va_gpfifo, gpfifo_buf.phys, 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_pb, pb_buf.phys, 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_shader, shader_vram, 0x1000, true, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_cb0, cb0_vram, 0x1000, true, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_qmd, qmd_vram, 0x1000, true, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_a, a_buf.phys, 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_b, b_buf.phys, 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_out, out_buf.phys, 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_sem, sem_buf.phys, 0x1000, false, false, false)?;

    // 5. Allocate & zero per-TSG GR context buffers [MAIN, PM, PATCH] and map all GR buffers into comp_pd4.
    let tsg_ctx_pa = [
        valloc.alloc_aligned(globals.ctx_sizes[0], 0x1000)?,
        valloc.alloc_aligned(globals.ctx_sizes[1], 0x1000)?,
        valloc.alloc_aligned(globals.ctx_sizes[2], 0x1000)?,
    ];
    for i in 0..3 {
        vram.zero_range(tsg_ctx_pa[i], globals.ctx_sizes[i]);
    }
    const COMP_IDS: [u16; 10] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 11];
    let mut comp_vas = [0u64; 10];
    let mut next_ctx_va = KERNEL_CTX_VA_START;
    for (slot_idx, &id) in COMP_IDS.iter().enumerate() {
        let (buf_pa, buf_sz, is_vram) = match id {
            0 => (tsg_ctx_pa[0], globals.ctx_sizes[0], true),
            1 => (tsg_ctx_pa[1], globals.ctx_sizes[1], true),
            2 => (tsg_ctx_pa[2], globals.ctx_sizes[2], true),
            _ => (globals.pa[id as usize], globals.size[id as usize], id != 9),
        };
        if buf_pa == 0 || buf_sz == 0 {
            continue;
        }
        let pow2 = buf_sz.next_power_of_two();
        let va = align_up(next_ctx_va, pow2);
        next_ctx_va = va + pow2;
        comp_vas[slot_idx] = va;
        let read_only = matches!(id, 9 | 10 | 11);
        map_range_4k(&vram, &mut valloc, comp_pd4, va, buf_pa, buf_sz, is_vram, true, read_only)?;
    }
    vram.fb_flush()?;
    if !mmu_v3::invalidate_tlb(bar0, comp_pd4, false, 100_000) {
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::TlbInvalidateTimeout);
    }

    // 6. Allocate BLACKWELL_CHANNEL_GPFIFO_B (0xCA6F) under H_TSG, promote GR context, and
    //    allocate BLACKWELL_COMPUTE_B (0xCEC0).
    let (ch_len, off_shift): (usize, usize) = match session.msgq.abi {
        crate::rpc::GspAbiVersion::R620 => (0x178, 8),
        crate::rpc::GspAbiVersion::R580 => (0x170, 0),
    };
    let mut ch_buf = [0u8; 0x178];
    let ch_p = &mut ch_buf[..ch_len];
    let chid_u32 = CHID as u32;
    let flags = (1u32 << 21) | ((chid_u32 / 8) << 12) | ((chid_u32 % 8) << 8) | (1u32 << 5);
    ch_p[0x08..0x10].copy_from_slice(&va_gpfifo.to_le_bytes());
    ch_p[0x10..0x14].copy_from_slice(&128u32.to_le_bytes());
    ch_p[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
    ch_p[0x80 + off_shift..0x84 + off_shift].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
    put_memdesc(ch_p, 0x90 + off_shift, inst_vram, 0x1000, 2, 1);
    put_memdesc(ch_p, 0xA8 + off_shift, userd_vram, 0x200, 2, 1);
    put_memdesc(ch_p, 0xC0 + off_shift, inst_vram, 0x200, 2, 1);
    put_memdesc(ch_p, 0xD8 + off_shift, mthd0.phys, fmb_size as u64, 1, 0);
    ch_p[0xF4 + off_shift..0xF8 + off_shift].copy_from_slice(&0x16u32.to_le_bytes());
    ch_p[0x128 + off_shift..0x12C + off_shift].copy_from_slice(&u32::MAX.to_le_bytes());
    let st = session
        .rm_alloc_inout(
            bar0,
            H_CLIENT,
            H_TSG,
            H_CHAN,
            classes::BLACKWELL_CHANNEL_GPFIFO_B,
            ch_p,
            MAX_POLLS,
        )
        .inspect_err(|_| {
            session.log_rm.drain_to(log_sink);
        })?;
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmAllocFailed {
            class_id: classes::BLACKWELL_CHANNEL_GPFIFO_B,
            status: st,
        });
    }

    let mut prom = [0u8; 0x230];
    prom[0x00..0x04].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
    prom[0x0C..0x10].copy_from_slice(&H_CLIENT.to_le_bytes());
    prom[0x10..0x14].copy_from_slice(&H_CHAN.to_le_bytes());
    let mut n = 0usize;
    for (slot_idx, &id) in COMP_IDS.iter().enumerate() {
        let va = comp_vas[slot_idx];
        if va == 0 {
            continue;
        }
        let o = 0x30 + 0x20 * n;
        if id < 3 {
            prom[o..o + 8].copy_from_slice(&tsg_ctx_pa[id as usize].to_le_bytes());
            prom[o + 0x10..o + 0x18].copy_from_slice(&globals.ctx_sizes[id as usize].to_le_bytes());
            prom[o + 0x18..o + 0x1C].copy_from_slice(&4u32.to_le_bytes());
            prom[o + 0x1E] = 1; // bInitialize for per-TSG MAIN/PM/PATCH
        }
        prom[o + 0x08..o + 0x10].copy_from_slice(&va.to_le_bytes());
        prom[o + 0x1C..o + 0x1E].copy_from_slice(&id.to_le_bytes());
        prom[o + 0x1F] = 0; // bNonmapped = 0 (mapped in comp_pd4)
        n += 1;
    }
    prom[0x28..0x2C].copy_from_slice(&(n as u32).to_le_bytes());
    let st = session
        .rm_control_inout(
            bar0,
            H_CLIENT,
            H_SUBDEV,
            rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
            &mut prom,
            MAX_POLLS,
        )
        .inspect_err(|_| {
            session.log_rm.drain_to(log_sink);
        })?;
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
            status: st,
        });
    }

    let comp_cls = classes::BLACKWELL_COMPUTE_B;
    let mut empty = [];
    let res = session.rm_alloc_inout(
        bar0,
        H_CLIENT,
        H_CHAN,
        H_COMP,
        comp_cls,
        &mut empty,
        MAX_POLLS,
    );
    let st = match res {
        Ok(st) => st,
        Err(e) => {
            session.log_rm.drain_to(log_sink);
            let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
            return Err(ExecError::Gsp(e));
        }
    };
    if st != 0 {
        session.log_rm.drain_to(log_sink);
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmAllocFailed {
            class_id: comp_cls,
            status: st,
        });
    }

    // 7. Schedule channel + TSG and fetch doorbell token.
    let mut ch_sched_p = [1u8, 0u8, 0u8];
    let _ = session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_CHAN,
        rm::NVA06F_CTRL_CMD_GPFIFO_SCHEDULE,
        &mut ch_sched_p,
        MAX_POLLS,
    );
    let mut sched_p = [1u8, 0u8, 0u8];
    let st = session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_TSG,
        rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
        &mut sched_p,
        MAX_POLLS,
    )?;
    if st != 0 {
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::RmControlFailed {
            cmd: rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
            status: st,
        });
    }
    let mut tok_p = [0u8; 4];
    let gsp_tok = match session.rm_control_inout(
        bar0,
        H_CLIENT,
        H_CHAN,
        rm::NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
        &mut tok_p,
        MAX_POLLS,
    ) {
        Ok(0) => Some(u32::from_le_bytes(tok_p)),
        _ => None,
    };
    let token = gsp_tok.unwrap_or_else(|| work_submit_token_gb202(gr_runlist, CHID));
    let _ = writeln!(
        log_sink,
        "[gr]   compute class {:#x} scheduled (chid={} rl={} token={:#010x})",
        comp_cls, CHID, gr_runlist, token
    );

    // 8. Stage inputs, `vecadd` SASS binary, CUDA 13.5 sm_120a c[0x0] parameters, and QmdV5.
    let a_slice = a_buf.as_mut_slice();
    let b_slice = b_buf.as_mut_slice();
    for i in 0..N_ELEMS {
        let va = 0x1000_0000u32.wrapping_add(i as u32);
        let vb = 0x0001_0000u32.wrapping_add((i as u32).wrapping_mul(7));
        a_slice[i * 4..i * 4 + 4].copy_from_slice(&va.to_le_bytes());
        b_slice[i * 4..i * 4 + 4].copy_from_slice(&vb.to_le_bytes());
    }
    out_buf.as_mut_slice().fill(0);
    sem_buf.as_mut_slice().fill(0);

    // Upload shader binary into VRAM (16-byte aligned start).
    vram.write_bytes(shader_vram, shader_bytes);

    // Populate c[0x0] matching `sm_120a` `vecadd` SASS ABI:
    //   c[0x0][0x360] = %ntid.x (BLOCK_X)
    //   c[0x0][0x380] = p_a (u64)
    //   c[0x0][0x388] = p_b (u64)
    //   c[0x0][0x390] = p_out (u64)
    //   c[0x0][0x398] = p_n (u32)
    vram.wr32(cb0_vram + 0x360, BLOCK_X as u32);
    vram.wr64(cb0_vram + 0x380, va_a);
    vram.wr64(cb0_vram + 0x388, va_b);
    vram.wr64(cb0_vram + 0x390, va_out);
    vram.wr32(cb0_vram + 0x398, N_ELEMS as u32);

    // Build and upload Blackwell QMD v5.0 descriptor.
    let mut qmd = QmdV5::new_cta(va_shader, [GRID_X, 1, 1], [BLOCK_X, 1, 1], 12, 0);
    qmd.set_cbuf(0, va_cb0, 0x1000);
    qmd.set_release0_64(va_sem, QMD_SEM_VALUE);
    vram.write_words(qmd_vram, qmd.as_words());

    // Build compute pushbuffer.
    let mut pb = PushBuffer::<64>::new();
    let _ = pb.push_set_object(SUBCH_COMPUTE, comp_cls);
    let _ = pb.push_compute_shader_windows(SHADER_SMEM_WINDOW_VA, SHADER_LMEM_WINDOW_VA);
    let _ = pb.push_compute_send_pcas(va_qmd);
    let _ = pb.push_host_semaphore_release64(va_sem + 0x40, HOST_SEM_VALUE);

    let pb_slice = pb_buf.as_mut_slice();
    for (i, &w) in pb.as_slice().iter().enumerate() {
        pb_slice[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let gp = encode_gp_entry(va_pb, pb.len_bytes(), false, 0).expect("valid GP entry");
    let gp_slice = gpfifo_buf.as_mut_slice();
    gp_slice[0..4].copy_from_slice(&gp[0].to_le_bytes());
    gp_slice[4..8].copy_from_slice(&gp[1].to_le_bytes());

    fence(Ordering::Release);
    vram.wr32(userd_vram + rm::USERD_GP_PUT_OFFSET, 1);
    vram.fb_flush()?;

    // 9. Ring doorbell and poll QMD + Host 64-bit semaphores.
    let t0 = read_gpu_time_ns(bar0);
    if let Some(b1) = bar1 {
        fence(Ordering::Release);
        b1.write32(0x90, token);
    }
    ring_channel_doorbell(bar0, token);

    let qmd_sem_ptr = sem_buf.ptr as *const u64;
    let host_sem_ptr = unsafe { (sem_buf.ptr as *const u8).add(0x40) as *const u64 };
    let mut got_qmd = 0u64;
    let mut got_host = 0u64;
    for _ in 0..MAX_POLLS {
        got_qmd = unsafe { core::ptr::read_volatile(qmd_sem_ptr) };
        got_host = unsafe { core::ptr::read_volatile(host_sem_ptr) };
        if got_qmd == QMD_SEM_VALUE && got_host == HOST_SEM_VALUE {
            break;
        }
        core::hint::spin_loop();
    }
    let t1 = read_gpu_time_ns(bar0);
    fence(Ordering::Acquire);

    if got_qmd != QMD_SEM_VALUE {
        let gp_get = vram.rd32(userd_vram + 0x88);
        let gp_put = vram.rd32(userd_vram + 0x8C);
        let _ = writeln!(
            log_sink,
            "[gr]   compute timeout: qmd_sem={:#018x} host_sem={:#018x} GP_GET={} GP_PUT={} dt={}ns",
            got_qmd,
            got_host,
            gp_get,
            gp_put,
            t1.saturating_sub(t0)
        );
        session.log_rm.drain_to(log_sink);
        session.log_intr.drain_to(log_sink);
        let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
        return Err(ExecError::SemaphoreTimeout {
            got: got_qmd,
            want: QMD_SEM_VALUE,
        });
    }

    // 10. Verify all 1024 output elements computed by the RTX 5090 sm_120a SMs.
    let out_slice = out_buf.as_mut_slice();
    for i in 0..N_ELEMS {
        let va = 0x1000_0000u32.wrapping_add(i as u32);
        let vb = 0x0001_0000u32.wrapping_add((i as u32).wrapping_mul(7));
        let want = va.wrapping_add(vb);
        let got = u32::from_le_bytes(out_slice[i * 4..i * 4 + 4].try_into().unwrap());
        if got != want {
            let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);
            return Err(ExecError::DataMismatch {
                word_index: i,
                got,
                want,
            });
        }
    }

    let dt = t1.saturating_sub(t0);
    let _ = writeln!(
        log_sink,
        "[gr]   SM120A COMPUTE PASS: {} u32 vecadd verified, qmd_sem={:#018x}, host_sem={:#018x}, dt={} ns",
        N_ELEMS, got_qmd, got_host, dt
    );

    let _ = session.rm_free(bar0, H_CLIENT, H_CLIENT, MAX_POLLS);

    Ok(ComputeSmokeReport {
        runlist_id: gr_runlist,
        chid: CHID,
        elements_verified: N_ELEMS,
        qmd_semaphore: got_qmd,
        host_semaphore: got_host,
        gpu_elapsed_ns: dt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_vas_copy_pdes_encoding_matches_mmu_v3() {
        let mut out = [0u8; 0xB8];
        let pds = [0x400_0000, 0x400_1000, 0x400_2000, 0x400_3000, 0x400_4000];
        encode_copy_server_reserved_pdes(pds, &mut out);
        assert_eq!(u64::from_le_bytes(out[0x08..0x10].try_into().unwrap()), 0x20_0000);
        assert_eq!(u64::from_le_bytes(out[0x10..0x18].try_into().unwrap()), SPLIT_VAS_START);
        assert_eq!(u32::from_le_bytes(out[0x20..0x24].try_into().unwrap()), 5);
        // Level 0 (PD4): size 0x10, shift 56
        assert_eq!(u64::from_le_bytes(out[0x28..0x30].try_into().unwrap()), 0x400_0000);
        assert_eq!(u64::from_le_bytes(out[0x30..0x38].try_into().unwrap()), 0x10);
        assert_eq!(u32::from_le_bytes(out[0x3C..0x40].try_into().unwrap()), 56);
        // Level 4 (PD0): size 0x1000, shift 21
        let l4 = 0x28 + 4 * 24;
        assert_eq!(u64::from_le_bytes(out[l4..l4 + 8].try_into().unwrap()), 0x400_4000);
        assert_eq!(u64::from_le_bytes(out[l4 + 8..l4 + 16].try_into().unwrap()), 0x1000);
        assert_eq!(u32::from_le_bytes(out[l4 + 20..l4 + 24].try_into().unwrap()), 21);
    }
}
