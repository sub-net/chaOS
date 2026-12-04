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
    PushBuffer, SUBCH_COPY_ENGINE, encode_gp_entry, read_gpu_time_ns, ring_channel_doorbell,
    work_submit_token_gb202,
};
use crate::gpu::classes;
use crate::gsp::{GspBootError, GspSession};
use crate::mmu_v3::{
    self, PTE_KIND_PITCH, PTE_KIND_SMSKED_MESSAGE, make_dual_pde, make_rm_pte, make_single_pde,
    va_indices_4k,
};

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

/// RM class & control command constants.
pub mod rm {
    pub const NV01_ROOT: u32 = 0x0000_0000;
    pub const NV01_DEVICE_0: u32 = 0x0000_0080;
    pub const NV20_SUBDEVICE_0: u32 = 0x0000_2080;
    pub const FERMI_VASPACE_A: u32 = 0x0000_90F1;
    pub const KEPLER_CHANNEL_GROUP_A: u32 = 0x0000_A06C;

    pub const NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY: u32 = 0x0080_1813;
    pub const NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
    pub const NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB: u32 = 0x2080_2A06;
    pub const NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE: u32 = 0x2080_2A08;
    pub const NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 0x90F1_0106;
    pub const NVA06C_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06C_0101;
    pub const NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS: u32 = 0xA06C_010A;
    pub const NVA06F_CTRL_CMD_BIND: u32 = 0xA06F_0102;
    pub const NVA06F_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06F_0103;
    pub const NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xC36F_0108;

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

    pub fn alloc_zeroed_4k(&mut self, vram: &Bar0Vram<'_>) -> Result<u64, ExecError> {
        let aligned = (self.next + 0xFFF) & !0xFFF;
        if aligned + 0x1000 > self.limit {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.next = aligned + 0x1000;
        vram.zero_4k(aligned);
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

fn put_memdesc(buf: &mut [u8], off: usize, base: u64, size: u64, aperture: u32, cache: u32) {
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
