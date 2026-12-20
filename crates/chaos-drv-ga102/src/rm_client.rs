//! GSP-RM client lifecycle helpers, error types, runlist discovery, and channel
//! allocation/scheduling shared between smoke tests and [`crate::runtime::BlackwellRuntime`].

use core::fmt::Write;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::channel::work_submit_token;
use crate::gpu::classes;
use crate::gsp::{GspBootError, GspSession};
use crate::rpc::GspAbiVersion;
use crate::vram::{Bar0Vram, VramError};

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
    pub const NVA06F_CTRL_CMD_STOP_CHANNEL: u32 = 0xA06F_0112;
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

/// Errors returned during Ring-0 channel creation or hardware DMA/compute execution.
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
    InvalidArgument,
    InvalidPageTable,
    GpfifoFull,
}

impl From<GspBootError> for ExecError {
    fn from(e: GspBootError) -> Self {
        Self::Gsp(e)
    }
}

impl From<VramError> for ExecError {
    fn from(e: VramError) -> Self {
        match e {
            VramError::OutOfMemory => Self::DmaOutOfMemory,
            VramError::FbFlushTimeout => Self::FbFlushTimeout,
        }
    }
}

/// RAII guard that automatically frees an RM client (`H_CLIENT`) on drop unless
/// explicitly disarmed via [`Self::disarm`].
pub(crate) struct RmClientGuard<'a, 'b> {
    bar0: &'a MmioRegion,
    session: &'b mut GspSession,
    client: u32,
    max_polls: u32,
    armed: bool,
}

impl<'a, 'b> RmClientGuard<'a, 'b> {
    pub fn new(
        bar0: &'a MmioRegion,
        session: &'b mut GspSession,
        client: u32,
        max_polls: u32,
    ) -> Self {
        Self {
            bar0,
            session,
            client,
            max_polls,
            armed: true,
        }
    }

    #[inline]
    pub fn session(&mut self) -> &mut GspSession {
        self.session
    }

    #[inline]
    pub fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for RmClientGuard<'_, '_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self
                .session
                .rm_free(self.bar0, self.client, self.client, self.max_polls);
        }
    }
}

pub(crate) fn put_memdesc(
    buf: &mut [u8],
    off: usize,
    base: u64,
    size: u64,
    aperture: u32,
    cache: u32,
) {
    buf[off..off + 8].copy_from_slice(&base.to_le_bytes());
    buf[off + 8..off + 16].copy_from_slice(&size.to_le_bytes());
    buf[off + 16..off + 20].copy_from_slice(&aperture.to_le_bytes());
    buf[off + 20..off + 24].copy_from_slice(&cache.to_le_bytes());
}

/// Query the stubbed Copy Engine bitmask via `NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB`.
pub(crate) fn query_ce_stub_mask(
    bar0: &MmioRegion,
    session: &mut GspSession,
    max_polls: u32,
) -> Result<(u32, Result<u32, GspBootError>), ExecError> {
    let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let mut ce_stub = [0u8; 4];
    let st = session.rm_control_inout(
        bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB,
        &mut ce_stub,
        max_polls,
    );
    let mask = if st == Ok(0) {
        u32::from_le_bytes(ce_stub)
    } else {
        0
    };
    Ok((mask, st))
}

/// Query the required fault method buffer byte size via
/// `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE`.
pub(crate) fn query_fmb_size(
    bar0: &MmioRegion,
    session: &mut GspSession,
    max_polls: u32,
) -> Result<usize, ExecError> {
    let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let mut fmb_size_bytes = [0u8; 4];
    let st = session.rm_control_inout(
        bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
        &mut fmb_size_bytes,
        max_polls,
    )?;
    if st != 0 {
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
            status: st,
        });
    }
    Ok(u32::from_le_bytes(fmb_size_bytes) as usize)
}

/// Discover the runlist ID of a non-stubbed async Copy Engine (`COPY2+` preferred,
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
        GspAbiVersion::R620 => 108,
        GspAbiVersion::R580 => 100,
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
        GspAbiVersion::R620 => 108,
        GspAbiVersion::R580 => 100,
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

/// RM handle bundle for a client + device + subdevice + VASpace hierarchy.
#[derive(Clone, Copy)]
pub(crate) struct ClientHandles {
    pub client: u32,
    pub device: u32,
    pub subdev: u32,
    pub vas: u32,
}

/// Allocate `NV01_ROOT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`, and `FERMI_VASPACE_A`,
/// returning an armed [`RmClientGuard`] that frees `handles.client` on any subsequent error.
pub(crate) fn alloc_client_device_subdev_vas<'a, 'b>(
    bar0: &'a MmioRegion,
    session: &'b mut GspSession,
    handles: ClientHandles,
    vas_flags: u32,
    max_polls: u32,
) -> Result<RmClientGuard<'a, 'b>, ExecError> {
    let mut root_p = [0u8; 120];
    root_p[0..4].copy_from_slice(&handles.client.to_le_bytes());
    root_p[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let st = session.rm_alloc_inout(
        bar0,
        handles.client,
        0,
        handles.client,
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

    let mut guard = RmClientGuard::new(bar0, session, handles.client, max_polls);

    let mut dev_p = [0u8; 0x38];
    let st = guard.session().rm_alloc_inout(
        bar0,
        handles.client,
        handles.client,
        handles.device,
        rm::NV01_DEVICE_0,
        &mut dev_p,
        max_polls,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV01_DEVICE_0,
            status: st,
        });
    }

    let mut sub_p = [0u8; 4];
    let st = guard.session().rm_alloc_inout(
        bar0,
        handles.client,
        handles.device,
        handles.subdev,
        rm::NV20_SUBDEVICE_0,
        &mut sub_p,
        max_polls,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::NV20_SUBDEVICE_0,
            status: st,
        });
    }

    let mut vas_p = [0u8; 0x38];
    vas_p[4..8].copy_from_slice(&vas_flags.to_le_bytes());
    let st = guard.session().rm_alloc_inout(
        bar0,
        handles.client,
        handles.device,
        handles.vas,
        rm::FERMI_VASPACE_A,
        &mut vas_p,
        max_polls,
    )?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: rm::FERMI_VASPACE_A,
            status: st,
        });
    }

    Ok(guard)
}

/// Allocate `KEPLER_CHANNEL_GROUP_A` (TSG) and promote 2 sysmem fault method buffers
/// using the verified 40-byte-stride `NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS` layout.
pub(crate) struct TsgAllocParams {
    pub client: u32,
    pub device: u32,
    pub vas: u32,
    pub tsg: u32,
    pub engine_type: u32,
    pub fmb_size: usize,
    pub max_polls: u32,
}

pub(crate) fn alloc_tsg_with_fmb(
    bar0: &MmioRegion,
    session: &mut GspSession,
    dma: &mut DmaAllocator,
    params: &TsgAllocParams,
    log_sink: Option<&mut dyn Write>,
) -> Result<[DmaBuf; 2], ExecError> {
    let mut tsg_p = [0u8; 0x20];
    tsg_p[0x08..0x0C].copy_from_slice(&params.vas.to_le_bytes());
    tsg_p[0x0C..0x10].copy_from_slice(&params.engine_type.to_le_bytes());
    let res = session.rm_alloc_inout(
        bar0,
        params.client,
        params.device,
        params.tsg,
        rm::KEPLER_CHANNEL_GROUP_A,
        &mut tsg_p,
        params.max_polls,
    );
    let st = match res {
        Ok(st) => st,
        Err(e) => {
            if let Some(mut sink) = log_sink {
                session.log_rm.drain_to(&mut sink);
            }
            return Err(ExecError::Gsp(e));
        }
    };
    if st != 0 {
        if let Some(mut sink) = log_sink {
            session.log_rm.drain_to(&mut sink);
        }
        return Err(ExecError::RmAllocFailed {
            class_id: rm::KEPLER_CHANNEL_GROUP_A,
            status: st,
        });
    }

    let fmb_alloc_len = params.fmb_size.max(PAGE_SIZE);
    let mthd0 = dma
        .alloc_zeroed(fmb_alloc_len, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mthd1 = dma
        .alloc_zeroed(fmb_alloc_len, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;

    // Verified 40-byte-stride `NVA06C_CTRL_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS_PARAMS`:
    //   2 x 40-byte descriptors [bar2Addr(0..8), physAddr/0(8..16), size(16..24),
    //   aperture(24..28), cache(28..32), pad(32..40)] + numValidBuffers at 0x50..0x54.
    let mut promote_fmb = [0u8; 0x58];
    for (i, m) in [&mthd0, &mthd1].iter().enumerate() {
        let o = i * 40;
        promote_fmb[o..o + 8].copy_from_slice(&m.phys().to_le_bytes());
        promote_fmb[o + 8..o + 16].copy_from_slice(&0u64.to_le_bytes());
        promote_fmb[o + 16..o + 24].copy_from_slice(&(params.fmb_size as u64).to_le_bytes());
        promote_fmb[o + 24..o + 28].copy_from_slice(&1u32.to_le_bytes()); // ADDR_SYSMEM
        promote_fmb[o + 28..o + 32].copy_from_slice(&0u32.to_le_bytes()); // CACHED
    }
    promote_fmb[0x50..0x54].copy_from_slice(&2u32.to_le_bytes());

    let res = session.rm_control_inout(
        bar0,
        params.client,
        params.tsg,
        rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
        &mut promote_fmb,
        params.max_polls,
    );
    let st = match res {
        Ok(st) => st,
        Err(e) => {
            if let Some(mut sink) = log_sink {
                session.log_rm.drain_to(&mut sink);
            }
            return Err(ExecError::Gsp(e));
        }
    };
    if st != 0 {
        if let Some(mut sink) = log_sink {
            session.log_rm.drain_to(&mut sink);
        }
        return Err(ExecError::RmControlFailed {
            cmd: rm::NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS,
            status: st,
        });
    }

    Ok([mthd0, mthd1])
}

/// Returns `true` when a system-memory USERD physical DMA address is 4 KiB-aligned
/// and within the 40-bit (`1 TiB`) GPU host aperture (`uvm_channel_gpput_loc=sys`).
#[inline]
pub const fn userd_sysmem_reachable(phys: u64) -> bool {
    (phys & 0xFFF) == 0 && phys < (1u64 << 40)
}

/// Host-visible backing for a channel's 512-byte USERD control page.
///
/// Prefers coherent cached sysmem (`ADDR_SYSMEM=1, CACHED=0`, `< 2^40`) so every
/// compute and Copy Engine kickoff writes `USERD.GP_PUT` via a cached RAM store
/// instead of a BAR0 PRAMIN window select plus `NV_UFLUSH_FB_FLUSH` spin-wait.
pub(crate) enum UserdBacking {
    Sysmem(DmaBuf),
    Vram(u64),
}

impl UserdBacking {
    #[inline]
    pub fn phys(&self) -> u64 {
        match self {
            Self::Sysmem(buf) => buf.phys(),
            Self::Vram(pa) => *pa,
        }
    }

    #[inline]
    pub fn is_sysmem(&self) -> bool {
        matches!(self, Self::Sysmem(_))
    }

    /// Update `USERD.GP_PUT` (`+0x8C`) and ensure GPU visibility before ringing the doorbell.
    #[inline]
    pub fn write_gp_put(&self, bar0: &MmioRegion, gp_put: u32) -> Result<(), ExecError> {
        match self {
            Self::Sysmem(buf) => {
                fence(Ordering::Release);
                unsafe {
                    let ptr = buf.ptr().add(rm::USERD_GP_PUT_OFFSET as usize).cast::<u32>();
                    core::ptr::write_volatile(ptr, gp_put);
                }
                fence(Ordering::SeqCst);
                Ok(())
            }
            Self::Vram(vram_pa) => {
                let vram = Bar0Vram::new(bar0);
                fence(Ordering::Release);
                vram.wr32(*vram_pa + rm::USERD_GP_PUT_OFFSET, gp_put);
                let _ = vram.rd32(*vram_pa + rm::USERD_GP_PUT_OFFSET);
                vram.fb_flush().map_err(ExecError::from)
            }
        }
    }

    /// Read `(gp_get, gp_put)` (`+0x88`, `+0x8C`) for timeout triage.
    pub fn read_gp_get_put(&self, bar0: &MmioRegion) -> (u32, u32) {
        match self {
            Self::Sysmem(buf) => unsafe {
                let base = buf.ptr().cast_const();
                let gp_get = core::ptr::read_volatile(base.add(0x88).cast::<u32>());
                let gp_put = core::ptr::read_volatile(
                    base.add(rm::USERD_GP_PUT_OFFSET as usize).cast::<u32>(),
                );
                (gp_get, gp_put)
            },
            Self::Vram(vram_pa) => {
                let vram = Bar0Vram::new(bar0);
                let gp_get = vram.rd32(*vram_pa + 0x88);
                let gp_put = vram.rd32(*vram_pa + rm::USERD_GP_PUT_OFFSET);
                (gp_get, gp_put)
            }
        }
    }
}

/// Parameters for allocating a `BLACKWELL_CHANNEL_GPFIFO_B` (`0xCA6F`) channel.
pub(crate) struct ChannelAllocParams {
    pub client: u32,
    pub parent: u32,
    pub chan: u32,
    /// Must be `0` for TSG-parented channels; set to `H_VAS` for standalone device-parented channels.
    pub vas_handle: u32,
    /// Optional `hPhysChannelGroup` (`0` for normal TSG-parented channels).
    pub phys_channel_group: u32,
    pub engine_type: u32,
    pub chid: u16,
    pub gpfifo_va: u64,
    pub gpfifo_entries: u32,
    pub inst_vram: u64,
    pub userd_phys: u64,
    pub userd_sysmem: bool,
    pub mthd0_phys: u64,
    pub fmb_size: usize,
    pub max_polls: u32,
}

/// Allocate a `BLACKWELL_CHANNEL_GPFIFO_B` (`0xCA6F`) channel and return the RM-assigned `cid`.
pub(crate) fn alloc_gpfifo_channel(
    bar0: &MmioRegion,
    session: &mut GspSession,
    params: &ChannelAllocParams,
    log_sink: Option<&mut dyn Write>,
) -> Result<u16, ExecError> {
    // R620 `NV_CHANNEL_ALLOC_PARAMS` added `hHandleVASpace` at +0x20 (+8 B shift) and `tpcConfigID` at +0x170 -> 0x178 B.
    let (ch_len, off_shift): (usize, usize) = match session.msgq.abi {
        GspAbiVersion::R620 => (0x178, 8),
        GspAbiVersion::R580 => (0x170, 0),
    };
    let mut ch_buf = [0u8; 0x178];
    let ch_p = &mut ch_buf[..ch_len];
    let chid_u32 = params.chid as u32;
    let flags = (1u32 << 21) | ((chid_u32 / 8) << 12) | ((chid_u32 % 8) << 8) | (1u32 << 5);
    ch_p[0x08..0x10].copy_from_slice(&params.gpfifo_va.to_le_bytes());
    ch_p[0x10..0x14].copy_from_slice(&params.gpfifo_entries.to_le_bytes());
    ch_p[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
    if params.vas_handle != 0 {
        ch_p[0x1C..0x20].copy_from_slice(&params.vas_handle.to_le_bytes());
    }
    ch_p[0x80 + off_shift..0x84 + off_shift].copy_from_slice(&params.engine_type.to_le_bytes());
    put_memdesc(ch_p, 0x90 + off_shift, params.inst_vram, 0x1000, 2, 1); // instanceMem (VRAM, UC)
    let (userd_ap, userd_cache) = if params.userd_sysmem {
        (1, 0) // ADDR_SYSMEM, MEMORY_CACHED
    } else {
        (2, 1) // ADDR_FBMEM, MEMORY_UNCACHED
    };
    put_memdesc(
        ch_p,
        0xA8 + off_shift,
        params.userd_phys,
        0x200,
        userd_ap,
        userd_cache,
    ); // userdMem
    put_memdesc(ch_p, 0xC0 + off_shift, params.inst_vram, 0x200, 2, 1); // ramfcMem (VRAM, UC)
    put_memdesc(
        ch_p,
        0xD8 + off_shift,
        params.mthd0_phys,
        params.fmb_size as u64,
        1,
        0,
    ); // mthdbufMem (sysmem)
    if params.phys_channel_group != 0 {
        ch_p[0xF0 + off_shift..0xF4 + off_shift]
            .copy_from_slice(&params.phys_channel_group.to_le_bytes());
    }
    // internalFlags: PRIVILEGE_KERNEL (2) | ERR_NOTIFIER_NONE (1<<2) | ECC_NOTIFIER_NONE (1<<4)
    ch_p[0xF4 + off_shift..0xF8 + off_shift].copy_from_slice(&0x16u32.to_le_bytes());
    ch_p[0x128 + off_shift..0x12C + off_shift].copy_from_slice(&u32::MAX.to_le_bytes()); // processID

    let res = session.rm_alloc_inout(
        bar0,
        params.client,
        params.parent,
        params.chan,
        classes::AMPERE_CHANNEL_GPFIFO_A,
        ch_p,
        params.max_polls,
    );
    let st = match res {
        Ok(st) => st,
        Err(e) => {
            if let Some(mut sink) = log_sink {
                session.log_rm.drain_to(&mut sink);
            }
            return Err(ExecError::Gsp(e));
        }
    };
    if st != 0 {
        if let Some(mut sink) = log_sink {
            session.log_rm.drain_to(&mut sink);
        }
        return Err(ExecError::RmAllocFailed {
            class_id: classes::AMPERE_CHANNEL_GPFIFO_A,
            status: st,
        });
    }

    let assigned_cid =
        u32::from_le_bytes(ch_p[0x84 + off_shift..0x88 + off_shift].try_into().unwrap());
    let cid = if assigned_cid != 0 && assigned_cid <= u16::MAX as u32 {
        assigned_cid as u16
    } else {
        params.chid
    };
    Ok(cid)
}

/// Schedule a channel (`0xA06F_0103`) and its parent TSG (`0xA06C_0101`), then query
/// GSP-RM's authoritative work submit token (`0xC36F_0108`), falling back to
/// `work_submit_token_gb202(runlist_id, assigned_cid)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_channel_and_get_token(
    bar0: &MmioRegion,
    session: &mut GspSession,
    client: u32,
    tsg: u32,
    chan: u32,
    runlist_id: u16,
    assigned_cid: u16,
    max_polls: u32,
) -> Result<u32, ExecError> {
    let mut ch_sched_p = [1u8, 0u8, 0u8];
    let _ = session.rm_control_inout(
        bar0,
        client,
        chan,
        rm::NVA06F_CTRL_CMD_GPFIFO_SCHEDULE,
        &mut ch_sched_p,
        max_polls,
    );
    let mut sched_p = [1u8, 0u8, 0u8];
    let st = session.rm_control_inout(
        bar0,
        client,
        tsg,
        rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
        &mut sched_p,
        max_polls,
    )?;
    if st != 0 {
        return Err(ExecError::RmControlFailed {
            cmd: rm::NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
            status: st,
        });
    }
    let mut tok_p = [0u8; 4];
    let token = match session.rm_control_inout(
        bar0,
        client,
        chan,
        rm::NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
        &mut tok_p,
        max_polls,
    ) {
        Ok(0) => u32::from_le_bytes(tok_p),
        _ => work_submit_token(runlist_id, assigned_cid),
    };
    Ok(token)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn userd_sysmem_reachability_enforces_4k_alignment_and_40bit_limit() {
        assert!(userd_sysmem_reachable(0));
        assert!(userd_sysmem_reachable(0x1000));
        assert!(userd_sysmem_reachable((1u64 << 40) - 0x1000));
        assert!(!userd_sysmem_reachable(0x1001));
        assert!(!userd_sysmem_reachable(0x200));
        assert!(!userd_sysmem_reachable(1u64 << 40));
        assert!(!userd_sysmem_reachable(!0xFFFu64));
    }
}
