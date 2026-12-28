//! Shared `GR0` global context buffer management, golden context capture
//! (`AMPERE_B` `0xC797` / `BLACKWELL_B` `0xCE97`), and per-TSG GR context mapping/promotion.

use core::fmt::Write;

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::gsp_session::GspSession;
use crate::rm_client::{
    ChannelAllocParams, ClientHandles, ExecError, alloc_client_device_subdev_vas,
    alloc_gpfifo_channel, rm,
};
use crate::vram::{Bar0Vram, VramBumpAlloc, align_up};

/// Reserved 40-bit VA region for kernel-mapped GR global and per-TSG context buffers.
pub const KERNEL_CTX_VA_START: u64 = 0x0000_00F0_0000_0000;

/// Chip-specific MMU VASpace operations required by GR golden capture and promotion.
pub trait GrVasOps {
    fn alloc_split_vas_root(
        &self,
        vram: &Bar0Vram<'_>,
        valloc: &mut VramBumpAlloc,
        copy_pdes: &mut [u8; 0xB8],
    ) -> Result<u64, ExecError>;

    #[allow(clippy::too_many_arguments)]
    fn map_range_4k(
        &self,
        vram: &Bar0Vram<'_>,
        valloc: &mut VramBumpAlloc,
        root_pd: u64,
        gpu_va: u64,
        phys_addr: u64,
        size: u64,
        is_vram: bool,
        priv_mode: bool,
        read_only: bool,
    ) -> Result<(), ExecError>;

    fn invalidate_tlb(
        &self,
        bar0: &MmioRegion,
        root_pd: u64,
        is_sysmem: bool,
        max_polls: u32,
    ) -> bool;
}

/// Persistent GR0 global context buffers allocated once for the lifetime of the GSP session.
pub struct GrGlobals {
    /// Physical addresses indexed by `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_*` (`0..12`).
    pub pa: [u64; 12],
    /// Aligned byte sizes indexed by `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_*` (`0..12`).
    pub size: [u64; 12],
    /// Per-TSG `[MAIN, PM, PATCH]` sizes reported by GSP-RM `0x2080_0A32`.
    pub ctx_sizes: [u64; 3],
    /// Keep FECS event sysmem buffer alive for the session.
    pub _fecs_buf: Option<DmaBuf>,
}

/// Fallback per-TSG GR context buffer sizes: `[MAIN, PM, PATCH]`.
const FALLBACK_GR_CTX_SIZES: [u64; 3] = [0x28_0000, 0x2_0000, 0x8000];

/// Context buffer IDs promoted for compute/GR channels.
const COMP_IDS: [u16; 10] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 11];

/// Borrowed environment passed into [`capture_gr_golden_context`].
pub struct GrCaptureEnv<'a, W: Write, V: GrVasOps> {
    pub bar0: &'a MmioRegion,
    pub vram: &'a Bar0Vram<'a>,
    pub valloc: &'a mut VramBumpAlloc,
    pub session: &'a mut GspSession,
    pub dma: &'a mut DmaAllocator,
    pub vas_ops: &'a V,
    pub channel_class: u32,
    pub gr_class_3d: u32,
    pub gr_class_label: &'static str,
    pub pd_label: &'static str,
    pub fmb_size: usize,
    pub max_polls: u32,
    pub log_sink: &'a mut W,
}

/// Query GR0 context buffer sizes (`0x2080_0A32`), allocate global GR buffers, and capture
/// the mandatory GR golden context image via a temporary privileged `GR0` channel +
/// 3D class allocation. Temporary golden VRAM is reclaimed via `valloc.rewind`.
pub fn capture_gr_golden_context<W: Write, V: GrVasOps>(
    env: &mut GrCaptureEnv<'_, W, V>,
) -> Result<GrGlobals, ExecError> {
    const GOLD_HANDLES: ClientHandles = ClientHandles {
        client: 0xC1D1_0001,
        device: 0xC1D1_0002,
        subdev: 0xC1D1_0003,
        vas: 0xC1D1_0004,
    };
    const GOLD_CHAN: u32 = 0xC1D1_0010;
    const GOLD_GR: u32 = 0xC1D1_0011;
    const GOLD_GROUP: u32 = 0x5A00_0001;
    const GOLD_CHID: u16 = 0;

    let info = env.session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let mut ctx_info = [0u8; 0x680];
    let st = env.session.rm_control_inout(
        env.bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO,
        &mut ctx_info,
        env.max_polls,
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
            let align = (gr_align[eng] as u64).max(0x1000).next_power_of_two();
            pa[id] = env.valloc.alloc_aligned(sz, align)?;
            env.vram.zero_range(pa[id], sz);
        }
    }
    let fecs_sz = align_up(gr_size[0x17] as u64, 0x1000);
    size[9] = fecs_sz;
    let fecs_buf = if fecs_sz != 0 {
        let buf = env
            .dma
            .alloc_zeroed(fecs_sz as usize, PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;
        pa[9] = buf.phys();
        Some(buf)
    } else {
        None
    };

    let mut gr_info_buf = [0u8; 0xFC0];
    let kgr_ok = env.session.rm_control_inout(
        env.bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO,
        &mut gr_info_buf[..0xE80],
        env.max_polls,
    ) == Ok(0)
        || env.session.rm_control_inout(
            env.bar0,
            info.internal_client,
            info.internal_subdevice,
            rm::NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO,
            &mut gr_info_buf[..0xFC0],
            env.max_polls,
        ) == Ok(0);
    let max_subctx = if kgr_ok {
        u32::from_le_bytes(gr_info_buf[0x164..0x168].try_into().unwrap())
    } else {
        64
    };
    let mut pdb_props = [0u8; 8];
    let per_subctx_hdr = if env.session.rm_control_inout(
        env.bar0,
        info.internal_client,
        info.internal_subdevice,
        rm::NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_PDB_PROPERTIES,
        &mut pdb_props,
        env.max_polls,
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
            FALLBACK_GR_CTX_SIZES[0] + subctx_extra
        },
        if gr_size[0x09] != 0 {
            align_up(gr_size[0x09] as u64, 0x1000)
        } else {
            FALLBACK_GR_CTX_SIZES[1]
        },
        if gr_size[0x10] != 0 {
            align_up(gr_size[0x10] as u64, 0x1000)
        } else {
            FALLBACK_GR_CTX_SIZES[2]
        },
    ];

    let _ = writeln!(
        env.log_sink,
        "[gr]   ctx: main={:#x} (base={:#x} + {}x4KiB subctx) pm={:#x} patch={:#x}",
        ctx_sizes[0],
        gr_size[0x00],
        if per_subctx_hdr { max_subctx } else { 0 },
        ctx_sizes[1],
        ctx_sizes[2]
    );
    let _ = writeln!(
        env.log_sink,
        "[gr]   globals: bundle={:#x} pagepool={:#x} attr={:#x} rtv={:#x} fecs={:#x} priv={:#x}",
        size[3], size[4], size[5], size[6], size[9], size[11]
    );

    let temp_vram_mark = env.valloc.mark();

    let capture_res: Result<(), ExecError> = (|| {
        let gold_main = env.valloc.alloc_aligned(ctx_sizes[0], 0x1000)?;
        let gold_pm = env.valloc.alloc_aligned(ctx_sizes[1], 0x1000)?;
        let gold_patch = env.valloc.alloc_aligned(ctx_sizes[2], 0x1000)?;
        env.vram.zero_range(gold_main, ctx_sizes[0]);
        env.vram.zero_range(gold_pm, ctx_sizes[1]);
        env.vram.zero_range(gold_patch, ctx_sizes[2]);
        let gold_inst = env.valloc.alloc_zeroed_4k(env.vram)?;
        let gold_userd = env.valloc.alloc_zeroed_4k(env.vram)?;
        let gold_mthd0 = env
            .dma
            .alloc_zeroed(env.fmb_size.max(PAGE_SIZE), PAGE_SIZE)
            .map_err(|_| ExecError::DmaOutOfMemory)?;

        let mut guard = alloc_client_device_subdev_vas(
            env.bar0,
            env.session,
            GOLD_HANDLES,
            0,
            env.max_polls,
        )?;

        let mut copy_pdes = [0u8; 0xB8];
        let gold_root_pd = env
            .vas_ops
            .alloc_split_vas_root(env.vram, env.valloc, &mut copy_pdes)?;
        let st = guard.session().rm_control_inout(
            env.bar0,
            GOLD_HANDLES.client,
            GOLD_HANDLES.vas,
            rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            &mut copy_pdes,
            env.max_polls,
        )?;
        if st != 0 {
            return Err(ExecError::RmControlFailed {
                cmd: rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
                status: st,
            });
        }
        let _ = writeln!(
            env.log_sink,
            "[gr]   golden: COPY_SERVER_RESERVED_PDES ok ({}={:#x})",
            env.pd_label, gold_root_pd
        );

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
                env.vas_ops.map_range_4k(
                    env.vram,
                    env.valloc,
                    gold_root_pd,
                    gva[i],
                    buf_pa,
                    buf_sz,
                    is_vram,
                    false,
                    read_only,
                )?;
            }
        }
        env.vram.fb_flush()?;
        if !env.vas_ops.invalidate_tlb(env.bar0, 0, false, 100_000) {
            return Err(ExecError::TlbInvalidateTimeout);
        }

        let ch_params = ChannelAllocParams {
            client: GOLD_HANDLES.client,
            parent: GOLD_HANDLES.device,
            chan: GOLD_CHAN,
            channel_class: env.channel_class,
            vas_handle: GOLD_HANDLES.vas,
            phys_channel_group: GOLD_GROUP,
            engine_type: rm::ENGINE_GR0,
            chid: GOLD_CHID,
            gpfifo_va: 0,
            gpfifo_entries: 0x20,
            inst_vram: gold_inst,
            userd_phys: gold_userd,
            userd_sysmem: false,
            mthd0_phys: gold_mthd0.phys(),
            fmb_size: env.fmb_size,
            max_polls: env.max_polls,
        };
        let _ = alloc_gpfifo_channel(env.bar0, guard.session(), &ch_params, Some(env.log_sink))?;

        let mut prom = [0u8; 0x230];
        prom[0x00..0x04].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
        prom[0x0C..0x10].copy_from_slice(&GOLD_HANDLES.client.to_le_bytes());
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
                prom[o + 0x1E] = 1;
            }
            prom[o + 0x08..o + 0x10].copy_from_slice(&gva[i].to_le_bytes());
            prom[o + 0x1C..o + 0x1E].copy_from_slice(&id.to_le_bytes());
            prom[o + 0x1F] = u8::from(gva[i] == 0);
            n += 1;
        }
        prom[0x28..0x2C].copy_from_slice(&(n as u32).to_le_bytes());
        let res = guard.session().rm_control_inout(
            env.bar0,
            GOLD_HANDLES.client,
            GOLD_HANDLES.subdev,
            rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
            &mut prom,
            env.max_polls,
        );
        let st = match res {
            Ok(st) => st,
            Err(e) => {
                guard.session().log_rm.drain_to(env.log_sink);
                return Err(ExecError::Gsp(e));
            }
        };
        if st != 0 {
            guard.session().log_rm.drain_to(env.log_sink);
            return Err(ExecError::RmControlFailed {
                cmd: rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
                status: st,
            });
        }

        let mut empty = [];
        let res = guard.session().rm_alloc_inout(
            env.bar0,
            GOLD_HANDLES.client,
            GOLD_CHAN,
            GOLD_GR,
            env.gr_class_3d,
            &mut empty,
            env.max_polls,
        );
        let st = match res {
            Ok(st) => st,
            Err(e) => {
                guard.session().log_rm.drain_to(env.log_sink);
                return Err(ExecError::Gsp(e));
            }
        };
        if st != 0 {
            guard.session().log_rm.drain_to(env.log_sink);
            return Err(ExecError::RmAllocFailed {
                class_id: env.gr_class_3d,
                status: st,
            });
        }
        Ok(())
    })();

    env.valloc.rewind(temp_vram_mark);
    capture_res?;

    let _ = writeln!(
        env.log_sink,
        "[gr]   golden context captured via {} ({:#06x})",
        env.gr_class_label, env.gr_class_3d
    );

    Ok(GrGlobals {
        pa,
        size,
        ctx_sizes,
        _fecs_buf: fecs_buf,
    })
}

/// Parameters for mapping per-TSG GR context buffers + GR globals into `root_pd` and
/// promoting them onto `chan` via `NV2080_CTRL_CMD_GPU_PROMOTE_CTX`.
pub struct PromoteGrCtxParams<'a, W: Write, V: GrVasOps> {
    pub bar0: &'a MmioRegion,
    pub vram: &'a Bar0Vram<'a>,
    pub valloc: &'a mut VramBumpAlloc,
    pub session: &'a mut GspSession,
    pub globals: &'a GrGlobals,
    pub vas_ops: &'a V,
    pub root_pd: u64,
    pub client: u32,
    pub subdev: u32,
    pub chan: u32,
    pub max_polls: u32,
    pub log_sink: &'a mut W,
}

/// Allocate per-TSG `[MAIN, PM, PATCH]` GR context buffers, map them together with
/// [`GrGlobals`] into `root_pd`, flush/invalidate the MMU TLB, and issue
/// `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` on `chan`.
pub fn map_and_promote_gr_ctx<W: Write, V: GrVasOps>(
    p: &mut PromoteGrCtxParams<'_, W, V>,
) -> Result<(), ExecError> {
    let tsg_ctx_pa = [
        p.valloc.alloc_aligned(p.globals.ctx_sizes[0], 0x1000)?,
        p.valloc.alloc_aligned(p.globals.ctx_sizes[1], 0x1000)?,
        p.valloc.alloc_aligned(p.globals.ctx_sizes[2], 0x1000)?,
    ];
    for i in 0..3 {
        p.vram.zero_range(tsg_ctx_pa[i], p.globals.ctx_sizes[i]);
    }

    let mut comp_vas = [0u64; 10];
    let mut next_ctx_va = KERNEL_CTX_VA_START;
    for (slot_idx, &id) in COMP_IDS.iter().enumerate() {
        let (buf_pa, buf_sz, is_vram) = match id {
            0 => (tsg_ctx_pa[0], p.globals.ctx_sizes[0], true),
            1 => (tsg_ctx_pa[1], p.globals.ctx_sizes[1], true),
            2 => (tsg_ctx_pa[2], p.globals.ctx_sizes[2], true),
            _ => (p.globals.pa[id as usize], p.globals.size[id as usize], id != 9),
        };
        if buf_pa == 0 || buf_sz == 0 {
            continue;
        }
        let pow2 = buf_sz.next_power_of_two();
        let va = align_up(next_ctx_va, pow2);
        next_ctx_va = va + pow2;
        comp_vas[slot_idx] = va;
        let read_only = matches!(id, 9..=11);
        p.vas_ops.map_range_4k(
            p.vram,
            p.valloc,
            p.root_pd,
            va,
            buf_pa,
            buf_sz,
            is_vram,
            true,
            read_only,
        )?;
    }
    p.vram.fb_flush()?;
    if !p.vas_ops.invalidate_tlb(p.bar0, p.root_pd, false, 100_000) {
        return Err(ExecError::TlbInvalidateTimeout);
    }

    let mut prom = [0u8; 0x230];
    prom[0x00..0x04].copy_from_slice(&rm::ENGINE_GR0.to_le_bytes());
    prom[0x0C..0x10].copy_from_slice(&p.client.to_le_bytes());
    prom[0x10..0x14].copy_from_slice(&p.chan.to_le_bytes());
    let mut n = 0usize;
    for (slot_idx, &id) in COMP_IDS.iter().enumerate() {
        let va = comp_vas[slot_idx];
        if va == 0 {
            continue;
        }
        let o = 0x30 + 0x20 * n;
        if id < 3 {
            prom[o..o + 8].copy_from_slice(&tsg_ctx_pa[id as usize].to_le_bytes());
            prom[o + 0x10..o + 0x18]
                .copy_from_slice(&p.globals.ctx_sizes[id as usize].to_le_bytes());
            prom[o + 0x18..o + 0x1C].copy_from_slice(&4u32.to_le_bytes());
            prom[o + 0x1E] = 1;
        }
        prom[o + 0x08..o + 0x10].copy_from_slice(&va.to_le_bytes());
        prom[o + 0x1C..o + 0x1E].copy_from_slice(&id.to_le_bytes());
        prom[o + 0x1F] = 0;
        n += 1;
    }
    prom[0x28..0x2C].copy_from_slice(&(n as u32).to_le_bytes());

    let res = p.session.rm_control_inout(
        p.bar0,
        p.client,
        p.subdev,
        rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
        &mut prom,
        p.max_polls,
    );
    let st = match res {
        Ok(st) => st,
        Err(e) => {
            p.session.log_rm.drain_to(p.log_sink);
            return Err(ExecError::Gsp(e));
        }
    };
    if st != 0 {
        p.session.log_rm.drain_to(p.log_sink);
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
            status: st,
        });
    }

    Ok(())
}
