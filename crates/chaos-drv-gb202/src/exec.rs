//! Blackwell (`GB202`) Ring-0 hardware channel smoke tests and execution facade.
//!
//! Cohesive subsystems live in [`crate::vram`], [`crate::vaspace`], [`crate::rm_client`],
//! [`crate::gr_ctx`], and [`crate::ce_channel`]; all previously public items are re-exported
//! here to preserve downstream API compatibility.

use core::fmt::Write;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::channel::{
    PushBuffer, SUBCH_COMPUTE, SUBCH_COPY_ENGINE, encode_gp_entry, read_gpu_time_ns, ring_doorbell,
    work_submit_token_gb202,
};
use crate::gpu::classes;
use crate::gr_ctx::{
    Gb202VasOps, GrCaptureEnv, PromoteGrCtxParams, capture_gr_golden_context,
    map_and_promote_gr_ctx,
};
use crate::gsp::GspSession;
use crate::mmu_v3;
use crate::qmd::QmdV5;
use crate::rm_client::{
    ChannelAllocParams, ClientHandles, TsgAllocParams, alloc_client_device_subdev_vas,
    alloc_gpfifo_channel, alloc_tsg_with_fmb, query_ce_stub_mask, query_fmb_size,
    schedule_channel_and_get_token,
};
use crate::vram::align_up;

pub use crate::rm_client::{
    ExecError, discover_copy_engine_runlist, discover_engine_runlist, rm,
};
pub use crate::vaspace::{
    CLIENT_VA_BASE, KERNEL_CTX_TSG_VA_BASE, KERNEL_CTX_VA_START, MmuV3Space,
    SHADER_LMEM_WINDOW_VA, SHADER_SMEM_WINDOW_VA, SPLIT_VAS_SIZE, SPLIT_VAS_START,
    alloc_split_vas_root, encode_copy_server_reserved_pdes, ensure_pt4k_for_va,
    map_bar1_doorbell_at_zero, map_range_2m, map_range_4k,
};
pub use crate::vram::{
    Bar0Vram, COMPUTE_VRAM_BASE, KERNEL_VRAM_BASE, NV_PRAMIN_BASE, NV_UFLUSH_FB_FLUSH,
    NV_XAL_EP_BAR0_WINDOW, SMOKE_VRAM_SIZE, VramBumpAlloc,
};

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
/// 2. Allocate RM client, device, subdevice, MMU V3 VASpace, TSG, GPFIFO channel (`0xCA6F`),
///    and Copy Engine object (`0xCAB5`).
/// 3. Submit a pushbuffer executing Sysmem -> VRAM -> Sysmem 4 KiB DMA + 64-bit host semaphore
///    release (`0xCAFE_BABE_1234_5678`), ring the channel doorbell, and verify semaphore
///    completion and bit-for-bit DMA payload integrity.
pub fn run_ce_dma_smoke_test(
    bar0: &MmioRegion,
    bar1: Option<&MmioRegion>,
    session: &mut GspSession,
    dma: &mut DmaAllocator,
    log_sink: &mut impl Write,
) -> Result<CeSmokeReport, ExecError> {
    const MAX_POLLS: u32 = 5_000_000;
    const HANDLES: ClientHandles = ClientHandles {
        client: 0xC1D0_0001,
        device: 0xC1D0_0002,
        subdev: 0xC1D0_0003,
        vas: 0xC1D0_0004,
    };
    const H_TSG: u32 = 0xC1D0_0010;
    const H_CHAN: u32 = 0xC1D0_0011;
    const H_CE: u32 = 0xC1D0_0012;
    const CHID: u16 = 8;

    let info = session.static_info.ok_or(ExecError::MissingStaticInfo)?;
    let (ce_stub_mask, ce_stub_st) = query_ce_stub_mask(bar0, session, MAX_POLLS)?;
    let (ce_engine, runlist_id) =
        discover_copy_engine_runlist(bar0, session, ce_stub_mask, MAX_POLLS)?;
    let _ = writeln!(
        log_sink,
        "[ce]   discovered CE engine={:#x} runlist={} ce_stub={:#x} (st={:?})",
        ce_engine, runlist_id, ce_stub_mask, ce_stub_st
    );

    let fmb_size = query_fmb_size(bar0, session, MAX_POLLS)?;
    let _ = writeln!(log_sink, "[ce]   fault method buffer size={} bytes", fmb_size);

    // 1. Allocate Client, Device, Subdevice, and externally owned VASpace (`IS_EXTERNALLY_OWNED = 1 << 3`).
    let mut guard =
        alloc_client_device_subdev_vas(bar0, session, HANDLES, 1u32 << 3, MAX_POLLS)?;

    // 2. Build 6-level MMU V3 tables in VRAM and bind PD4 via `SET_PAGE_DIRECTORY`.
    let vram = Bar0Vram::xal_ep(bar0);
    let mut valloc = VramBumpAlloc::new(KERNEL_VRAM_BASE, SMOKE_VRAM_SIZE);
    let bar1_doorbell_mapped = if bar1.is_some() && info.bar1_pde != 0 {
        map_bar1_doorbell_at_zero(bar0, &vram, &mut valloc, info.bar1_pde)?;
        if let Some(b1) = bar1 {
            let b1_t0 = b1.read32(0x80);
            let _ = writeln!(
                log_sink,
                "[ce]   BAR1 SMSKED doorbell mapped @ BAR1+0 (TIME_0={:#010x})",
                b1_t0
            );
        }
        true
    } else {
        false
    };

    let pd4 = valloc.alloc_zeroed_4k(&vram)?;
    let mut set_pd = [0u8; 0x20];
    set_pd[0x00..0x08].copy_from_slice(&pd4.to_le_bytes());
    set_pd[0x08..0x0C].copy_from_slice(&2u32.to_le_bytes()); // 2 PDE4 entries (MMU V3)
    set_pd[0x0C..0x10].copy_from_slice(&(1u32 << 3).to_le_bytes()); // ALL_CHANNELS | VIDMEM
    set_pd[0x10..0x14].copy_from_slice(&HANDLES.vas.to_le_bytes());
    set_pd[0x18..0x1C].copy_from_slice(&1u32.to_le_bytes()); // subDeviceId = 1
    set_pd[0x1C..0x20].copy_from_slice(&u32::MAX.to_le_bytes()); // pasid = invalid
    let st = guard.session().rm_control_inout(
        bar0,
        HANDLES.client,
        HANDLES.device,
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
    let _ = writeln!(
        log_sink,
        "[ce]   MMU V3 external VAS bound via SET_PAGE_DIRECTORY (pd4={:#x})",
        pd4
    );

    // 3. Allocate TSG + promote 2 sysmem fault method buffers (verified 40-byte stride).
    let tsg_params = TsgAllocParams {
        client: HANDLES.client,
        device: HANDLES.device,
        vas: HANDLES.vas,
        tsg: H_TSG,
        engine_type: ce_engine,
        fmb_size,
        max_polls: MAX_POLLS,
    };
    let [mthd0, _mthd1] =
        alloc_tsg_with_fmb(bar0, guard.session(), dma, &tsg_params, Some(log_sink))?;
    let _ = writeln!(log_sink, "[ce]   TSG 0xA06C allocated + fault method buffers promoted");

    // 4. Allocate GPFIFO, PushBuffer, Src, Dst, Semaphore (sysmem) + Bounce/Inst/USERD (VRAM).
    let mut gpfifo_buf: DmaBuf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut pb_buf: DmaBuf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut src_buf: DmaBuf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut dst_buf: DmaBuf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut sem_buf: DmaBuf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;

    let inst_vram = valloc.alloc_zeroed_4k(&vram)?;
    let userd_vram = valloc.alloc_zeroed_4k(&vram)?;
    let bounce_vram = valloc.alloc_zeroed_4k(&vram)?;

    let va_gpfifo = CLIENT_VA_BASE;
    let va_pb = CLIENT_VA_BASE + 0x1_0000;
    let va_src = CLIENT_VA_BASE + 0x2_0000;
    let va_dst = CLIENT_VA_BASE + 0x3_0000;
    let va_sem = CLIENT_VA_BASE + 0x4_0000;
    let va_bounce = CLIENT_VA_BASE + 0x5_0000;

    map_range_4k(&vram, &mut valloc, pd4, va_gpfifo, gpfifo_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, pd4, va_pb, pb_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, pd4, va_src, src_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, pd4, va_dst, dst_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, pd4, va_sem, sem_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, pd4, va_bounce, bounce_vram, 0x1000, true, false, false)?;
    vram.fb_flush()?;
    if !mmu_v3::invalidate_tlb(bar0, pd4, false, 100_000) {
        return Err(ExecError::TlbInvalidateTimeout);
    }

    // 5. Allocate BLACKWELL_CHANNEL_GPFIFO_B (0xCA6F) + BLACKWELL_DMA_COPY_B (0xCAB5).
    let ch_params = ChannelAllocParams {
        client: HANDLES.client,
        parent: H_TSG,
        chan: H_CHAN,
        channel_class: classes::BLACKWELL_CHANNEL_GPFIFO_B,
        vas_handle: 0,
        phys_channel_group: 0,
        engine_type: ce_engine,
        chid: CHID,
        gpfifo_va: va_gpfifo,
        gpfifo_entries: 128,
        inst_vram,
        userd_phys: userd_vram,
        userd_sysmem: false,
        mthd0_phys: mthd0.phys(),
        fmb_size,
        max_polls: MAX_POLLS,
    };
    let assigned_cid =
        alloc_gpfifo_channel(bar0, guard.session(), &ch_params, Some(log_sink))?;
    let inst_pdb = vram.rd64(inst_vram + 0x200);
    let _ = writeln!(
        log_sink,
        "[ce]   channel 0xCA6F allocated (assigned_cid={} inst_pdb={:#018x})",
        assigned_cid, inst_pdb
    );

    let mut ce_p = [0u8; 8];
    ce_p[0..4].copy_from_slice(&1u32.to_le_bytes()); // version = 1
    ce_p[4..8].copy_from_slice(&ce_engine.to_le_bytes());
    let st = guard
        .session()
        .rm_alloc_inout(
            bar0,
            HANDLES.client,
            H_CHAN,
            H_CE,
            classes::BLACKWELL_DMA_COPY_B,
            &mut ce_p,
            MAX_POLLS,
        )
        .inspect_err(|_| {
            guard.session().log_rm.drain_to(log_sink);
        })?;
    if st != 0 {
        return Err(ExecError::RmAllocFailed {
            class_id: classes::BLACKWELL_DMA_COPY_B,
            status: st,
        });
    }

    // 6. Schedule channel + TSG and fetch doorbell token.
    let token = schedule_channel_and_get_token(
        bar0,
        guard.session(),
        HANDLES.client,
        H_TSG,
        H_CHAN,
        work_submit_token_gb202(runlist_id, assigned_cid),
        MAX_POLLS,
    )?;
    let _ = writeln!(
        log_sink,
        "[ce]   channel 0xCA6F + CE 0xCAB5 scheduled (chid={} runlist={} token={:#010x})",
        assigned_cid, runlist_id, token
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

    let gp = encode_gp_entry(va_pb, pb.len_bytes(), false, 0).ok_or(ExecError::InvalidArgument)?;
    let gp_slice = gpfifo_buf.as_mut_slice();
    gp_slice[0..4].copy_from_slice(&gp[0].to_le_bytes());
    gp_slice[4..8].copy_from_slice(&gp[1].to_le_bytes());

    fence(Ordering::Release);
    vram.wr32(userd_vram + rm::USERD_GP_PUT_OFFSET, 1);
    let _ = vram.rd32(userd_vram + rm::USERD_GP_PUT_OFFSET);
    vram.fb_flush()?;

    let t0 = read_gpu_time_ns(bar0);
    ring_doorbell(bar0, bar1, bar1_doorbell_mapped, token);

    // 8. Poll 64-bit host semaphore in coherent sysmem.
    let sem_ptr = sem_buf.ptr() as *const u64;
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
            match guard.session().msgq.try_recv_msg(bar0, &mut ev_buf) {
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
        guard.session().log_rm.drain_to(log_sink);
        guard.session().log_intr.drain_to(log_sink);
        return Err(ExecError::SemaphoreTimeout {
            got: got_sem,
            want: TEST_SEM_VALUE,
        });
    }

    // 9. Verify 4 KiB Sysmem -> GDDR7 VRAM -> Sysmem round-trip bit-for-bit.
    let dst_slice = dst_buf.as_slice();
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

    Ok(CeSmokeReport {
        engine_type: ce_engine,
        runlist_id,
        chid: assigned_cid,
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

/// End-to-end Ring-0 compute shader proof on Blackwell (`GB202`):
/// 1. Capture GR0 golden context (`BLACKWELL_B` `0xCE97`).
/// 2. Allocate `GR0` TSG + GPFIFO channel (`0xCA6F`), map & promote GR context buffers,
///    and allocate `BLACKWELL_COMPUTE_B` (`0xCEC0`).
/// 3. Stage the `sm_120a` `vecadd` SASS binary, constant buffer `c[0x0]`, and `QmdV5`
///    descriptor (`NVCEC0_QMDV05_00`), dispatch via `SEND_PCAS_A` + `SEND_SIGNALING_PCAS2_B`,
///    and verify QMD + Host 64-bit semaphore release and 1024-element `out[i] == a[i] + b[i]` output.
pub fn run_compute_smoke_test(
    bar0: &MmioRegion,
    bar1: Option<&MmioRegion>,
    session: &mut GspSession,
    dma: &mut DmaAllocator,
    shader_bytes: &[u8],
    log_sink: &mut impl Write,
) -> Result<ComputeSmokeReport, ExecError> {
    const MAX_POLLS: u32 = 50_000_000;
    const HANDLES: ClientHandles = ClientHandles {
        client: 0xC1D2_0001,
        device: 0xC1D2_0002,
        subdev: 0xC1D2_0003,
        vas: 0xC1D2_0004,
    };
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
    let fmb_size = query_fmb_size(bar0, session, MAX_POLLS)?;
    let _ = writeln!(
        log_sink,
        "[gr]   discovered GR0 runlist={} fmb_size={} shader_bytes={}",
        gr_runlist,
        fmb_size,
        shader_bytes.len(),
    );

    let vram = Bar0Vram::xal_ep(bar0);
    // Disjoint 16 MiB smoke pool `[80 MiB .. 96 MiB)`, never overlapping `RUNTIME_VRAM_BASE` (96 MiB).
    let mut valloc = VramBumpAlloc::new(COMPUTE_VRAM_BASE, SMOKE_VRAM_SIZE);
    let bar1_doorbell_mapped = if bar1.is_some() && info.bar1_pde != 0 {
        map_bar1_doorbell_at_zero(bar0, &vram, &mut valloc, info.bar1_pde)?;
        true
    } else {
        false
    };

    let globals = {
        let mut env = GrCaptureEnv {
            bar0,
            vram: &vram,
            valloc: &mut valloc,
            session,
            dma,
            vas_ops: &Gb202VasOps,
            channel_class: classes::BLACKWELL_CHANNEL_GPFIFO_B,
            gr_class_3d: classes::BLACKWELL_B,
            gr_class_label: "BLACKWELL_B",
            pd_label: "pd4",
            fmb_size,
            max_polls: MAX_POLLS,
            log_sink,
        };
        capture_gr_golden_context(&mut env)?
    };

    // 2. Allocate compute client, device, subdevice, and kernel-managed split VASpace (flags = 0).
    let mut guard = alloc_client_device_subdev_vas(bar0, session, HANDLES, 0, MAX_POLLS)?;

    let mut copy_pdes = [0u8; 0xB8];
    let comp_pd4 = alloc_split_vas_root(&vram, &mut valloc, &mut copy_pdes)?;
    let st = guard.session().rm_control_inout(
        bar0,
        HANDLES.client,
        HANDLES.vas,
        rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
        &mut copy_pdes,
        MAX_POLLS,
    )?;
    if st != 0 {
        return Err(ExecError::RmControlFailed {
            cmd: rm::NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            status: st,
        });
    }

    // 3. Allocate GR0 TSG + promote 2 sysmem fault method buffers (verified 40-byte stride).
    let tsg_params = TsgAllocParams {
        client: HANDLES.client,
        device: HANDLES.device,
        vas: HANDLES.vas,
        tsg: H_TSG,
        engine_type: rm::ENGINE_GR0,
        fmb_size,
        max_polls: MAX_POLLS,
    };
    let [mthd0, _mthd1] =
        alloc_tsg_with_fmb(bar0, guard.session(), dma, &tsg_params, Some(log_sink))?;

    // 4. Allocate GPFIFO, PushBuffer, A, B, Out, Sem (sysmem) + Inst/USERD/Shader/CB0/QMD (VRAM).
    let mut gpfifo_buf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut pb_buf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut a_buf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut b_buf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut out_buf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;
    let mut sem_buf = dma
        .alloc_zeroed(PAGE_SIZE, PAGE_SIZE)
        .map_err(|_| ExecError::DmaOutOfMemory)?;

    let inst_vram = valloc.alloc_zeroed_4k(&vram)?;
    let userd_vram = valloc.alloc_zeroed_4k(&vram)?;
    let shader_alloc_size = align_up((shader_bytes.len() as u64).max(1), 0x1000);
    let shader_vram = valloc.alloc_aligned(shader_alloc_size, 0x1000)?;
    vram.zero_range(shader_vram, shader_alloc_size);
    let cb0_vram = valloc.alloc_zeroed_4k(&vram)?;
    let qmd_vram = valloc.alloc_zeroed_4k(&vram)?;

    let shader_va_span = align_up(shader_alloc_size, 0x1_0000);
    let va_gpfifo = CLIENT_VA_BASE;
    let va_pb = CLIENT_VA_BASE + 0x1_0000;
    let va_shader = CLIENT_VA_BASE + 0x2_0000;
    let va_cb0 = va_shader + shader_va_span;
    let va_qmd = va_cb0 + 0x1_0000;
    let va_a = va_qmd + 0x1_0000;
    let va_b = va_a + 0x1_0000;
    let va_out = va_b + 0x1_0000;
    let va_sem = va_out + 0x1_0000;

    map_range_4k(&vram, &mut valloc, comp_pd4, va_gpfifo, gpfifo_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_pb, pb_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_shader, shader_vram, shader_alloc_size, true, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_cb0, cb0_vram, 0x1000, true, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_qmd, qmd_vram, 0x1000, true, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_a, a_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_b, b_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_out, out_buf.phys(), 0x1000, false, false, false)?;
    map_range_4k(&vram, &mut valloc, comp_pd4, va_sem, sem_buf.phys(), 0x1000, false, false, false)?;

    // 5. Allocate BLACKWELL_CHANNEL_GPFIFO_B (0xCA6F) under H_TSG, map & promote GR context,
    //    and allocate BLACKWELL_COMPUTE_B (0xCEC0).
    let ch_params = ChannelAllocParams {
        client: HANDLES.client,
        parent: H_TSG,
        chan: H_CHAN,
        channel_class: classes::BLACKWELL_CHANNEL_GPFIFO_B,
        vas_handle: 0,
        phys_channel_group: 0,
        engine_type: rm::ENGINE_GR0,
        chid: CHID,
        gpfifo_va: va_gpfifo,
        gpfifo_entries: 128,
        inst_vram,
        userd_phys: userd_vram,
        userd_sysmem: false,
        mthd0_phys: mthd0.phys(),
        fmb_size,
        max_polls: MAX_POLLS,
    };
    let assigned_cid =
        alloc_gpfifo_channel(bar0, guard.session(), &ch_params, Some(log_sink))?;

    {
        let mut prom_params = PromoteGrCtxParams {
            bar0,
            vram: &vram,
            valloc: &mut valloc,
            session: guard.session(),
            globals: &globals,
            vas_ops: &Gb202VasOps,
            root_pd: comp_pd4,
            client: HANDLES.client,
            subdev: HANDLES.subdev,
            chan: H_CHAN,
            max_polls: MAX_POLLS,
            log_sink,
        };
        map_and_promote_gr_ctx(&mut prom_params)?;
    }

    let comp_cls = classes::BLACKWELL_COMPUTE_B;
    let mut empty = [];
    let res = guard.session().rm_alloc_inout(
        bar0,
        HANDLES.client,
        H_CHAN,
        H_COMP,
        comp_cls,
        &mut empty,
        MAX_POLLS,
    );
    let st = match res {
        Ok(st) => st,
        Err(e) => {
            guard.session().log_rm.drain_to(log_sink);
            return Err(ExecError::Gsp(e));
        }
    };
    if st != 0 {
        guard.session().log_rm.drain_to(log_sink);
        return Err(ExecError::RmAllocFailed {
            class_id: comp_cls,
            status: st,
        });
    }

    // 6. Schedule channel + TSG and fetch doorbell token.
    let token = schedule_channel_and_get_token(
        bar0,
        guard.session(),
        HANDLES.client,
        H_TSG,
        H_CHAN,
        work_submit_token_gb202(gr_runlist, assigned_cid),
        MAX_POLLS,
    )?;
    let _ = writeln!(
        log_sink,
        "[gr]   compute class {:#x} scheduled (chid={} rl={} token={:#010x})",
        comp_cls, assigned_cid, gr_runlist, token
    );

    // 7. Stage inputs, `vecadd` SASS binary, CUDA 13.5 sm_120a c[0x0] parameters, and QmdV5.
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
    let gp = encode_gp_entry(va_pb, pb.len_bytes(), false, 0).ok_or(ExecError::InvalidArgument)?;
    let gp_slice = gpfifo_buf.as_mut_slice();
    gp_slice[0..4].copy_from_slice(&gp[0].to_le_bytes());
    gp_slice[4..8].copy_from_slice(&gp[1].to_le_bytes());

    fence(Ordering::Release);
    vram.wr32(userd_vram + rm::USERD_GP_PUT_OFFSET, 1);
    let _ = vram.rd32(userd_vram + rm::USERD_GP_PUT_OFFSET);
    vram.fb_flush()?;

    // 8. Ring doorbell once and poll QMD + Host 64-bit semaphores.
    let t0 = read_gpu_time_ns(bar0);
    ring_doorbell(bar0, bar1, bar1_doorbell_mapped, token);

    let qmd_sem_ptr = sem_buf.ptr() as *const u64;
    let host_sem_ptr = unsafe { sem_buf.ptr().add(0x40) as *const u64 };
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

    if got_qmd != QMD_SEM_VALUE || got_host != HOST_SEM_VALUE {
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
        guard.session().log_rm.drain_to(log_sink);
        guard.session().log_intr.drain_to(log_sink);
        let (got, want) = if got_qmd != QMD_SEM_VALUE {
            (got_qmd, QMD_SEM_VALUE)
        } else {
            (got_host, HOST_SEM_VALUE)
        };
        return Err(ExecError::SemaphoreTimeout { got, want });
    }

    // 9. Verify all 1024 output elements computed by the RTX 5090 sm_120a SMs.
    let out_slice = out_buf.as_slice();
    for i in 0..N_ELEMS {
        let va = 0x1000_0000u32.wrapping_add(i as u32);
        let vb = 0x0001_0000u32.wrapping_add((i as u32).wrapping_mul(7));
        let want = va.wrapping_add(vb);
        let got = u32::from_le_bytes(out_slice[i * 4..i * 4 + 4].try_into().unwrap());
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
        "[gr]   SM120A COMPUTE PASS: {} u32 vecadd verified, qmd_sem={:#018x}, host_sem={:#018x}, dt={} ns",
        N_ELEMS, got_qmd, got_host, dt
    );

    Ok(ComputeSmokeReport {
        runlist_id: gr_runlist,
        chid: assigned_cid,
        elements_verified: N_ELEMS,
        qmd_semaphore: got_qmd,
        host_semaphore: got_host,
        gpu_elapsed_ns: dt,
    })
}
