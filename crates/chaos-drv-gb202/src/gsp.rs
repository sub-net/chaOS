//! NVIDIA Blackwell (`GB202`) GSP-RM boot orchestration and public facade.
//!
//! ABI definitions live in [`crate::gsp_abi`], the live RPC session lives in
//! [`crate::gsp_session`], wire RPC types live in [`crate::rpc`], and MSGQ v2.0
//! / LIBOS log rings live in [`crate::msgq`]; all public items are re-exported
//! here for caller convenience.

use core::fmt::Write;
use core::mem::size_of;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::firmware::FmcAuth;
use crate::fsp::{self, NvdmPayloadCot};
use crate::gpu;
use crate::sequencer::{self, Bar0SeqBus};

pub use crate::gsp_abi::{
    GB202_FB_END_RESERVE, GB202_NON_WPR_HEAP_SIZE, GB202_PMU_RESERVED_SIZE,
    GB202_VGA_WORKSPACE_SIZE, GSP_ARGUMENTS_MAGIC, GSP_DMA_TARGET_COHERENT_SYSTEM,
    GSP_DMA_TARGET_LOCAL_FB, GSP_FMC_BOOT_PARAMS_MAGIC, GSP_FW_WPR_META_MAGIC,
    GSP_FW_WPR_META_REVISION, GSP_FW_WPR_META_VERIFIED, GspAcrBootGspRmParams, GspArgumentsCached,
    GspBootError, GspFmcBootParams, GspFmcInitParams, GspFwWprMeta, GspRmMemParams, GspRmParams,
    GspSpdmParams, GspSrInitArguments, GspTdispParams, LIBOS_MEM_KIND_CONTIGUOUS,
    LIBOS_MEM_KIND_NONE, LIBOS_MEM_KIND_RADIX3, LIBOS_MEM_LOC_SYSMEM,
    LibosMemoryRegionInitArgument, MessageQueueInitArguments,
    NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI, NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO,
    NV_PGSP_FALCON_CPUCTL, NV_PGSP_FALCON_CPUCTL_ALIAS, NV_PGSP_FALCON_DMACTL,
    NV_PGSP_FALCON_ENGINE, NV_PGSP_FALCON_HWCFG2,
    NV_PGSP_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_MASK, NV_PGSP_FALCON_MAILBOX0,
    NV_PGSP_FALCON_MAILBOX1, NV_PGSP_FALCON_OS, NV_PGSP_FBIF_CTL, NV_PGSP_MSGQ_HEAD_0,
    NV_PGSP_MSGQ_TAIL_0, NV_PGSP_QUEUE_HEAD_0, NV_PGSP_QUEUE_TAIL_0, NV_PRISCV_RISCV_CPUCTL,
    PaSize, calculate_gb202_wpr_heap_size, libos_id8,
};
pub use crate::gsp_session::GspSession;
pub use crate::msgq::{GspLogRing, GspMsgq, LOG_BUF_SIZE, MsgqTxHeader};
pub use crate::rpc::{
    GMCAPI_CMD_GSP_INIT, GMCAPI_CMD_GSP_SUSPEND, GSP_SET_SYSTEM_INFO_BYTES, GmcApiHeader,
    GspAbiVersion, GspMsgQueueElementHeader, GspMsgQueueElementHeader580, GspStaticInfo,
    GspSystemInfo, MCTP_MAGIC, MCTP_MAGIC_SEEN, NV_VGPU_MSG_HEADER_VERSION_3_0,
    NV_VGPU_MSG_SIGNATURE_VALID, RpcMessageHeaderV3, RxGmcApiHeader, RxMessage, RxRpcHeader,
    encode_packed_registry_dwords, rpc_fn,
};

/// RISC-V GSP-RM bootloader ucode (`kgspBinArchiveGspRmBoot_GB202`) + `RM_RISCV_UCODE_DESC` offsets.
#[derive(Clone, Copy)]
pub struct StagedBootloader<'a> {
    pub image: &'a [u8],
    pub code_offset: u64,
    pub data_offset: u64,
    pub manifest_offset: u64,
}

/// Inputs supplied from locally staged NVIDIA firmware on ESP or PVH `-initrd`.
pub struct StagedFirmware<'a> {
    pub fmc_image: &'a [u8],
    pub fmc_auth: FmcAuth,
    pub gsp_elf_image: &'a [u8],
    pub gsp_signature: &'a [u8],
    pub bootloader: Option<StagedBootloader<'a>>,
    /// R620 external ucodes container (`ucodes_ga10x.bin`), passed via `GspArgumentsCached.bindataArgs`.
    pub external_bindata: Option<&'a [u8]>,
    pub fb_size_bytes: u64,
    pub sys_info: GspSystemInfo,
    pub abi: GspAbiVersion,
}

/// CrashCat packet magic signature (`"CCAT"` in little-endian).
pub const CRASHCAT_MAGIC: u32 = 0x5441_4343;

/// `NV_CRASHCAT_CAUSE_TYPE` classifications.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CrashCatCause {
    Exception = 1,
    Timeout = 2,
    Watchdog = 3,
    Panic = 4,
    Unknown = 0xFF,
}

impl CrashCatCause {
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::Exception,
            2 => Self::Timeout,
            3 => Self::Watchdog,
            4 => Self::Panic,
            _ => Self::Unknown,
        }
    }
}

/// Decoded 32-byte little-endian GSP/LIBOS CrashCat header packet (`NV_CRASHCAT_PACKET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrashCatReport {
    pub version: u8,
    pub cause: CrashCatCause,
    pub partition_id: u8,
    pub task_id: u8,
    pub faulting_pc: u64,
    pub trap_cause: u64,
    pub trap_val: u64,
}

/// Decode a 32-byte little-endian CrashCat header packet if `"CCAT"` magic matches.
pub fn decode_crashcat_packet(raw: &[u8]) -> Option<CrashCatReport> {
    if raw.len() < 32 {
        return None;
    }
    let magic = u32::from_le_bytes(raw[0..4].try_into().ok()?);
    if magic != CRASHCAT_MAGIC {
        return None;
    }
    Some(CrashCatReport {
        version: raw[4],
        cause: CrashCatCause::from_raw(raw[5]),
        partition_id: raw[6],
        task_id: raw[7],
        faulting_pc: u64::from_le_bytes(raw[8..16].try_into().ok()?),
        trap_cause: u64::from_le_bytes(raw[16..24].try_into().ok()?),
        trap_val: u64::from_le_bytes(raw[24..32].try_into().ok()?),
    })
}

fn dump_crashcat_if_present(crashcat_buf: &DmaBuf, log_sink: &mut impl Write) {
    fence(Ordering::Acquire);
    let word_count = (crashcat_buf.len() / 4).min(64);
    let ptr = crashcat_buf.ptr() as *const u32;
    let mut words = [0u32; 64];
    let mut any_nonzero = false;
    for (i, slot) in words.iter_mut().enumerate().take(word_count) {
        let w = unsafe { core::ptr::read_volatile(ptr.add(i)) };
        *slot = w;
        if w != 0 {
            any_nonzero = true;
        }
    }
    if any_nonzero {
        let mut hdr_bytes = [0u8; 32];
        for (i, &w) in words.iter().take(8).enumerate() {
            hdr_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        if let Some(rep) = decode_crashcat_packet(&hdr_bytes) {
            let _ = writeln!(
                log_sink,
                "[gsp]  CrashCat v{} {:?} part={} task={} pc={:#x} cause={:#x} tval={:#x}",
                rep.version,
                rep.cause,
                rep.partition_id,
                rep.task_id,
                rep.faulting_pc,
                rep.trap_cause,
                rep.trap_val,
            );
        }
        let _ = write!(log_sink, "[gsp]  CrashCat queue non-zero:");
        for &w in words.iter().take(word_count.min(24)) {
            let _ = write!(log_sink, " {:#010x}", w);
        }
        let _ = writeln!(log_sink);
    }
}

fn dump_boot_diagnostics(
    label: &str,
    bar0: &MmioRegion,
    msgq: &GspMsgq,
    logs: [&mut GspLogRing; 3],
    crashcat_buf: &DmaBuf,
    include_stat_hdr: bool,
    log_sink: &mut impl Write,
) {
    for log in logs {
        log.drain_to(log_sink);
    }
    dump_crashcat_if_present(crashcat_buf, log_sink);
    let mb0 = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
    let mb1 = bar0.read32(NV_PGSP_FALCON_MAILBOX1);
    let cpuctl = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
    let ch = bar0.read32(NV_PGSP_QUEUE_HEAD_0);
    let ct = bar0.read32(NV_PGSP_QUEUE_TAIL_0);
    let qh = bar0.read32(NV_PGSP_MSGQ_HEAD_0);
    let qt = bar0.read32(NV_PGSP_MSGQ_TAIL_0);
    if include_stat_hdr {
        fence(Ordering::Acquire);
        let stat_hdr = unsafe {
            core::ptr::read_volatile(
                msgq.shared_buf.ptr().add(msgq.stat_queue_offset) as *const MsgqTxHeader
            )
        };
        let _ = writeln!(
            log_sink,
            "[gsp]  {} (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} CMDQ={}/{} MSGQ={}/{} stat={:?})",
            label, mb0, mb1, cpuctl, ch, ct, qh, qt, stat_hdr
        );
    } else {
        let _ = writeln!(
            log_sink,
            "[gsp]  {} (MB0={:#010x} MB1={:#010x} CPUCTL={:#010x} CMDQ={}/{} MSGQ={}/{})",
            label, mb0, mb1, cpuctl, ch, ct, qh, qt
        );
    }
}

/// Execute the complete GB202 FSP → FMC → GSP-RM bring-up sequence.
pub fn boot_gsp_rm(
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    fw: &StagedFirmware<'_>,
    log_sink: &mut impl Write,
    max_polls: u32,
) -> Result<GspSession, GspBootError> {
    let diag = fsp::wait_fsp_boot_complete(bar0, max_polls)?;
    let _ = writeln!(
        log_sink,
        "[fsp]  boot complete (ucode v{}.{}, scratch2={:#x?})",
        diag.ucode_major, diag.ucode_minor, diag.scratch2
    );

    let flush_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    gpu::program_sysmem_flush_page(bar0, flush_buf.phys());

    let mut log_init = GspLogRing::alloc("LOGINIT", dma)?;
    let mut log_intr = GspLogRing::alloc("LOGINTR", dma)?;
    let mut log_rm = GspLogRing::alloc("LOGRM", dma)?;
    let (mut msgq, msgq_init_args) = GspMsgq::alloc(dma, fw.abi)?;

    let default_reg: [(&str, u32); 0] = [];

    if fw.abi == GspAbiVersion::R580 {
        let mut sysinfo_wire = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        if let Some(n) = fw.sys_info.encode(&mut sysinfo_wire) {
            msgq.enqueue_rpc(None, rpc_fn::GSP_SET_SYSTEM_INFO, &sysinfo_wire[..n])?;
        }
        let mut reg_wire = [0u8; 512];
        if let Some(n) = encode_packed_registry_dwords(&default_reg, &mut reg_wire) {
            msgq.enqueue_rpc(None, rpc_fn::SET_REGISTRY, &reg_wire[..n])?;
        }
    } else {
        // R620 `msgqTxCreate`: initialize TX doorbell to 0 before FSP boots FMC.
        msgq.init_tx_doorbell(bar0);
    }

    let rm_state_monitor_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let crashcat_buf = dma.alloc_zeroed(64 * 1024, PAGE_SIZE)?;

    let mut gsp_args_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let gsp_args = unsafe { gsp_args_buf.as_mut::<GspArgumentsCached>() }.unwrap();
    gsp_args.magic = GSP_ARGUMENTS_MAGIC;
    gsp_args.size = size_of::<GspArgumentsCached>() as u16;
    gsp_args.flags = 0x02; // GSP_ARGUMENTS_FLAG_STACK_IN_DMEM
    gsp_args.message_queue_init_arguments = msgq_init_args;
    gsp_args.rm_state_monitor_buffer_args = PaSize {
        pa: rm_state_monitor_buf.phys(),
        size: rm_state_monitor_buf.len() as u64,
    };
    if let Some(ucodes) = fw.external_bindata {
        let ucodes_buf = dma.alloc_copy(ucodes, PAGE_SIZE)?;
        let bindata_radix3 = dma.build_radix3(ucodes_buf.phys(), ucodes_buf.len())?;
        gsp_args.bindata_args = PaSize {
            pa: bindata_radix3,
            size: ucodes_buf.len() as u64,
        };
        let _ = writeln!(
            log_sink,
            "[fw]   staged external bindata ({} KiB, radix3={:#x})",
            ucodes_buf.len() >> 10,
            bindata_radix3
        );
    }

    let libos_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let entries = unsafe {
        core::slice::from_raw_parts_mut(
            libos_buf.ptr() as *mut LibosMemoryRegionInitArgument,
            PAGE_SIZE / size_of::<LibosMemoryRegionInitArgument>(),
        )
    };
    entries[0] = LibosMemoryRegionInitArgument {
        id8: libos_id8(b"LOGINIT"),
        pa: log_init.buf.phys(),
        size: log_init.buf.len() as u64,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };
    entries[1] = LibosMemoryRegionInitArgument {
        id8: libos_id8(b"LOGINTR"),
        pa: log_intr.buf.phys(),
        size: log_intr.buf.len() as u64,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };
    entries[2] = LibosMemoryRegionInitArgument {
        id8: libos_id8(b"LOGRM"),
        pa: log_rm.buf.phys(),
        size: log_rm.buf.len() as u64,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };
    entries[3] = LibosMemoryRegionInitArgument {
        id8: libos_id8(b"RMARGS"),
        pa: gsp_args_buf.phys(),
        size: gsp_args_buf.len() as u64,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };

    let fmc_buf = dma.alloc_copy(fw.fmc_image, PAGE_SIZE)?;
    let elf_buf = dma.alloc_copy(fw.gsp_elf_image, PAGE_SIZE)?;
    let sig_buf = dma.alloc_copy(fw.gsp_signature, PAGE_SIZE)?;
    let radix3_root = dma.build_radix3(elf_buf.phys(), elf_buf.len())?;
    let boot_buf = if let Some(bl) = fw.bootloader {
        Some((dma.alloc_copy(bl.image, PAGE_SIZE)?, bl))
    } else {
        None
    };

    let fb_size = gpu::read_usable_vram_bytes(bar0).unwrap_or(fw.fb_size_bytes);
    let frts_size: u64 = 1024 * 1024;
    let vga_workspace_size: u64 = GB202_VGA_WORKSPACE_SIZE;
    let frts_from_fb_end =
        ((GB202_FB_END_RESERVE + GB202_PMU_RESERVED_SIZE as u64) + 0x1F_FFFF) & !0x1F_FFFF;
    let gsp_fw_heap_size: u64 = calculate_gb202_wpr_heap_size(fb_size);
    let non_wpr_heap_size: u64 = GB202_NON_WPR_HEAP_SIZE;

    // GH100/GB20x WPR2 metadata (`kgspPopulateWprMeta_GH100`): leave VRAM offsets zeroed
    // so GSP-FMC computes WPR2 placement itself from sizes + PMU reserve.
    let mut wpr_meta_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let wpr = unsafe { wpr_meta_buf.as_mut::<GspFwWprMeta>() }.unwrap();
    wpr.magic = GSP_FW_WPR_META_MAGIC;
    wpr.revision = GSP_FW_WPR_META_REVISION;
    wpr.sysmem_addr_of_radix3_elf = radix3_root;
    wpr.size_of_radix3_elf = elf_buf.len() as u64;
    if let Some((ref bbuf, bl)) = boot_buf {
        wpr.sysmem_addr_of_bootloader = bbuf.phys();
        wpr.size_of_bootloader = bbuf.len() as u64;
        wpr.bootloader_code_offset = bl.code_offset;
        wpr.bootloader_data_offset = bl.data_offset;
        wpr.bootloader_manifest_offset = bl.manifest_offset;
    }
    wpr.sysmem_addr_of_signature = sig_buf.phys();
    wpr.size_of_signature = sig_buf.len() as u64;
    wpr.non_wpr_heap_size = non_wpr_heap_size;
    wpr.gsp_fw_heap_size = gsp_fw_heap_size;
    wpr.frts_size = frts_size;
    wpr.vga_workspace_size = vga_workspace_size;
    wpr.pmu_reserved_size = GB202_PMU_RESERVED_SIZE;
    wpr.set_crashcat_queue(crashcat_buf.phys(), crashcat_buf.len() as u32);

    // Program GB202 FBHUB0 sysmem flush buffer before FSP launches GSP-FMC.
    bar0.write32(
        NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI,
        ((flush_buf.phys() >> 32) as u32) & 0x000F_FFFF,
    );
    bar0.write32(NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO, flush_buf.phys() as u32);

    let mut boot_params_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let bp = unsafe { boot_params_buf.as_mut::<GspFmcBootParams>() }.unwrap();
    bp.magic = GSP_FMC_BOOT_PARAMS_MAGIC;
    bp.size = size_of::<GspFmcBootParams>() as u16;
    bp.boot_gsp_rm_params = GspAcrBootGspRmParams {
        target: GSP_DMA_TARGET_COHERENT_SYSTEM,
        gsp_rm_desc_size: size_of::<GspFwWprMeta>() as u32,
        gsp_rm_desc_offset: wpr_meta_buf.phys(),
        wpr_carveout_offset: 0,
        wpr_carveout_size: 0,
        is_gsp_rm_boot: 1,
        inst_in_sys_mode: 0,
        icu_enabled: 0,
        scrub_cbc_sr: 1,
        flags: 0,
        reserved: 0,
    };
    bp.gsp_rm_params = GspRmParams {
        target: GSP_DMA_TARGET_COHERENT_SYSTEM,
        reserved: 0,
        boot_args_offset: libos_buf.phys(),
    };
    // Non-CC GB202 leaves `gsp_rm_mem_params` zeroed (`kernel_gsp_gh100.c:504-505`).
    bp.gsp_rm_mem_params = GspRmMemParams::default();
    fence(Ordering::Release);

    let cot = NvdmPayloadCot::new(
        fmc_buf.phys(),
        boot_params_buf.phys(),
        frts_from_fb_end,
        frts_size as u32,
        fw.fmc_auth.hash384,
        fw.fmc_auth.public_key,
        fw.fmc_auth.signature,
    );
    let _ = writeln!(
        log_sink,
        "[fsp]  sending COT (abi={:?} fmc={:#x} boot_params={:#x} wpr_heap={} MiB)",
        fw.abi,
        fmc_buf.phys(),
        boot_params_buf.phys(),
        gsp_fw_heap_size >> 20
    );
    let fsp_resp = fsp::send_cot_and_boot_fmc(bar0, &cot, max_polls)?;
    let _ = writeln!(
        log_sink,
        "[fsp]  COT accepted (task={}, err={})",
        fsp_resp.task_id, fsp_resp.error_code
    );

    // Wait for FSP target mask release (`0xbadfxxxx` clears) and PRIV lockdown unlock (bit 13 == 0).
    let mut lockdown_unlocked = false;
    for _ in 0..5_000_000 {
        let hwcfg2 = bar0.read32(NV_PGSP_FALCON_HWCFG2);
        if hwcfg2 != u32::MAX
            && (hwcfg2 & 0xFFFF_0000) != 0xBADF_0000
            && (hwcfg2 & NV_PGSP_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_MASK) == 0
        {
            lockdown_unlocked = true;
            break;
        }
        core::hint::spin_loop();
    }
    let mb0_post = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
    let hwcfg2_post = bar0.read32(NV_PGSP_FALCON_HWCFG2);
    let cpuctl_post = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
    let _ = writeln!(
        log_sink,
        "[gsp]  post-FMC unlocked={} HWCFG2={:#010x} MB0={:#010x} CPUCTL={:#010x}",
        lockdown_unlocked, hwcfg2_post, mb0_post, cpuctl_post
    );
    bar0.write32(NV_PGSP_FALCON_OS, 0);

    let mut rpc_resp_buf = dma.alloc_zeroed(48 * 1024, PAGE_SIZE)?;

    if fw.abi == GspAbiVersion::R620 {
        // R620: `GspStatusQueueInit` — wait for GSP-RM to initialize the 512 KiB status queue header.
        let mut linked = false;
        for poll_idx in 0..max_polls {
            if msgq.try_link_status_queue(bar0) {
                linked = true;
                break;
            }
            if (poll_idx & 0xFFF) == 0xFFF && crate::gpu::bar0_bus_lost(bar0) {
                return Err(GspBootError::BusLost);
            }
            core::hint::spin_loop();
        }
        if !linked {
            dump_boot_diagnostics(
                "StatusQueueInit timeout",
                bar0,
                &msgq,
                [&mut log_init, &mut log_intr, &mut log_rm],
                &crashcat_buf,
                true,
                log_sink,
            );
            return Err(GspBootError::InitDoneTimeout);
        }
        let _ = writeln!(log_sink, "[gsp]  R620 status queue linked (MSGQ v2.0 512 KiB)");

        // R620: `kgspSendInitRpcs` — send `GMCAPI_CMD_GSP_INIT` with NVKV system info.
        let mut kv_req = [0u8; 4096];
        let kv_len = fw
            .sys_info
            .encode_nvkv(&default_reg, &mut kv_req)
            .ok_or(GspBootError::PayloadTooLarge)?;
        let init_seq = msgq.send_gmcapi(
            bar0,
            GMCAPI_CMD_GSP_INIT,
            &kv_req[..kv_len],
            rpc_resp_buf.len() as u32,
        )?;
        let _ = writeln!(
            log_sink,
            "[gsp]  sent GMCAPI_CMD_GSP_INIT (seq={}, {} bytes NVKV)",
            init_seq, kv_len
        );

        let resp_slice = rpc_resp_buf.as_mut_slice();
        for poll_idx in 0..max_polls {
            if let Some(msg) = msgq.try_recv_msg(bar0, resp_slice) {
                match msg {
                    RxMessage::GmcApi(gmc) => {
                        if gmc.is_response
                            && gmc.command == GMCAPI_CMD_GSP_INIT
                            && gmc.sequence == init_seq
                        {
                            if gmc.status != 0 {
                                dump_boot_diagnostics(
                                    "GMCAPI_CMD_GSP_INIT failed",
                                    bar0,
                                    &msgq,
                                    [&mut log_init, &mut log_intr, &mut log_rm],
                                    &crashcat_buf,
                                    false,
                                    log_sink,
                                );
                                return Err(GspBootError::RpcFailed {
                                    function: GMCAPI_CMD_GSP_INIT,
                                    status: gmc.status,
                                });
                            }
                            let static_info =
                                GspStaticInfo::decode_nvkv(&resp_slice[..gmc.payload_len as usize]);
                            let mut actual_fb = fb_size;
                            if let Some(info) = static_info {
                                if info.fb_length > 0 {
                                    actual_fb = info.fb_length;
                                }
                                let _ = writeln!(
                                    log_sink,
                                    "[gsp]  GSP_INIT READY fb={} MiB bar1_pde={:#x} bar2_pde={:#x} client={:#x} ({} B NVKV)",
                                    actual_fb >> 20,
                                    info.bar1_pde,
                                    info.bar2_pde,
                                    info.internal_client,
                                    gmc.payload_len
                                );
                            } else {
                                let _ = writeln!(
                                    log_sink,
                                    "[gsp]  GSP_INIT READY ({} bytes NVKV, fb={} MiB)",
                                    gmc.payload_len,
                                    actual_fb >> 20
                                );
                            }
                            return Ok(GspSession {
                                msgq,
                                log_init,
                                log_intr,
                                log_rm,
                                libos_dma: libos_buf.phys(),
                                fb_size_bytes: actual_fb,
                                static_info,
                                fsp_ucode_major: diag.ucode_major,
                                fsp_ucode_minor: diag.ucode_minor,
                                last_async_event: None,
                                async_event_count: 0,
                            });
                        }
                    }
                    RxMessage::Rpc(hdr) => {
                        if hdr.function == rpc_fn::EVENT_GSP_RUN_CPU_SEQUENCER {
                            let mut bus = Bar0SeqBus { bar0 };
                            let out = sequencer::run_cpu_sequencer(
                                &mut bus,
                                &resp_slice[..hdr.payload_len as usize],
                                libos_buf.phys(),
                            )?;
                            let _ = writeln!(
                                log_sink,
                                "[gsp]  sequencer executed {} commands",
                                out.commands_executed
                            );
                        }
                    }
                }
            }
            if (poll_idx & 0xFFF) == 0xFFF && crate::gpu::bar0_bus_lost(bar0) {
                return Err(GspBootError::BusLost);
            }
            core::hint::spin_loop();
        }

        dump_boot_diagnostics(
            "GMCAPI_CMD_GSP_INIT timeout",
            bar0,
            &msgq,
            [&mut log_init, &mut log_intr, &mut log_rm],
            &crashcat_buf,
            false,
            log_sink,
        );
        return Err(GspBootError::InitDoneTimeout);
    }

    // Legacy R580 flow: ring doorbell for pre-enqueued GSP_SET_SYSTEM_INFO + SET_REGISTRY.
    msgq.ring_doorbell(bar0);

    let rpc_payload = rpc_resp_buf.as_mut_slice();
    for step in 0..max_polls {
        if step % 4096 == 0 {
            if step > 0 && crate::gpu::bar0_bus_lost(bar0) {
                return Err(GspBootError::BusLost);
            }
            log_init.drain_to(log_sink);
            log_intr.drain_to(log_sink);
            log_rm.drain_to(log_sink);
        }
        if let Some(hdr) = msgq.try_recv_rpc(bar0, rpc_payload) {
            let _ = writeln!(
                log_sink,
                "[gsp]  rx RPC fn={:#x} seq={} res={:#x} len={}",
                hdr.function, hdr.sequence, hdr.result, hdr.payload_len
            );
            match hdr.function {
                rpc_fn::EVENT_GSP_RUN_CPU_SEQUENCER => {
                    let mut bus = Bar0SeqBus { bar0 };
                    let out = sequencer::run_cpu_sequencer(
                        &mut bus,
                        &rpc_payload[..hdr.payload_len as usize],
                        libos_buf.phys(),
                    )?;
                    let _ = writeln!(
                        log_sink,
                        "[gsp]  sequencer executed {} commands",
                        out.commands_executed
                    );
                }
                rpc_fn::EVENT_GSP_INIT_DONE => {
                    log_init.drain_to(log_sink);
                    log_intr.drain_to(log_sink);
                    log_rm.drain_to(log_sink);
                    let mut session = GspSession {
                        msgq,
                        log_init,
                        log_intr,
                        log_rm,
                        libos_dma: libos_buf.phys(),
                        fb_size_bytes: fb_size,
                        static_info: None,
                        fsp_ucode_major: diag.ucode_major,
                        fsp_ucode_minor: diag.ucode_minor,
                        last_async_event: None,
                        async_event_count: 0,
                    };

                    if let Ok(shdr) = session.call_rpc(
                        bar0,
                        rpc_fn::GET_GSP_STATIC_INFO,
                        &[],
                        rpc_payload,
                        max_polls,
                    ) && let Some(info) =
                        GspStaticInfo::decode(&rpc_payload[..shdr.payload_len as usize])
                    {
                        if info.fb_length > 0 {
                            session.fb_size_bytes = info.fb_length;
                        }
                        let _ = writeln!(
                            log_sink,
                            "[gsp]  STATIC_INFO fb={} MiB bar1_pde={:#x} bar2_pde={:#x} client={:#x}",
                            session.fb_size_bytes >> 20,
                            info.bar1_pde,
                            info.bar2_pde,
                            info.internal_client
                        );
                        session.static_info = Some(info);
                    }
                    let _ = session.call_rpc(
                        bar0,
                        rpc_fn::GSP_INIT_POST_OBJGPU,
                        &[],
                        rpc_payload,
                        max_polls,
                    );
                    let _ = writeln!(
                        log_sink,
                        "[gsp]  INIT_DONE + POST_OBJGPU complete (fb={} MiB)",
                        session.fb_size_bytes >> 20
                    );
                    return Ok(session);
                }
                _ => {}
            }
        }
        core::hint::spin_loop();
    }

    dump_boot_diagnostics(
        "INIT_DONE timeout",
        bar0,
        &msgq,
        [&mut log_init, &mut log_intr, &mut log_rm],
        &crashcat_buf,
        false,
        log_sink,
    );
    Err(GspBootError::InitDoneTimeout)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_crashcat_header_and_rejects_bad_magic() {
        let mut pkt = [0u8; 32];
        pkt[0..4].copy_from_slice(&CRASHCAT_MAGIC.to_le_bytes());
        pkt[4] = 1;
        pkt[5] = CrashCatCause::Watchdog as u8;
        pkt[6] = 2;
        pkt[7] = 5;
        pkt[8..16].copy_from_slice(&0x0040_1234u64.to_le_bytes());
        pkt[16..24].copy_from_slice(&0x8000_0000_0000_0007u64.to_le_bytes());
        pkt[24..32].copy_from_slice(&0xdead_beefu64.to_le_bytes());

        let rep = decode_crashcat_packet(&pkt).unwrap();
        assert_eq!(rep.cause, CrashCatCause::Watchdog);
        assert_eq!(rep.partition_id, 2);
        assert_eq!(rep.task_id, 5);
        assert_eq!(rep.faulting_pc, 0x0040_1234);
        assert_eq!(rep.trap_val, 0xdead_beef);
        assert!(decode_crashcat_packet(&[0u8; 32]).is_none());
    }
}
