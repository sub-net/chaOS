//! NVIDIA Ampere (`GA102`) GSP-RM boot orchestration and public facade.
//!
//! Boot pipeline:
//! 1. Read VBIOS PROM (`0x30_0000`) and parse `FWSEC` (`FALCON_UCODE_DESC_V3`).
//! 2. Compute `Ga102FbLayout`, stage Radix-3 `gsp_ga10x.bin` + RISC-V bootloader +
//!    `.fwsignature_ga10x`, and populate `GspFwWprMeta`.
//! 3. Run `FWSEC-FRTS` (`0x15`) on GSP Falcon (`0x11_0000`) to carve WPR2.
//! 4. Reset GSP into RISC-V BRFETCH mode, write LIBOS init-args DMA address to `MAILBOX0/1`,
//!    and execute SEC2 `booter_load` (`0x84_0000`) with automatic stale-WPR2 (`0x29`) recovery.
//! 5. Run R620 `GMCAPI_CMD_GSP_INIT` or R580 `GSP_SET_SYSTEM_INFO` + CPU sequencer +
//!    `GSP_INIT_DONE` to yield a live [`GspSession`].

use core::fmt::Write;
use core::mem::size_of;
use core::sync::atomic::{Ordering, fence};

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};
use chaos_pci::{Ecam, MmioRegion, PciAddr};

use crate::gpu;
use crate::sequencer::{self, Bar0SeqBus};
use crate::vbios_sec2::{
    self, Ga102FbLayout, NV_PDISP_VGA_WORKSPACE_BASE, Sec2BootError, VBIOS_MAX_BYTES,
};

pub use crate::gsp_abi::{
    GSP_ARGUMENTS_MAGIC, GSP_FW_WPR_META_MAGIC, GSP_FW_WPR_META_REVISION,
    GSP_FW_WPR_META_VERIFIED, GspArgumentsCached, GspBootError, GspFwWprMeta, GspSrInitArguments,
    LIBOS_MEM_KIND_CONTIGUOUS, LIBOS_MEM_KIND_NONE, LIBOS_MEM_KIND_RADIX3, LIBOS_MEM_LOC_SYSMEM,
    LibosMemoryRegionInitArgument, MessageQueueInitArguments, NV_PGC6_BSI_SECURE_SCRATCH_14,
    NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE, NV_PGSP_FALCON_CPUCTL,
    NV_PGSP_FALCON_CPUCTL_ALIAS, NV_PGSP_FALCON_DMACTL, NV_PGSP_FALCON_ENGINE,
    NV_PGSP_FALCON_HWCFG2, NV_PGSP_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_MASK,
    NV_PGSP_FALCON_MAILBOX0, NV_PGSP_FALCON_MAILBOX1, NV_PGSP_FALCON_OS, NV_PGSP_FBIF_CTL,
    NV_PGSP_MSGQ_HEAD_0, NV_PGSP_MSGQ_TAIL_0, NV_PGSP_QUEUE_HEAD_0, NV_PGSP_QUEUE_TAIL_0,
    NV_PRISCV_RISCV_BCR_CTRL, NV_PRISCV_RISCV_BCR_DMACFG, NV_PRISCV_RISCV_BR_RETCODE,
    NV_PRISCV_RISCV_CPUCTL, PaSize,
    RISCV_BCR_CTRL_RISCV_BRFETCH, libos_id8,
};
pub use crate::gsp_session::{GspAsyncEvent, GspSession, decode_async_event};
pub use crate::msgq::{GspLogRing, GspMsgq, LOG_BUF_SIZE, MsgqTxHeader};
pub use crate::rpc::{
    GMCAPI_CMD_EXEC_GENERIC_BOOTLOADER, GMCAPI_CMD_EXEC_HS_BINARY, GMCAPI_CMD_GSP_INIT,
    GMCAPI_CMD_GSP_SUSPEND, GSP_SET_SYSTEM_INFO_BYTES, GmcApiHeader, GspAbiVersion,
    GspMsgQueueElementHeader, GspMsgQueueElementHeader580, GspStaticInfo, GspSystemInfo,
    MCTP_MAGIC, MCTP_MAGIC_SEEN, NV_VGPU_MSG_HEADER_VERSION_3_0, NV_VGPU_MSG_SIGNATURE_VALID,
    RpcMessageHeaderV3, RxGmcApiHeader, RxMessage, RxRpcHeader, encode_packed_registry_dwords,
    rpc_fn,
};

/// RISC-V GSP-RM bootloader ucode (`bootloader_ga102.bin`) + `RM_RISCV_UCODE_DESC` offsets.
#[derive(Clone, Copy)]
pub struct StagedBootloader<'a> {
    pub image: &'a [u8],
    pub code_offset: u64,
    pub data_offset: u64,
    pub manifest_offset: u64,
    pub app_version: u32,
}

/// Locally staged NVIDIA firmware blobs for GA102 (never committed to the repo).
pub struct StagedFirmware<'a> {
    /// `.fwimage` section extracted from `gsp_ga10x.bin`.
    pub gsp_elf_image: &'a [u8],
    /// `.fwsignature_ga10x` section extracted from `gsp_ga10x.bin`.
    pub gsp_signature: &'a [u8],
    /// RISC-V GSP bootloader (`bootloader-580.bin` / `bootloader-620.bin`).
    pub bootloader: StagedBootloader<'a>,
    /// SEC2 HS `booter_load` ucode (`booter_load-580.bin` / `booter_load-620.bin`).
    pub booter_load: &'a [u8],
    /// Optional SEC2 HS `booter_unload` ucode (used to recover from stale WPR2 `0x29` and clean teardown).
    pub booter_unload: Option<&'a [u8]>,
    /// Optional R620 external ucodes container (`ucodes_ga10x.bin`), passed via `bindata_args`.
    pub external_bindata: Option<&'a [u8]>,
    /// Optional pre-read VBIOS ROM image; if `None`, [`boot_gsp_rm`] reads PROM via `NV_PROM_DATA`.
    pub vbios_override: Option<&'a [u8]>,
    pub fb_size_bytes: u64,
    pub sys_info: GspSystemInfo,
    pub abi: GspAbiVersion,
    /// Major version of the staged GSP-RM ELF (`615` for `615.78.08`); `0` when unknown.
    /// Selects the `GSP_ARGUMENTS_CACHED` wire size via [`GspArgumentsCached::wire_size`].
    pub fw_version_major: u16,
    /// `.fwversion` string of the staged GSP-RM ELF (e.g. `"615.78.08"`), sent to GSP-RM as
    /// `NVGMC_SI_KERNEL_DRIVER_VERSION_STRING` so the reported driver version matches the firmware.
    pub fw_version: &'a str,
}

pub use chaos_drv_nvgsp::gsp_diag::{
    CRASHCAT_MAGIC, CrashCatCause, CrashCatReport, decode_crashcat_packet,
};
use chaos_drv_nvgsp::gsp_diag::dump_boot_diagnostics;
use crate::gsp_session::handle_ga102_gmcapi;
use crate::rpc::PCI_CONFIG_MIRROR_GA102;
use crate::sequencer::GspChipProfile;

/// Execute the complete GA102 VBIOS FWSEC-FRTS -> SEC2 `booter_load` -> GSP-RM bring-up sequence.
#[allow(clippy::too_many_arguments)]
pub fn boot_gsp_rm(
    ecam: &Ecam,
    pci_addr: PciAddr,
    bar0: &MmioRegion,
    dma: &mut DmaAllocator,
    fw: &StagedFirmware<'_>,
    log_sink: &mut impl Write,
    max_polls: u32,
) -> Result<GspSession, GspBootError> {
    // 1. Program GA102 NISO sysmem flush page (`0x10_0C10` / `0x10_0C40`).
    let flush_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    gpu::program_niso_sysmem_flush_page(bar0, flush_buf.phys());

    // 2. Read VBIOS PROM (or use caller-provided override) and parse FWSEC V3.
    let vbios_dma: Option<DmaBuf> = if fw.vbios_override.is_none() {
        let mut buf = dma.alloc_zeroed(VBIOS_MAX_BYTES, PAGE_SIZE)?;
        vbios_sec2::read_vbios_prom(ecam, pci_addr, bar0, buf.as_mut_slice());
        Some(buf)
    } else {
        None
    };
    let rom_slice: &[u8] = fw
        .vbios_override
        .unwrap_or_else(|| vbios_dma.as_ref().unwrap().as_slice());
    let fwsec_loc = vbios_sec2::find_fwsec_v3(rom_slice)?;
    let fwsec = vbios_sec2::parse_fwsec_v3(rom_slice, &fwsec_loc)?;
    let booter_load = vbios_sec2::parse_booter(fw.booter_load)?;
    let booter_unload = match fw.booter_unload {
        Some(blob) => Some((blob, vbios_sec2::parse_booter(blob)?)),
        None => None,
    };

    // 3. Compute GA102 VRAM + WPR2 layout from live usable VRAM register (`NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`).
    let fb_size = gpu::read_usable_vram_bytes(bar0).unwrap_or(fw.fb_size_bytes);
    let usable_fb_mb = (fb_size >> 20) as u32;
    let vga_reg = bar0.read32(NV_PDISP_VGA_WORKSPACE_BASE);
    let mut layout = Ga102FbLayout::compute(usable_fb_mb, vga_reg)?;
    layout.place_wpr2(fw.bootloader.image.len() as u64, fw.gsp_elf_image.len() as u64)?;
    let _ = writeln!(
        log_sink,
        "[ga102] layout fb={} MiB frts={:#x} wpr2={:#x}..{:#x} heap={} MiB",
        usable_fb_mb,
        layout.frts_addr,
        layout.wpr2_addr,
        layout.wpr2_end(),
        layout.heap_size >> 20
    );

    // 4. Allocate LIBOS log rings, MSGQ, RM init arguments, and LIBOS init argument table.
    let mut log_init = GspLogRing::alloc_for_abi("LOGINIT", LOG_BUF_SIZE, fw.abi, dma)?;
    let mut log_intr = GspLogRing::alloc_for_abi("LOGINTR", LOG_BUF_SIZE, fw.abi, dma)?;
    let mut log_rm = GspLogRing::alloc_for_abi("LOGRM", LOG_BUF_SIZE, fw.abi, dma)?;
    let (mut msgq, msgq_init_args) = GspMsgq::alloc(dma, fw.abi)?;

    // Enable PCIe Relaxed Ordering for faster host <-> VRAM CE DMA transfers (matches `nvdriver`
    // `PCIE_RELAXED_ORDERING_REGISTRY`, `nv-reg.h:700-716`).
    let default_reg: [(&str, u32); 2] = [
        ("EnablePCIERelaxedOrderingMode", 1),
        ("RmSetPCIERelaxedOrdering", 1),
    ];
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
        msgq.init_tx_doorbell(bar0);
    }

    let rm_state_monitor_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let crashcat_buf = dma.alloc_zeroed(64 * 1024, PAGE_SIZE)?;

    let mut gsp_args_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let gsp_args = unsafe { gsp_args_buf.as_mut::<GspArgumentsCached>() }.unwrap();
    gsp_args.magic = GSP_ARGUMENTS_MAGIC;
    gsp_args.size = GspArgumentsCached::wire_size(fw.fw_version_major);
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
    }

    let libos_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let entries = unsafe {
        core::slice::from_raw_parts_mut(
            libos_buf.ptr() as *mut LibosMemoryRegionInitArgument,
            PAGE_SIZE / size_of::<LibosMemoryRegionInitArgument>(),
        )
    };
    let log_region = |id8_tag: &[u8], pa: u64, size: u64| LibosMemoryRegionInitArgument {
        id8: libos_id8(id8_tag),
        pa,
        size,
        kind: LIBOS_MEM_KIND_CONTIGUOUS,
        loc: LIBOS_MEM_LOC_SYSMEM,
        _pad: [0; 6],
    };
    // R620 / LibOS-3 (`LOGS_GMC`): 8 log regions, RMARGS at index 8, OOMRPT (16 KiB) at index 9.
    // R580: 3 log regions, RMARGS at index 3.
    let mut extra_logs: Option<[GspLogRing; 5]> = None;
    if fw.abi == GspAbiVersion::R620 {
        let log_mnoc = GspLogRing::alloc_for_abi("LOGMNOC", LOG_BUF_SIZE, fw.abi, dma)?;
        let log_dbg = GspLogRing::alloc_for_abi("LOGDBG", LOG_BUF_SIZE, fw.abi, dma)?;
        let log_root = GspLogRing::alloc_for_abi("LOGROOT", PAGE_SIZE, fw.abi, dma)?;
        let log_rmon = GspLogRing::alloc_for_abi("LOGRMON", PAGE_SIZE, fw.abi, dma)?;
        let log_krnl = GspLogRing::alloc_for_abi("LOGKRNL", LOG_BUF_SIZE, fw.abi, dma)?;
        let oom_buf = dma.alloc_zeroed(16 * 1024, PAGE_SIZE)?;
        entries[0] = log_region(b"LOGINIT", log_init.buf.phys(), log_init.buf.len() as u64);
        entries[1] = log_region(b"LOGINTR", log_intr.buf.phys(), log_intr.buf.len() as u64);
        entries[2] = log_region(b"LOGRM", log_rm.buf.phys(), log_rm.buf.len() as u64);
        entries[3] = log_region(b"LOGMNOC", log_mnoc.buf.phys(), log_mnoc.buf.len() as u64);
        entries[4] = log_region(b"LOGDBG", log_dbg.buf.phys(), log_dbg.buf.len() as u64);
        entries[5] = log_region(b"LOGROOT", log_root.buf.phys(), log_root.buf.len() as u64);
        entries[6] = log_region(b"LOGRMON", log_rmon.buf.phys(), log_rmon.buf.len() as u64);
        entries[7] = log_region(b"LOGKRNL", log_krnl.buf.phys(), log_krnl.buf.len() as u64);
        entries[8] = log_region(b"RMARGS", gsp_args_buf.phys(), gsp_args_buf.len() as u64);
        entries[9] = log_region(b"OOMRPT", oom_buf.phys(), oom_buf.len() as u64);
        extra_logs = Some([log_mnoc, log_dbg, log_root, log_rmon, log_krnl]);
    } else {
        entries[0] = log_region(b"LOGINIT", log_init.buf.phys(), log_init.buf.len() as u64);
        entries[1] = log_region(b"LOGINTR", log_intr.buf.phys(), log_intr.buf.len() as u64);
        entries[2] = log_region(b"LOGRM", log_rm.buf.phys(), log_rm.buf.len() as u64);
        entries[3] = log_region(b"RMARGS", gsp_args_buf.phys(), gsp_args_buf.len() as u64);
    }

    // 5. Stage Radix-3 GSP ELF, RISC-V bootloader, 256B-aligned signature, and 256-byte `GspFwWprMeta`.
    let elf_buf = dma.alloc_copy(fw.gsp_elf_image, PAGE_SIZE)?;
    let sig_len_aligned = (fw.gsp_signature.len() + 255) & !255;
    let mut sig_buf = dma.alloc_zeroed(sig_len_aligned.max(256), PAGE_SIZE)?;
    sig_buf.as_mut_slice()[..fw.gsp_signature.len()].copy_from_slice(fw.gsp_signature);
    let boot_buf = dma.alloc_copy(fw.bootloader.image, PAGE_SIZE)?;
    let radix3_root = dma.build_radix3(elf_buf.phys(), elf_buf.len())?;

    let mut wpr_meta_buf = dma.alloc_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    let mut raw_meta = [0u8; 256];
    layout.fill_wpr_meta(
        &mut raw_meta,
        radix3_root,
        boot_buf.phys(),
        boot_buf.len() as u64,
        fw.bootloader.code_offset,
        sig_buf.phys(),
        sig_buf.len() as u64,
    )?;
    wpr_meta_buf.as_mut_slice()[..256].copy_from_slice(&raw_meta);
    let wpr = unsafe { wpr_meta_buf.as_mut::<GspFwWprMeta>() }.unwrap();
    wpr.bootloader_data_offset = fw.bootloader.data_offset;
    wpr.bootloader_manifest_offset = fw.bootloader.manifest_offset;
    // Leave CrashCat (`0xE0..0xEB`, union with elfCode/Data offsets) zeroed on GA102 to match
    // `nvdriver`'s proven RTX 3090 620.85.02 WPR2 metadata layout.
    fence(Ordering::Release);
    let _ = writeln!(
        log_sink,
        "[gsp]  dma wpr_meta={:#x} libos={:#x} rmargs={:#x} shm={:#x} radix3={:#x} sig={:#x}({}->{}) elf_sz={:#x}",
        wpr_meta_buf.phys(),
        libos_buf.phys(),
        gsp_args_buf.phys(),
        msgq.shared_buf.phys(),
        radix3_root,
        sig_buf.phys(),
        fw.gsp_signature.len(),
        sig_buf.len(),
        elf_buf.len(),
    );

    // 6. Run FWSEC-FRTS on GSP Falcon (tolerate already-active WPR2 by attempting SEC2 recovery).
    {
        let fuse_reg = fwsec.ucode.fuse_register().unwrap_or(0);
        let fuse = if fuse_reg != 0 {
            bar0.read32(fuse_reg)
        } else {
            0
        };
        let _ = writeln!(
            log_sink,
            "[ga102] fwsec engine_id={:#x} ucode_id={} sig_count={} sig_vers={:#x} fuse_reg={:x} fuse={:#x} sig_idx={:?}",
            fwsec.ucode.engine_id,
            fwsec.ucode.ucode_id,
            fwsec.ucode.sig_count,
            fwsec.ucode.fuse_ver,
            fuse_reg,
            fuse,
            fwsec.ucode.select_signature(fuse),
        );
    }
    match vbios_sec2::run_fwsec_frts(bar0, dma, rom_slice, &fwsec, &layout) {
        Ok(()) => {
            let _ = writeln!(log_sink, "[ga102] FWSEC-FRTS carved WPR2 at {:#x}", layout.frts_addr);
        }
        Err(Sec2BootError::Wpr2AlreadyActive) => {
            if let Some((ul_blob, ref ul_parsed)) = booter_unload {
                let _ = writeln!(log_sink, "[ga102] stale WPR2 detected; running FWSEC-SB + booter_unload");
                vbios_sec2::teardown_wpr2_clean(
                    bar0,
                    dma,
                    rom_slice,
                    &fwsec,
                    ul_blob,
                    ul_parsed,
                    wpr_meta_buf.phys(),
                )?;
                vbios_sec2::run_fwsec_frts(bar0, dma, rom_slice, &fwsec, &layout)?;
            } else {
                return Err(GspBootError::Sec2(Sec2BootError::Wpr2AlreadyActive));
            }
        }
        Err(e) => return Err(GspBootError::Sec2(e)),
    }

    // 7. Reset GSP into RISC-V BRFETCH, program LIBOS boot-args mailboxes, and execute SEC2 `booter_load`.
    let mut seq_bus = Bar0SeqBus { bar0 };
    sequencer::reset_into_riscv_ga102(&mut seq_bus)?;
    bar0.write32(NV_PGSP_FALCON_MAILBOX0, libos_buf.phys() as u32);
    bar0.write32(NV_PGSP_FALCON_MAILBOX1, (libos_buf.phys() >> 32) as u32);

    match vbios_sec2::run_sec2_booter(bar0, dma, fw.booter_load, &booter_load, wpr_meta_buf.phys()) {
        Ok(()) => {}
        Err(Sec2BootError::BooterFailed { mbox0: 0x29, .. }) => {
            // `0x29` = WPR2_ALREADY_EXISTS: clean teardown + retry FRTS + booter_load once.
            if let Some((ul_blob, ref ul_parsed)) = booter_unload {
                let _ = writeln!(log_sink, "[ga102] booter_load mbox0=0x29; tearing down WPR2 and retrying");
                vbios_sec2::teardown_wpr2_clean(
                    bar0,
                    dma,
                    rom_slice,
                    &fwsec,
                    ul_blob,
                    ul_parsed,
                    wpr_meta_buf.phys(),
                )?;
                vbios_sec2::run_fwsec_frts(bar0, dma, rom_slice, &fwsec, &layout)?;
                let mut seq_bus2 = Bar0SeqBus { bar0 };
                sequencer::reset_into_riscv_ga102(&mut seq_bus2)?;
                bar0.write32(NV_PGSP_FALCON_MAILBOX0, libos_buf.phys() as u32);
                bar0.write32(NV_PGSP_FALCON_MAILBOX1, (libos_buf.phys() >> 32) as u32);
                vbios_sec2::run_sec2_booter(bar0, dma, fw.booter_load, &booter_load, wpr_meta_buf.phys())?;
            } else {
                return Err(GspBootError::Sec2(Sec2BootError::BooterFailed {
                    mbox0: 0x29,
                    mbox1: 0,
                }));
            }
        }
        Err(e) => return Err(GspBootError::Sec2(e)),
    }

    // Write `NV_PGSP_FALCON_OS = 0` matching proven GA102 620.85.02 boot (`nvdriver`).
    let _ = fw.bootloader.app_version;
    bar0.write32(NV_PGSP_FALCON_OS, 0);
    let cpuctl_post = bar0.read32(NV_PRISCV_RISCV_CPUCTL);
    let br_post = bar0.read32(NV_PRISCV_RISCV_BR_RETCODE);
    let wpr2_lo_post = ((bar0.read32(gpu::NV_PFB_PRI_MMU_WPR2_ADDR_LO) >> 4) as u64) << 12;
    let wpr2_hi_post = ((bar0.read32(gpu::NV_PFB_PRI_MMU_WPR2_ADDR_HI) >> 4) as u64) << 12;
    let hwcfg2_post = bar0.read32(NV_PGSP_FALCON_HWCFG2);
    let mb0_post = bar0.read32(NV_PGSP_FALCON_MAILBOX0);
    let mb1_post = bar0.read32(NV_PGSP_FALCON_MAILBOX1);
    let fmccode_lo = bar0.read32(0x0011_1678);
    let pkcparam_lo = bar0.read32(0x0011_1670);
    let _ = writeln!(
        log_sink,
        "[gsp]  post-booter_load CPUCTL={:#010x} BR_RETCODE={:#010x} WPR2={:#x}..{:#x} HWCFG2={:#010x} MB0={:#x} MB1={:#x} FMCCODE={:#x} PKCPARAM={:#x}",
        cpuctl_post,
        br_post,
        wpr2_lo_post,
        wpr2_hi_post,
        hwcfg2_post,
        mb0_post,
        mb1_post,
        fmccode_lo,
        pkcparam_lo,
    );

    // 8. Complete GSP-RM initialization handshake (R620 GMCAPI or R580 legacy RPC).
    let mut rpc_resp_buf = dma.alloc_zeroed(48 * 1024, PAGE_SIZE)?;

    if fw.abi == GspAbiVersion::R620 {
        let mut linked = false;
        for poll_idx in 0..max_polls {
            if msgq.try_link_status_queue(bar0) {
                linked = true;
                break;
            }
            if (poll_idx & 0xFFF) == 0xFFF && gpu::bar0_bus_lost(bar0) {
                return Err(GspBootError::BusLost);
            }
            core::hint::spin_loop();
        }
        if !linked {
            let gsp_rv = 0x0011_1000usize;
            let wpr2_lo_now = ((bar0.read32(gpu::NV_PFB_PRI_MMU_WPR2_ADDR_LO) >> 4) as u64) << 12;
            let wpr2_hi_now = ((bar0.read32(gpu::NV_PFB_PRI_MMU_WPR2_ADDR_HI) >> 4) as u64) << 12;
            let _ = writeln!(
                log_sink,
                "[gsp]  riscv diag CPUCTL={:#x} HALT={} HWCFG2={:#x} SCTL={:#x} DBG={:#x} EXCI={:#x} DMACFG={:#x} WPR2={:#x}..{:#x} RPC={:#x} PRIV_ERR={:#x} HUB_ERR={:#x} TRACEPC={:#x} BCR={:#x}",
                bar0.read32(gsp_rv + 0x388),
                (bar0.read32(gsp_rv + 0x388) >> 4) & 1,
                bar0.read32(NV_PGSP_FALCON_HWCFG2),
                bar0.read32(0x0011_0240),
                bar0.read32(0x0011_00F0),
                bar0.read32(0x0011_00D0),
                bar0.read32(NV_PRISCV_RISCV_BCR_DMACFG),
                wpr2_lo_now,
                wpr2_hi_now,
                bar0.read32(gsp_rv + 0x3EC),
                bar0.read32(gsp_rv + 0x500),
                bar0.read32(gsp_rv + 0x510),
                bar0.read32(gsp_rv + 0x40C),
                bar0.read32(gsp_rv + 0x668),
            );
            if let Some(ref mut extras) = extra_logs {
                for l in extras.iter_mut() {
                    l.drain_to(log_sink);
                }
            }
            dump_boot_diagnostics(
                "StatusQueueInit timeout",
                bar0,
                &msgq,
                [&mut log_init, &mut log_intr, &mut log_rm],
                &crashcat_buf,
                true,
                true,
                log_sink,
            );
            return Err(GspBootError::InitDoneTimeout);
        }

        let mut kv_req = [0u8; 4096];
        let kv_len = fw
            .sys_info
            .encode_nvkv_for_chip(
                PCI_CONFIG_MIRROR_GA102,
                fw.fw_version_major,
                fw.fw_version.as_bytes(),
                &default_reg,
                &mut kv_req,
            )
            .ok_or(GspBootError::PayloadTooLarge)?;
        let init_seq = msgq.send_gmcapi(
            bar0,
            GMCAPI_CMD_GSP_INIT,
            &kv_req[..kv_len],
            rpc_resp_buf.len() as u32,
        )?;
        let _ = writeln!(
            log_sink,
            "[gsp]  sent GMCAPI_CMD_GSP_INIT seq={} drv_ver={} ({} B NVKV)",
            init_seq,
            fw.fw_version,
            kv_len
        );

        let resp_slice = rpc_resp_buf.as_mut_slice();
        // `try_recv_msg` performs a BAR0 MMIO read per poll (~0.8 us on Xeon), so cap the
        // MMIO poll window to ~20 s (`25M` iterations) and reset on any handled boot event.
        let mmio_budget = max_polls.min(25_000_000);
        let mut poll_idx = 0u32;
        while poll_idx < mmio_budget {
            poll_idx += 1;
            if let Some(msg) = msgq.try_recv_msg(bar0, resp_slice) {
                match msg {
                    RxMessage::GmcApi(gmc) => {
                        if !gmc.is_response && gmc.command == GMCAPI_CMD_EXEC_HS_BINARY {
                            let Some(hs) = vbios_sec2::HsBinaryParams::decode(
                                &resp_slice[..gmc.payload_len as usize],
                            ) else {
                                let _ = writeln!(
                                    log_sink,
                                    "[gsp]  EXEC_HS_BINARY payload too short ({} B)",
                                    gmc.payload_len
                                );
                                return Err(GspBootError::PayloadTooLarge);
                            };
                            let _ = writeln!(
                                log_sink,
                                "[gsp]  EXEC_HS_BINARY imem={:#x}+{:#x} dmem={:#x}+{:#x} eng={:#x} uid={}",
                                hs.imem_phys_addr,
                                hs.ucode_imem_size,
                                hs.dmem_phys_addr,
                                hs.ucode_dmem_size,
                                hs.engine_id_mask,
                                hs.ucode_id,
                            );
                            vbios_sec2::exec_hs_binary_ga102(bar0, &hs, libos_buf.phys())?;
                            let _ = writeln!(
                                log_sink,
                                "[gsp]  EXEC_HS_BINARY done, GSP resumed (MB0={:#x} CPUCTL={:#x})",
                                bar0.read32(NV_PGSP_FALCON_MAILBOX0),
                                bar0.read32(NV_PRISCV_RISCV_CPUCTL),
                            );
                            poll_idx = 0;
                            continue;
                        }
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
                                    true,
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
                            if let Some(info) = static_info
                                && info.fb_length > 0
                            {
                                actual_fb = info.fb_length;
                            }
                            let _ = writeln!(
                                log_sink,
                                "[gsp]  GSP_INIT response seq={} len={} static_info={}",
                                gmc.sequence,
                                gmc.payload_len,
                                static_info.is_some()
                            );
                            let _ = writeln!(
                                log_sink,
                                "[gsp]  GSP_INIT READY (R620, fb={} MiB)",
                                actual_fb >> 20
                            );
                            return Ok(GspSession(chaos_drv_nvgsp::gsp_session::GspSession {
                                msgq,
                                log_init,
                                log_intr,
                                log_rm,
                                libos_dma: libos_buf.phys(),
                                wpr_meta_dma: wpr_meta_buf.phys(),
                                fb_size_bytes: actual_fb,
                                static_info,
                                fsp_ucode_major: 0,
                                fsp_ucode_minor: 0,
                                last_async_event: None,
                                async_event_count: 0,
                                chip: GspChipProfile::Ga102,
                                fw_version_major: fw.fw_version_major,
                                gmcapi_handler: Some(handle_ga102_gmcapi),
                            }));
                        }
                        let _ = writeln!(
                            log_sink,
                            "[gsp]  rx gmcapi cmd={:#x} resp={} seq={} status={:#x} len={}",
                            gmc.command, gmc.is_response, gmc.sequence, gmc.status, gmc.payload_len
                        );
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
                            poll_idx = 0;
                        } else {
                            let _ = writeln!(
                                log_sink,
                                "[gsp]  rx rpc event fn={:#x} seq={} len={}",
                                hdr.function, hdr.sequence, hdr.payload_len
                            );
                        }
                    }
                }
            }
            if (poll_idx & 0xFFF) == 0xFFF && gpu::bar0_bus_lost(bar0) {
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
            true,
            log_sink,
        );
        return Err(GspBootError::InitDoneTimeout);
    }

    // Legacy R580 flow.
    msgq.ring_doorbell(bar0);
    let rpc_payload = rpc_resp_buf.as_mut_slice();
    for step in 0..max_polls {
        if step % 4096 == 0 {
            if step > 0 && gpu::bar0_bus_lost(bar0) {
                return Err(GspBootError::BusLost);
            }
            log_init.drain_to(log_sink);
            log_intr.drain_to(log_sink);
            log_rm.drain_to(log_sink);
        }
        if let Some(hdr) = msgq.try_recv_rpc(bar0, rpc_payload) {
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
                    let mut session = GspSession(chaos_drv_nvgsp::gsp_session::GspSession {
                        msgq,
                        log_init,
                        log_intr,
                        log_rm,
                        libos_dma: libos_buf.phys(),
                        wpr_meta_dma: wpr_meta_buf.phys(),
                        fb_size_bytes: fb_size,
                        static_info: None,
                        fsp_ucode_major: 0,
                        fsp_ucode_minor: 0,
                        last_async_event: None,
                        async_event_count: 0,
                        chip: GspChipProfile::Ga102,
                        fw_version_major: fw.fw_version_major,
                        gmcapi_handler: Some(handle_ga102_gmcapi),
                    });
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
                        "[gsp]  INIT_DONE + POST_OBJGPU complete (R580, fb={} MiB)",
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
        true,
        log_sink,
    );
    Err(GspBootError::InitDoneTimeout)
}
