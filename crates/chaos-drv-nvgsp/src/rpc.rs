//! Shared NVIDIA GSP-RM vGPU RPC v3.0 wire headers, function/event discriminants,
//! `GSP_SET_SYSTEM_INFO`, `PACKED_REGISTRY_TABLE`, `NVKV`, and `GET_GSP_STATIC_INFO`.
//!
//! Wire layouts match MIT-licensed `nvdriver` (Copyright (c) 2026 QuixiAI / Eric Hartford)
//! and NVIDIA's MIT-licensed `open-gpu-kernel-modules` headers (`rpc_headers.h`, `rpc_global_enums.h`).

use core::mem::size_of;

pub const MCTP_MAGIC: u32 = 0x4D43_5450; // "MCTP"
pub const MCTP_MAGIC_SEEN: u32 = 0x5345_454E; // "SEEN"
pub const NV_VGPU_MSG_SIGNATURE_VALID: u32 = 0x4350_5256; // "VRPC"
pub const NV_VGPU_MSG_HEADER_VERSION_3_0: u32 = 0x0300_0000;

/// PCI config space PRI mirror base on Turing/Ampere/Ada (`kbifGetPciConfigSpacePriMirror_TU102`).
pub const PCI_CONFIG_MIRROR_GA102: u32 = 0x0008_8000;
/// PCI config space PRI mirror base on Hopper/Blackwell (`kbifGetPciConfigSpacePriMirror_GH100`).
pub const PCI_CONFIG_MIRROR_GB202: u32 = 0x0009_2000;

/// GSP-RM vGPU RPC function and event IDs (`rpc_global_enums.h`).
pub mod rpc_fn {
    pub const ALLOC_ROOT: u32 = 0x02;
    pub const ALLOC_DEVICE: u32 = 0x03;
    pub const ALLOC_MEMORY: u32 = 0x04;
    pub const FREE: u32 = 0x0A;
    pub const MAP_MEMORY_DMA: u32 = 0x0E;
    pub const DUP_OBJECT: u32 = 0x15;
    pub const UNLOADING_GUEST_DRIVER: u32 = 0x2F;
    pub const GET_GSP_STATIC_INFO: u32 = 0x41;
    pub const UPDATE_BAR_PDE: u32 = 0x46;
    pub const CONTINUATION_RECORD: u32 = 0x47;
    pub const GSP_SET_SYSTEM_INFO: u32 = 0x48;
    pub const SET_REGISTRY: u32 = 0x49;
    pub const GSP_INIT_POST_OBJGPU: u32 = 0x4A;
    pub const GSP_RM_CONTROL: u32 = 0x4C;
    pub const GSP_RM_ALLOC: u32 = 0x67;

    // Async events from GSP-RM:
    pub const EVENT_GSP_INIT_DONE: u32 = 0x1001;
    pub const EVENT_GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
    pub const EVENT_POST_EVENT: u32 = 0x1003;
    pub const EVENT_RC_TRIGGERED: u32 = 0x1004;
    pub const EVENT_MMU_FAULT_QUEUED: u32 = 0x1005;
    pub const EVENT_OS_ERROR_LOG: u32 = 0x1006;
    pub const EVENT_UCODE_LIBOS_PRINT: u32 = 0x100C;
    pub const EVENT_GSP_LOCKDOWN_NOTICE: u32 = 0x101C;
    pub const EVENT_GSP_POST_NOCAT_RECORD: u32 = 0x1020;
    pub const EVENT_BIND_BAR2: u32 = 0x1024;
    pub const EVENT_FORCED_DRIVER_SHUTDOWN: u32 = 0x1025;
}

/// GSP-RM MSGQ framing ABI version (`R620` = 620.70.06+ MCTP+NVDM, `R580` = 580.x legacy).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GspAbiVersion {
    /// R620+ (`620.70.06`): 24-byte plaintext MCTP+NVDM element header.
    #[default]
    R620,
    /// R580 (`580.178.04` / `580.196.07`): 48-byte element header with XOR-fold checksum.
    R580,
}

/// Plaintext R620 `GSP_MSG_QUEUE_ELEMENT` header (`message_queue_priv.h`, 24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspMsgQueueElementHeader {
    pub mctp_magic: u32,
    pub mctp_payload_size: u32,
    pub mctp_header: u32,
    pub nvdm_header: u32,
    pub nvdm_payload_size: u32,
    pub reserved: u32,
}

/// Legacy R580 `GSP_MSG_QUEUE_ELEMENT` header (48 bytes with XOR-fold checksum).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GspMsgQueueElementHeader580 {
    pub auth_tag: [u8; 16],
    pub aad: [u8; 16],
    pub checksum: u32,
    pub seq_num: u32,
    pub elem_count: u32,
    pub reserved: u32,
}

/// Exact 32-byte `rpc_message_header_v` (`rpc_headers.h` / `nvdriver` `RpcHeader`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RpcMessageHeaderV3 {
    pub header_version: u32,
    pub signature: u32,
    pub length: u32,
    pub function: u32,
    pub rpc_result: u32,
    pub rpc_result_private: u32,
    pub sequence: u32,
    pub cpu_rm_gfid: u32,
}

/// R620 `GMCAPI_HEADER` (`gmcapi_base.h`, 40 bytes) sent under `NVDM_TYPE_GMCAPI` (`0x26`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GmcApiHeader {
    pub command: u32,
    pub size: u32,
    pub sequence: u64,
    pub status_or_max_resp: u32,
    pub reserved: [u32; 5],
}

pub const GMCAPI_CMD_GSP_INIT: u32 = 0x0001_0001;
pub const GMCAPI_CMD_EXEC_GENERIC_BOOTLOADER: u32 = 0x0001_0002;
pub const GMCAPI_CMD_EXEC_HS_BINARY: u32 = 0x0001_0003;
pub const GMCAPI_CMD_GSP_SUSPEND: u32 = 0x0001_0004;
pub const GMCAPI_HEADER_CMD_MASK: u32 = 0x00FF_FFFF;
pub const GMCAPI_HEADER_FLAG_RESPONSE: u32 = 0x0100_0000;

/// Decoded incoming GSP-RM RPC message from the MSGQ status ring.
#[derive(Debug, Clone, Copy)]
pub struct RxRpcHeader {
    pub nvdm_type: u8,
    pub function: u32,
    pub sequence: u32,
    pub result: u32,
    pub payload_len: u32,
}

/// Decoded incoming R620 GMCAPI message from the MSGQ status ring.
#[derive(Debug, Clone, Copy)]
pub struct RxGmcApiHeader {
    pub command: u32,
    pub is_response: bool,
    pub sequence: u64,
    pub status: u32,
    pub payload_len: u32,
}

/// Unified decoded status-queue message (`NVDM_TYPE_RM_RPC` vs `NVDM_TYPE_GMCAPI`).
#[derive(Debug, Clone, Copy)]
pub enum RxMessage {
    Rpc(RxRpcHeader),
    GmcApi(RxGmcApiHeader),
}

const _: () = {
    assert!(size_of::<GspMsgQueueElementHeader>() == 24);
    assert!(size_of::<GspMsgQueueElementHeader580>() == 48);
    assert!(size_of::<RpcMessageHeaderV3>() == 32);
    assert!(size_of::<GmcApiHeader>() == 40);
};

/// `GSP_SET_SYSTEM_INFO` (`0x48`) wire size (`0x3a8` = 936 bytes).
pub const GSP_SET_SYSTEM_INFO_BYTES: usize = 0x3A8;

/// `HYPERVISOR_TYPE` enum values from OpenRM `nv-hypervisor.h` (`nvdriver` `860fe117`).
pub const HYPERVISOR_XEN: u32 = 0;
pub const HYPERVISOR_VMWARE: u32 = 1;
pub const HYPERVISOR_HYPERV: u32 = 2;
pub const HYPERVISOR_KVM: u32 = 3;
pub const HYPERVISOR_UNKNOWN: u32 = 4;

/// `OOR_ARCH` enum (`g_gpu_nvoc.h`): `0` = x86_64, `3` = aarch64, `4` = none.
pub const OOR_ARCH_X86_64: u8 = 0;

/// PCI host-bridge / chipset `BUSINFO` (`g_chipset_nvoc.h`, 10 bytes packed on R580).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PciBusInfo {
    pub device_id: u16,
    pub vendor_id: u16,
    pub subdevice_id: u16,
    pub subvendor_id: u16,
    pub revision_id: u8,
}

impl PciBusInfo {
    #[inline]
    fn write_r580(&self, out: &mut [u8], off: usize) {
        out[off..off + 2].copy_from_slice(&self.device_id.to_le_bytes());
        out[off + 2..off + 4].copy_from_slice(&self.vendor_id.to_le_bytes());
        out[off + 4..off + 6].copy_from_slice(&self.subdevice_id.to_le_bytes());
        out[off + 6..off + 8].copy_from_slice(&self.subvendor_id.to_le_bytes());
        out[off + 8] = self.revision_id;
    }

    #[inline]
    const fn pack_nvkv_u64(&self) -> u64 {
        (self.device_id as u64)
            | ((self.vendor_id as u64) << 16)
            | ((self.subdevice_id as u64) << 32)
            | ((self.subvendor_id as u64) << 48)
    }
}

/// System/PCI handoff payload sent via `GSP_SET_SYSTEM_INFO` (`0x48`) or R620 `NVKV`.
#[derive(Debug, Clone, Copy)]
pub struct GspSystemInfo {
    pub gpu_phys_addr: u64,
    pub gpu_phys_fb_addr: u64,
    pub gpu_phys_inst_addr: u64,
    pub gpu_phys_io_addr: u64,
    pub nv_domain_bus_device_func: u64,
    pub pcie_config_bdf: u64,
    pub os_tick_freq: u64,
    pub max_user_va: u64,
    pub pci_vendor_device_id: u32,
    pub pci_sub_id: u32,
    pub pci_rev_id: u32,
    pub oor_arch: u8,
    pub behind_bridge: bool,
    pub flr_supported: bool,
    pub bar0_64b: bool,
    pub upstream_l0s_unsupported: bool,
    pub upstream_l1_unsupported: bool,
    pub upstream_address_valid: bool,
    pub fhb_bus_info: PciBusInfo,
    pub chipset_id_info: PciBusInfo,
    pub hypervisor_type: u32,
    pub is_passthru: bool,
    pub chip_flags: u32,
    pub pci_domain: u16,
    pub link_cap: u32,
    pub host_page_size: u64,
    pub gsp_log_timestamp_freq: u64,
    pub os_wall_clock_ns: u64,
}

impl Default for GspSystemInfo {
    fn default() -> Self {
        Self {
            gpu_phys_addr: 0,
            gpu_phys_fb_addr: 0,
            gpu_phys_inst_addr: 0,
            gpu_phys_io_addr: 0,
            nv_domain_bus_device_func: 0,
            pcie_config_bdf: 0,
            os_tick_freq: 1_000_000_000,
            max_user_va: 1u64 << 56,
            pci_vendor_device_id: 0,
            pci_sub_id: 0,
            pci_rev_id: 0xA1,
            oor_arch: OOR_ARCH_X86_64,
            behind_bridge: false,
            flr_supported: true,
            bar0_64b: true,
            upstream_l0s_unsupported: false,
            upstream_l1_unsupported: false,
            upstream_address_valid: false,
            fhb_bus_info: PciBusInfo::default(),
            chipset_id_info: PciBusInfo::default(),
            hypervisor_type: HYPERVISOR_UNKNOWN,
            is_passthru: false,
            chip_flags: 0,
            pci_domain: 0,
            link_cap: 0,
            host_page_size: 4096,
            gsp_log_timestamp_freq: 1_000_000_000,
            os_wall_clock_ns: 0,
        }
    }
}

impl GspSystemInfo {
    /// Construct from probed PCIe BARs and BDF (`vendor_id | (device_id << 16)`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_pci(
        bar0_phys: u64,
        bar1_phys: u64,
        bus: u8,
        dev: u8,
        func: u8,
        vendor_id: u16,
        device_id: u16,
        is_passthru: bool,
    ) -> Self {
        let bdf = ((bus as u64) << 8) | (((dev as u64) & 0x1F) << 3) | ((func as u64) & 0x7);
        Self {
            gpu_phys_addr: bar0_phys,
            gpu_phys_fb_addr: bar1_phys,
            nv_domain_bus_device_func: bdf,
            pcie_config_bdf: bdf,
            pci_vendor_device_id: (vendor_id as u32) | ((device_id as u32) << 16),
            behind_bridge: bus != 0,
            hypervisor_type: if is_passthru {
                HYPERVISOR_KVM
            } else {
                HYPERVISOR_UNKNOWN
            },
            is_passthru,
            ..Self::default()
        }
    }

    /// Populate `fhb_bus_info` from PCI `00:00.0` (first host bridge) via ECAM.
    pub fn populate_host_bridge(&mut self, ecam: &chaos_pci::Ecam) {
        if ecam.start_bus() != 0 {
            return;
        }
        let fhb_addr = chaos_pci::pci::PciAddr {
            bus: 0,
            dev: 0,
            func: 0,
        };
        if let Some(dev) = ecam.read_device(fhb_addr) {
            let sub = ecam.read32(fhb_addr, 0x2C);
            let rev = ecam.read8(fhb_addr, 0x08);
            self.fhb_bus_info = PciBusInfo {
                device_id: dev.device_id,
                vendor_id: dev.vendor_id,
                subvendor_id: (sub & 0xFFFF) as u16,
                subdevice_id: (sub >> 16) as u16,
                revision_id: rev,
            };
        }
    }

    #[inline]
    fn effective_dbdf(&self) -> u64 {
        if (self.nv_domain_bus_device_func >> 16) == 0 && self.pci_domain != 0 {
            self.nv_domain_bus_device_func | ((self.pci_domain as u64) << 16)
        } else {
            self.nv_domain_bus_device_func
        }
    }

    pub fn encode(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < GSP_SET_SYSTEM_INFO_BYTES {
            return None;
        }
        out[..GSP_SET_SYSTEM_INFO_BYTES].fill(0);
        let wr64 =
            |buf: &mut [u8], o: usize, v: u64| buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
        let wr32 =
            |buf: &mut [u8], o: usize, v: u32| buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        let dbdf = self.effective_dbdf();
        wr64(out, 0x00, self.gpu_phys_addr);
        wr64(out, 0x08, self.gpu_phys_fb_addr);
        wr64(out, 0x10, self.gpu_phys_inst_addr);
        wr64(out, 0x18, self.gpu_phys_io_addr);
        wr64(out, 0x20, dbdf);
        wr64(out, 0x40, self.pcie_config_bdf);
        wr64(out, 0x48, self.os_tick_freq);
        wr32(out, 0x50, self.max_user_va as u32);
        wr32(out, 0x54, (self.max_user_va >> 32) as u32);
        wr32(out, 0x58, self.pci_vendor_device_id);
        wr32(out, 0x5C, self.pci_sub_id);
        wr32(out, 0x60, self.pci_rev_id);
        out[0x68] = self.oor_arch;
        wr64(out, 0x70, 1); // PDB_PROP_CL_PCIE_CONFIG_ACCESSIBLE
        out[0x7C] = u8::from(self.behind_bridge);
        out[0x7D] = u8::from(self.flr_supported);
        out[0x7E] = u8::from(self.bar0_64b);
        out[0x84] = u8::from(self.upstream_l0s_unsupported);
        out[0x85] = u8::from(self.upstream_l1_unsupported);
        out[0x89] = u8::from(self.upstream_address_valid);
        self.fhb_bus_info.write_r580(out, 0x8A);
        self.chipset_id_info.write_r580(out, 0x94);
        wr32(out, 0x344, self.hypervisor_type);
        out[0x348..0x34A].copy_from_slice(&self.pci_domain.to_le_bytes());
        out[0x34A] = u8::from(self.is_passthru);
        wr64(out, 0x350, self.gsp_log_timestamp_freq);
        wr32(out, 0x384, self.link_cap);
        wr64(out, 0x398, self.host_page_size);
        Some(GSP_SET_SYSTEM_INFO_BYTES)
    }

    /// Encode R620 `GMCAPI_CMD_GSP_INIT` system info in NVIDIA `NVKV` (`nvkv.h`) format
    /// with chip-specific PCI config PRI mirror base and driver version string.
    pub fn encode_nvkv_for_chip(
        &self,
        pci_mirror_base: u32,
        fw_version_major: u16,
        driver_version: &[u8],
        regkeys: &[(&str, u32)],
        out: &mut [u8],
    ) -> Option<usize> {
        let mut w = NvkvWriter::new(out);
        w.push_seq32(
            0x0001,
            &[self.pci_vendor_device_id, self.pci_sub_id, self.pci_rev_id],
        )?;
        w.push_seq64(
            0x1010,
            &[
                self.gpu_phys_addr,
                self.gpu_phys_fb_addr,
                self.gpu_phys_inst_addr,
                self.gpu_phys_io_addr,
            ],
        )?;
        w.push_seq64(0x1020, &[self.effective_dbdf()])?;
        // HOST_ARCH = X86_64 (1), HOST_OS_TYPE = UNIX (1)
        w.push_imm32(0x0070, 1)?;
        w.push_imm32(0x0071, 1)?;
        // PCI config mirror (`0x0010..0x0011`: `0x88000` on GA10x, `0x92000` on GH100/GB20x)
        w.push_seq32(0x0010, &[pci_mirror_base, 0x1000])?;
        w.push_imm32(0x0031, 0)?;
        w.push_seq32(0x0050, &[0, 0, self.link_cap])?;
        w.push_seq64(0x1030, &[0])?;
        w.push_imm32(0x0020, 0)?;
        w.push_seq64(0x1031, &[0, self.max_user_va])?;
        w.push_seq64(0x1033, &[1])?;
        w.push_seq64(
            0x1090,
            &[
                self.fhb_bus_info.pack_nvkv_u64(),
                self.chipset_id_info.pack_nvkv_u64(),
            ],
        )?;
        w.push_seq32(
            0x0090,
            &[
                self.fhb_bus_info.revision_id as u32,
                self.chipset_id_info.revision_id as u32,
            ],
        )?;
        w.push_imm32(0x0030, 0)?;
        w.push_imm32(0x0078, self.host_page_size as u32)?;
        // Default timeouts (0x00A0..0x00A2): VGPU (4 s), GRAPHICS (4 s), COMPUTE (30 s).
        // Added in 620 (`gmcapi_system_info.h`); 615's GSP-RM does not know these keys.
        if fw_version_major >= 620 {
            w.push_seq32(0x00A0, &[4_000_000, 4_000_000, 30_000_000])?;
        }
        w.push_seq32(0x0040, &[self.hypervisor_type, 0])?;
        w.push_seq32(0x0080, &[0, 0])?;
        w.push_seq64(0x1050, &[0, 0, 0])?;
        w.push_seq64(0x1040, &[0])?;
        w.push_imm32(0x0060, 0)?;
        let mut pcie_flags = 0u64;
        if self.behind_bridge {
            pcie_flags |= 1 << 0;
        }
        if self.flr_supported {
            pcie_flags |= 1 << 1;
        }
        if self.bar0_64b {
            pcie_flags |= 1 << 2;
        }
        if self.upstream_l0s_unsupported {
            pcie_flags |= 1 << 4;
        }
        if self.upstream_l1_unsupported {
            pcie_flags |= 1 << 5;
        }
        let platform_flags = if self.is_passthru { 1u64 << 1 } else { 0 };
        // DEFAULT_CHANNEL_INTERLEAVED_SCHED is bit 8, defined from 620 on; 615 leaves it reserved.
        let feature_flags = if fw_version_major >= 620 { 1u64 << 8 } else { 0 };
        w.push_seq64(0x1000, &[pcie_flags, platform_flags, feature_flags, 0])?;
        w.push_string8(0x1100, b"NVRM")?;
        w.push_string8(0x1101, driver_version)?;
        w.push_imm32(0x1102, 0)?;
        w.push_imm32(0x1110, 0x3)?; // UNSTABLE_INTERFACE_SUPPORT: RPC | EVENTS
        for &(name, val) in regkeys {
            w.push_string8(0x3070, name.as_bytes())?;
            w.push_imm32(0x3071, val)?;
        }
        Some(w.finish())
    }

    /// Encode R620 `NVKV` using Hopper/Blackwell defaults (`0x92000` mirror, `620.85.02`).
    pub fn encode_nvkv(&self, regkeys: &[(&str, u32)], out: &mut [u8]) -> Option<usize> {
        self.encode_nvkv_for_chip(PCI_CONFIG_MIRROR_GB202, 620, b"620.85.02", regkeys, out)
    }
}

struct NvkvWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> NvkvWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn push_u64(&mut self, v: u64) -> Option<()> {
        let end = self.pos.checked_add(8)?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(&v.to_le_bytes());
        self.pos = end;
        Some(())
    }

    fn push_imm32(&mut self, key: u16, val: u32) -> Option<()> {
        let word = (key as u64) | ((val as u64) << 32);
        self.push_u64(word)
    }

    fn push_seq32(&mut self, start_key: u16, vals: &[u32]) -> Option<()> {
        let hdr = (start_key as u64) | (1u64 << 28) | ((vals.len() as u64) << 32);
        self.push_u64(hdr)?;
        let mut i = 0;
        while i < vals.len() {
            let lo = vals[i] as u64;
            let hi = vals.get(i + 1).copied().unwrap_or(0) as u64;
            self.push_u64(lo | (hi << 32))?;
            i += 2;
        }
        Some(())
    }

    fn push_seq64(&mut self, start_key: u16, vals: &[u64]) -> Option<()> {
        let hdr = (start_key as u64) | (2u64 << 28) | ((vals.len() as u64) << 32);
        self.push_u64(hdr)?;
        for &v in vals {
            self.push_u64(v)?;
        }
        Some(())
    }

    fn push_string8(&mut self, key: u16, s: &[u8]) -> Option<()> {
        let count = s.len().checked_add(1)?;
        let padded = count.checked_add(7)? & !7;
        let end = self.pos.checked_add(8)?.checked_add(padded)?;
        if end > self.buf.len() {
            return None;
        }
        let hdr = (key as u64) | (3u64 << 28) | ((count as u64) << 32);
        self.push_u64(hdr)?;
        let data_end = self.pos.checked_add(padded)?;
        self.buf[self.pos..data_end].fill(0);
        self.buf[self.pos..self.pos + s.len()].copy_from_slice(s);
        self.pos = data_end;
        Some(())
    }

    fn finish(self) -> usize {
        self.pos
    }
}

/// Encode a `PACKED_REGISTRY_TABLE` (`SET_REGISTRY = 0x49`) of DWORD entries.
pub fn encode_packed_registry_dwords(entries: &[(&str, u32)], out: &mut [u8]) -> Option<usize> {
    let mut total = 8usize.checked_add(entries.len().checked_mul(16)?)?;
    for &(name, _) in entries {
        total = total.checked_add(name.len())?.checked_add(1)?;
    }
    if out.len() < total {
        return None;
    }
    out[..total].fill(0);
    out[0..4].copy_from_slice(&(total as u32).to_le_bytes());
    out[4..8].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    let mut data_off = 8 + entries.len() * 16;
    for (idx, &(name, val)) in entries.iter().enumerate() {
        let eoff = 8 + idx * 16;
        let nb = name.as_bytes();
        out[eoff..eoff + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
        out[eoff + 4] = 1; // REGISTRY_TABLE_ENTRY_TYPE_DWORD
        out[eoff + 8..eoff + 12].copy_from_slice(&val.to_le_bytes());
        out[eoff + 12..eoff + 16].copy_from_slice(&4u32.to_le_bytes());
        out[data_off..data_off + nb.len()].copy_from_slice(nb);
        out[data_off + nb.len()] = 0;
        data_off += nb.len() + 1;
    }
    Some(total)
}

/// Parsed fields from `GET_GSP_STATIC_INFO` (`0x41`, `0x700` bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GspStaticInfo {
    pub fb_length: u64,
    pub bar1_pde: u64,
    pub bar2_pde: u64,
    pub split_vas: bool,
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
}

impl GspStaticInfo {
    pub const WIRE_BYTES: usize = 0x700;

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::WIRE_BYTES {
            return None;
        }
        let rd64 = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let rd32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        Some(Self {
            fb_length: rd64(0x548),
            bar1_pde: rd64(0x680),
            bar2_pde: rd64(0x688),
            split_vas: bytes[0x69D] != 0,
            internal_client: rd32(0x6C0),
            internal_device: rd32(0x6C4),
            internal_subdevice: rd32(0x6C8),
        })
    }

    /// Decode R620 `GMCAPI_CMD_GSP_INIT` static config response in `NVKV` format (`gmcapi_gsp_config.h`).
    pub fn decode_nvkv(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 8 {
            return None;
        }
        let mut info = Self::default();
        let mut seen = false;
        let mut pos = 0usize;
        let apply_u32 = |info: &mut Self, seen: &mut bool, key: u16, val: u32| match key {
            0x0FF0 => {
                info.internal_client = val;
                *seen = true;
            }
            0x0FF1 => info.internal_device = val,
            0x0FF2 => info.internal_subdevice = val,
            _ => {}
        };
        let apply_u64 = |info: &mut Self, seen: &mut bool, key: u16, val: u64| match key {
            0x1001 => info.split_vas = (val & (1u64 << 7)) != 0,
            0x1010 => {
                info.fb_length = val;
                *seen = true;
            }
            0x1020 => {
                info.bar1_pde = val;
                *seen = true;
            }
            0x1021 => info.bar2_pde = val,
            _ => {}
        };

        while pos < bytes.len() {
            let hdr_end = pos.checked_add(8)?;
            if hdr_end > bytes.len() {
                return None;
            }
            let hdr = u64::from_le_bytes(bytes[pos..hdr_end].try_into().ok()?);
            pos = hdr_end;
            let key = (hdr & 0xFFFF) as u16;
            let opcode = ((hdr >> 28) & 0xF) as u8;
            let count = (hdr >> 32) as u32;
            match opcode {
                0x0 => apply_u32(&mut info, &mut seen, key, count),
                0x1 => {
                    let n = count as usize;
                    let padded = n.checked_mul(4)?.checked_add(7)? & !7;
                    let end = pos.checked_add(padded)?;
                    if end > bytes.len() {
                        return None;
                    }
                    for i in 0..n {
                        let o = pos + i * 4;
                        let v = u32::from_le_bytes(bytes[o..o + 4].try_into().ok()?);
                        apply_u32(&mut info, &mut seen, key.wrapping_add(i as u16), v);
                    }
                    pos = end;
                }
                0x2 => {
                    let n = count as usize;
                    let byte_len = n.checked_mul(8)?;
                    let end = pos.checked_add(byte_len)?;
                    if end > bytes.len() {
                        return None;
                    }
                    for i in 0..n {
                        let o = pos + i * 8;
                        let v = u64::from_le_bytes(bytes[o..o + 8].try_into().ok()?);
                        apply_u64(&mut info, &mut seen, key.wrapping_add(i as u16), v);
                    }
                    pos = end;
                }
                0x3 => {
                    let padded = (count as usize).checked_add(7)? & !7;
                    let end = pos.checked_add(padded)?;
                    if end > bytes.len() {
                        return None;
                    }
                    pos = end;
                }
                0x4 => {
                    let padded = (count as usize).checked_mul(4)?.checked_add(7)? & !7;
                    let end = pos.checked_add(padded)?;
                    if end > bytes.len() {
                        return None;
                    }
                    pos = end;
                }
                0x5 => {
                    let byte_len = (count as usize).checked_mul(8)?;
                    let end = pos.checked_add(byte_len)?;
                    if end > bytes.len() {
                        return None;
                    }
                    pos = end;
                }
                _ => return None,
            }
        }
        seen.then_some(info)
    }
}

/// Streaming legacy R580 32-bit XOR-fold checksum over arbitrary byte chunks.
pub(crate) struct XorChecksum580 {
    acc: u64,
    tail: [u8; 8],
    tail_len: usize,
}

impl XorChecksum580 {
    pub const fn new() -> Self {
        Self {
            acc: 0,
            tail: [0; 8],
            tail_len: 0,
        }
    }

    pub fn update(&mut self, mut bytes: &[u8]) {
        if self.tail_len != 0 {
            let need = 8 - self.tail_len;
            let take = bytes.len().min(need);
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&bytes[..take]);
            self.tail_len += take;
            bytes = &bytes[take..];
            if self.tail_len == 8 {
                self.acc ^= u64::from_le_bytes(self.tail);
                self.tail = [0; 8];
                self.tail_len = 0;
            }
        }
        while bytes.len() >= 8 {
            self.acc ^= u64::from_le_bytes(bytes[..8].try_into().unwrap());
            bytes = &bytes[8..];
        }
        if !bytes.is_empty() {
            self.tail[..bytes.len()].copy_from_slice(bytes);
            self.tail_len = bytes.len();
        }
    }

    pub fn finish(mut self) -> u32 {
        if self.tail_len != 0 {
            self.acc ^= u64::from_le_bytes(self.tail);
        }
        (self.acc as u32) ^ ((self.acc >> 32) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysinfo_and_packed_registry_encode_and_fold_domain() {
        let mut info =
            GspSystemInfo::from_pci(0xFB00_0000, 0x10_0000_0000, 1, 0, 0, 0x10DE, 0x2B85, true);
        info.pci_domain = 3;
        let mut wire = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        assert_eq!(info.encode(&mut wire), Some(GSP_SET_SYSTEM_INFO_BYTES));
        assert_eq!(u64::from_le_bytes(wire[0..8].try_into().unwrap()), 0xFB00_0000);
        assert_eq!(
            u64::from_le_bytes(wire[0x20..0x28].try_into().unwrap()),
            (3u64 << 16) | 0x0100
        );
        assert_eq!(u32::from_le_bytes(wire[0x58..0x5C].try_into().unwrap()), 0x2B85_10DE);
        assert_eq!(wire[0x68], OOR_ARCH_X86_64);
        assert_eq!(wire[0x7C], 1);
        assert_eq!(u32::from_le_bytes(wire[0x344..0x348].try_into().unwrap()), HYPERVISOR_KVM);
        assert_eq!(u16::from_le_bytes(wire[0x348..0x34A].try_into().unwrap()), 3);
        assert_eq!(wire[0x34A], 1);
        assert_eq!(u64::from_le_bytes(wire[0x398..0x3A0].try_into().unwrap()), 4096);

        let mut bm = [0u8; GSP_SET_SYSTEM_INFO_BYTES];
        GspSystemInfo::default().encode(&mut bm).unwrap();
        assert_eq!(
            u32::from_le_bytes(bm[0x344..0x348].try_into().unwrap()),
            HYPERVISOR_UNKNOWN
        );
        assert_eq!(bm[0x34A], 0);

        let mut reg = [0u8; 256];
        let n = encode_packed_registry_dwords(&[("RMDynBar1P2PEnable", 1)], &mut reg).unwrap();
        assert_eq!(u32::from_le_bytes(reg[0..4].try_into().unwrap()) as usize, n);
        assert_eq!(u32::from_le_bytes(reg[4..8].try_into().unwrap()), 1);

        let truncated = [0x10, 0x10, 0x00, 0x20, 0x01, 0x00, 0x00, 0x00];
        assert_eq!(GspStaticInfo::decode_nvkv(&truncated), None);
    }

    #[test]
    fn streaming_xor_checksum_matches_contiguous() {
        let sample = b"0123456789abcdefghijklmnopqrstuvwxyz!";
        let mut s1 = XorChecksum580::new();
        s1.update(sample);
        let mut s2 = XorChecksum580::new();
        s2.update(&sample[..3]);
        s2.update(&sample[3..11]);
        s2.update(&sample[11..12]);
        s2.update(&sample[12..]);
        assert_eq!(s1.finish(), s2.finish());
    }

    #[test]
    fn nvkv_encodes_30s_compute_timeout_and_chip_mirror() {
        let info =
            GspSystemInfo::from_pci(0xFB00_0000, 0x10_0000_0000, 1, 0, 0, 0x10DE, 0x2B85, true);
        let mut buf = [0u8; 1024];
        let n = info
            .encode_nvkv_for_chip(PCI_CONFIG_MIRROR_GA102, 620, b"620.85.02", &[], &mut buf)
            .unwrap();
        let expected_timeout: [u8; 20] = [
            0xA0, 0x00, 0x00, 0x10,
            0x03, 0x00, 0x00, 0x00,
            0x00, 0x09, 0x3D, 0x00,
            0x00, 0x09, 0x3D, 0x00,
            0x80, 0xC3, 0xC9, 0x01,
        ];
        assert!(buf[..n].windows(expected_timeout.len()).any(|w| w == expected_timeout));
        let ga_mirror: [u8; 16] = [
            0x10, 0x00, 0x00, 0x10,
            0x02, 0x00, 0x00, 0x00,
            0x00, 0x80, 0x08, 0x00,
            0x00, 0x10, 0x00, 0x00,
        ];
        assert!(buf[..n].windows(ga_mirror.len()).any(|w| w == ga_mirror));
    }

    /// The GSP-RM `GMCAPI_CMD_GSP_INIT` system info must carry the *staged firmware's*
    /// version string (`NVGMC_SI_KERNEL_DRIVER_VERSION_STRING`), not a hard-coded one:
    /// GSP-RM validates its own version against it and stalls when they disagree.
    #[test]
    fn nvkv_embeds_caller_driver_version() {
        let info =
            GspSystemInfo::from_pci(0xFB00_0000, 0x10_0000_0000, 1, 0, 0, 0x10DE, 0x2216, true);
        let mut buf = [0u8; 2048];
        let n = info
            .encode_nvkv_for_chip(PCI_CONFIG_MIRROR_GA102, 615, b"615.78.08", &[], &mut buf)
            .unwrap();
        let hdr = 0x1101u64 | (3u64 << 28) | (10u64 << 32);
        assert!(
            buf[..n]
                .windows(8)
                .any(|w| u64::from_le_bytes(w.try_into().unwrap()) == hdr),
            "missing NVGMC_SI_KERNEL_DRIVER_VERSION_STRING header"
        );
        assert!(buf[..n].windows(10).any(|w| w == b"615.78.08\0"));
        assert!(!buf[..n].windows(10).any(|w| w == b"620.85.02\0"));
    }

    /// `NV_ERR_INVALID_STATE` from a 615 GSP-RM while 620 accepts the same encoder:
    /// the `0x00A0` timeout sequence and `FEATURE_FLAGS` bit 8 exist only from 620 on,
    /// so they must not be sent to older firmware.
    #[test]
    fn nvkv_omits_620_only_fields_for_615() {
        let info =
            GspSystemInfo::from_pci(0xFB00_0000, 0x10_0000_0000, 1, 0, 0, 0x10DE, 0x2216, true);
        let timeout_hdr: [u8; 8] = [0xA0, 0x00, 0x00, 0x10, 0x03, 0x00, 0x00, 0x00];
        let flags_hdr: [u8; 8] = [0x00, 0x10, 0x00, 0x20, 0x04, 0x00, 0x00, 0x00];
        let mut b615 = [0u8; 2048];
        let n615 = info
            .encode_nvkv_for_chip(PCI_CONFIG_MIRROR_GA102, 615, b"615.78.08", &[], &mut b615)
            .unwrap();
        let mut b620 = [0u8; 2048];
        let n620 = info
            .encode_nvkv_for_chip(PCI_CONFIG_MIRROR_GA102, 620, b"620.85.02", &[], &mut b620)
            .unwrap();
        assert!(!b615[..n615].windows(8).any(|w| w == timeout_hdr));
        assert!(b620[..n620].windows(8).any(|w| w == timeout_hdr));
        assert_eq!(n620 - n615, 24);
        let feature_flags = |buf: &[u8]| -> u64 {
            let off = buf
                .windows(8)
                .position(|w| w == flags_hdr)
                .expect("0x1000 seq64");
            u64::from_le_bytes(buf[off + 24..off + 32].try_into().unwrap())
        };
        assert_eq!(feature_flags(&b615[..n615]), 0);
        assert_eq!(feature_flags(&b620[..n620]), 1u64 << 8);
    }
}
