//! NVIDIA Blackwell (`GB202`) GSP-RM vGPU RPC v3.0 wire headers, function/event
//! discriminants, `GSP_SET_SYSTEM_INFO`, `PACKED_REGISTRY_TABLE`, and `GET_GSP_STATIC_INFO`.
//!
//! Wire layouts match MIT-licensed `nvdriver` (Copyright (c) 2026 QuixiAI / Eric Hartford)
//! and NVIDIA's MIT-licensed `open-gpu-kernel-modules` headers (`rpc_headers.h`, `rpc_global_enums.h`).

use core::mem::size_of;

pub const MCTP_MAGIC: u32 = 0x4D43_5450; // "MCTP"
pub const MCTP_MAGIC_SEEN: u32 = 0x5345_454E; // "SEEN"
pub const NV_VGPU_MSG_SIGNATURE_VALID: u32 = 0x4350_5256; // "VRPC"
pub const NV_VGPU_MSG_HEADER_VERSION_3_0: u32 = 0x0300_0000;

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

pub const NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO: u32 = rpc_fn::GSP_SET_SYSTEM_INFO;
pub const NV_VGPU_MSG_EVENT_GSP_INIT_DONE: u32 = rpc_fn::EVENT_GSP_INIT_DONE;

/// GSP-RM MSGQ framing ABI version (`R620` = 620.70.06+ MCTP+NVDM, `R580` = 580.x legacy).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GspAbiVersion {
    /// R620+ (`620.70.06`): 24-byte plaintext MCTP+NVDM element header (`DEFAULT` on Blackwell).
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

/// System/PCI handoff payload sent via `GSP_SET_SYSTEM_INFO` (`0x48`) before GSP boots.
#[derive(Debug, Clone, Copy, Default)]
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
    pub is_passthru: bool,
    pub chip_flags: u32,
    pub pci_domain: u16,
    pub gsp_log_timestamp_freq: u64,
    pub os_wall_clock_ns: u64,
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
            gpu_phys_inst_addr: 0,
            gpu_phys_io_addr: 0,
            nv_domain_bus_device_func: bdf,
            pcie_config_bdf: bdf,
            os_tick_freq: 1_000_000_000,
            max_user_va: 1u64 << 56,
            pci_vendor_device_id: (vendor_id as u32) | ((device_id as u32) << 16),
            pci_sub_id: 0,
            pci_rev_id: 0xA1,
            is_passthru,
            chip_flags: 0,
            pci_domain: 0,
            gsp_log_timestamp_freq: 1_000_000_000,
            os_wall_clock_ns: 0,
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
        wr64(out, 0x00, self.gpu_phys_addr);
        wr64(out, 0x08, self.gpu_phys_fb_addr);
        wr64(out, 0x10, self.gpu_phys_inst_addr);
        wr64(out, 0x18, self.gpu_phys_io_addr);
        wr64(out, 0x20, self.nv_domain_bus_device_func);
        wr64(out, 0x40, self.pcie_config_bdf);
        wr64(out, 0x48, self.os_tick_freq);
        wr32(out, 0x50, self.max_user_va as u32);
        wr32(out, 0x54, (self.max_user_va >> 32) as u32);
        wr32(out, 0x58, self.pci_vendor_device_id);
        wr32(out, 0x5C, self.pci_sub_id);
        wr32(out, 0x60, self.pci_rev_id);
        out[0x68] = u8::from(self.is_passthru);
        wr32(out, 0x344, self.chip_flags);
        out[0x348..0x34A].copy_from_slice(&self.pci_domain.to_le_bytes());
        wr64(out, 0x350, self.gsp_log_timestamp_freq);
        wr64(out, 0x398, self.os_wall_clock_ns);
        Some(GSP_SET_SYSTEM_INFO_BYTES)
    }

    /// Encode R620 `GMCAPI_CMD_GSP_INIT` system info in NVIDIA `NVKV` (`nvkv.h`) format,
    /// matching `_kgspEncodeSystemInfo` in `kernel_gsp.c`.
    pub fn encode_nvkv(&self, regkeys: &[(&str, u32)], out: &mut [u8]) -> Option<usize> {
        let mut w = NvkvWriter::new(out);
        // PCI IDs: DEVICE_ID (0x0001), SUB_DEVICE_ID (0x0002), REVISION_ID (0x0003)
        w.push_seq32(0x0001, &[self.pci_vendor_device_id, self.pci_sub_id, self.pci_rev_id])?;
        // GPU physical BARs (0x1010..0x1013): BAR0, BAR1 (FB), BAR2/3 (INST), IO
        w.push_seq64(
            0x1010,
            &[
                self.gpu_phys_addr,
                self.gpu_phys_fb_addr,
                self.gpu_phys_inst_addr,
                self.gpu_phys_io_addr,
            ],
        )?;
        // Domain/Bus/Dev/Func (0x1020)
        w.push_seq64(0x1020, &[self.nv_domain_bus_device_func])?;
        // HOST_ARCH = X86_64 (1), HOST_OS_TYPE = UNIX (1)
        w.push_imm32(0x0070, 1)?;
        w.push_imm32(0x0071, 1)?;
        // PCI config mirror (0x0010..0x0011 = 0 on Blackwell)
        w.push_seq32(0x0010, &[0, 0])?;
        // L1SS / PCIe power / link cap / atomics
        w.push_imm32(0x0031, 0)?;
        w.push_seq32(0x0050, &[0, 0, 0])?;
        w.push_seq64(0x1030, &[0])?;
        w.push_imm32(0x0020, 0)?;
        // CONSOLE_MEM_SIZE (0x1031), MAX_USER_VA (0x1032)
        w.push_seq64(0x1031, &[0, self.max_user_va])?;
        // CL_FLAGS (0x1033), FHB_BUSINFO (0x1090), CHIPSET_BUSINFO (0x1091), REV_IDs, CHIPSET
        w.push_seq64(0x1033, &[0])?;
        w.push_seq64(0x1090, &[0, 0])?;
        w.push_seq32(0x0090, &[0, 0])?;
        w.push_imm32(0x0030, 0)?;
        // HOST_PAGE_SIZE (0x0078) = 4096
        w.push_imm32(0x0078, 4096)?;
        // Default timeouts (0x00A0..0x00A2): VGPU, GRAPHICS, COMPUTE (4_000_000 us)
        w.push_seq32(0x00A0, &[4_000_000, 4_000_000, 4_000_000])?;
        // HYPERVISOR_TYPE (0x0040) = 0 (NONE/KVM), VIRTUAL_CONFIG_BITS (0x0041) = 0
        w.push_seq32(0x0040, &[0, 0])?;
        // VF info (0x0080..0x0081, 0x1050..0x1052)
        w.push_seq32(0x0080, &[0, 0])?;
        w.push_seq64(0x1050, &[0, 0, 0])?;
        // SYS_TIMER_OFFSET_NS (0x1040)
        w.push_seq64(0x1040, &[0])?;
        // GRID_BUILD_CSP (0x0060)
        w.push_imm32(0x0060, 0)?;
        // Flags: PCIE_FLAGS (0x1000), PLATFORM_FLAGS (0x1001), FEATURE_FLAGS (0x1002), VF_FLAGS (0x1003)
        let pcie_flags = (1u64 << 1) | (1u64 << 2); // FLR_SUPPORTED | 64B_BAR0_SUPPORTED
        let platform_flags = if self.is_passthru { 1u64 << 1 } else { 0 };
        let feature_flags = 1u64 << 8; // DEFAULT_CHANNEL_INTERLEAVED_SCHED
        w.push_seq64(0x1000, &[pcie_flags, platform_flags, feature_flags, 0])?;
        // Driver identity & unstable interface opt-in
        w.push_string8(0x1100, b"NVRM")?;
        w.push_string8(0x1101, b"620.73.04")?;
        w.push_imm32(0x1102, 0)?;
        w.push_imm32(0x1110, 0x3)?; // UNSTABLE_INTERFACE_SUPPORT: RPC | EVENTS
        // Registry key/value pairs (0x3070 = REGKEY_NAME, 0x3071 = REGKEY_VALUE_U32)
        for &(name, val) in regkeys {
            w.push_string8(0x3070, name.as_bytes())?;
            w.push_imm32(0x3071, val)?;
        }
        Some(w.finish())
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
        if self.pos + 8 > self.buf.len() {
            return None;
        }
        self.buf[self.pos..self.pos + 8].copy_from_slice(&v.to_le_bytes());
        self.pos += 8;
        Some(())
    }

    fn push_imm32(&mut self, key: u16, val: u32) -> Option<()> {
        // opcode=0 (IMM32), idx=0
        let word = (key as u64) | ((val as u64) << 32);
        self.push_u64(word)
    }

    fn push_seq32(&mut self, start_key: u16, vals: &[u32]) -> Option<()> {
        // opcode=1 (SEQ32), idx=0, zero-padded to 8 bytes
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
        // opcode=2 (SEQ64), idx=0
        let hdr = (start_key as u64) | (2u64 << 28) | ((vals.len() as u64) << 32);
        self.push_u64(hdr)?;
        for &v in vals {
            self.push_u64(v)?;
        }
        Some(())
    }

    fn push_string8(&mut self, key: u16, s: &[u8]) -> Option<()> {
        // opcode=3 (ARRAY8), NUL-terminated, zero-padded to 8 bytes
        let count = s.len() + 1;
        let padded = (count + 7) & !7;
        if self.pos + 8 + padded > self.buf.len() {
            return None;
        }
        let hdr = (key as u64) | (3u64 << 28) | ((count as u64) << 32);
        self.push_u64(hdr)?;
        self.buf[self.pos..self.pos + padded].fill(0);
        self.buf[self.pos..self.pos + s.len()].copy_from_slice(s);
        self.pos += padded;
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

        while pos + 8 <= bytes.len() {
            let hdr = u64::from_le_bytes(bytes[pos..pos + 8].try_into().ok()?);
            pos += 8;
            let key = (hdr & 0xFFFF) as u16;
            let opcode = ((hdr >> 28) & 0xF) as u8;
            let count = (hdr >> 32) as u32;
            match opcode {
                0x0 => apply_u32(&mut info, &mut seen, key, count),
                0x1 => {
                    let n = count as usize;
                    let padded = (n.checked_mul(4)?.checked_add(7)?) & !7;
                    if pos + padded > bytes.len() {
                        break;
                    }
                    for i in 0..n {
                        let o = pos + i * 4;
                        let v = u32::from_le_bytes(bytes[o..o + 4].try_into().ok()?);
                        apply_u32(&mut info, &mut seen, key.wrapping_add(i as u16), v);
                    }
                    pos += padded;
                }
                0x2 => {
                    let n = count as usize;
                    let byte_len = n.checked_mul(8)?;
                    if pos + byte_len > bytes.len() {
                        break;
                    }
                    for i in 0..n {
                        let o = pos + i * 8;
                        let v = u64::from_le_bytes(bytes[o..o + 8].try_into().ok()?);
                        apply_u64(&mut info, &mut seen, key.wrapping_add(i as u16), v);
                    }
                    pos += byte_len;
                }
                0x3 => {
                    let padded = (count as usize).checked_add(7)? & !7;
                    if pos + padded > bytes.len() {
                        break;
                    }
                    pos += padded;
                }
                0x4 => {
                    let padded = ((count as usize).checked_mul(4)?.checked_add(7)?) & !7;
                    if pos + padded > bytes.len() {
                        break;
                    }
                    pos += padded;
                }
                0x5 => {
                    let byte_len = (count as usize).checked_mul(8)?;
                    if pos + byte_len > bytes.len() {
                        break;
                    }
                    pos += byte_len;
                }
                _ => break,
            }
        }
        seen.then_some(info)
    }
}

/// Compute legacy R580 32-bit XOR-fold checksum over a packed element frame.
#[inline]
pub(crate) fn xor_checksum_580(bytes: &[u8]) -> u32 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        acc ^= u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        i += 8;
    }
    if i < bytes.len() {
        let mut tail = [0u8; 8];
        tail[..bytes.len() - i].copy_from_slice(&bytes[i..]);
        acc ^= u64::from_le_bytes(tail);
    }
    (acc as u32) ^ ((acc >> 32) as u32)
}
