//! NVIDIA Blackwell (GB202) FSP (Falcon Security Processor) MCTP/NVDM transport
//! and Chain-of-Trust (COT) handshake.
//!
//! Register offsets and wire structs match NVIDIA's MIT-licensed
//! `open-gpu-kernel-modules` published definitions (`dev_therm.h`, `dev_fsp_pri.h`,
//! `mctp_format.h`, `nvdm_format.h`, `kern_fsp_cot_payload.h`).

use chaos_pci::MmioRegion;

/// GB202 `NV_THERM_I2CS_SCRATCH` — FSP writes `0xFF` here when secure boot finishes.
pub const NV_THERM_I2CS_SCRATCH: usize = 0x00AD_00BC;
pub const FSP_BOOT_COMPLETE_SUCCESS: u32 = 0x0000_00FF;

/// FSP Falcon common scratch group 2 (4 DWORDs) — diagnostic state on error.
pub const NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2_BASE: usize = 0x008F_0320;
/// `NV_GFW_FSP_UCODE_VERSION` (`NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_3(1)`).
pub const NV_GFW_FSP_UCODE_VERSION: usize = 0x008F_0334;

/// FSP EMEM channel 0 (RM channel, 1024 bytes).
pub const FSP_EMEM_CHANNEL_RM_SIZE: usize = 1024;
pub const NV_PFSP_EMEMC_0: usize = 0x008F_2AC0;
pub const NV_PFSP_EMEMD_0: usize = 0x008F_2AC4;
pub const NV_PFSP_QUEUE_HEAD_0: usize = 0x008F_2C00;
pub const NV_PFSP_QUEUE_TAIL_0: usize = 0x008F_2C04;
pub const NV_PFSP_MSGQ_HEAD_0: usize = 0x008F_2C80;
pub const NV_PFSP_MSGQ_TAIL_0: usize = 0x008F_2C84;

const EMEMC_AINCW: u32 = 1 << 24;
const EMEMC_AINCR: u32 = 1 << 25;

/// MCTP / NVDM protocol constants (`mctp_format.h`, `nvdm_format.h`).
pub const MCTP_VERSION_1_0: u32 = 0x1;
pub const MCTP_MSG_TYPE_VENDOR_PCI: u32 = 0x7E;
pub const MCTP_VENDOR_ID_NVIDIA: u32 = 0x10DE;

pub const NVDM_TYPE_COT: u8 = 0x14;
pub const NVDM_TYPE_FSP_RESPONSE: u8 = 0x15;
pub const NVDM_TYPE_RM_RPC: u8 = 0x25;
pub const NVDM_TYPE_GMCAPI: u8 = 0x26;

/// Construct MCTP transport header (DWORD 0).
#[inline]
pub const fn mctp_transport_header(som: bool, eom: bool, seid: u8, deid: u8, seq: u8) -> u32 {
    (MCTP_VERSION_1_0 & 0xF)
        | ((deid as u32) << 8)
        | ((seid as u32) << 16)
        | (((seq as u32) & 0x3) << 28)
        | ((eom as u32) << 30)
        | ((som as u32) << 31)
}

/// Construct NVDM over MCTP message header (DWORD 1).
#[inline]
pub const fn mctp_nvdm_header(nvdm_type: u8) -> u32 {
    (MCTP_MSG_TYPE_VENDOR_PCI & 0x7F)
        | (MCTP_VENDOR_ID_NVIDIA << 8)
        | ((nvdm_type as u32) << 24)
}

/// Exact packed `NVDM_PAYLOAD_COT` structure sent over FSP EMEM to authenticate
/// and boot GSP-FMC (`kern_fsp_cot_payload.h`).
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct NvdmPayloadCot {
    pub version: u16,
    pub size: u16,
    pub gsp_fmc_sysmem_offset: u64,
    pub frts_sysmem_offset: u64,
    pub frts_sysmem_size: u32,
    pub frts_vidmem_offset: u64,
    pub frts_vidmem_size: u32,
    pub hash384: [u32; 12],
    pub public_key: [u32; 96],
    pub signature: [u32; 96],
    pub gsp_boot_args_sysmem_offset: u64,
}

const _: () = {
    assert!(core::mem::size_of::<NvdmPayloadCot>() == 860);
};

impl NvdmPayloadCot {
    pub const VERSION_V2: u16 = 2;

    pub fn new(
        gsp_fmc_sysmem_offset: u64,
        gsp_boot_args_sysmem_offset: u64,
        frts_vidmem_offset: u64,
        frts_vidmem_size: u32,
        hash384: [u32; 12],
        public_key: [u32; 96],
        signature: [u32; 96],
    ) -> Self {
        Self {
            version: Self::VERSION_V2,
            size: core::mem::size_of::<Self>() as u16,
            gsp_fmc_sysmem_offset,
            frts_sysmem_offset: 0,
            frts_sysmem_size: 0,
            frts_vidmem_offset,
            frts_vidmem_size,
            hash384,
            public_key,
            signature,
            gsp_boot_args_sysmem_offset,
        }
    }

    pub fn as_bytes(&self) -> &[u8; 860] {
        // SAFETY: `NvdmPayloadCot` is `#[repr(C, packed)]` of integer fields with no padding.
        unsafe { &*(self as *const Self as *const [u8; 860]) }
    }
}

/// FSP command response payload (`NVDM_TYPE_FSP_RESPONSE`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FspCmdResponse {
    pub task_id: u32,
    pub command_nvdm_type: u32,
    pub error_code: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FspDiagnostics {
    pub boot_status: u32,
    pub ucode_major: u8,
    pub ucode_minor: u8,
    pub scratch2: [u32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FspError {
    BootTimeout(FspDiagnostics),
    QueueBusy,
    ResponseTimeout,
    PacketTooLarge,
    BadEmemOffset { expected: u32, got: u32 },
    InvalidResponseLength(usize),
    BadResponseHeader { mctp: u32, nvdm: u32 },
    BadResponseType(u8),
    UnexpectedCommandType { expected: u32, got: u32 },
    CommandFailed { task_id: u32, nvdm_type: u32, error_code: u32 },
    BusLost,
}

pub fn read_diagnostics(bar0: &MmioRegion) -> FspDiagnostics {
    let boot_status = bar0.read32(NV_THERM_I2CS_SCRATCH);
    let ver = bar0.read32(NV_GFW_FSP_UCODE_VERSION);
    let ucode_major = ((ver >> 8) & 0x0F) as u8;
    let ucode_minor = (ver & 0xFF) as u8;
    let scratch2 = [
        bar0.read32(NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2_BASE),
        bar0.read32(NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2_BASE + 4),
        bar0.read32(NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2_BASE + 8),
        bar0.read32(NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2_BASE + 12),
    ];
    FspDiagnostics {
        boot_status,
        ucode_major,
        ucode_minor,
        scratch2,
    }
}

/// Poll `NV_THERM_I2CS_SCRATCH` until FSP reports `0xFF` (boot complete).
pub fn wait_fsp_boot_complete(bar0: &MmioRegion, max_polls: u32) -> Result<FspDiagnostics, FspError> {
    for _ in 0..max_polls {
        let val = bar0.read32(NV_THERM_I2CS_SCRATCH);
        if val == FSP_BOOT_COMPLETE_SUCCESS {
            return Ok(read_diagnostics(bar0));
        }
        if val == 0xFFFF_FFFF && crate::gpu::bar0_bus_lost(bar0) {
            return Err(FspError::BusLost);
        }
        core::hint::spin_loop();
    }
    Err(FspError::BootTimeout(read_diagnostics(bar0)))
}

fn can_send_packet(bar0: &MmioRegion) -> bool {
    let q_head = bar0.read32(NV_PFSP_QUEUE_HEAD_0);
    let q_tail = bar0.read32(NV_PFSP_QUEUE_TAIL_0);
    let m_head = bar0.read32(NV_PFSP_MSGQ_HEAD_0);
    let m_tail = bar0.read32(NV_PFSP_MSGQ_TAIL_0);
    q_head == q_tail && m_head == m_tail
}

fn response_available(bar0: &MmioRegion) -> bool {
    bar0.read32(NV_PFSP_MSGQ_HEAD_0) != bar0.read32(NV_PFSP_MSGQ_TAIL_0)
}

fn read_emem_dword_offset(bar0: &MmioRegion) -> u32 {
    let ememc = bar0.read32(NV_PFSP_EMEMC_0);
    let offs = (ememc >> 2) & 0x3F;
    let blk = (ememc >> 8) & 0xFF;
    offs + blk * 64
}

/// Send one raw MCTP packet (up to 1024 bytes) over FSP EMEM channel 0.
pub fn send_emem_packet(bar0: &MmioRegion, packet: &[u8], max_polls: u32) -> Result<(), FspError> {
    if packet.is_empty() || packet.len() > FSP_EMEM_CHANNEL_RM_SIZE {
        return Err(FspError::PacketTooLarge);
    }

    let mut ready = false;
    for i in 0..max_polls {
        if can_send_packet(bar0) {
            ready = true;
            break;
        }
        if (i & 0xFF) == 0xFF && crate::gpu::bar0_bus_lost(bar0) {
            return Err(FspError::BusLost);
        }
        core::hint::spin_loop();
    }
    if !ready {
        return Err(FspError::QueueBusy);
    }

    // Reset EMEM channel 0 pointer to offset 0 with auto-increment on write.
    bar0.write32(NV_PFSP_EMEMC_0, EMEMC_AINCW);

    let full_dwords = packet.len() / 4;
    for i in 0..full_dwords {
        let word = u32::from_le_bytes(packet[i * 4..i * 4 + 4].try_into().unwrap());
        bar0.write32(NV_PFSP_EMEMD_0, word);
    }
    let rem = packet.len() % 4;
    let mut words_written = full_dwords as u32;
    if rem != 0 {
        let mut tail = [0u8; 4];
        tail[..rem].copy_from_slice(&packet[full_dwords * 4..]);
        bar0.write32(NV_PFSP_EMEMD_0, u32::from_le_bytes(tail));
        words_written += 1;
    }

    let end_off = read_emem_dword_offset(bar0);
    if end_off != words_written {
        return Err(FspError::BadEmemOffset {
            expected: words_written,
            got: end_off,
        });
    }

    let padded_bytes = words_written * 4;
    // Write TAIL first, then HEAD (HEAD write triggers the FSP interrupt).
    bar0.write32(NV_PFSP_QUEUE_TAIL_0, padded_bytes - 4);
    bar0.write32(NV_PFSP_QUEUE_HEAD_0, 0);
    Ok(())
}

/// Poll for and read one MCTP response packet from FSP EMEM channel 0.
pub fn read_emem_packet(
    bar0: &MmioRegion,
    out: &mut [u8],
    max_polls: u32,
) -> Result<usize, FspError> {
    let mut avail = false;
    for i in 0..max_polls {
        if response_available(bar0) {
            avail = true;
            break;
        }
        if (i & 0xFF) == 0xFF && crate::gpu::bar0_bus_lost(bar0) {
            return Err(FspError::BusLost);
        }
        core::hint::spin_loop();
    }
    if !avail {
        return Err(FspError::ResponseTimeout);
    }

    let head = bar0.read32(NV_PFSP_MSGQ_HEAD_0);
    let tail = bar0.read32(NV_PFSP_MSGQ_TAIL_0);
    let ack = |h: u32| {
        // Acknowledge receipt by setting TAIL = HEAD so `can_send_packet()` is never wedged.
        bar0.write32(NV_PFSP_MSGQ_TAIL_0, h);
        bar0.write32(NV_PFSP_MSGQ_HEAD_0, h);
    };

    if head > tail || (head & 3) != 0 || (tail & 3) != 0 {
        ack(head);
        return Err(FspError::InvalidResponseLength(0));
    }
    let Some(packet_size_u32) = (tail - head).checked_add(4) else {
        ack(head);
        return Err(FspError::InvalidResponseLength(usize::MAX));
    };
    let packet_size = packet_size_u32 as usize;
    if packet_size < 4
        || !packet_size.is_multiple_of(4)
        || packet_size > out.len()
        || (head as usize).saturating_add(packet_size) > FSP_EMEM_CHANNEL_RM_SIZE
    {
        ack(head);
        return Err(FspError::InvalidResponseLength(packet_size));
    }

    bar0.write32(NV_PFSP_EMEMC_0, (head & 0xFFFC) | EMEMC_AINCR);
    let dwords = packet_size / 4;
    for i in 0..dwords {
        let word = bar0.read32(NV_PFSP_EMEMD_0);
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }

    ack(head);

    Ok(packet_size)
}

/// Frame an NVDM message into a single MCTP packet (used for COT, which is 868 bytes).
pub fn frame_single_mctp_nvdm(nvdm_type: u8, payload: &[u8], out: &mut [u8]) -> Option<usize> {
    let total = 8 + payload.len();
    if total > out.len() || total > FSP_EMEM_CHANNEL_RM_SIZE {
        return None;
    }
    let mctp_hdr = mctp_transport_header(true, true, 0, 0, 0);
    let nvdm_hdr = mctp_nvdm_header(nvdm_type);
    out[0..4].copy_from_slice(&mctp_hdr.to_le_bytes());
    out[4..8].copy_from_slice(&nvdm_hdr.to_le_bytes());
    out[8..total].copy_from_slice(payload);
    Some(total)
}

/// Send the Chain-of-Trust (COT) payload to FSP to verify and boot GSP-FMC,
/// then wait for and validate `NVDM_TYPE_FSP_RESPONSE`.
pub fn send_cot_and_boot_fmc(
    bar0: &MmioRegion,
    cot: &NvdmPayloadCot,
    max_polls: u32,
) -> Result<FspCmdResponse, FspError> {
    let mut tx_buf = [0u8; FSP_EMEM_CHANNEL_RM_SIZE];
    let tx_len = frame_single_mctp_nvdm(NVDM_TYPE_COT, cot.as_bytes(), &mut tx_buf)
        .ok_or(FspError::PacketTooLarge)?;

    send_emem_packet(bar0, &tx_buf[..tx_len], max_polls)?;

    let mut rx_buf = [0u8; FSP_EMEM_CHANNEL_RM_SIZE];
    let rx_len = read_emem_packet(bar0, &mut rx_buf, max_polls)?;
    parse_cot_response(&rx_buf[..rx_len])
}

/// Validate and decode an FSP COT command response packet (`NVDM_TYPE_FSP_RESPONSE`).
pub fn parse_cot_response(rx: &[u8]) -> Result<FspCmdResponse, FspError> {
    if rx.len() < 8 + core::mem::size_of::<FspCmdResponse>() {
        return Err(FspError::InvalidResponseLength(rx.len()));
    }

    let mctp_hdr = u32::from_le_bytes(rx[0..4].try_into().unwrap());
    let nvdm_hdr = u32::from_le_bytes(rx[4..8].try_into().unwrap());
    let mctp_ver = mctp_hdr & 0xF;
    let som_eom = (mctp_hdr >> 30) & 0x3;
    let msg_type = nvdm_hdr & 0x7F;
    let vendor_id = (nvdm_hdr >> 8) & 0xFFFF;
    // Real GB202 FSP firmware (ucode v4.76) returns `0xC000_0000` (SOM|EOM with version=0)
    // rather than setting `MCTP_VERSION_1_0` in the response transport DWORD.
    if (mctp_ver != 0 && mctp_ver != MCTP_VERSION_1_0)
        || som_eom != 0x3
        || msg_type != MCTP_MSG_TYPE_VENDOR_PCI
        || vendor_id != MCTP_VENDOR_ID_NVIDIA
    {
        return Err(FspError::BadResponseHeader {
            mctp: mctp_hdr,
            nvdm: nvdm_hdr,
        });
    }

    let resp_type = ((nvdm_hdr >> 24) & 0xFF) as u8;
    if resp_type != NVDM_TYPE_FSP_RESPONSE {
        return Err(FspError::BadResponseType(resp_type));
    }

    let resp = FspCmdResponse {
        task_id: u32::from_le_bytes(rx[8..12].try_into().unwrap()),
        command_nvdm_type: u32::from_le_bytes(rx[12..16].try_into().unwrap()),
        error_code: u32::from_le_bytes(rx[16..20].try_into().unwrap()),
    };
    if resp.command_nvdm_type != NVDM_TYPE_COT as u32 {
        return Err(FspError::UnexpectedCommandType {
            expected: NVDM_TYPE_COT as u32,
            got: resp.command_nvdm_type,
        });
    }
    if resp.error_code != 0 {
        return Err(FspError::CommandFailed {
            task_id: resp.task_id,
            nvdm_type: resp.command_nvdm_type,
            error_code: resp.error_code,
        });
    }
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mctp_nvdm_cot_framing_matches_spec() {
        let mctp = mctp_transport_header(true, true, 0, 0, 0);
        // SOM=bit31, EOM=bit30, version=1 -> 0xC000_0001
        assert_eq!(mctp, 0xC000_0001);

        let nvdm = mctp_nvdm_header(NVDM_TYPE_COT);
        // nvdm_type=0x14 << 24 | vendor=0x10DE << 8 | type=0x7E -> 0x1410_DE7E
        assert_eq!(nvdm, 0x1410_DE7E);

        let cot = NvdmPayloadCot::new(0x1000_0000, 0x2000_0000, 0x10_0000, 0x10_0000, [0; 12], [0; 96], [0; 96]);
        let mut pkt = [0u8; FSP_EMEM_CHANNEL_RM_SIZE];
        let n = frame_single_mctp_nvdm(NVDM_TYPE_COT, cot.as_bytes(), &mut pkt).unwrap();
        assert_eq!(n, 868);
        assert_eq!(u32::from_le_bytes(pkt[0..4].try_into().unwrap()), 0xC000_0001);
        assert_eq!(u32::from_le_bytes(pkt[4..8].try_into().unwrap()), 0x1410_DE7E);
    }

    #[test]
    fn parse_cot_response_accepts_gb202_fsp_version_zero_mctp_header() {
        let mut rx = [0u8; 20];
        // Observed on GB202 FSP ucode v4.76: SOM|EOM with mctp_ver=0 (`0xC000_0000`).
        rx[0..4].copy_from_slice(&0xC000_0000u32.to_le_bytes());
        rx[4..8].copy_from_slice(&0x1510_DE7Eu32.to_le_bytes());
        rx[8..12].copy_from_slice(&1u32.to_le_bytes());
        rx[12..16].copy_from_slice(&(NVDM_TYPE_COT as u32).to_le_bytes());
        rx[16..20].copy_from_slice(&0u32.to_le_bytes());
        let resp = parse_cot_response(&rx).expect("GB202 FSP COT response must parse");
        assert_eq!(
            resp,
            FspCmdResponse {
                task_id: 1,
                command_nvdm_type: NVDM_TYPE_COT as u32,
                error_code: 0,
            }
        );
    }
}
