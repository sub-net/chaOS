//! NVIDIA GPFIFO entries, Copy Engine (`0xC7B5`/`0xCAB5`) / Host (`0xC56F`/`0xCA6F`)
//! pushbuffer encoders, and `TURING_USERMODE_A`/`HOPPER_USERMODE_A` BAR0 doorbell helpers.
//!
//! Ported from MIT-licensed `nvdriver` (Copyright (c) 2026 QuixiAI / Eric Hartford).

use core::sync::atomic::{Ordering, fence};

use chaos_pci::MmioRegion;

use crate::gpu::NV_USERMODE_BAR0_BASE;

/// Fixed subchannel assignments matching NVIDIA Host / Compute / Copy Engine hardware.
pub const SUBCH_3D: u32 = 0;
pub const SUBCH_COMPUTE: u32 = 1;
pub const SUBCH_I2M: u32 = 2;
pub const SUBCH_2D: u32 = 3;
pub const SUBCH_COPY_ENGINE: u32 = 4;

/// Pushbuffer method submission opcodes (bits `[31:29]` of header DWORD).
pub const SEC_OP_GRP0_USE_TERT: u32 = 0;
pub const SEC_OP_INC_METHOD: u32 = 1;
pub const SEC_OP_NON_INC_METHOD: u32 = 3;
pub const SEC_OP_IMMD_DATA_METHOD: u32 = 4;

/// Common `SET_OBJECT` method byte offset (binds a class ID to a subchannel).
pub const METHOD_SET_OBJECT: u32 = 0x0000;

/// Copy Engine (`0xC3B5`..`0xCAB5`) DMA method offsets.
pub const CE_LAUNCH_DMA: u32 = 0x300;
pub const CE_OFFSET_IN_UPPER: u32 = 0x400;
pub const CE_OFFSET_IN_LOWER: u32 = 0x404;
pub const CE_OFFSET_OUT_UPPER: u32 = 0x408;
pub const CE_OFFSET_OUT_LOWER: u32 = 0x40C;
pub const CE_LINE_LENGTH_IN: u32 = 0x418;
pub const CE_SET_REMAP_CONST_A: u32 = 0x700;
pub const CE_SET_REMAP_COMPONENTS: u32 = 0x708;

/// Pipelined pitch-to-pitch memcopy (`DATA_TRANSFER_TYPE_PIPELINED | SRC/DST_MEMORY_LAYOUT_PITCH`).
pub const CE_LAUNCH_MEMCOPY_PIPELINED: u32 = 0x0000_0185;
/// Pipelined pitch memset using `SET_REMAP_CONST_A`.
pub const CE_LAUNCH_MEMSET_REMAP: u32 = 0x0000_0585;

/// Host GPFIFO (`0xC46F`..`0xCA6F`) 64-bit semaphore method offsets.
pub const HOST_SEM_ADDR_LO: u32 = 0x5C;
pub const HOST_SEM_ADDR_HI: u32 = 0x60;
pub const HOST_SEM_PAYLOAD_LO: u32 = 0x64;
pub const HOST_SEM_PAYLOAD_HI: u32 = 0x68;
pub const HOST_SEM_EXECUTE: u32 = 0x6C;

/// `OPERATION_RELEASE | RELEASE_WFI_EN | PAYLOAD_SIZE_64BIT | TIMESTAMP_DIS`.
pub const HOST_SEM_RELEASE_WFI_64BIT: u32 = 0x0110_0001;

/// Compute (`AMPERE_COMPUTE_B` `0xC7C0` / `BLACKWELL_COMPUTE_B` `0xCEC0`) method offsets.
pub const COMPUTE_WAIT_FOR_IDLE: u32 = 0x0110;
pub const COMPUTE_SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02A0;
pub const COMPUTE_SET_SHADER_SHARED_MEMORY_WINDOW_B: u32 = 0x02A4;
pub const COMPUTE_SEND_PCAS_A: u32 = 0x02B4;
pub const COMPUTE_SEND_SIGNALING_PCAS2_B: u32 = 0x02C0;
pub const COMPUTE_SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07B0;
pub const COMPUTE_SET_SHADER_LOCAL_MEMORY_WINDOW_B: u32 = 0x07B4;

/// `SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE`.
pub const COMPUTE_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE: u32 = 0x3;

/// Usermode BAR0 register offsets relative to `NV_USERMODE_BAR0_BASE` (`0x00BB_0000`).
pub const NV_USERMODE_TIME_0: usize = 0x80;
pub const NV_USERMODE_TIME_1: usize = 0x84;
pub const NV_USERMODE_NOTIFY_CHANNEL_PENDING: usize = 0x90;

/// Encode an incrementing pushbuffer method header (`SEC_OP_INC_METHOD`).
#[inline]
pub const fn method_inc(subch: u32, address: u32, count: u32) -> u32 {
    (SEC_OP_INC_METHOD << 29)
        | ((count & 0x1FFF) << 16)
        | ((subch & 0x7) << 13)
        | ((address >> 2) & 0x0FFF)
}

/// Encode a non-incrementing pushbuffer method header (`SEC_OP_NON_INC_METHOD`).
#[inline]
pub const fn method_noninc(subch: u32, address: u32, count: u32) -> u32 {
    (SEC_OP_NON_INC_METHOD << 29)
        | ((count & 0x1FFF) << 16)
        | ((subch & 0x7) << 13)
        | ((address >> 2) & 0x0FFF)
}

/// Encode an immediate-data pushbuffer method header (`SEC_OP_IMMD_DATA_METHOD`).
#[inline]
pub const fn method_immd(subch: u32, address: u32, immd_val: u32) -> u32 {
    (SEC_OP_IMMD_DATA_METHOD << 29)
        | ((immd_val & 0x1FFF) << 16)
        | ((subch & 0x7) << 13)
        | ((address >> 2) & 0x0FFF)
}

/// Encode one 64-bit Ampere/Hopper/Blackwell GPFIFO entry (`[low, high]`).
///
/// Requires 4-byte aligned `gpu_va` and `bytes` within a single 1 TiB
/// `segment_base` (bits `[63:40]`). Returns `None` if alignment or bounds fail.
#[inline]
pub const fn encode_gp_entry(
    gpu_va: u64,
    bytes: u32,
    wait: bool,
    segment_base: u64,
) -> Option<[u32; 2]> {
    if (gpu_va & 3) != 0 || bytes == 0 || (bytes & 3) != 0 {
        return None;
    }
    let words = bytes >> 2;
    if words > 0x001F_FFFF {
        return None;
    }
    if (gpu_va >> 40) != (segment_base >> 40) {
        return None;
    }
    let low = (gpu_va as u32) & !3;
    let hi_va = ((gpu_va >> 32) as u32) & 0xFF;
    let mut high = hi_va | (words << 10);
    if wait {
        high |= 1 << 31;
    }
    Some([low, high])
}

/// Fixed-capacity `no_std` pushbuffer builder emitting 32-bit GPU method words.
pub struct PushBuffer<const N: usize> {
    words: [u32; N],
    len: usize,
}

impl<const N: usize> Default for PushBuffer<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> PushBuffer<N> {
    pub const fn new() -> Self {
        Self {
            words: [0; N],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn len_words(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn len_bytes(&self) -> u32 {
        (self.len * 4) as u32
    }

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.words[..self.len]
    }

    #[inline]
    pub fn push_word(&mut self, word: u32) -> bool {
        if self.len >= N {
            return false;
        }
        self.words[self.len] = word;
        self.len += 1;
        true
    }

    /// Emit `SET_OBJECT` binding `class_id` (e.g. `0xC7B5`/`0xCAB5` or `0xC7C0`/`0xCEC0`) on `subch`.
    pub fn push_set_object(&mut self, subch: u32, class_id: u32) -> bool {
        if N.saturating_sub(self.len) < 2 {
            return false;
        }
        self.push_word(method_inc(subch, METHOD_SET_OBJECT, 1));
        self.push_word(class_id);
        true
    }

    /// Emit a contiguous pitch-to-pitch Copy Engine DMA memcopy.
    pub fn push_ce_memcopy(&mut self, dst: u64, src: u64, len_bytes: u32) -> bool {
        if N.saturating_sub(self.len) < 9 {
            return false;
        }
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_IN_UPPER, 4));
        self.push_word((src >> 32) as u32);
        self.push_word(src as u32);
        self.push_word((dst >> 32) as u32);
        self.push_word(dst as u32);
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_LINE_LENGTH_IN, 1));
        self.push_word(len_bytes);
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_LAUNCH_DMA, 1));
        self.push_word(CE_LAUNCH_MEMCOPY_PIPELINED);
        true
    }

    /// Emit a 32-bit pattern Copy Engine memset over `num_u32s * 4` bytes.
    pub fn push_ce_memset_u32(&mut self, dst: u64, num_u32s: u32, val: u32) -> bool {
        if N.saturating_sub(self.len) < 11 {
            return false;
        }
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_SET_REMAP_CONST_A, 1));
        self.push_word(val);
        // DST_X = CONST_A (4), COMPONENT_SIZE = FOUR (3 -> 4 bytes/elem), NUM_DST_COMPONENTS = 1 (0)
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_SET_REMAP_COMPONENTS, 1));
        self.push_word(0x0003_0004);
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_OUT_UPPER, 2));
        self.push_word((dst >> 32) as u32);
        self.push_word(dst as u32);
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_LINE_LENGTH_IN, 1));
        self.push_word(num_u32s);
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_LAUNCH_DMA, 1));
        self.push_word(CE_LAUNCH_MEMSET_REMAP);
        true
    }

    /// Emit `WAIT_FOR_IDLE` (`0x0110`) on `SUBCH_COMPUTE` so all prior CTAs finish
    /// writing to L2 before the next QMD launches.
    pub fn push_compute_wait_for_idle(&mut self) -> bool {
        if N.saturating_sub(self.len) < 1 {
            return false;
        }
        self.push_word(method_immd(SUBCH_COMPUTE, COMPUTE_WAIT_FOR_IDLE, 0));
        true
    }

    /// Emit a Host (`0xC56F`/`0xCA6F`) 64-bit WFI semaphore release to `gpu_va`.
    pub fn push_host_semaphore_release64(&mut self, gpu_va: u64, payload: u64) -> bool {
        if N.saturating_sub(self.len) < 6 {
            return false;
        }
        self.push_word(method_inc(0, HOST_SEM_ADDR_LO, 5));
        self.push_word(gpu_va as u32);
        self.push_word((gpu_va >> 32) as u32);
        self.push_word(payload as u32);
        self.push_word((payload >> 32) as u32);
        self.push_word(HOST_SEM_RELEASE_WFI_64BIT);
        true
    }

    /// Program the 4 GiB-aligned SM shared-memory and local-memory virtual apertures
    /// required by Ampere/Hopper/Blackwell compute channels before dispatching QMDs.
    pub fn push_compute_shader_windows(&mut self, smem_window: u64, lmem_window: u64) -> bool {
        if N.saturating_sub(self.len) < 6 {
            return false;
        }
        self.push_word(method_inc(
            SUBCH_COMPUTE,
            COMPUTE_SET_SHADER_SHARED_MEMORY_WINDOW_A,
            2,
        ));
        self.push_word((smem_window >> 32) as u32);
        self.push_word(smem_window as u32);
        self.push_word(method_inc(
            SUBCH_COMPUTE,
            COMPUTE_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
            2,
        ));
        self.push_word((lmem_window >> 32) as u32);
        self.push_word(lmem_window as u32);
        true
    }

    /// Dispatch a 256-byte-aligned QMD (`qmd_va`) on `SUBCH_COMPUTE`
    /// using `SEND_PCAS_A` + `SEND_SIGNALING_PCAS2_B(INVALIDATE_COPY_SCHEDULE)`.
    pub fn push_compute_send_pcas(&mut self, qmd_va: u64) -> bool {
        if (qmd_va & 0xFF) != 0 || qmd_va >= (1u64 << 40) || N.saturating_sub(self.len) < 3 {
            return false;
        }
        self.push_word(method_inc(SUBCH_COMPUTE, COMPUTE_SEND_PCAS_A, 1));
        self.push_word((qmd_va >> 8) as u32);
        self.push_word(method_immd(
            SUBCH_COMPUTE,
            COMPUTE_SEND_SIGNALING_PCAS2_B,
            COMPUTE_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE,
        ));
        true
    }
}

/// Compute the 32-bit doorbell token written to `NV_USERMODE_NOTIFY_CHANNEL_PENDING`
/// on Hopper (`GH100`) and earlier (including Ampere `GA102`).
#[inline]
pub const fn work_submit_token(runlist_id: u16, chid: u16) -> u32 {
    ((runlist_id as u32) << 16) | ((chid as u32) & 0x0FFF)
}

/// Blackwell (`GB202`) runlist doorbell bit (`kfifoGenerateWorkSubmitTokenHal_GB202`).
/// Without bit 30 set, GB202 ignores the doorbell write and never fetches GPFIFO work.
pub const RUNLIST_DOORBELL_GB202: u32 = 1 << 30;

/// Compute the 32-bit Blackwell (`GB202`) doorbell token written to
/// `NV_USERMODE_NOTIFY_CHANNEL_PENDING` (`BAR0 + 0x00BB_0090`).
#[inline]
pub const fn work_submit_token_gb202(runlist_id: u16, chid: u16) -> u32 {
    RUNLIST_DOORBELL_GB202 | ((runlist_id as u32) << 16) | ((chid as u32) & 0x0FFF)
}

/// Read the GPU monotonic nanosecond timer (`PTIMER`) from `BAR0 + 0x00BB_0080/84`
/// with wrap-safe hi/lo/hi sampling.
#[inline]
pub fn read_gpu_time_ns(bar0: &MmioRegion) -> u64 {
    loop {
        let hi1 = bar0.read32(NV_USERMODE_BAR0_BASE + NV_USERMODE_TIME_1);
        let lo = bar0.read32(NV_USERMODE_BAR0_BASE + NV_USERMODE_TIME_0);
        let hi2 = bar0.read32(NV_USERMODE_BAR0_BASE + NV_USERMODE_TIME_1);
        if hi1 == hi2 {
            return ((hi1 as u64) << 32) | (lo as u64);
        }
    }
}

/// Ring the `TURING_USERMODE_A` / `HOPPER_USERMODE_A` channel doorbell after updating `USERD.GP_PUT`.
#[inline]
pub fn ring_channel_doorbell(bar0: &MmioRegion, token: u32) {
    fence(Ordering::Release);
    bar0.write32(NV_USERMODE_BAR0_BASE + NV_USERMODE_NOTIFY_CHANNEL_PENDING, token);
}

/// Ring the channel doorbell: write the mapped BAR1 SMSKED doorbell when mapped
/// (never touching an unmapped BAR1+0x90) and always ring the BAR0 usermode
/// doorbell so host submission wakes even when BAR1 is behind a non-UC mapping
/// or VFIO BAR1 doorbell forwarding is inactive.
#[inline]
pub fn ring_doorbell(
    bar0: &MmioRegion,
    bar1: Option<&MmioRegion>,
    bar1_doorbell_mapped: bool,
    token: u32,
) {
    fence(Ordering::Release);
    if bar1_doorbell_mapped
        && let Some(b1) = bar1
        && b1.len() >= 0x94
    {
        b1.write32(NV_USERMODE_NOTIFY_CHANNEL_PENDING, token);
    }
    ring_channel_doorbell(bar0, token);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::classes;

    #[test]
    fn pushbuffer_and_gp_entry_encode_ampere_and_blackwell_methods() {
        let mut pb = PushBuffer::<32>::new();
        assert!(pb.push_set_object(SUBCH_COPY_ENGINE, classes::BLACKWELL_DMA_COPY_B));
        assert!(pb.push_ce_memcopy(0x1_0000_2000, 0x1_0000_1000, 4096));
        assert!(pb.push_host_semaphore_release64(0x1_0000_0000, 0xCAFE_BABE_1234_5678));
        assert_eq!(pb.len_words(), 2 + 9 + 6);
        assert_eq!(pb.as_slice()[0], 0x2001_8000);
        assert_eq!(pb.as_slice()[1], 0xCAB5);
        assert_eq!(pb.as_slice()[2], method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_IN_UPPER, 4));
        assert_eq!(pb.as_slice()[10], CE_LAUNCH_MEMCOPY_PIPELINED);
        assert_eq!(pb.as_slice()[16], HOST_SEM_RELEASE_WFI_64BIT);

        let gp = encode_gp_entry(0x0000_0001_0000_1000, pb.len_bytes(), false, 0).unwrap();
        assert_eq!(gp[0], 0x0000_1000);
        assert_eq!(gp[1], 0x01 | ((pb.len_words() as u32) << 10));
        assert_eq!(work_submit_token(2, 5), 0x0002_0005);
        assert_eq!(work_submit_token_gb202(2, 5), 0x4002_0005);

        let mut cpb = PushBuffer::<16>::new();
        assert!(cpb.push_set_object(SUBCH_COMPUTE, classes::BLACKWELL_COMPUTE_B));
        assert!(cpb.push_compute_shader_windows(0x4_0000_0000, 0x8_0000_0000));
        assert!(cpb.push_compute_send_pcas(0x2_0005_0000));
        assert_eq!(cpb.len_words(), 2 + 6 + 3);
        assert_eq!(cpb.as_slice()[1], 0xCEC0);
        assert_eq!(cpb.as_slice()[9], 0x0200_0500);
        assert_eq!(
            cpb.as_slice()[10],
            method_immd(SUBCH_COMPUTE, COMPUTE_SEND_SIGNALING_PCAS2_B, 0x3)
        );
        assert_eq!(encode_gp_entry(0x1000, 0x80_0000, false, 0), None);
        assert!(!cpb.push_compute_send_pcas(1u64 << 40));
    }
}
