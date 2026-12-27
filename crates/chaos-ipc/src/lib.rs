#![no_std]

//! Lock-free SPSC shared-memory IPC layout shared between the bare-metal
//! `unikernel` (Ring 0) and the Linux `host-proxy` over QEMU `ivshmem-plain`.

use core::cell::UnsafeCell;
use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

/// ASCII `"CHAOSIPC"` in big-endian byte order.
pub const SHM_MAGIC: u64 = u64::from_be_bytes(*b"CHAOSIPC");
pub const SHM_VERSION: u32 = 1;

/// Number of 64-byte message slots per SPSC ring (must be a power of two).
pub const RING_CAPACITY: usize = 1024;
const RING_MASK: u32 = (RING_CAPACITY as u32) - 1;

/// Control-plane window size reserved ahead of bulk transfer payloads (1 MiB).
pub const MIN_SHM_SIZE: usize = 1024 * 1024;
/// Byte offset inside the `ivshmem-plain` BAR2 aperture where bulk transfer payloads start (1 MiB).
pub const BULK_OFFSET: usize = MIN_SHM_SIZE;
/// Maximum single bulk transfer chunk size (8 MiB, fits comfortably inside a 16 MiB `ivshmem`).
pub const BULK_CHUNK_MAX: usize = 8 * 1024 * 1024;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestState {
    Offline = 0,
    Booting = 1,
    Ready = 2,
    Faulted = 3,
}

impl GuestState {
    #[inline(always)]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Booting,
            2 => Self::Ready,
            3 => Self::Faulted,
            _ => Self::Offline,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostState {
    Offline = 0,
    Ready = 1,
}

impl HostState {
    #[inline(always)]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Ready,
            _ => Self::Offline,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GspState {
    Skipped = 0,
    Booting = 1,
    Ready = 2,
    Failed = 3,
}

impl GspState {
    #[inline(always)]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Booting,
            2 => Self::Ready,
            3 => Self::Failed,
            _ => Self::Skipped,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsgType {
    Invalid = 0,
    Ping = 1,
    Pong = 2,
    InfoRequest = 3,
    InfoResponse = 4,
    PromptToken = 10,
    OutputToken = 11,
    EndOfStream = 12,
    ModelInit = 20,
    ModelAck = 21,
    ModelChunk = 22,
    ModelFinalize = 23,
    SessionReset = 24,
    TokenStep = 25,
    ErrorResponse = 26,
    Shutdown = 0xFF,
}

impl MsgType {
    #[inline(always)]
    pub fn from_u32(v: u32) -> Self {
        const VALID_MASK: u32 = (1 << 1)
            | (1 << 2)
            | (1 << 3)
            | (1 << 4)
            | (1 << 10)
            | (1 << 11)
            | (1 << 12)
            | (1 << 20)
            | (1 << 21)
            | (1 << 22)
            | (1 << 23)
            | (1 << 24)
            | (1 << 25)
            | (1 << 26);
        let valid = (v <= 26 && ((VALID_MASK >> v) & 1) != 0) || v == 0xFF;
        let disc = if valid { v } else { 0 };
        // SAFETY: `disc` is either 0 (`Invalid`) or a valid `#[repr(u32)]` `MsgType` discriminant.
        unsafe { core::mem::transmute::<u32, Self>(disc) }
    }
}

/// Fixed 64-byte (one cache line) IPC message envelope.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Message {
    pub msg_type: u32,
    pub flags: u32,
    pub seq: u64,
    pub payload: [u8; 48],
}

#[inline(always)]
fn pack_u128(lo: u64, hi: u64) -> u128 {
    (lo as u128) | ((hi as u128) << 64)
}

/// Load bytes `[base .. min(base + 8, len)]` from `src[0..len]`, zero-padded in high bytes.
/// Requires `len >= 8` and `base <= 40`.
#[inline(always)]
unsafe fn load_chunk8(src: *const u8, len: usize, base: usize) -> u64 {
    let max_off = len - 8;
    let off = base.min(max_off);
    // SAFETY: `off <= len - 8`, so `src[off .. off + 8]` is in bounds.
    let raw = unsafe { (src.add(off) as *const u64).read_unaligned() };
    let shift = ((base.wrapping_sub(off) & 7) * 8) as u32;
    let mask = 0u64.wrapping_sub((len > base) as u64);
    (raw >> shift) & mask
}

impl Message {
    pub const ZERO: Self = Self {
        msg_type: 0,
        flags: 0,
        seq: 0,
        payload: [0; 48],
    };

    #[inline(always)]
    pub fn new(msg_type: MsgType, seq: u64, payload: &[u8]) -> Self {
        let len = payload.len().min(48);
        let p = payload.as_ptr();
        let hdr_lo = (msg_type as u32 as u64) | ((len as u64) << 32);
        let v0 = pack_u128(hdr_lo, seq);

        // SAFETY: Every branch only reads within `p[0..len]` and zero-pads `[len..48]`.
        let (v1, v2, v3) = unsafe {
            if len >= 32 {
                let a = (p as *const u128).read_unaligned();
                let b = (p.add(16) as *const u128).read_unaligned();
                let lo = load_chunk8(p, len, 32);
                let hi = load_chunk8(p, len, 40);
                (a, b, pack_u128(lo, hi))
            } else if len >= 8 {
                let q0 = (p as *const u64).read_unaligned();
                let q1 = load_chunk8(p, len, 8);
                let q2 = load_chunk8(p, len, 16);
                let q3 = load_chunk8(p, len, 24);
                (pack_u128(q0, q1), pack_u128(q2, q3), 0u128)
            } else if len >= 4 {
                let lo = (p as *const u32).read_unaligned() as u64;
                let hi = (p.add(len - 4) as *const u32).read_unaligned() as u64;
                let w = lo | (hi << (((len - 4) * 8) as u32));
                (w as u128, 0u128, 0u128)
            } else {
                let w = match len {
                    0 => 0u64,
                    1 => *p as u64,
                    2 => (p as *const u16).read_unaligned() as u64,
                    _ => {
                        ((p as *const u16).read_unaligned() as u64)
                            | ((*p.add(2) as u64) << 16)
                    }
                };
                (w as u128, 0u128, 0u128)
            }
        };

        // SAFETY: `Message` is `#[repr(C, align(64))]` with exact 64-byte layout
        // `(u32, u32, u64, [u8; 48])` matching `[u128; 4]` on little-endian x86_64.
        unsafe { core::mem::transmute::<[u128; 4], Self>([v0, v1, v2, v3]) }
    }

    #[inline(always)]
    pub fn kind(&self) -> MsgType {
        MsgType::from_u32(self.msg_type)
    }

    #[inline(always)]
    pub fn payload_slice(&self) -> &[u8] {
        let len = (self.flags as usize).min(self.payload.len());
        // SAFETY: `len <= self.payload.len()`.
        unsafe { self.payload.get_unchecked(..len) }
    }
}

/// Page-aligned control header placed at offset 0 of the `ivshmem` region.
#[repr(C, align(4096))]
pub struct ShmHeader {
    pub magic: AtomicU64,
    pub version: AtomicU32,
    pub guest_state: AtomicU32,
    pub host_state: AtomicU32,
    pub guest_boot_count: AtomicU32,
    pub gpu_vendor_id: AtomicU32,
    pub gpu_device_id: AtomicU32,
    pub gpu_pmc_boot_0: AtomicU32,
    pub gpu_pmc_boot_42: AtomicU32,
    pub gpu_bar0_addr: AtomicU64,
    pub gpu_bar1_addr: AtomicU64,
    pub gpu_bar1_size: AtomicU64,
    pub gpu_vram_bytes: AtomicU64,
    pub ring_capacity: AtomicU32,
    pub gsp_state: AtomicU32,
    pub dma_pool_mib: AtomicU32,
    pub gpu_temp_mc: AtomicU32,
    pub gpu_power_mw: AtomicU32,
    pub gpu_power_limit_mw: AtomicU32,
    pub gpu_pstate: AtomicU32,
    pub gpu_vram_used_mib: AtomicU32,
    pub gpu_telemetry_seq: AtomicU32,
    pub gpu_mem_temp_mc: AtomicU32,
    pub gpu_gpc_mhz: AtomicU32,
    pub gpu_mclk_mhz: AtomicU32,
    pub gpu_fan_rpm: AtomicU32,
    pub gpu_throttle_mask: AtomicU32,
}

/// Snapshot of live Ring-0 GPU telemetry written by the unikernel into `ShmHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShmGpuTelemetry {
    pub temp_mc: u32,
    pub mem_temp_mc: u32,
    pub power_mw: u32,
    pub power_limit_mw: u32,
    pub gpc_mhz: u32,
    pub mclk_mhz: u32,
    pub fan_rpm: u32,
    pub throttle_mask: u32,
    pub pstate: u32,
    pub vram_used_mib: u32,
    pub seq: u32,
}

#[repr(C, align(64))]
struct CacheLineU32 {
    val: AtomicU32,
}

/// Lock-free single-producer / single-consumer ring buffer of 64-byte messages.
///
/// Producer owns `head`, consumer owns `tail`. Each index sits on its own
/// 64-byte cache line to avoid false sharing across VM exits or host cores.
/// Assumes Write-Back coherent shared memory (standard QEMU `ivshmem-plain`).
#[repr(C, align(64))]
pub struct SpscRing {
    head: CacheLineU32,
    tail: CacheLineU32,
    slots: [UnsafeCell<Message>; RING_CAPACITY],
}

impl SpscRing {
    #[inline]
    pub fn reset(&self) {
        self.head.val.store(0, Ordering::Relaxed);
        self.tail.val.store(0, Ordering::Release);
    }

    /// Push one message into the ring. Returns `Err(msg)` if full.
    #[inline(always)]
    pub fn try_push(&self, msg: Message) -> Result<(), Message> {
        let head = self.head.val.load(Ordering::Relaxed);
        let tail = self.tail.val.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= RING_CAPACITY as u32 {
            return Err(msg);
        }
        let idx = (head & RING_MASK) as usize;
        // SAFETY: Producer exclusively owns slots in `[head, tail + RING_CAPACITY)`.
        // Release store on `head` publishes the slot write to the consumer's Acquire load.
        unsafe {
            let [w0, w1, w2, w3] = core::mem::transmute::<Message, [u128; 4]>(msg);
            let p = self.slots.get_unchecked(idx).get() as *mut u128;
            p.write(w0);
            p.add(1).write(w1);
            p.add(2).write(w2);
            p.add(3).write(w3);
        }
        self.head.val.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Pop one message from the ring. Returns `None` if empty.
    #[inline(always)]
    pub fn try_pop(&self) -> Option<Message> {
        let tail = self.tail.val.load(Ordering::Relaxed);
        let head = self.head.val.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = (tail & RING_MASK) as usize;
        // SAFETY: Consumer exclusively reads slots in `[tail, head)`.
        // Acquire load on `head` observes the producer's write; Release store on `tail`
        // prevents slot reads from sinking past slot reclamation.
        let msg = unsafe {
            let p = self.slots.get_unchecked(idx).get() as *const u128;
            let w0 = p.read();
            let w1 = p.add(1).read();
            let w2 = p.add(2).read();
            let w3 = p.add(3).read();
            self.tail.val.store(tail.wrapping_add(1), Ordering::Release);
            core::mem::transmute::<[u128; 4], Message>([w0, w1, w2, w3])
        };
        Some(msg)
    }

    /// Approximate number of queued messages (clamped if `tail` overtakes a stale `head`).
    #[inline(always)]
    pub fn len(&self) -> u32 {
        let head = self.head.val.load(Ordering::Acquire);
        let tail = self.tail.val.load(Ordering::Acquire);
        let diff = head.wrapping_sub(tail);
        if diff > RING_CAPACITY as u32 {
            0
        } else {
            diff
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Complete shared-memory IPC layout mapped at the base of `ivshmem-plain` BAR2.
#[repr(C, align(4096))]
pub struct ShmLayout {
    pub header: ShmHeader,
    /// Host -> Guest command ring.
    pub h2g: SpscRing,
    /// Guest -> Host response ring.
    pub g2h: SpscRing,
}

const _: () = {
    assert!(size_of::<Message>() == 64);
    assert!(align_of::<Message>() == 64);
    assert!(size_of::<CacheLineU32>() == 64);
    assert!(offset_of!(SpscRing, head) == 0);
    assert!(offset_of!(SpscRing, tail) == 64);
    assert!(offset_of!(SpscRing, slots) == 128);
    assert!(size_of::<ShmHeader>() == 4096);
    assert!(size_of::<ShmLayout>() <= MIN_SHM_SIZE);
    assert!(RING_CAPACITY.is_power_of_two());
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShmError {
    NullPointer,
    Unaligned,
    TooSmall,
}

/// Validate a raw shared-memory base pointer and length, returning a reference
/// to the `ShmLayout` header and SPSC rings.
///
/// # Safety
/// Caller must ensure `base..base+len` does not wrap, points to initialized,
/// Write-Back coherent shared memory mapped for `'a`, and has no conflicting
/// `&mut` aliases.
#[inline]
pub unsafe fn map_layout<'a>(base: *mut u8, len: usize) -> Result<&'a ShmLayout, ShmError> {
    if base.is_null() {
        return Err(ShmError::NullPointer);
    }
    if !(base as usize).is_multiple_of(align_of::<ShmLayout>()) {
        return Err(ShmError::Unaligned);
    }
    if len < size_of::<ShmLayout>() || (base as usize).checked_add(len).is_none() {
        return Err(ShmError::TooSmall);
    }
    Ok(unsafe { &*(base as *const ShmLayout) })
}

impl ShmLayout {
    /// Initialize header and rings from the guest side on boot.
    ///
    /// Invalidates `magic` and marks the guest `Booting` before resetting rings
    /// and clearing prior-boot GPU/telemetry metadata so a live host peer sees a
    /// clean reboot transition.
    pub fn init_guest(&self) {
        self.header.magic.store(0, Ordering::Release);
        self.header
            .guest_state
            .store(GuestState::Booting as u32, Ordering::Release);
        fence(Ordering::SeqCst);

        self.h2g.reset();
        self.g2h.reset();
        self.header.version.store(SHM_VERSION, Ordering::Relaxed);
        self.header
            .ring_capacity
            .store(RING_CAPACITY as u32, Ordering::Relaxed);
        self.header.gpu_vendor_id.store(0, Ordering::Relaxed);
        self.header.gpu_device_id.store(0, Ordering::Relaxed);
        self.header.gpu_pmc_boot_0.store(0, Ordering::Relaxed);
        self.header.gpu_pmc_boot_42.store(0, Ordering::Relaxed);
        self.header.gpu_bar0_addr.store(0, Ordering::Relaxed);
        self.header.gpu_bar1_addr.store(0, Ordering::Relaxed);
        self.header.gpu_bar1_size.store(0, Ordering::Relaxed);
        self.header.gpu_vram_bytes.store(0, Ordering::Relaxed);
        self.header
            .gsp_state
            .store(GspState::Skipped as u32, Ordering::Relaxed);
        self.header.dma_pool_mib.store(0, Ordering::Relaxed);
        self.header.gpu_temp_mc.store(0, Ordering::Relaxed);
        self.header.gpu_power_mw.store(0, Ordering::Relaxed);
        self.header.gpu_power_limit_mw.store(0, Ordering::Relaxed);
        self.header.gpu_pstate.store(0, Ordering::Relaxed);
        self.header.gpu_vram_used_mib.store(0, Ordering::Relaxed);
        self.header.gpu_telemetry_seq.store(0, Ordering::Relaxed);
        self.header.gpu_mem_temp_mc.store(0, Ordering::Relaxed);
        self.header.gpu_gpc_mhz.store(0, Ordering::Relaxed);
        self.header.gpu_mclk_mhz.store(0, Ordering::Relaxed);
        self.header.gpu_fan_rpm.store(0, Ordering::Relaxed);
        self.header.gpu_throttle_mask.store(0, Ordering::Relaxed);
        self.header
            .guest_boot_count
            .fetch_add(1, Ordering::Relaxed);
        // Publish magic last with Release so host sees initialized rings and fields.
        self.header.magic.store(SHM_MAGIC, Ordering::Release);
    }

    #[inline(always)]
    pub fn is_initialized(&self) -> bool {
        self.header.magic.load(Ordering::Acquire) == SHM_MAGIC
            && self.header.version.load(Ordering::Relaxed) == SHM_VERSION
    }

    #[inline(always)]
    pub fn set_guest_state(&self, state: GuestState) {
        self.header
            .guest_state
            .store(state as u32, Ordering::Release);
    }

    #[inline(always)]
    pub fn guest_state(&self) -> GuestState {
        GuestState::from_u32(self.header.guest_state.load(Ordering::Acquire))
    }

    #[inline(always)]
    pub fn set_host_state(&self, state: HostState) {
        self.header
            .host_state
            .store(state as u32, Ordering::Release);
    }

    #[inline(always)]
    pub fn host_state(&self) -> HostState {
        HostState::from_u32(self.header.host_state.load(Ordering::Acquire))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_gpu_info(
        &self,
        vendor_id: u16,
        device_id: u16,
        pmc_boot_0: u32,
        pmc_boot_42: u32,
        bar0_addr: u64,
        bar1_addr: u64,
        bar1_size: u64,
    ) {
        self.header
            .gpu_vendor_id
            .store(vendor_id as u32, Ordering::Relaxed);
        self.header
            .gpu_device_id
            .store(device_id as u32, Ordering::Relaxed);
        self.header
            .gpu_pmc_boot_0
            .store(pmc_boot_0, Ordering::Relaxed);
        self.header
            .gpu_pmc_boot_42
            .store(pmc_boot_42, Ordering::Relaxed);
        self.header
            .gpu_bar0_addr
            .store(bar0_addr, Ordering::Relaxed);
        self.header
            .gpu_bar1_addr
            .store(bar1_addr, Ordering::Relaxed);
        self.header
            .gpu_bar1_size
            .store(bar1_size, Ordering::Release);
    }

    pub fn record_dma_pool_mib(&self, mib: u32) {
        self.header.dma_pool_mib.store(mib, Ordering::Release);
    }

    pub fn record_gsp_state(&self, state: GspState, vram_bytes: u64) {
        self.header
            .gpu_vram_bytes
            .store(vram_bytes, Ordering::Relaxed);
        self.header
            .gsp_state
            .store(state as u32, Ordering::Release);
    }

    pub fn gsp_state(&self) -> GspState {
        GspState::from_u32(self.header.gsp_state.load(Ordering::Acquire))
    }

    /// Publish a consistent telemetry snapshot using an even/odd seqlock.
    pub fn record_gpu_telemetry(&self, snap: ShmGpuTelemetry) {
        let prev = self.header.gpu_telemetry_seq.load(Ordering::Relaxed);
        let odd = (prev & !1).wrapping_add(1);
        self.header.gpu_telemetry_seq.store(odd, Ordering::Relaxed);
        fence(Ordering::Release);

        self.header.gpu_temp_mc.store(snap.temp_mc, Ordering::Relaxed);
        self.header
            .gpu_mem_temp_mc
            .store(snap.mem_temp_mc, Ordering::Relaxed);
        self.header.gpu_power_mw.store(snap.power_mw, Ordering::Relaxed);
        self.header
            .gpu_power_limit_mw
            .store(snap.power_limit_mw, Ordering::Relaxed);
        self.header.gpu_gpc_mhz.store(snap.gpc_mhz, Ordering::Relaxed);
        self.header.gpu_mclk_mhz.store(snap.mclk_mhz, Ordering::Relaxed);
        self.header.gpu_fan_rpm.store(snap.fan_rpm, Ordering::Relaxed);
        self.header
            .gpu_throttle_mask
            .store(snap.throttle_mask, Ordering::Relaxed);
        self.header.gpu_pstate.store(snap.pstate, Ordering::Relaxed);
        self.header
            .gpu_vram_used_mib
            .store(snap.vram_used_mib, Ordering::Relaxed);

        self.header
            .gpu_telemetry_seq
            .store(odd.wrapping_add(1), Ordering::Release);
    }

    /// Invalidate live sensor channels after a telemetry acquisition failure
    /// while preserving static limit/VRAM metadata.
    pub fn invalidate_gpu_telemetry(&self, power_limit_mw: u32, vram_used_mib: u32) {
        self.record_gpu_telemetry(ShmGpuTelemetry {
            power_limit_mw,
            pstate: u32::MAX,
            vram_used_mib,
            ..Default::default()
        });
    }

    /// Read a tear-free telemetry snapshot (bounded seqlock retry).
    pub fn read_gpu_telemetry(&self) -> ShmGpuTelemetry {
        for _ in 0..64 {
            let seq1 = self.header.gpu_telemetry_seq.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let snap = ShmGpuTelemetry {
                temp_mc: self.header.gpu_temp_mc.load(Ordering::Relaxed),
                mem_temp_mc: self.header.gpu_mem_temp_mc.load(Ordering::Relaxed),
                power_mw: self.header.gpu_power_mw.load(Ordering::Relaxed),
                power_limit_mw: self.header.gpu_power_limit_mw.load(Ordering::Relaxed),
                gpc_mhz: self.header.gpu_gpc_mhz.load(Ordering::Relaxed),
                mclk_mhz: self.header.gpu_mclk_mhz.load(Ordering::Relaxed),
                fan_rpm: self.header.gpu_fan_rpm.load(Ordering::Relaxed),
                throttle_mask: self.header.gpu_throttle_mask.load(Ordering::Relaxed),
                pstate: self.header.gpu_pstate.load(Ordering::Relaxed),
                vram_used_mib: self.header.gpu_vram_used_mib.load(Ordering::Relaxed),
                seq: seq1 >> 1,
            };
            fence(Ordering::Acquire);
            let seq2 = self.header.gpu_telemetry_seq.load(Ordering::Relaxed);
            if seq1 == seq2 {
                return snap;
            }
            core::hint::spin_loop();
        }
        ShmGpuTelemetry::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::alloc::{Layout, alloc_zeroed, dealloc};

    #[test]
    fn ring_full_empty_and_wraparound() {
        let layout = Layout::from_size_align(size_of::<ShmLayout>(), align_of::<ShmLayout>()).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) };
        let shm = unsafe { map_layout(ptr, size_of::<ShmLayout>()).unwrap() };
        shm.init_guest();
        assert!(shm.is_initialized());

        // Fill to exact capacity, verify backpressure, drain half, wrap around.
        for i in 0..RING_CAPACITY as u64 {
            let m = Message::new(MsgType::Ping, i, b"ping");
            assert!(shm.h2g.try_push(m).is_ok());
        }
        assert!(shm.h2g.try_push(Message::new(MsgType::Ping, 9999, b"x")).is_err());

        for i in 0..(RING_CAPACITY / 2) as u64 {
            let m = shm.h2g.try_pop().unwrap();
            assert_eq!(m.seq, i);
            assert_eq!(m.payload_slice(), b"ping");
        }
        for i in 0..(RING_CAPACITY / 2) as u64 {
            let m = Message::new(MsgType::Pong, 10_000 + i, b"pong");
            assert!(shm.h2g.try_push(m).is_ok());
        }
        for i in (RING_CAPACITY / 2) as u64..RING_CAPACITY as u64 {
            assert_eq!(shm.h2g.try_pop().unwrap().seq, i);
        }
        for i in 0..(RING_CAPACITY / 2) as u64 {
            assert_eq!(shm.h2g.try_pop().unwrap().seq, 10_000 + i);
        }
        assert!(shm.h2g.try_pop().is_none());

        // Verify seqlock telemetry round-trip and clean reboot reset.
        shm.record_gpu_telemetry(ShmGpuTelemetry {
            temp_mc: 62_000,
            mem_temp_mc: 70_000,
            power_mw: 310_000,
            power_limit_mw: 450_000,
            gpc_mhz: 2745,
            mclk_mhz: 14001,
            fan_rpm: 1920,
            throttle_mask: 0x04,
            pstate: 1,
            vram_used_mib: 24_576,
            seq: 0,
        });
        let t = shm.read_gpu_telemetry();
        assert_eq!(t.temp_mc, 62_000);
        assert_eq!(t.mem_temp_mc, 70_000);
        assert_eq!(t.gpc_mhz, 2745);
        assert_eq!(t.mclk_mhz, 14001);
        assert_eq!(t.fan_rpm, 1920);
        assert_eq!(t.throttle_mask, 0x04);
        assert_eq!(t.power_limit_mw, 450_000);
        assert_eq!(t.vram_used_mib, 24_576);
        assert_eq!(t.seq, 1);

        shm.invalidate_gpu_telemetry(450_000, 24_576);
        let stale = shm.read_gpu_telemetry();
        assert_eq!(stale.temp_mc, 0);
        assert_eq!(stale.power_mw, 0);
        assert_eq!(stale.power_limit_mw, 450_000);
        assert_eq!(stale.pstate, u32::MAX);
        assert_eq!(stale.vram_used_mib, 24_576);
        assert_eq!(stale.seq, 2);

        shm.init_guest();
        assert_eq!(shm.read_gpu_telemetry().seq, 0);
        assert_eq!(shm.gsp_state(), GspState::Skipped);

        unsafe { dealloc(ptr, layout) };
    }

    #[test]
    fn message_new_all_lengths_and_zero_padding() {
        let mut src = [0u8; 64];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(1);
        }
        for len in 0..=64 {
            let msg = Message::new(MsgType::TokenStep, len as u64, &src[..len]);
            let expected_len = len.min(48);
            assert_eq!(msg.kind(), MsgType::TokenStep);
            assert_eq!(msg.seq, len as u64);
            assert_eq!(msg.flags as usize, expected_len);
            assert_eq!(msg.payload_slice(), &src[..expected_len]);
            assert!(msg.payload[expected_len..].iter().all(|&b| b == 0));
        }
    }
}
