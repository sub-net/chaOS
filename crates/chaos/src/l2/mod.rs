//! Raw Layer-2 Ethernet fabric (`feature = "l2-fabric"`): zero-IP, zero-TCP
//! VirtIO-net 1.0 DMA frame transport using IEEE Local Experimental EtherType `0x88B5`.
//!
//! Designed for dedicated MikroTik hardware-switched L2 VLANs (MTU 9000 jumbo frames)
//! connecting `chaOS` unikernels across Proxmox VE hosts with zero L3 attack surface
//! and sub-50 us wire-speed replication / RPC.

mod crc32_simd;

use chaos_dma::DmaAllocator;
use chaos_pci::{Ecam, PciDevice};

pub use crc32_simd::crc32;
use crc32_simd::crc32_ge16;
#[cfg(target_arch = "x86_64")]
use crc32_simd::{encode_fused_avx512, simd_tier, simd_tier_is_avx512};

use crate::virtio::net_rings::{
    ETH_HDR_LEN, VIRTIO_NET_HDR_LEN, VirtioNetRxRing as RxRing, VirtioNetTxRing as TxRing,
    init_virtio_net_rings,
};

/// IEEE 802 Local Experimental EtherType 1 used by `chaOS` raw L2 fabric frames.
pub const ETHERTYPE_CHAOS_FABRIC: u16 = 0x88B5;
/// Ethernet broadcast destination MAC (`ff:ff:ff:ff:ff:ff`).
pub const BROADCAST_MAC: [u8; 6] = [0xFF; 6];
/// 2-byte `chaOS` fabric protocol magic (`"CF"`).
pub const FABRIC_MAGIC: [u8; 2] = *b"CF";
/// Current `chaOS` fabric wire header version.
pub const FABRIC_VERSION: u8 = 1;

/// `magic(2) + version(1) + msg_type(1) + cluster_id(2) + payload_len(2) + seq(8)`.
pub const FABRIC_HDR_LEN: usize = 16;
/// Trailing IEEE 802.3 CRC32 integrity tag.
pub const FABRIC_CRC_LEN: usize = 4;

const MIN_FRAME_LEN: usize = ETH_HDR_LEN + FABRIC_HDR_LEN + FABRIC_CRC_LEN; // 34

/// Little-endian 5-byte prefix at `frame[12..17]`:
/// `[0x88, 0xB5, b'C', b'F', FABRIC_VERSION]` = `0x0000_0001_4643_B588`.
const EXPECTED_HDR_5B_MASK: u64 = 0x0000_00FF_FFFF_FFFF;
const EXPECTED_HDR_5B_VAL: u64 = 0x0000_0001_4643_B588;
const FABRIC_HDR_PREFIX_U64: u64 =
    (FABRIC_MAGIC[0] as u64) | ((FABRIC_MAGIC[1] as u64) << 8) | ((FABRIC_VERSION as u64) << 16);

/// Decoded zero-copy view of one received `chaOS` raw L2 fabric frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FabricFrame<'a> {
    pub src_mac: [u8; 6],
    pub dst_mac: [u8; 6],
    pub msg_type: u8,
    pub cluster_id: u16,
    pub seq: u64,
    pub payload: &'a [u8],
}

#[inline(always)]
fn pack_fabric_hdr_lo(cluster_id: u16, msg_type: u8, payload_len: usize) -> u64 {
    FABRIC_HDR_PREFIX_U64
        | ((msg_type as u64) << 24)
        | ((cluster_id as u64) << 32)
        | ((payload_len as u64) << 48)
}

#[inline(always)]
unsafe fn write_eth_header(dst_ptr: *mut u8, dst_mac: [u8; 6], src_mac: [u8; 6]) {
    unsafe {
        core::ptr::copy_nonoverlapping(dst_mac.as_ptr(), dst_ptr, 6);
        core::ptr::copy_nonoverlapping(src_mac.as_ptr(), dst_ptr.add(6), 6);
        core::ptr::write_unaligned(dst_ptr.add(12) as *mut u16, ETHERTYPE_CHAOS_FABRIC.to_be());
    }
}

/// Write Ethernet II header, `chaOS` fabric header, and trailing CRC32 around a payload
/// already placed at `dst[ETH_HDR_LEN + FABRIC_HDR_LEN..][..payload_len]`.
#[inline]
fn write_fabric_envelope(
    dst: &mut [u8],
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    cluster_id: u16,
    msg_type: u8,
    seq: u64,
    payload_len: usize,
) -> usize {
    let p_end = ETH_HDR_LEN + FABRIC_HDR_LEN + payload_len;
    let total = p_end + FABRIC_CRC_LEN;
    debug_assert!(dst.len() >= total);
    let hdr_lo = pack_fabric_hdr_lo(cluster_id, msg_type, payload_len);
    unsafe {
        let p = dst.as_mut_ptr();
        write_eth_header(p, dst_mac, src_mac);
        core::ptr::write_unaligned(p.add(ETH_HDR_LEN) as *mut u64, hdr_lo.to_le());
        core::ptr::write_unaligned(p.add(ETH_HDR_LEN + 8) as *mut u64, seq.to_le());
        let sum = crc32_ge16(p.add(ETH_HDR_LEN), FABRIC_HDR_LEN + payload_len);
        core::ptr::write_unaligned(p.add(p_end) as *mut u32, sum.to_le());
    }
    total
}

/// Encode a payload via `write_payload` directly into `dst` with an upfront bounds check
/// guaranteeing `dst.len() >= MIN_FRAME_LEN` before writing any envelope bytes.
#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_with_envelope<F>(
    dst: &mut [u8],
    max_payload: usize,
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    cluster_id: u16,
    msg_type: u8,
    seq: u64,
    write_payload: F,
) -> Option<usize>
where
    F: FnOnce(&mut [u8]) -> Option<usize>,
{
    if dst.len() < MIN_FRAME_LEN {
        return None;
    }
    let p_start = ETH_HDR_LEN + FABRIC_HDR_LEN;
    let avail = (dst.len() - MIN_FRAME_LEN).min(max_payload);
    let payload_len = write_payload(&mut dst[p_start..p_start + avail])?;
    if payload_len > avail || payload_len > u16::MAX as usize {
        return None;
    }
    Some(write_fabric_envelope(
        dst,
        dst_mac,
        src_mac,
        cluster_id,
        msg_type,
        seq,
        payload_len,
    ))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_fabric_frame_slow(
    dst: &mut [u8],
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    cluster_id: u16,
    msg_type: u8,
    seq: u64,
    payload: &[u8],
    hdr_lo: u64,
) -> usize {
    let plen = payload.len();
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == 3 {
        unsafe {
            let dp = dst.as_mut_ptr();
            write_eth_header(dp, dst_mac, src_mac);
            encode_fused_avx512(dp.add(ETH_HDR_LEN), payload.as_ptr(), plen, hdr_lo, seq);
        }
        return MIN_FRAME_LEN + plen;
    }

    let _ = hdr_lo;
    unsafe {
        let dp = dst.as_mut_ptr();
        core::ptr::copy_nonoverlapping(
            payload.as_ptr(),
            dp.add(ETH_HDR_LEN + FABRIC_HDR_LEN),
            plen,
        );
    }
    write_fabric_envelope(dst, dst_mac, src_mac, cluster_id, msg_type, seq, plen)
}

/// Encode a complete Ethernet + `chaOS` fabric frame (`0x88B5`) into `dst`, returning total bytes written.
#[inline]
pub fn encode_fabric_frame(
    dst: &mut [u8],
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    cluster_id: u16,
    msg_type: u8,
    seq: u64,
    payload: &[u8],
) -> Option<usize> {
    let plen = payload.len();
    if plen > u16::MAX as usize {
        return None;
    }
    let total = MIN_FRAME_LEN + plen;
    if dst.len() < total {
        return None;
    }

    let hdr_lo = pack_fabric_hdr_lo(cluster_id, msg_type, plen);

    #[cfg(target_arch = "x86_64")]
    if simd_tier_is_avx512() {
        // SAFETY: `dst.len() >= 34 + plen`, `payload.len() == plen`, and Tier 3 CPUID + XCR0
        // verified AVX2 + AVX-512F/DQ/BW/VL/VBMI + VPCLMULQDQ.
        unsafe {
            let dp = dst.as_mut_ptr();
            write_eth_header(dp, dst_mac, src_mac);
            encode_fused_avx512(dp.add(ETH_HDR_LEN), payload.as_ptr(), plen, hdr_lo, seq);
        }
        return Some(total);
    }

    Some(encode_fabric_frame_slow(
        dst, dst_mac, src_mac, cluster_id, msg_type, seq, payload, hdr_lo,
    ))
}

/// Decode and CRC32-validate a raw Ethernet frame as a `chaOS` fabric (`0x88B5`) message.
#[inline(always)]
pub fn decode_fabric_frame(frame: &[u8]) -> Option<FabricFrame<'_>> {
    let flen = frame.len();
    if flen < MIN_FRAME_LEN {
        return None;
    }

    let ptr = frame.as_ptr();
    // SAFETY: `flen >= 34`, so bytes `0..34` are strictly in-bounds.
    let w12 = unsafe { u64::from_le(core::ptr::read_unaligned(ptr.add(12) as *const u64)) };
    if (w12 & EXPECTED_HDR_5B_MASK) != EXPECTED_HDR_5B_VAL {
        return None;
    }

    let payload_len =
        unsafe { u16::from_le(core::ptr::read_unaligned(ptr.add(20) as *const u16)) } as usize;
    if payload_len > flen - MIN_FRAME_LEN {
        return None;
    }

    let crc_len = FABRIC_HDR_LEN + payload_len;
    let p_end = ETH_HDR_LEN + crc_len;
    let expected = unsafe { u32::from_le(core::ptr::read_unaligned(ptr.add(p_end) as *const u32)) };
    if crc32_ge16(unsafe { ptr.add(ETH_HDR_LEN) }, crc_len) != expected {
        return None;
    }

    let msg_type = (w12 >> 40) as u8;
    let cluster_id = (w12 >> 48) as u16;
    let seq = unsafe { u64::from_le(core::ptr::read_unaligned(ptr.add(22) as *const u64)) };
    let mut dst_mac = [0u8; 6];
    let mut src_mac = [0u8; 6];
    unsafe {
        core::ptr::copy_nonoverlapping(ptr, dst_mac.as_mut_ptr(), 6);
        core::ptr::copy_nonoverlapping(ptr.add(6), src_mac.as_mut_ptr(), 6);
    }

    Some(FabricFrame {
        src_mac,
        dst_mac,
        msg_type,
        cluster_id,
        seq,
        payload: unsafe {
            core::slice::from_raw_parts(ptr.add(ETH_HDR_LEN + FABRIC_HDR_LEN), payload_len)
        },
    })
}

/// Device abstraction for raw Layer-2 Ethernet frames (`VirtioL2Device`, `dwmac::DwmacDriver`, etc.).
pub trait RawFrameDevice {
    fn mac(&self) -> [u8; 6];
    fn ip_mtu(&self) -> usize;
    fn has_rx_ready(&self) -> bool;

    fn rx_irq_capable(&self) -> bool {
        false
    }

    fn set_rx_irq(&mut self, _enable: bool) {}

    /// Write one raw Ethernet II frame directly into a free TX DMA slot without ringing
    /// the doorbell (call [`Self::flush_tx`] after a burst).
    fn tx_enqueue_with<F>(&mut self, write_frame: F) -> bool
    where
        F: FnOnce(&mut [u8]) -> Option<usize>;

    /// Ring the TX doorbell for frames queued via [`Self::tx_enqueue_with`].
    fn flush_tx(&mut self);

    /// Poll completed RX frames and invoke `on_raw_frame` with each raw Ethernet II slice.
    fn poll_rx_frames<F>(&mut self, on_raw_frame: F) -> usize
    where
        F: FnMut(&[u8]);
}

/// VirtIO-net 1.0 PCI DMA backend implementing [`RawFrameDevice`].
pub struct VirtioL2Device {
    pub pci: PciDevice,
    mac: [u8; 6],
    ip_mtu: usize,
    rx: RxRing,
    tx: TxRing,
}

impl RawFrameDevice for VirtioL2Device {
    #[inline]
    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    #[inline]
    fn ip_mtu(&self) -> usize {
        self.ip_mtu
    }

    #[inline]
    fn has_rx_ready(&self) -> bool {
        self.rx.queue.has_used()
    }

    #[inline]
    fn rx_irq_capable(&self) -> bool {
        self.rx.queue.irq_capable()
    }

    #[inline]
    fn set_rx_irq(&mut self, enable: bool) {
        self.rx.queue.set_interrupts(enable);
    }

    fn tx_enqueue_with<F>(&mut self, write_frame: F) -> bool
    where
        F: FnOnce(&mut [u8]) -> Option<usize>,
    {
        let Some(desc_idx) = self.tx.pop_free() else {
            return false;
        };
        let frame_len = {
            let slot = self.tx.slot_slice_mut(desc_idx);
            if slot.len() < VIRTIO_NET_HDR_LEN + MIN_FRAME_LEN {
                None
            } else {
                slot[..VIRTIO_NET_HDR_LEN].fill(0);
                write_frame(&mut slot[VIRTIO_NET_HDR_LEN..])
            }
        };
        let Some(frame_len) = frame_len else {
            self.tx.push_free(desc_idx);
            return false;
        };
        let phys = self.tx.slot_phys(desc_idx);
        let total = (VIRTIO_NET_HDR_LEN + frame_len) as u32;
        self.tx.queue.push_desc(desc_idx, phys, total, false);
        self.tx.dirty = true;
        true
    }

    #[inline]
    fn flush_tx(&mut self) {
        self.tx.flush_notify();
    }

    fn poll_rx_frames<F>(&mut self, mut on_raw_frame: F) -> usize
    where
        F: FnMut(&[u8]),
    {
        self.tx.reclaim();
        let mut count = 0usize;
        let mut recycled = 0usize;
        while let Some((rx_idx, used_len)) = self.rx.queue.poll_used() {
            let frame_len = (used_len as usize).saturating_sub(VIRTIO_NET_HDR_LEN);
            let max_frame = self.rx.slot_size.saturating_sub(VIRTIO_NET_HDR_LEN);
            let end = VIRTIO_NET_HDR_LEN + frame_len.min(max_frame);
            {
                let raw = &self.rx.slot_slice(rx_idx)[VIRTIO_NET_HDR_LEN..end];
                on_raw_frame(raw);
            }
            self.rx.recycle_no_notify(rx_idx);
            recycled += 1;
            count += 1;
        }
        if recycled > 0 {
            self.rx.notify();
        }
        count
    }
}

/// Polling zero-IP raw Layer-2 Ethernet fabric over any [`RawFrameDevice`]
/// (defaults to `VirtioL2Device`; also supports `dwmac::DwmacDriver`).
pub struct L2Fabric<D: RawFrameDevice = VirtioL2Device> {
    dev: D,
    mac: [u8; 6],
    ip_mtu: usize,
    tx_seq: u64,
    tx_frames: u64,
    rx_frames: u64,
    rx_dropped: u64,
}

impl<D: RawFrameDevice> L2Fabric<D> {
    /// Wrap any initialized [`RawFrameDevice`] as a `chaOS` raw Layer-2 fabric endpoint.
    pub fn from_device(dev: D) -> Self {
        let mac = dev.mac();
        let ip_mtu = dev.ip_mtu();
        Self {
            dev,
            mac,
            ip_mtu,
            tx_seq: 0,
            tx_frames: 0,
            rx_frames: 0,
            rx_dropped: 0,
        }
    }

    pub fn device(&self) -> &D {
        &self.dev
    }

    pub fn device_mut(&mut self) -> &mut D {
        &mut self.dev
    }

    #[inline]
    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    #[inline]
    pub fn ip_mtu(&self) -> usize {
        self.ip_mtu
    }

    /// Maximum single-frame payload bytes (e.g. `8980` bytes on an MTU 9000 fabric VLAN).
    #[inline]
    pub fn max_payload_len(&self) -> usize {
        self.ip_mtu.saturating_sub(FABRIC_HDR_LEN + FABRIC_CRC_LEN)
    }

    #[inline]
    pub fn tx_frames(&self) -> u64 {
        self.tx_frames
    }

    #[inline]
    pub fn rx_frames(&self) -> u64 {
        self.rx_frames
    }

    #[inline]
    pub fn rx_dropped(&self) -> u64 {
        self.rx_dropped
    }

    /// Return `true` when at least one completed RX frame is waiting.
    #[inline]
    pub fn has_rx_ready(&self) -> bool {
        self.dev.has_rx_ready()
    }

    /// Return `true` when the RX path is wired to an interrupt wakeup vector.
    #[inline]
    pub fn rx_irq_capable(&self) -> bool {
        self.dev.rx_irq_capable()
    }

    /// Enable (`true`) or suppress (`false`) RX interrupt wakeups.
    #[inline]
    pub fn set_rx_irq(&mut self, enable: bool) {
        self.dev.set_rx_irq(enable);
    }

    /// Encode a payload directly into a TX DMA slot (zero intermediate copy) and ring the doorbell.
    #[inline]
    pub fn send_with<F>(
        &mut self,
        dst_mac: [u8; 6],
        cluster_id: u16,
        msg_type: u8,
        write_payload: F,
    ) -> Option<u64>
    where
        F: FnOnce(&mut [u8]) -> Option<usize>,
    {
        let seq = self.send_with_queued(dst_mac, cluster_id, msg_type, write_payload)?;
        self.flush_tx();
        Some(seq)
    }

    /// Encode a payload directly into a TX DMA slot without ringing the doorbell yet.
    ///
    /// Call [`Self::flush_tx`] after queuing a burst of frames to amortize doorbell cost.
    pub fn send_with_queued<F>(
        &mut self,
        dst_mac: [u8; 6],
        cluster_id: u16,
        msg_type: u8,
        write_payload: F,
    ) -> Option<u64>
    where
        F: FnOnce(&mut [u8]) -> Option<usize>,
    {
        let max_payload = self.max_payload_len();
        let seq = self.tx_seq.wrapping_add(1);
        let mac = self.mac;
        let ok = self.dev.tx_enqueue_with(|dst| {
            encode_with_envelope(
                dst,
                max_payload,
                dst_mac,
                mac,
                cluster_id,
                msg_type,
                seq,
                write_payload,
            )
        });
        if !ok {
            return None;
        }
        self.tx_seq = seq;
        self.tx_frames = self.tx_frames.saturating_add(1);
        Some(seq)
    }

    /// Ring the TX doorbell for all frames queued via [`Self::send_with_queued`] or [`Self::send_queued`].
    #[inline]
    pub fn flush_tx(&mut self) {
        self.dev.flush_tx();
    }

    /// Queue one `chaOS` raw L2 fabric frame (`0x88B5`) to `dst_mac` without ringing the TX doorbell.
    #[inline]
    pub fn send_queued(
        &mut self,
        dst_mac: [u8; 6],
        cluster_id: u16,
        msg_type: u8,
        payload: &[u8],
    ) -> Option<u64> {
        let max_payload = self.max_payload_len();
        if payload.len() > max_payload {
            return None;
        }
        let seq = self.tx_seq.wrapping_add(1);
        let mac = self.mac;
        let ok = self.dev.tx_enqueue_with(|dst| {
            encode_fabric_frame(dst, dst_mac, mac, cluster_id, msg_type, seq, payload)
        });
        if !ok {
            return None;
        }
        self.tx_seq = seq;
        self.tx_frames = self.tx_frames.saturating_add(1);
        Some(seq)
    }

    /// Transmit one `chaOS` raw L2 fabric frame (`0x88B5`) to `dst_mac`.
    /// Returns the assigned monotonic sequence number on success.
    #[inline]
    pub fn send(
        &mut self,
        dst_mac: [u8; 6],
        cluster_id: u16,
        msg_type: u8,
        payload: &[u8],
    ) -> Option<u64> {
        let seq = self.send_queued(dst_mac, cluster_id, msg_type, payload)?;
        self.flush_tx();
        Some(seq)
    }

    /// Queue one broadcast `chaOS` raw L2 fabric frame without ringing the TX doorbell.
    #[inline]
    pub fn broadcast_queued(
        &mut self,
        cluster_id: u16,
        msg_type: u8,
        payload: &[u8],
    ) -> Option<u64> {
        self.send_queued(BROADCAST_MAC, cluster_id, msg_type, payload)
    }

    /// Broadcast one `chaOS` raw L2 fabric frame across the dedicated L2 VLAN.
    #[inline]
    pub fn broadcast(&mut self, cluster_id: u16, msg_type: u8, payload: &[u8]) -> Option<u64> {
        self.send(BROADCAST_MAC, cluster_id, msg_type, payload)
    }

    /// Poll RX rings and invoke `on_frame` for every valid `0x88B5` fabric frame addressed
    /// to our unicast MAC or broadcast.
    pub fn poll_recv<F>(&mut self, mut on_frame: F) -> usize
    where
        F: FnMut(FabricFrame<'_>),
    {
        let mac = self.mac;
        let mut delivered = 0usize;
        let mut rx_ok = 0u64;
        let mut rx_drop = 0u64;
        self.dev.poll_rx_frames(|raw| {
            if let Some(frame) = decode_fabric_frame(raw) {
                if frame.src_mac != mac
                    && (frame.dst_mac == mac || frame.dst_mac == BROADCAST_MAC)
                {
                    rx_ok = rx_ok.saturating_add(1);
                    delivered += 1;
                    on_frame(frame);
                }
            } else {
                rx_drop = rx_drop.saturating_add(1);
            }
        });
        self.rx_frames = self.rx_frames.saturating_add(rx_ok);
        self.rx_dropped = self.rx_dropped.saturating_add(rx_drop);
        delivered
    }
}

/// Probe and initialize a `virtio-net-pci` NIC in pure raw Layer-2 fabric mode.
pub fn init_l2_fabric(ecam: &Ecam, pci: PciDevice, dma: &mut DmaAllocator) -> Option<L2Fabric> {
    let rings = init_virtio_net_rings(ecam, pci, [0x52, 0x54, 0x00, 0x88, 0xB5, 0x01], dma)?;
    let mac = rings.mac;
    let ip_mtu = rings.ip_mtu;
    let rx_irq = rings.rx_irq;

    let fabric = L2Fabric::from_device(VirtioL2Device {
        pci,
        mac,
        ip_mtu,
        rx: rings.rx,
        tx: rings.tx,
    });

    crate::kprintln!(
        "[l2]   virtio-net {:02x}:{:02x}.{} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} mtu={} ethertype={:#06x} max_payload={}B msix={} (raw L2 fabric ready)",
        pci.addr.bus,
        pci.addr.dev,
        pci.addr.func,
        mac[0],
        mac[1],
        mac[2],
        mac[3],
        mac[4],
        mac[5],
        ip_mtu,
        ETHERTYPE_CHAOS_FABRIC,
        fabric.max_payload_len(),
        if rx_irq { "on" } else { "off" },
    );
    Some(fabric)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::{SplitVirtqueue, VirtqDesc, net_rings::QUEUE_SIZE};
    use chaos_dma::PAGE_SIZE;
    use chaos_pci::PciAddr;
    use crc32_simd::crc32_scalar_update;
    #[cfg(target_arch = "x86_64")]
    use crc32_simd::crc32_pclmul_sse;

    #[test]
    fn fabric_frame_roundtrip_and_crc_tamper_rejection() {
        let mut wire = [0u8; 256];
        let src = [0x02, 0xca, 0xfe, 0x00, 0x00, 0x01];
        let dst = BROADCAST_MAC;
        let payload = b"wal-record-payload-42";

        let n = encode_fabric_frame(&mut wire, dst, src, 7, 1, 99, payload).unwrap();
        let dec = decode_fabric_frame(&wire[..n]).unwrap();
        assert_eq!(dec.src_mac, src);
        assert_eq!(dec.dst_mac, dst);
        assert_eq!(dec.cluster_id, 7);
        assert_eq!(dec.msg_type, 1);
        assert_eq!(dec.seq, 99);
        assert_eq!(dec.payload, payload);

        // Flip 1 bit in payload -> CRC32 must reject
        wire[ETH_HDR_LEN + FABRIC_HDR_LEN] ^= 0x01;
        assert_eq!(decode_fabric_frame(&wire[..n]), None);
    }

    #[test]
    fn encode_with_envelope_rejects_undersized_buffer() {
        let src = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
        for len in 0..MIN_FRAME_LEN {
            let mut buf = [0xAAu8; MIN_FRAME_LEN];
            let mut called = false;
            let res = encode_with_envelope(
                &mut buf[..len],
                1500,
                BROADCAST_MAC,
                src,
                1,
                1,
                1,
                |_| {
                    called = true;
                    Some(0)
                },
            );
            assert_eq!(res, None, "must reject dst.len()={len} < MIN_FRAME_LEN");
            assert!(!called, "must not invoke callback on undersized buffer");
            assert!(buf.iter().all(|&b| b == 0xAA), "must not touch buffer");
        }
    }

    #[test]
    fn tx_burst_sets_dirty_and_flushes_doorbell_on_ring_full() {
        let mut rx_desc = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; 2];
        let mut rx_avail = [0u8; 64];
        let mut rx_used = [0u8; 64];
        let mut rx_notify = 0xFFFFu16;

        let mut tx_desc = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; 2];
        let mut tx_avail = [0u8; 64];
        let mut tx_used = [0u8; 64];
        let mut tx_notify = 0xFFFFu16;

        let mut arena = [0u8; 4 * PAGE_SIZE];
        let mut dma = unsafe { DmaAllocator::new(arena.as_mut_ptr() as u64, arena.len() as u64) };
        let rx_pool = dma.alloc_zeroed(2 * 2048, PAGE_SIZE).unwrap();
        let tx_pool = dma.alloc_zeroed(2 * 2048, PAGE_SIZE).unwrap();

        let rx_queue = unsafe {
            SplitVirtqueue::new_for_test(
                0,
                2,
                rx_desc.as_mut_ptr(),
                rx_avail.as_mut_ptr(),
                rx_used.as_mut_ptr(),
                (&mut rx_notify as *mut u16) as usize,
            )
        };
        let tx_queue = unsafe {
            SplitVirtqueue::new_for_test(
                1,
                2,
                tx_desc.as_mut_ptr(),
                tx_avail.as_mut_ptr(),
                tx_used.as_mut_ptr(),
                (&mut tx_notify as *mut u16) as usize,
            )
        };

        let mut free_stack = [0u16; QUEUE_SIZE];
        free_stack[0] = 0;
        free_stack[1] = 1;

        let mut fabric = L2Fabric::from_device(VirtioL2Device {
            pci: PciDevice {
                addr: PciAddr {
                    bus: 0,
                    dev: 0,
                    func: 0,
                },
                vendor_id: 0x1AF4,
                device_id: 0x1041,
                class_code: 0x02,
                subclass: 0x00,
                prog_if: 0,
                header_type: 0,
            },
            mac: [0x02, 0xca, 0xfe, 0x00, 0x00, 0x01],
            ip_mtu: 1500,
            rx: RxRing {
                queue: rx_queue,
                pool: rx_pool,
                slots: 2,
                slot_size: 2048,
                defer_notify: false,
                dirty: false,
            },
            tx: TxRing {
                queue: tx_queue,
                pool: tx_pool,
                slots: 2,
                slot_size: 2048,
                free_stack,
                free_count: 2,
                defer_notify: false,
                dirty: false,
            },
        });

        // Queue two frames without flushing: ring becomes full, dirty is set, doorbell not yet rung.
        assert_eq!(fabric.send_queued(BROADCAST_MAC, 1, 1, b"frame-1"), Some(1));
        assert!(fabric.dev.tx.dirty);
        assert_eq!(
            fabric.send_with_queued(BROADCAST_MAC, 1, 2, |buf| {
                buf[..7].copy_from_slice(b"frame-2");
                Some(7)
            }),
            Some(2)
        );
        assert!(fabric.dev.tx.dirty);
        assert_eq!(unsafe { core::ptr::read_volatile(&tx_notify) }, 0xFFFF);

        // Third queued frame hits free_count == 0; pop_free must ring the TX doorbell
        // because dirty == true, clearing dirty so the NIC can reclaim slots.
        assert_eq!(fabric.send_queued(BROADCAST_MAC, 1, 3, b"frame-3"), None);
        assert_eq!(unsafe { core::ptr::read_volatile(&tx_notify) }, 1);
        assert!(!fabric.dev.tx.dirty);

        // Subsequent flush_tx is a no-op once dirty is cleared.
        unsafe { core::ptr::write_volatile(&mut tx_notify, 0xFFFF) };
        fabric.flush_tx();
        assert_eq!(unsafe { core::ptr::read_volatile(&tx_notify) }, 0xFFFF);
    }

    #[test]
    fn crc32_tiers_match_scalar_all_lengths() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        let mut buf = [0u8; 4096];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i.wrapping_mul(73).wrapping_add(19) ^ (i >> 3)) as u8;
        }
        for len in 0..=600 {
            let exp = crc32_scalar_update(0, &buf[..len]);
            assert_eq!(crc32(&buf[..len]), exp, "crc32 mismatch len={len}");
            #[cfg(target_arch = "x86_64")]
            if len >= 16 && simd_tier() >= 2 {
                let sse = unsafe { crc32_pclmul_sse(buf.as_ptr(), len) };
                assert_eq!(sse, exp, "sse crc32 mismatch len={len}");
            }
        }
        for &len in &[1024usize, 1480, 2048, 2049, 2500, 4096] {
            let exp = crc32_scalar_update(0, &buf[..len]);
            assert_eq!(crc32(&buf[..len]), exp, "crc32 mismatch len={len}");
        }
        // Exhaustive sparse 4-term fold boundary & alignment verification
        let mut big = [0u8; 18500];
        for (i, b) in big.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131).wrapping_add(7) ^ (i >> 5)) as u8;
        }
        for off in [0usize, 1, 7, 14, 15, 31, 32, 47, 63] {
            for &len in &[
                8064usize, 8128, 8192, 8208, 8832, 8959, 8960, 8975, 8976, 8995, 8996, 9024, 10000,
                18000,
            ] {
                let slice = &big[off..off + len];
                let exp = crc32_scalar_update(0, slice);
                assert_eq!(
                    crc32(slice),
                    exp,
                    "sparse crc32 mismatch off={off} len={len}"
                );
            }
        }
    }
}
