//! Raw Layer-2 Ethernet fabric (`feature = "l2-fabric"`): zero-IP, zero-TCP
//! VirtIO-net 1.0 DMA frame transport using IEEE Local Experimental EtherType `0x88B5`.
//!
//! Designed for dedicated MikroTik hardware-switched L2 VLANs (MTU 9000 jumbo frames)
//! connecting `chaOS` unikernels across Proxmox VE hosts with zero L3 attack surface
//! and sub-50 us wire-speed replication / RPC.

use chaos_dma::{DmaAllocator, DmaBuf};
use chaos_pci::{Ecam, PciDevice};

use crate::virtio::{SplitVirtqueue, VirtioPciTransport};

/// IEEE 802 Local Experimental EtherType 1 used by `chaOS` raw L2 fabric frames.
pub const ETHERTYPE_CHAOS_FABRIC: u16 = 0x88B5;
/// Ethernet broadcast destination MAC (`ff:ff:ff:ff:ff:ff`).
pub const BROADCAST_MAC: [u8; 6] = [0xFF; 6];
/// 2-byte `chaOS` fabric protocol magic (`"CF"`).
pub const FABRIC_MAGIC: [u8; 2] = *b"CF";
/// Current `chaOS` fabric wire header version.
pub const FABRIC_VERSION: u8 = 1;

const VIRTIO_NET_F_MTU: u64 = 1 << 3;
const VIRTIO_NET_F_MAC: u64 = 1 << 5;
const VIRTIO_NET_F_STATUS: u64 = 1 << 16;

const VIRTIO_NET_HDR_LEN: usize = 12;
const ETH_HDR_LEN: usize = 14;
/// `magic(2) + version(1) + msg_type(1) + cluster_id(2) + payload_len(2) + seq(8)`.
pub const FABRIC_HDR_LEN: usize = 16;
/// Trailing IEEE 802.3 CRC32 integrity tag.
pub const FABRIC_CRC_LEN: usize = 4;

const DEFAULT_IP_MTU: usize = 1500;
const MAX_IP_MTU: usize = 9000;
const QUEUE_SIZE: usize = 64;

const fn slot_size_for_mtu(ip_mtu: usize) -> usize {
    let clamped = if ip_mtu < DEFAULT_IP_MTU {
        DEFAULT_IP_MTU
    } else if ip_mtu > MAX_IP_MTU {
        MAX_IP_MTU
    } else {
        ip_mtu
    };
    let raw = VIRTIO_NET_HDR_LEN + ETH_HDR_LEN + clamped + 4;
    let pow2 = raw.next_power_of_two();
    if pow2 < 2048 { 2048 } else { pow2 }
}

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

/// Encode a complete Ethernet + `chaOS` fabric frame (`0x88B5`) into `dst`, returning total bytes written.
pub fn encode_fabric_frame(
    dst: &mut [u8],
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    cluster_id: u16,
    msg_type: u8,
    seq: u64,
    payload: &[u8],
) -> Option<usize> {
    if payload.len() > u16::MAX as usize {
        return None;
    }
    let total = ETH_HDR_LEN + FABRIC_HDR_LEN + payload.len() + FABRIC_CRC_LEN;
    if dst.len() < total {
        return None;
    }

    // Ethernet II header
    dst[0..6].copy_from_slice(&dst_mac);
    dst[6..12].copy_from_slice(&src_mac);
    dst[12..14].copy_from_slice(&ETHERTYPE_CHAOS_FABRIC.to_be_bytes());

    // Fabric header (16 bytes)
    let h = ETH_HDR_LEN;
    dst[h..h + 2].copy_from_slice(&FABRIC_MAGIC);
    dst[h + 2] = FABRIC_VERSION;
    dst[h + 3] = msg_type;
    dst[h + 4..h + 6].copy_from_slice(&cluster_id.to_le_bytes());
    dst[h + 6..h + 8].copy_from_slice(&(payload.len() as u16).to_le_bytes());
    dst[h + 8..h + 16].copy_from_slice(&seq.to_le_bytes());

    let p_start = h + FABRIC_HDR_LEN;
    let p_end = p_start + payload.len();
    dst[p_start..p_end].copy_from_slice(payload);

    let sum = crc32(&dst[h..p_end]);
    dst[p_end..p_end + FABRIC_CRC_LEN].copy_from_slice(&sum.to_le_bytes());
    Some(total)
}

/// Decode and CRC32-validate a raw Ethernet frame as a `chaOS` fabric (`0x88B5`) message.
pub fn decode_fabric_frame(frame: &[u8]) -> Option<FabricFrame<'_>> {
    if frame.len() < ETH_HDR_LEN + FABRIC_HDR_LEN + FABRIC_CRC_LEN {
        return None;
    }
    let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
    if ethertype != ETHERTYPE_CHAOS_FABRIC {
        return None;
    }
    let h = ETH_HDR_LEN;
    if frame[h..h + 2] != FABRIC_MAGIC || frame[h + 2] != FABRIC_VERSION {
        return None;
    }
    let msg_type = frame[h + 3];
    let cluster_id = u16::from_le_bytes([frame[h + 4], frame[h + 5]]);
    let payload_len = u16::from_le_bytes([frame[h + 6], frame[h + 7]]) as usize;
    let seq = u64::from_le_bytes(frame[h + 8..h + 16].try_into().ok()?);

    let p_start = h + FABRIC_HDR_LEN;
    let p_end = p_start.checked_add(payload_len)?;
    let crc_end = p_end.checked_add(FABRIC_CRC_LEN)?;
    if frame.len() < crc_end {
        return None;
    }
    let expected = u32::from_le_bytes(frame[p_end..crc_end].try_into().ok()?);
    if crc32(&frame[h..p_end]) != expected {
        return None;
    }

    let mut dst_mac = [0u8; 6];
    let mut src_mac = [0u8; 6];
    dst_mac.copy_from_slice(&frame[0..6]);
    src_mac.copy_from_slice(&frame[6..12]);

    Some(FabricFrame {
        src_mac,
        dst_mac,
        msg_type,
        cluster_id,
        seq,
        payload: &frame[p_start..p_end],
    })
}

/// Standard IEEE 802.3 CRC32 (hardware `PCLMULQDQ` SIMD with slice-by-8 fallback).
pub use crate::crc32::crc32;

struct RxRing {
    queue: SplitVirtqueue,
    pool: DmaBuf,
    slots: u16,
    slot_size: usize,
}

impl RxRing {
    #[inline]
    fn slot_phys(&self, idx: u16) -> u64 {
        self.pool.phys + (idx as u64) * (self.slot_size as u64)
    }

    #[inline]
    fn slot_slice(&self, idx: u16) -> &[u8] {
        let start = (idx as usize) * self.slot_size;
        &self.pool.as_slice()[start..start + self.slot_size]
    }

    fn post_all(&mut self) {
        let len = self.slot_size as u32;
        for i in 0..self.slots {
            let phys = self.slot_phys(i);
            self.queue.push_desc(i, phys, len, true);
        }
        self.queue.notify();
    }

    #[inline]
    fn recycle_no_notify(&mut self, idx: u16) {
        let phys = self.slot_phys(idx);
        self.queue.push_desc(idx, phys, self.slot_size as u32, true);
    }

    #[inline]
    fn notify(&self) {
        self.queue.notify();
    }
}

struct TxRing {
    queue: SplitVirtqueue,
    pool: DmaBuf,
    slot_size: usize,
    free_stack: [u16; QUEUE_SIZE],
    free_count: usize,
}

impl TxRing {
    #[inline]
    fn slot_phys(&self, idx: u16) -> u64 {
        self.pool.phys + (idx as u64) * (self.slot_size as u64)
    }

    #[inline]
    fn slot_slice_mut(&mut self, idx: u16) -> &mut [u8] {
        let start = (idx as usize) * self.slot_size;
        &mut self.pool.as_mut_slice()[start..start + self.slot_size]
    }

    fn reclaim(&mut self) {
        while let Some((id, _len)) = self.queue.poll_used() {
            if self.free_count < self.free_stack.len() {
                self.free_stack[self.free_count] = id;
                self.free_count += 1;
            }
        }
    }

    #[inline]
    fn pop_free(&mut self) -> Option<u16> {
        if self.free_count == 0 {
            self.reclaim();
            if self.free_count == 0 {
                return None;
            }
        }
        self.free_count -= 1;
        Some(self.free_stack[self.free_count])
    }
}

/// Polling zero-IP raw Layer-2 Ethernet fabric over `virtio-net-pci`.
pub struct L2Fabric {
    pub pci: PciDevice,
    mac: [u8; 6],
    ip_mtu: usize,
    rx: RxRing,
    tx: TxRing,
    tx_seq: u64,
    tx_frames: u64,
    rx_frames: u64,
    rx_dropped: u64,
}

impl L2Fabric {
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

    /// Return `true` when at least one completed RX frame is waiting in the virtqueue.
    #[inline]
    pub fn has_rx_ready(&self) -> bool {
        self.rx.queue.has_used()
    }

    /// Return `true` when the RX virtqueue is wired to a PCI MSI-X wakeup vector.
    #[inline]
    pub fn rx_irq_capable(&self) -> bool {
        self.rx.queue.irq_capable()
    }

    /// Enable (`true`) or suppress (`false`) RX virtqueue MSI-X wakeups.
    #[inline]
    pub fn set_rx_irq(&mut self, enable: bool) {
        self.rx.queue.set_interrupts(enable);
    }

    /// Encode a payload directly into a VirtIO TX DMA slot (zero intermediate copy) and ring the doorbell.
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
        self.tx.queue.notify();
        Some(seq)
    }

    /// Encode a payload directly into a VirtIO TX DMA slot without ringing the doorbell yet.
    ///
    /// Call [`Self::flush_tx`] after queuing a burst of frames to amortize KVM VMEXIT cost.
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
        let desc_idx = self.tx.pop_free()?;
        let seq = self.tx_seq.wrapping_add(1);
        let mac = self.mac;
        let frame_len = {
            let slot = self.tx.slot_slice_mut(desc_idx);
            slot[..VIRTIO_NET_HDR_LEN].fill(0);
            let dst = &mut slot[VIRTIO_NET_HDR_LEN..];
            let p_start = ETH_HDR_LEN + FABRIC_HDR_LEN;
            let avail = dst.len().saturating_sub(p_start + FABRIC_CRC_LEN).min(max_payload);
            if let Some(payload_len) = write_payload(&mut dst[p_start..p_start + avail]) {
                if payload_len > avail || payload_len > u16::MAX as usize {
                    None
                } else {
                    dst[0..6].copy_from_slice(&dst_mac);
                    dst[6..12].copy_from_slice(&mac);
                    dst[12..14].copy_from_slice(&ETHERTYPE_CHAOS_FABRIC.to_be_bytes());
                    let h = ETH_HDR_LEN;
                    dst[h..h + 2].copy_from_slice(&FABRIC_MAGIC);
                    dst[h + 2] = FABRIC_VERSION;
                    dst[h + 3] = msg_type;
                    dst[h + 4..h + 6].copy_from_slice(&cluster_id.to_le_bytes());
                    dst[h + 6..h + 8].copy_from_slice(&(payload_len as u16).to_le_bytes());
                    dst[h + 8..h + 16].copy_from_slice(&seq.to_le_bytes());
                    let p_end = p_start + payload_len;
                    let sum = crc32(&dst[h..p_end]);
                    dst[p_end..p_end + FABRIC_CRC_LEN].copy_from_slice(&sum.to_le_bytes());
                    Some(p_end + FABRIC_CRC_LEN)
                }
            } else {
                None
            }
        };
        let Some(frame_len) = frame_len else {
            self.tx.free_stack[self.tx.free_count] = desc_idx;
            self.tx.free_count += 1;
            return None;
        };
        let phys = self.tx.slot_phys(desc_idx);
        let total = (VIRTIO_NET_HDR_LEN + frame_len) as u32;
        self.tx.queue.push_desc(desc_idx, phys, total, false);
        self.tx_seq = seq;
        self.tx_frames = self.tx_frames.saturating_add(1);
        Some(seq)
    }

    /// Ring the TX virtqueue doorbell for all frames queued via [`Self::send_with_queued`] or [`Self::send_queued`].
    #[inline]
    pub fn flush_tx(&self) {
        self.tx.queue.notify();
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
        if payload.len() > self.max_payload_len() {
            return None;
        }
        self.send_with_queued(dst_mac, cluster_id, msg_type, |dst| {
            dst[..payload.len()].copy_from_slice(payload);
            Some(payload.len())
        })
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

    /// Poll RX virtqueue and invoke `on_frame` for every valid `0x88B5` fabric frame.
    /// Frames sent by our own MAC (loopback) or failing CRC32 are dropped automatically.
    pub fn poll_recv<F>(&mut self, mut on_frame: F) -> usize
    where
        F: FnMut(FabricFrame<'_>),
    {
        self.tx.reclaim();
        let mut delivered = 0usize;
        let mut recycled = 0usize;
        while let Some((rx_idx, used_len)) = self.rx.queue.poll_used() {
            let frame_len = (used_len as usize).saturating_sub(VIRTIO_NET_HDR_LEN);
            let max_frame = self.rx.slot_size.saturating_sub(VIRTIO_NET_HDR_LEN);
            let end = VIRTIO_NET_HDR_LEN + frame_len.min(max_frame);
            {
                let raw = &self.rx.slot_slice(rx_idx)[VIRTIO_NET_HDR_LEN..end];
                if let Some(frame) = decode_fabric_frame(raw) {
                    if frame.src_mac != self.mac {
                        self.rx_frames = self.rx_frames.saturating_add(1);
                        delivered += 1;
                        on_frame(frame);
                    }
                } else {
                    self.rx_dropped = self.rx_dropped.saturating_add(1);
                }
            }
            self.rx.recycle_no_notify(rx_idx);
            recycled += 1;
        }
        if recycled > 0 {
            self.rx.notify();
        }
        delivered
    }
}

/// Probe and initialize a `virtio-net-pci` NIC in pure raw Layer-2 fabric mode.
pub fn init_l2_fabric(ecam: &Ecam, pci: PciDevice, dma: &mut DmaAllocator) -> Option<L2Fabric> {
    let mut transport = VirtioPciTransport::from_pci(ecam, pci.addr)?;
    let device_cfg = transport.device_cfg?;
    if device_cfg.len() < 6 {
        crate::kprintln!("[l2]   virtio-net DEVICE_CFG too small");
        return None;
    }

    let accepted =
        transport.negotiate_features(VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS | VIRTIO_NET_F_MTU)?;
    let msix_ok = transport.enable_msix(ecam, pci.addr);

    let mut mac = [0x52, 0x54, 0x00, 0x88, 0xB5, 0x01];
    if (accepted & VIRTIO_NET_F_MAC) != 0 {
        for (i, b) in mac.iter_mut().enumerate() {
            *b = device_cfg.read8(i);
        }
    }

    let ip_mtu = if (accepted & VIRTIO_NET_F_MTU) != 0 && device_cfg.len() >= 12 {
        let dev_mtu = device_cfg.read16(10) as usize;
        dev_mtu.clamp(DEFAULT_IP_MTU, MAX_IP_MTU)
    } else {
        DEFAULT_IP_MTU
    };
    let slot_size = slot_size_for_mtu(ip_mtu);

    let rx_q = transport.setup_queue_with_msix(0, QUEUE_SIZE as u16, msix_ok.then_some(0), dma)?;
    let tx_q = transport.setup_queue_with_msix(1, QUEUE_SIZE as u16, None, dma)?;
    let rx_irq = rx_q.irq_capable();
    let rx_slots = rx_q.size().min(QUEUE_SIZE as u16);
    let tx_slots = tx_q.size().min(QUEUE_SIZE as u16);

    let rx_pool = dma
        .alloc_zeroed((rx_slots as usize) * slot_size, 4096)
        .ok()?;
    let tx_pool = dma
        .alloc_zeroed((tx_slots as usize) * slot_size, 4096)
        .ok()?;

    let mut rx = RxRing {
        queue: rx_q,
        pool: rx_pool,
        slots: rx_slots,
        slot_size,
    };
    let mut free_stack = [0u16; QUEUE_SIZE];
    for i in 0..(tx_slots as usize) {
        free_stack[i] = i as u16;
    }
    let tx = TxRing {
        queue: tx_q,
        pool: tx_pool,
        slot_size,
        free_stack,
        free_count: tx_slots as usize,
    };

    transport.set_driver_ok();
    rx.post_all();

    let fabric = L2Fabric {
        pci,
        mac,
        ip_mtu,
        rx,
        tx,
        tx_seq: 0,
        tx_frames: 0,
        rx_frames: 0,
        rx_dropped: 0,
    };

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
}
