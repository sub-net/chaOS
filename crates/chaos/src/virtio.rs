//! Shared VirtIO 1.0 PCI modern transport and split virtqueue implementation.
//!
//! Used by `ipv6` (`virtio-net`), `virtio-pmem`, and `rng` (`virtio-rng`).

use core::sync::atomic::{Ordering, fence};

use chaos_pci::{Ecam, MmioRegion, PciAddr, PciBar};

#[cfg(all(feature = "idt", target_arch = "x86_64"))]
const PCI_COMMAND_OFFSET: u16 = 0x04;
#[cfg(all(feature = "idt", target_arch = "x86_64"))]
const PCI_COMMAND_INTX_DISABLE: u16 = 1 << 10;
const PCI_STATUS_OFFSET: u16 = 0x06;
const PCI_STATUS_CAP_LIST: u16 = 1 << 4;
const PCI_CAP_PTR_OFFSET: u16 = 0x34;
const PCI_CAP_ID_VNDR: u8 = 0x09;
const PCI_CAP_ID_MSIX: u8 = 0x11;

const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

// VirtIO 1.0 Common Config register offsets
const COMMON_DEV_FEAT_SEL: usize = 0x00;
const COMMON_DEV_FEAT: usize = 0x04;
const COMMON_DRV_FEAT_SEL: usize = 0x08;
const COMMON_DRV_FEAT: usize = 0x0C;
#[cfg(all(feature = "idt", target_arch = "x86_64"))]
const COMMON_MSIX_CONFIG: usize = 0x10;
const COMMON_STATUS: usize = 0x14;
const COMMON_Q_SELECT: usize = 0x16;
const COMMON_Q_SIZE: usize = 0x18;
const COMMON_Q_MSIX_VECTOR: usize = 0x1A;
const COMMON_Q_ENABLE: usize = 0x1C;
const COMMON_Q_NOTIFY_OFF: usize = 0x1E;
const COMMON_Q_DESC: usize = 0x20;
const COMMON_Q_DRIVER: usize = 0x28;
const COMMON_Q_DEVICE: usize = 0x30;

const VIRTIO_MSI_NO_VECTOR: u16 = 0xFFFF;

// VirtIO status bits
const STATUS_ACKNOWLEDGE: u8 = 1;
const STATUS_DRIVER: u8 = 2;
const STATUS_DRIVER_OK: u8 = 4;
const STATUS_FEATURES_OK: u8 = 8;

/// Mandatory VirtIO 1.0 feature bit.
pub const VIRTIO_F_VERSION_1: u64 = 1u64 << 32;

/// Split virtqueue descriptor flags.
pub const VIRTQ_DESC_F_WRITE: u16 = 2;
const VIRTQ_AVAIL_F_NO_INTERRUPT: u16 = 1;

/// Parsed VirtIO 1.0 PCI modern capability regions.
#[derive(Debug, Clone, Copy)]
pub struct VirtioPciTransport {
    pub common: MmioRegion,
    pub notify_base: usize,
    pub notify_len: usize,
    pub notify_off_multiplier: u32,
    pub device_cfg: Option<MmioRegion>,
    #[allow(dead_code)]
    msix_cap: Option<(u16, usize)>,
    msix_enabled: bool,
}

impl VirtioPciTransport {
    /// Discover VirtIO 1.0 PCI modern capabilities for `addr` and enable MMIO + bus mastering.
    pub fn from_pci(ecam: &Ecam, addr: PciAddr) -> Option<Self> {
        let status = ecam.read16(addr, PCI_STATUS_OFFSET);
        if (status & PCI_STATUS_CAP_LIST) == 0 {
            return None;
        }

        ecam.enable_mmio_and_bus_master(addr);

        let mut bars: [Option<PciBar>; 6] = [None; 6];
        let mut probed = [false; 6];

        let mut common: Option<MmioRegion> = None;
        let mut notify: Option<(usize, usize, u32)> = None;
        let mut device_cfg: Option<MmioRegion> = None;
        let mut msix_cap: Option<(u16, usize)> = None;

        let mut cap_ptr = (ecam.read8(addr, PCI_CAP_PTR_OFFSET) & !0x3) as u16;
        for _ in 0..64 {
            if !(0x40..=0xFC).contains(&cap_ptr) {
                break;
            }
            let cap_id = ecam.read8(addr, cap_ptr);
            let next = (ecam.read8(addr, cap_ptr + 1) & !0x3) as u16;

            if cap_id == PCI_CAP_ID_VNDR {
                if cap_ptr <= 0xEC {
                    let cap_len = ecam.read8(addr, cap_ptr + 2);
                    if cap_len >= 16 {
                        let cfg_type = ecam.read8(addr, cap_ptr + 3);
                        let bar_idx = ecam.read8(addr, cap_ptr + 4);
                        let offset = ecam.read32(addr, cap_ptr + 8) as usize;
                        let length = ecam.read32(addr, cap_ptr + 12) as usize;

                        if matches!(
                            cfg_type,
                            VIRTIO_PCI_CAP_COMMON_CFG
                                | VIRTIO_PCI_CAP_NOTIFY_CFG
                                | VIRTIO_PCI_CAP_DEVICE_CFG
                        ) && (bar_idx as usize) < 6
                            && length > 0
                        {
                            if !probed[bar_idx as usize] {
                                bars[bar_idx as usize] = ecam.probe_bar(addr, bar_idx);
                                probed[bar_idx as usize] = true;
                            }
                            if let Some(bar) = bars[bar_idx as usize]
                                && !bar.is_io
                                && bar.addr != 0
                                && let Some(end) = (offset as u64).checked_add(length as u64)
                                && end <= bar.size
                                && let Some(phys_base) = bar.addr.checked_add(offset as u64)
                                && let Ok(base) = usize::try_from(phys_base)
                                && unsafe {
                                    crate::paging::ensure_identity_mapped_mmio(bar.addr, bar.size)
                                }
                            {
                                match cfg_type {
                                    VIRTIO_PCI_CAP_COMMON_CFG
                                        if common.is_none() && length >= 0x38 =>
                                    {
                                        common = Some(unsafe { MmioRegion::new(base, length) });
                                    }
                                    VIRTIO_PCI_CAP_NOTIFY_CFG
                                        if notify.is_none() && cap_len >= 20 =>
                                    {
                                        let mult = ecam.read32(addr, cap_ptr + 16);
                                        notify = Some((base, length, mult));
                                    }
                                    VIRTIO_PCI_CAP_DEVICE_CFG if device_cfg.is_none() => {
                                        device_cfg = Some(unsafe { MmioRegion::new(base, length) });
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            } else if cap_id == PCI_CAP_ID_MSIX && msix_cap.is_none() && cap_ptr <= 0xF8 {
                let table_bir_off = ecam.read32(addr, cap_ptr + 4);
                let bar_idx = (table_bir_off & 0x7) as u8;
                let offset = (table_bir_off & !0x7) as usize;
                if (bar_idx as usize) < 6 {
                    if !probed[bar_idx as usize] {
                        bars[bar_idx as usize] = ecam.probe_bar(addr, bar_idx);
                        probed[bar_idx as usize] = true;
                    }
                    if let Some(bar) = bars[bar_idx as usize]
                        && !bar.is_io
                        && bar.addr != 0
                        && let Some(end) = (offset as u64).checked_add(16)
                        && end <= bar.size
                        && let Some(phys_base) = bar.addr.checked_add(offset as u64)
                        && let Ok(table_base) = usize::try_from(phys_base)
                        && unsafe { crate::paging::ensure_identity_mapped_mmio(bar.addr, bar.size) }
                    {
                        msix_cap = Some((cap_ptr, table_base));
                    }
                }
            }

            if next == 0 || next == cap_ptr {
                break;
            }
            cap_ptr = next;
        }

        let common = common?;
        if common.len() < 0x38 {
            return None;
        }
        let (notify_base, notify_len, notify_off_multiplier) = notify?;

        Some(Self {
            common,
            notify_base,
            notify_len,
            notify_off_multiplier,
            device_cfg,
            msix_cap,
            msix_enabled: false,
        })
    }

    /// Enable PCI MSI-X on this VirtIO device and route Table Entry 0 to the BSP LAPIC
    /// wake vector (`idt::VECTOR_DEVICE_IRQ`).
    ///
    /// Must be called *after* [`Self::negotiate_features`] (which resets the VirtIO device)
    /// and *before* [`Self::setup_queue_with_msix`].
    pub fn enable_msix(&mut self, ecam: &Ecam, addr: PciAddr) -> bool {
        #[cfg(all(feature = "idt", target_arch = "x86_64"))]
        {
            let Some(apic_id) = crate::idt::lapic_id() else {
                return false;
            };
            if apic_id > 0xFF {
                return false;
            }
            let Some((cap_ptr, table_base)) = self.msix_cap else {
                return false;
            };

            // Mask legacy INTx while using MSI-X.
            let cmd = ecam.read16(addr, PCI_COMMAND_OFFSET);
            ecam.write16(addr, PCI_COMMAND_OFFSET, cmd | PCI_COMMAND_INTX_DISABLE);

            // Enable MSI-X with Function Mask held while programming Table Entry 0.
            let ctrl = ecam.read16(addr, cap_ptr + 2);
            ecam.write16(addr, cap_ptr + 2, ctrl | (1 << 15) | (1 << 14));

            // Entry 0: physical fixed edge-triggered delivery to BSP LAPIC.
            let msg_addr_lo = 0xFEE0_0000u32 | ((apic_id & 0xFF) << 12);
            let msg_data = crate::idt::VECTOR_DEVICE_IRQ as u32;
            unsafe {
                core::ptr::write_volatile(table_base as *mut u32, msg_addr_lo);
                core::ptr::write_volatile((table_base + 4) as *mut u32, 0u32);
                core::ptr::write_volatile((table_base + 8) as *mut u32, msg_data);
                core::ptr::write_volatile((table_base + 12) as *mut u32, 0u32);
            }
            fence(Ordering::SeqCst);

            // Clear Function Mask, keeping MSI-X Enable set.
            ecam.write16(addr, cap_ptr + 2, (ctrl | (1 << 15)) & !(1 << 14));

            // Suppress device-config change IRQs; only queues bound to entry 0 interrupt.
            self.common
                .write16(COMMON_MSIX_CONFIG, VIRTIO_MSI_NO_VECTOR);
            self.msix_enabled = true;
            true
        }
        #[cfg(not(all(feature = "idt", target_arch = "x86_64")))]
        {
            let _ = (ecam, addr);
            false
        }
    }

    /// Reset device, negotiate `wanted_features | VIRTIO_F_VERSION_1`, and leave in `FEATURES_OK`.
    pub fn negotiate_features(&self, wanted_features: u64) -> Option<u64> {
        // 1. Reset
        self.common.write8(COMMON_STATUS, 0);
        for _ in 0..100_000u32 {
            if self.common.read8(COMMON_STATUS) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        if self.common.read8(COMMON_STATUS) != 0 {
            return None;
        }

        // 2. ACKNOWLEDGE | DRIVER
        self.common
            .write8(COMMON_STATUS, STATUS_ACKNOWLEDGE | STATUS_DRIVER);

        // 3. Read 64-bit device features
        self.common.write32(COMMON_DEV_FEAT_SEL, 0);
        let lo = self.common.read32(COMMON_DEV_FEAT) as u64;
        self.common.write32(COMMON_DEV_FEAT_SEL, 1);
        let hi = self.common.read32(COMMON_DEV_FEAT) as u64;
        let device_features = lo | (hi << 32);

        if (device_features & VIRTIO_F_VERSION_1) == 0 {
            return None;
        }

        let accepted = device_features & (wanted_features | VIRTIO_F_VERSION_1);
        self.common.write32(COMMON_DRV_FEAT_SEL, 0);
        self.common.write32(COMMON_DRV_FEAT, accepted as u32);
        self.common.write32(COMMON_DRV_FEAT_SEL, 1);
        self.common
            .write32(COMMON_DRV_FEAT, (accepted >> 32) as u32);

        // 4. Set FEATURES_OK and verify
        let st = STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK;
        self.common.write8(COMMON_STATUS, st);
        if (self.common.read8(COMMON_STATUS) & STATUS_FEATURES_OK) == 0 {
            return None;
        }

        Some(accepted)
    }

    /// Transition the VirtIO device into live `DRIVER_OK` state.
    pub fn set_driver_ok(&self) {
        let cur = self.common.read8(COMMON_STATUS);
        self.common.write8(COMMON_STATUS, cur | STATUS_DRIVER_OK);
    }

    #[cfg(feature = "dma")]
    pub fn setup_queue(
        &self,
        queue_idx: u16,
        desired_size: u16,
        dma: &mut chaos_dma::DmaAllocator,
    ) -> Option<SplitVirtqueue> {
        self.setup_queue_with_msix(queue_idx, desired_size, None, dma)
    }

    #[cfg(feature = "dma")]
    pub fn setup_queue_with_msix(
        &self,
        queue_idx: u16,
        desired_size: u16,
        msix_entry: Option<u16>,
        dma: &mut chaos_dma::DmaAllocator,
    ) -> Option<SplitVirtqueue> {
        self.common.write16(COMMON_Q_SELECT, queue_idx);
        let max_size = self.common.read16(COMMON_Q_SIZE);
        if max_size == 0 {
            return None;
        }
        let size = desired_size.min(max_size);
        if !size.is_power_of_two() {
            return None;
        }
        self.common.write16(COMMON_Q_SIZE, size);

        let desc_bytes = (size as usize) * core::mem::size_of::<VirtqDesc>();
        let avail_bytes = 6 + (size as usize) * 2;
        let used_bytes = 6 + (size as usize) * core::mem::size_of::<VirtqUsedElem>();

        let desc_buf = dma.alloc_zeroed(desc_bytes, 4096).ok()?;
        let avail_buf = dma.alloc_zeroed(avail_bytes, 4096).ok()?;
        let used_buf = dma.alloc_zeroed(used_bytes, 4096).ok()?;

        // Suppress device interrupts by default (hot-path polling); callers arm
        // interrupts via `SplitVirtqueue::set_interrupts(true)` right before `hlt`.
        unsafe {
            core::ptr::write_volatile(avail_buf.ptr() as *mut u16, VIRTQ_AVAIL_F_NO_INTERRUPT);
        }

        self.common.write64(COMMON_Q_DESC, desc_buf.phys());
        self.common.write64(COMMON_Q_DRIVER, avail_buf.phys());
        self.common.write64(COMMON_Q_DEVICE, used_buf.phys());

        let irq_capable = if self.msix_enabled {
            let vector = msix_entry.unwrap_or(VIRTIO_MSI_NO_VECTOR);
            self.common.write16(COMMON_Q_MSIX_VECTOR, vector);
            msix_entry.is_some() && self.common.read16(COMMON_Q_MSIX_VECTOR) == vector
        } else {
            false
        };

        let notify_off = self.common.read16(COMMON_Q_NOTIFY_OFF) as usize;
        let byte_off = notify_off.checked_mul(self.notify_off_multiplier as usize)?;
        if byte_off.checked_add(2)? > self.notify_len {
            return None;
        }
        let notify_addr = self.notify_base.checked_add(byte_off)?;

        self.common.write16(COMMON_Q_ENABLE, 1);

        Some(SplitVirtqueue {
            queue_idx,
            size,
            mask: size - 1,
            desc_ptr: desc_buf.ptr() as *mut VirtqDesc,
            avail_ptr: avail_buf.ptr(),
            used_ptr: used_buf.ptr(),
            notify_addr,
            avail_idx: 0,
            last_used_idx: 0,
            irq_capable,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VirtqDesc {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VirtqUsedElem {
    pub id: u32,
    pub len: u32,
}

/// Polling split virtqueue backed by identity-mapped `chaos-dma` rings.
#[cfg(feature = "dma")]
pub struct SplitVirtqueue {
    queue_idx: u16,
    size: u16,
    mask: u16,
    desc_ptr: *mut VirtqDesc,
    avail_ptr: *mut u8,
    used_ptr: *mut u8,
    notify_addr: usize,
    avail_idx: u16,
    last_used_idx: u16,
    irq_capable: bool,
}

#[cfg(feature = "dma")]
impl SplitVirtqueue {
    #[cfg(test)]
    pub(crate) unsafe fn new_for_test(
        queue_idx: u16,
        size: u16,
        desc_ptr: *mut VirtqDesc,
        avail_ptr: *mut u8,
        used_ptr: *mut u8,
        notify_addr: usize,
    ) -> Self {
        assert!(size.is_power_of_two() && size > 0);
        Self {
            queue_idx,
            size,
            mask: size - 1,
            desc_ptr,
            avail_ptr,
            used_ptr,
            notify_addr,
            avail_idx: 0,
            last_used_idx: 0,
            irq_capable: false,
        }
    }

    pub fn size(&self) -> u16 {
        self.size
    }

    /// Return `true` when this queue is bound to an active PCI MSI-X vector.
    #[inline]
    pub fn irq_capable(&self) -> bool {
        self.irq_capable
    }

    /// Enable or suppress VirtIO device interrupts for this queue (`avail.flags`).
    ///
    /// Issues a full `SeqCst` memory fence so callers checking [`Self::has_used`]
    /// immediately after `set_interrupts(true)` cannot suffer a lost wakeup before `hlt`.
    #[inline]
    pub fn set_interrupts(&mut self, enable: bool) {
        let flags = if enable {
            0u16
        } else {
            VIRTQ_AVAIL_F_NO_INTERRUPT
        };
        unsafe {
            core::ptr::write_volatile(self.avail_ptr as *mut u16, flags);
        }
        fence(Ordering::SeqCst);
    }

    /// Populate descriptor `desc_idx` and push it to the driver available ring.
    #[inline]
    pub fn push_desc(&mut self, desc_idx: u16, phys_addr: u64, len: u32, device_writable: bool) {
        assert!(desc_idx < self.size);
        let flags = if device_writable {
            VIRTQ_DESC_F_WRITE
        } else {
            0
        };
        unsafe {
            core::ptr::write_volatile(
                self.desc_ptr.add(desc_idx as usize),
                VirtqDesc {
                    addr: phys_addr,
                    len,
                    flags,
                    next: 0,
                },
            );
            let ring_slot = (self.avail_idx & self.mask) as usize;
            let ring_ptr = self.avail_ptr.add(4) as *mut u16;
            core::ptr::write_volatile(ring_ptr.add(ring_slot), desc_idx);
        }
        fence(Ordering::Release);
        self.avail_idx = self.avail_idx.wrapping_add(1);
        unsafe {
            let idx_ptr = self.avail_ptr.add(2) as *mut u16;
            core::ptr::write_volatile(idx_ptr, self.avail_idx);
        }
    }

    /// Ring the VirtIO PCI doorbell for this queue.
    #[inline]
    pub fn notify(&self) {
        fence(Ordering::SeqCst);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            // Ensure Normal-memory descriptor/avail writes reach Outer-Shareable PCIe
            // bus masters before the Device-nGnRnE MMIO doorbell store is observed.
            core::arch::asm!("dsb sy", options(nostack, preserves_flags));
        }
        unsafe {
            core::ptr::write_volatile(self.notify_addr as *mut u16, self.queue_idx);
        }
    }

    /// Check whether the device has written at least one unconsumed used-ring entry.
    #[inline]
    pub fn has_used(&self) -> bool {
        let used_idx = unsafe { core::ptr::read_volatile(self.used_ptr.add(2) as *const u16) };
        used_idx != self.last_used_idx
    }

    /// Pop the next completed descriptor `(desc_idx, bytes_written)` from the device used ring.
    #[inline]
    pub fn poll_used(&mut self) -> Option<(u16, u32)> {
        loop {
            let used_idx =
                unsafe { core::ptr::read_volatile(self.used_ptr.add(2) as *const u16) };
            if used_idx == self.last_used_idx {
                return None;
            }
            fence(Ordering::Acquire);
            #[cfg(target_arch = "aarch64")]
            unsafe {
                core::arch::asm!("dmb oshld", options(nostack, preserves_flags));
            }
            let slot = (self.last_used_idx & self.mask) as usize;
            let elem = unsafe {
                let ring_ptr = self.used_ptr.add(4) as *const VirtqUsedElem;
                core::ptr::read_volatile(ring_ptr.add(slot))
            };
            self.last_used_idx = self.last_used_idx.wrapping_add(1);
            if elem.id < self.size as u32 {
                return Some((elem.id as u16, elem.len));
            }
        }
    }
}

/// Shared VirtIO-net 1.0 RX/TX DMA ring pool used by both `ipv6` (`smoltcp`) and `l2-fabric`.
#[cfg(any(feature = "ipv6", feature = "l2-fabric"))]
pub mod net_rings {
    use chaos_dma::{DmaAllocator, DmaBuf};
    use chaos_pci::{Ecam, PciDevice};

    use super::{SplitVirtqueue, VirtioPciTransport};

    const VIRTIO_NET_F_MTU: u64 = 1 << 3;
    const VIRTIO_NET_F_MAC: u64 = 1 << 5;
    const VIRTIO_NET_F_STATUS: u64 = 1 << 16;

    pub const VIRTIO_NET_HDR_LEN: usize = 12;
    pub const ETH_HDR_LEN: usize = 14;
    pub const DEFAULT_IP_MTU: usize = 1500;
    pub const MAX_IP_MTU: usize = 9000;
    pub const QUEUE_SIZE: usize = 64;

    /// Compute power-of-two DMA buffer slot size for an IP MTU (2 KiB for 1500, 16 KiB for 9000).
    pub const fn slot_size_for_mtu(ip_mtu: usize) -> usize {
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

    pub struct VirtioNetRxRing {
        pub queue: SplitVirtqueue,
        pub pool: DmaBuf,
        pub slots: u16,
        pub slot_size: usize,
        pub defer_notify: bool,
        pub dirty: bool,
    }

    impl VirtioNetRxRing {
        #[inline]
        pub fn slot_phys(&self, idx: u16) -> u64 {
            assert!(idx < self.slots);
            self.pool.phys() + (idx as u64) * (self.slot_size as u64)
        }

        #[inline]
        pub fn slot_slice(&self, idx: u16) -> &[u8] {
            assert!(idx < self.slots);
            let start = (idx as usize) * self.slot_size;
            debug_assert!(start + self.slot_size <= self.pool.len());
            unsafe { core::slice::from_raw_parts(self.pool.ptr().add(start), self.slot_size) }
        }

        #[inline]
        pub fn slot_slice_mut(&mut self, idx: u16) -> &mut [u8] {
            assert!(idx < self.slots);
            let start = (idx as usize) * self.slot_size;
            debug_assert!(start + self.slot_size <= self.pool.len());
            unsafe { core::slice::from_raw_parts_mut(self.pool.ptr().add(start), self.slot_size) }
        }

        pub fn post_all(&mut self) {
            let len = self.slot_size as u32;
            for i in 0..self.slots {
                let phys = self.slot_phys(i);
                self.queue.push_desc(i, phys, len, true);
            }
            self.queue.notify();
        }

        #[inline]
        pub fn recycle_no_notify(&mut self, idx: u16) {
            let phys = self.slot_phys(idx);
            self.queue.push_desc(idx, phys, self.slot_size as u32, true);
        }

        #[inline]
        pub fn recycle(&mut self, idx: u16) {
            self.recycle_no_notify(idx);
            if self.defer_notify {
                self.dirty = true;
            } else {
                self.queue.notify();
            }
        }

        #[inline]
        pub fn notify(&self) {
            self.queue.notify();
        }

        #[inline]
        pub fn flush_notify(&mut self) {
            if self.dirty {
                self.dirty = false;
                self.queue.notify();
            }
        }
    }

    pub struct VirtioNetTxRing {
        pub queue: SplitVirtqueue,
        pub pool: DmaBuf,
        pub slots: u16,
        pub slot_size: usize,
        pub free_stack: [u16; QUEUE_SIZE],
        pub free_count: usize,
        pub defer_notify: bool,
        pub dirty: bool,
    }

    impl VirtioNetTxRing {
        #[inline]
        pub fn slot_phys(&self, idx: u16) -> u64 {
            assert!(idx < self.slots);
            self.pool.phys() + (idx as u64) * (self.slot_size as u64)
        }

        #[inline]
        pub fn slot_slice_mut(&mut self, idx: u16) -> &mut [u8] {
            assert!(idx < self.slots);
            let start = (idx as usize) * self.slot_size;
            debug_assert!(start + self.slot_size <= self.pool.len());
            unsafe { core::slice::from_raw_parts_mut(self.pool.ptr().add(start), self.slot_size) }
        }

        #[inline]
        pub fn push_free(&mut self, id: u16) {
            if self.free_count < self.free_stack.len() {
                self.free_stack[self.free_count] = id;
                self.free_count += 1;
            }
        }

        pub fn reclaim(&mut self) {
            while let Some((id, _len)) = self.queue.poll_used() {
                self.push_free(id);
            }
        }

        #[inline]
        pub fn pop_free(&mut self) -> Option<u16> {
            if self.free_count == 0 {
                if self.dirty {
                    self.flush_notify();
                }
                self.reclaim();
                if self.free_count == 0 {
                    return None;
                }
            }
            self.free_count -= 1;
            Some(self.free_stack[self.free_count])
        }

        #[inline]
        pub fn flush_notify(&mut self) {
            if self.dirty {
                self.dirty = false;
                self.queue.notify();
            }
        }
    }

    pub struct VirtioNetRings {
        pub mac: [u8; 6],
        pub ip_mtu: usize,
        pub slot_size: usize,
        pub rx_irq: bool,
        pub rx: VirtioNetRxRing,
        pub tx: VirtioNetTxRing,
    }

    /// Probe, negotiate MTU/MAC/MSI-X, allocate DMA pools, and activate a `virtio-net-pci` NIC.
    pub fn init_virtio_net_rings(
        ecam: &Ecam,
        pci: PciDevice,
        default_mac: [u8; 6],
        dma: &mut DmaAllocator,
    ) -> Option<VirtioNetRings> {
        let mut transport = VirtioPciTransport::from_pci(ecam, pci.addr)?;
        let device_cfg = transport.device_cfg?;
        if device_cfg.len() < 6 {
            return None;
        }

        let accepted = transport
            .negotiate_features(VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS | VIRTIO_NET_F_MTU)?;
        let msix_ok = transport.enable_msix(ecam, pci.addr);

        let mut mac = default_mac;
        if (accepted & VIRTIO_NET_F_MAC) != 0 {
            for (i, b) in mac.iter_mut().enumerate() {
                *b = device_cfg.read8(i);
            }
        }

        let ip_mtu = if (accepted & VIRTIO_NET_F_MTU) != 0 && device_cfg.len() >= 12 {
            let dev_mtu = device_cfg.read16(10) as usize;
            if dev_mtu == 0 {
                DEFAULT_IP_MTU
            } else {
                dev_mtu.clamp(68, MAX_IP_MTU)
            }
        } else {
            DEFAULT_IP_MTU
        };
        let slot_size = slot_size_for_mtu(ip_mtu);

        let rx_q =
            transport.setup_queue_with_msix(0, QUEUE_SIZE as u16, msix_ok.then_some(0), dma)?;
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

        let mut free_stack = [0u16; QUEUE_SIZE];
        for (i, slot) in free_stack.iter_mut().take(tx_slots as usize).enumerate() {
            *slot = i as u16;
        }

        let mut rx = VirtioNetRxRing {
            queue: rx_q,
            pool: rx_pool,
            slots: rx_slots,
            slot_size,
            defer_notify: false,
            dirty: false,
        };
        let tx = VirtioNetTxRing {
            queue: tx_q,
            pool: tx_pool,
            slots: tx_slots,
            slot_size,
            free_stack,
            free_count: tx_slots as usize,
            defer_notify: false,
            dirty: false,
        };

        transport.set_driver_ok();
        rx.post_all();

        Some(VirtioNetRings {
            mac,
            ip_mtu,
            slot_size,
            rx_irq,
            rx,
            tx,
        })
    }
}
