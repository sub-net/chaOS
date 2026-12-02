//! Shared VirtIO 1.0 PCI modern transport and split virtqueue implementation.
//!
//! Used by `ipv6` (`virtio-net`), `virtio-pmem`, and `rng` (`virtio-rng`).

use core::sync::atomic::{Ordering, fence};

use chaos_pci::{Ecam, MmioRegion, PciAddr, PciBar};

const PCI_STATUS_OFFSET: u16 = 0x06;
const PCI_STATUS_CAP_LIST: u16 = 1 << 4;
const PCI_CAP_PTR_OFFSET: u16 = 0x34;
const PCI_CAP_ID_VNDR: u8 = 0x09;

const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

// VirtIO 1.0 Common Config register offsets
const COMMON_DEV_FEAT_SEL: usize = 0x00;
const COMMON_DEV_FEAT: usize = 0x04;
const COMMON_DRV_FEAT_SEL: usize = 0x08;
const COMMON_DRV_FEAT: usize = 0x0C;
const COMMON_STATUS: usize = 0x14;
const COMMON_Q_SELECT: usize = 0x16;
const COMMON_Q_SIZE: usize = 0x18;
const COMMON_Q_ENABLE: usize = 0x1C;
const COMMON_Q_NOTIFY_OFF: usize = 0x1E;
const COMMON_Q_DESC: usize = 0x20;
const COMMON_Q_DRIVER: usize = 0x28;
const COMMON_Q_DEVICE: usize = 0x30;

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

        let mut cap_ptr = (ecam.read8(addr, PCI_CAP_PTR_OFFSET) & !0x3) as u16;
        for _ in 0..64 {
            if cap_ptr < 0x40 {
                break;
            }
            let cap_id = ecam.read8(addr, cap_ptr);
            let next = (ecam.read8(addr, cap_ptr + 1) & !0x3) as u16;

            if cap_id == PCI_CAP_ID_VNDR {
                let cfg_type = ecam.read8(addr, cap_ptr + 3);
                let bar_idx = ecam.read8(addr, cap_ptr + 4);
                let offset = ecam.read32(addr, cap_ptr + 8) as usize;
                let length = ecam.read32(addr, cap_ptr + 12) as usize;

                if (bar_idx as usize) < 6 && length > 0 {
                    if !probed[bar_idx as usize] {
                        bars[bar_idx as usize] = ecam.probe_bar(addr, bar_idx);
                        probed[bar_idx as usize] = true;
                    }
                    if let Some(bar) = bars[bar_idx as usize]
                        && !bar.is_io
                        && bar.addr != 0
                        && (offset as u64).saturating_add(length as u64) <= bar.size
                    {
                        #[cfg(any(feature = "nvdimm", feature = "virtio-pmem", feature = "pvh"))]
                        unsafe {
                            let _ = crate::paging::ensure_identity_mapped(bar.addr, bar.size);
                        }
                        let base = (bar.addr as usize).saturating_add(offset);
                        match cfg_type {
                            VIRTIO_PCI_CAP_COMMON_CFG if common.is_none() => {
                                common = Some(unsafe { MmioRegion::new(base, length) });
                            }
                            VIRTIO_PCI_CAP_NOTIFY_CFG if notify.is_none() => {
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

            if next == 0 || next == cap_ptr {
                break;
            }
            cap_ptr = next;
        }

        let common = common?;
        let (notify_base, notify_len, notify_off_multiplier) = notify?;

        Some(Self {
            common,
            notify_base,
            notify_len,
            notify_off_multiplier,
            device_cfg,
        })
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

        // Suppress device interrupts since chaOS runs polled with IRQs disabled.
        unsafe {
            core::ptr::write_volatile(avail_buf.ptr as *mut u16, VIRTQ_AVAIL_F_NO_INTERRUPT);
        }

        self.common.write64(COMMON_Q_DESC, desc_buf.phys);
        self.common.write64(COMMON_Q_DRIVER, avail_buf.phys);
        self.common.write64(COMMON_Q_DEVICE, used_buf.phys);

        let notify_off = self.common.read16(COMMON_Q_NOTIFY_OFF) as usize;
        let byte_off = notify_off.saturating_mul(self.notify_off_multiplier as usize);
        if byte_off + 2 > self.notify_len {
            return None;
        }
        let notify_addr = self.notify_base + byte_off;

        self.common.write16(COMMON_Q_ENABLE, 1);

        Some(SplitVirtqueue {
            queue_idx,
            size,
            desc_ptr: desc_buf.ptr as *mut VirtqDesc,
            avail_ptr: avail_buf.ptr,
            used_ptr: used_buf.ptr,
            notify_addr,
            avail_idx: 0,
            last_used_idx: 0,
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
    desc_ptr: *mut VirtqDesc,
    avail_ptr: *mut u8,
    used_ptr: *mut u8,
    notify_addr: usize,
    avail_idx: u16,
    last_used_idx: u16,
}

#[cfg(feature = "dma")]
impl SplitVirtqueue {
    pub fn size(&self) -> u16 {
        self.size
    }

    /// Populate descriptor `desc_idx` and push it to the driver available ring.
    pub fn push_desc(&mut self, desc_idx: u16, phys_addr: u64, len: u32, device_writable: bool) {
        debug_assert!(desc_idx < self.size);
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
            let ring_slot = (self.avail_idx % self.size) as usize;
            let ring_ptr = self.avail_ptr.add(4) as *mut u16;
            core::ptr::write_volatile(ring_ptr.add(ring_slot), desc_idx);
        }
        fence(Ordering::Release);
        self.avail_idx = self.avail_idx.wrapping_add(1);
        unsafe {
            let idx_ptr = self.avail_ptr.add(2) as *mut u16;
            core::ptr::write_volatile(idx_ptr, self.avail_idx);
        }
        fence(Ordering::SeqCst);
    }

    /// Ring the VirtIO PCI doorbell for this queue.
    pub fn notify(&self) {
        fence(Ordering::SeqCst);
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
    pub fn poll_used(&mut self) -> Option<(u16, u32)> {
        let used_idx = unsafe { core::ptr::read_volatile(self.used_ptr.add(2) as *const u16) };
        if used_idx == self.last_used_idx {
            return None;
        }
        fence(Ordering::Acquire);
        let slot = (self.last_used_idx % self.size) as usize;
        let elem = unsafe {
            let ring_ptr = self.used_ptr.add(4) as *const VirtqUsedElem;
            core::ptr::read_volatile(ring_ptr.add(slot))
        };
        self.last_used_idx = self.last_used_idx.wrapping_add(1);
        Some((elem.id as u16, elem.len))
    }
}
