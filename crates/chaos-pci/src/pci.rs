//! PCIe Enhanced Configuration Access Mechanism (ECAM) scanner and BAR prober.

/// PCI vendor ID for NVIDIA Corporation.
pub const PCI_VENDOR_NVIDIA: u16 = 0x10DE;
/// PCI vendor ID for Intel Corporation.
pub const PCI_VENDOR_INTEL: u16 = 0x8086;
/// PCI vendor ID for Red Hat / Qumranet (QEMU virtual devices).
pub const PCI_VENDOR_REDHAT: u16 = 0x1AF4;
/// PCI device ID for QEMU `ivshmem-plain` / `ivshmem-doorbell`.
pub const PCI_DEVICE_IVSHMEM: u16 = 0x1110;
/// PCI device IDs for `virtio-net` (transitional `0x1000`, modern `0x1041`).
pub const PCI_DEVICE_VIRTIO_NET_LEGACY: u16 = 0x1000;
pub const PCI_DEVICE_VIRTIO_NET_MODERN: u16 = 0x1041;
/// PCI device IDs for `virtio-rng` (transitional `0x1005`, modern `0x1044`).
pub const PCI_DEVICE_VIRTIO_RNG_LEGACY: u16 = 0x1005;
pub const PCI_DEVICE_VIRTIO_RNG_MODERN: u16 = 0x1044;
/// PCI device ID for `virtio-pmem` (modern `0x105B`).
pub const PCI_DEVICE_VIRTIO_PMEM: u16 = 0x105B;

/// Known Blackwell GB202 PCI device IDs.
pub const PCI_DEVICE_RTX_5090: u16 = 0x2B85;
pub const PCI_DEVICE_RTX_PRO_6000_WS: u16 = 0x2BB1;
pub const PCI_DEVICE_RTX_PRO_6000_WS_ALT: u16 = 0x2BB2;
pub const PCI_DEVICE_RTX_PRO_6000D_MAXQ: u16 = 0x2BB4;
pub const PCI_DEVICE_RTX_PRO_6000_SERVER: u16 = 0x2BB5;

/// Known Ampere GA102 PCI device IDs.
pub const PCI_DEVICE_RTX_3090_TI: u16 = 0x2203;
pub const PCI_DEVICE_RTX_3090: u16 = 0x2204;
pub const PCI_DEVICE_RTX_3080: u16 = 0x2206;
pub const PCI_DEVICE_RTX_3080_TI: u16 = 0x2208;
pub const PCI_DEVICE_RTX_3080_12G: u16 = 0x220A;
pub const PCI_DEVICE_RTX_3080_LHR: u16 = 0x2216;
pub const PCI_DEVICE_RTX_A6000: u16 = 0x2230;
pub const PCI_DEVICE_RTX_A5000: u16 = 0x2231;
pub const PCI_DEVICE_RTX_A4500: u16 = 0x2232;
pub const PCI_DEVICE_RTX_A40: u16 = 0x2235;
pub const PCI_DEVICE_RTX_A10: u16 = 0x2236;

/// Known Intel Arc Battlemage (Xe2-HPG: BMG-G21 / BMG-G31) PCI device IDs.
pub const PCI_DEVICE_BMG_G21_0: u16 = 0xE202;
pub const PCI_DEVICE_BMG_G21_1: u16 = 0xE209;
pub const PCI_DEVICE_ARC_B580: u16 = 0xE20B;
pub const PCI_DEVICE_ARC_B570: u16 = 0xE20C;
pub const PCI_DEVICE_BMG_G21_2: u16 = 0xE20D;
pub const PCI_DEVICE_BMG_G21_3: u16 = 0xE210;
pub const PCI_DEVICE_ARC_PRO_B60: u16 = 0xE211;
pub const PCI_DEVICE_ARC_PRO_B50: u16 = 0xE212;
pub const PCI_DEVICE_ARC_PRO_B60_DUAL: u16 = 0xE215;
pub const PCI_DEVICE_ARC_PRO_B60_ALT: u16 = 0xE216;
pub const PCI_DEVICE_BMG_G31_0: u16 = 0xE220;
pub const PCI_DEVICE_BMG_G31_1: u16 = 0xE221;
pub const PCI_DEVICE_BMG_G31_2: u16 = 0xE222;
pub const PCI_DEVICE_ARC_PRO_B70: u16 = 0xE223;

const PCI_VENDOR_DEVICE_OFFSET: u16 = 0x00;
const PCI_COMMAND_OFFSET: u16 = 0x04;
const PCI_CLASS_REV_OFFSET: u16 = 0x08;
const PCI_HEADER_TYPE_OFFSET: u16 = 0x0C;
const PCI_BAR0_OFFSET: u16 = 0x10;
const PCI_SECONDARY_BUS_OFFSET: u16 = 0x19;
const PCI_HEADER_TYPE_MASK: u8 = 0x7F;
const PCI_HEADER_MULTIFUNC_BIT: u8 = 0x80;
const PCI_COMMAND_IO_SPACE: u16 = 1 << 0;
const PCI_COMMAND_MEM_SPACE: u16 = 1 << 1;
const PCI_COMMAND_BUS_MASTER: u16 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciAddr {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciDevice {
    pub addr: PciAddr,
    pub vendor_id: u16,
    pub device_id: u16,
    pub class_code: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub header_type: u8,
}

impl PciDevice {
    pub fn is_nvidia_gpu(&self) -> bool {
        // Class 0x03 = Display Controller (0x00 VGA, 0x02 3D controller)
        self.vendor_id == PCI_VENDOR_NVIDIA && self.class_code == 0x03
    }

    pub fn is_intel_gpu(&self) -> bool {
        self.vendor_id == PCI_VENDOR_INTEL && self.class_code == 0x03
    }

    pub fn is_battlemage_gpu(&self) -> bool {
        self.is_intel_gpu()
            && matches!(
                self.device_id,
                PCI_DEVICE_BMG_G21_0
                    | PCI_DEVICE_BMG_G21_1
                    | PCI_DEVICE_ARC_B580
                    | PCI_DEVICE_ARC_B570
                    | PCI_DEVICE_BMG_G21_2
                    | PCI_DEVICE_BMG_G21_3
                    | PCI_DEVICE_ARC_PRO_B60
                    | PCI_DEVICE_ARC_PRO_B50
                    | PCI_DEVICE_ARC_PRO_B60_DUAL
                    | PCI_DEVICE_ARC_PRO_B60_ALT
                    | PCI_DEVICE_BMG_G31_0
                    | PCI_DEVICE_BMG_G31_1
                    | PCI_DEVICE_BMG_G31_2
                    | PCI_DEVICE_ARC_PRO_B70
            )
    }

    pub fn is_ivshmem(&self) -> bool {
        self.vendor_id == PCI_VENDOR_REDHAT && self.device_id == PCI_DEVICE_IVSHMEM
    }

    pub fn is_virtio_net(&self) -> bool {
        self.vendor_id == PCI_VENDOR_REDHAT
            && (self.device_id == PCI_DEVICE_VIRTIO_NET_LEGACY
                || self.device_id == PCI_DEVICE_VIRTIO_NET_MODERN)
    }

    pub fn is_virtio_pmem(&self) -> bool {
        self.vendor_id == PCI_VENDOR_REDHAT && self.device_id == PCI_DEVICE_VIRTIO_PMEM
    }

    pub fn is_virtio_rng(&self) -> bool {
        self.vendor_id == PCI_VENDOR_REDHAT
            && (self.device_id == PCI_DEVICE_VIRTIO_RNG_LEGACY
                || self.device_id == PCI_DEVICE_VIRTIO_RNG_MODERN)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciBar {
    pub index: u8,
    pub addr: u64,
    pub size: u64,
    pub is_64bit: bool,
    pub prefetchable: bool,
    pub is_io: bool,
}

/// ACPI MCFG ECAM segment window.
///
/// Per the PCI Firmware Specification (ACPI MCFG), `base` is the base address
/// corresponding to Bus 0 of the segment, and `start_bus..=end_bus` is the
/// valid bus range covered by this allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ecam {
    base: u64,
    start_bus: u8,
    end_bus: u8,
}

impl Ecam {
    /// Create an ECAM accessor for an identity-mapped PCIe configuration window.
    ///
    /// # Safety
    /// Caller must ensure `base` is 4 KiB-aligned, corresponds to bus 0 of the
    /// segment per ACPI MCFG, and is identity-mapped as MMIO memory across
    /// `start_bus..=end_bus` (each bus is 1 MiB).
    pub const unsafe fn new(base: u64, start_bus: u8, end_bus: u8) -> Self {
        assert!(base != 0 && (base & 0xFFF) == 0, "ECAM base must be non-null and 4 KiB aligned");
        assert!(start_bus <= end_bus, "ECAM start_bus must be <= end_bus");
        Self {
            base,
            start_bus,
            end_bus,
        }
    }

    #[inline]
    pub const fn base(&self) -> u64 {
        self.base
    }

    #[inline]
    pub const fn start_bus(&self) -> u8 {
        self.start_bus
    }

    #[inline]
    pub const fn end_bus(&self) -> u8 {
        self.end_bus
    }

    #[inline]
    fn reg_ptr(&self, addr: PciAddr, offset: u16) -> usize {
        assert!(
            addr.bus >= self.start_bus && addr.bus <= self.end_bus,
            "PCI bus out of ECAM range"
        );
        assert!(
            addr.dev < 32 && addr.func < 8 && offset < 4096,
            "PCI address or config offset out of range"
        );
        let off = ((addr.bus as u64) << 20)
            | ((addr.dev as u64) << 15)
            | ((addr.func as u64) << 12)
            | (offset as u64);
        (self.base + off) as usize
    }

    pub fn read32(&self, addr: PciAddr, offset: u16) -> u32 {
        assert!(offset.is_multiple_of(4));
        unsafe { core::ptr::read_volatile(self.reg_ptr(addr, offset) as *const u32) }
    }

    pub fn write32(&self, addr: PciAddr, offset: u16, val: u32) {
        assert!(offset.is_multiple_of(4));
        unsafe { core::ptr::write_volatile(self.reg_ptr(addr, offset) as *mut u32, val) }
    }

    pub fn read8(&self, addr: PciAddr, offset: u16) -> u8 {
        unsafe { core::ptr::read_volatile(self.reg_ptr(addr, offset) as *const u8) }
    }

    pub fn write8(&self, addr: PciAddr, offset: u16, val: u8) {
        unsafe { core::ptr::write_volatile(self.reg_ptr(addr, offset) as *mut u8, val) }
    }

    pub fn read16(&self, addr: PciAddr, offset: u16) -> u16 {
        assert!(offset.is_multiple_of(2));
        unsafe { core::ptr::read_volatile(self.reg_ptr(addr, offset) as *const u16) }
    }

    pub fn write16(&self, addr: PciAddr, offset: u16, val: u16) {
        assert!(offset.is_multiple_of(2));
        unsafe { core::ptr::write_volatile(self.reg_ptr(addr, offset) as *mut u16, val) }
    }

    pub fn read_device(&self, addr: PciAddr) -> Option<PciDevice> {
        let id = self.read32(addr, PCI_VENDOR_DEVICE_OFFSET);
        let vendor_id = (id & 0xFFFF) as u16;
        if vendor_id == 0xFFFF || vendor_id == 0x0000 {
            return None;
        }
        let device_id = (id >> 16) as u16;
        let class_rev = self.read32(addr, PCI_CLASS_REV_OFFSET);
        let prog_if = ((class_rev >> 8) & 0xFF) as u8;
        let subclass = ((class_rev >> 16) & 0xFF) as u8;
        let class_code = ((class_rev >> 24) & 0xFF) as u8;
        let hdr = self.read32(addr, PCI_HEADER_TYPE_OFFSET);
        let header_type = ((hdr >> 16) & 0xFF) as u8;

        Some(PciDevice {
            addr,
            vendor_id,
            device_id,
            class_code,
            subclass,
            prog_if,
            header_type,
        })
    }

    fn scan_bus(&self, bus: u8, mut visit: impl FnMut(PciDevice)) {
        for dev in 0..32u8 {
            let addr0 = PciAddr { bus, dev, func: 0 };
            let Some(dev0) = self.read_device(addr0) else {
                continue;
            };
            let is_multifunc = (dev0.header_type & PCI_HEADER_MULTIFUNC_BIT) != 0;
            visit(dev0);
            if is_multifunc {
                for func in 1..8u8 {
                    let addr = PciAddr { bus, dev, func };
                    if let Some(d) = self.read_device(addr) {
                        visit(d);
                    }
                }
            }
        }
    }

    /// Enumerate reachable PCIe functions via recursive PCI-to-PCI bridge discovery.
    ///
    /// Starts at `start_bus` (bus 0) and only descends into secondary buses exposed
    /// by Type-1 PCI-to-PCI bridges, avoiding ~8,000 unnecessary ECAM reads on empty
    /// buses (cuts PCI scan time from ~24 ms to < 1 ms).
    pub fn for_each_device(&self, mut f: impl FnMut(PciDevice)) {
        let mut visited = [false; 256];
        self.scan_bus_recursive(self.start_bus, &mut visited, &mut f);

        // Multi-function host bridge at 00:00.x can expose additional root buses.
        if self.start_bus == 0 {
            let root0 = PciAddr {
                bus: 0,
                dev: 0,
                func: 0,
            };
            if let Some(d0) = self.read_device(root0)
                && (d0.header_type & PCI_HEADER_MULTIFUNC_BIT) != 0
            {
                for func in 1..8u8 {
                    let root_f = PciAddr {
                        bus: 0,
                        dev: 0,
                        func,
                    };
                    if self.read_device(root_f).is_some()
                        && func >= self.start_bus
                        && func <= self.end_bus
                    {
                        self.scan_bus_recursive(func, &mut visited, &mut f);
                    }
                }
            }
        }
    }

    fn scan_bus_recursive(&self, bus: u8, visited: &mut [bool; 256], f: &mut impl FnMut(PciDevice)) {
        if bus < self.start_bus || bus > self.end_bus || visited[bus as usize] {
            return;
        }
        visited[bus as usize] = true;

        self.scan_bus(bus, |d| {
            f(d);
            // Header Type 1 = PCI-to-PCI bridge: Secondary Bus Number is at config offset 0x19.
            if (d.header_type & PCI_HEADER_TYPE_MASK) == 0x01 {
                let secondary_bus = self.read8(d.addr, PCI_SECONDARY_BUS_OFFSET);
                if secondary_bus != 0 && secondary_bus != d.addr.bus {
                    self.scan_bus_recursive(secondary_bus, visited, f);
                }
            }
        });
    }

    /// Brute-force enumerate every bus in `start_bus..=end_bus`.
    pub fn for_each_device_all_buses(&self, mut f: impl FnMut(PciDevice)) {
        for bus in self.start_bus..=self.end_bus {
            self.scan_bus(bus, &mut f);
        }
    }

    /// Enable PCI Memory Space decode and Bus Mastering for DMA/MMIO access.
    pub fn enable_mmio_and_bus_master(&self, addr: PciAddr) {
        let cmd = self.read16(addr, PCI_COMMAND_OFFSET);
        self.write16(
            addr,
            PCI_COMMAND_OFFSET,
            cmd | PCI_COMMAND_MEM_SPACE | PCI_COMMAND_BUS_MASTER,
        );
    }

    /// Probe a PCI BAR (`0..6` for Type-0 endpoints, `0..2` for Type-1 bridges)
    /// for its physical base address and exact byte size.
    ///
    /// Returns `None` if the function is absent, `index` is out of range for the
    /// device's header type, `index` is the upper half of a 64-bit BAR, or the
    /// BAR is unimplemented.
    ///
    /// Temporarily disables Memory and I/O decode on the device while sizing,
    /// then restores both the BAR and Command register.
    pub fn probe_bar(&self, addr: PciAddr, index: u8) -> Option<PciBar> {
        let dev = self.read_device(addr)?;
        let max_bars = match dev.header_type & PCI_HEADER_TYPE_MASK {
            0x00 => 6,
            0x01 => 2,
            _ => return None,
        };
        if index >= max_bars {
            return None;
        }

        // Ensure `index` is not the upper 32 bits of a preceding 64-bit memory BAR.
        let mut i = 0u8;
        while i < index {
            let val = self.read32(addr, PCI_BAR0_OFFSET + (i as u16) * 4);
            let is_mem_64 = (val & 0x1) == 0 && ((val >> 1) & 0x3) == 0x2;
            if is_mem_64 {
                if i + 1 == index {
                    return None;
                }
                i += 2;
            } else {
                i += 1;
            }
        }

        let reg = PCI_BAR0_OFFSET + (index as u16) * 4;
        let orig_cmd = self.read16(addr, PCI_COMMAND_OFFSET);
        let orig_low = self.read32(addr, reg);
        if orig_low == 0xFFFF_FFFF {
            return None;
        }

        let is_io = (orig_low & 0x1) != 0;
        if is_io {
            let base = (orig_low & !0x3) as u64;
            if base == 0 {
                return None;
            }
            self.write16(
                addr,
                PCI_COMMAND_OFFSET,
                orig_cmd & !(PCI_COMMAND_IO_SPACE | PCI_COMMAND_MEM_SPACE),
            );
            self.write32(addr, reg, 0xFFFF_FFFF);
            let mask = self.read32(addr, reg) & !0x3;
            self.write32(addr, reg, orig_low);
            self.write16(addr, PCI_COMMAND_OFFSET, orig_cmd);
            // Isolate lowest set bit so both 16-bit and 32-bit I/O BARs decode accurately.
            let size = mask.isolate_lowest_one() as u64;
            if size == 0 {
                return None;
            }
            return Some(PciBar {
                index,
                addr: base,
                size,
                is_64bit: false,
                prefetchable: false,
                is_io: true,
            });
        }

        let bar_type = (orig_low >> 1) & 0x3;
        let is_64bit = match bar_type {
            0x0 => false,
            0x2 => true,
            _ => return None, // Reserved PCI BAR type (0x1 / 0x3).
        };
        let prefetchable = (orig_low & 0x8) != 0;

        if is_64bit && index + 1 >= max_bars {
            return None;
        }

        let orig_high = if is_64bit {
            self.read32(addr, reg + 4)
        } else {
            0
        };
        let base = ((orig_high as u64) << 32) | ((orig_low & !0xF) as u64);

        // Disable decode while sizing BAR.
        self.write16(
            addr,
            PCI_COMMAND_OFFSET,
            orig_cmd & !(PCI_COMMAND_IO_SPACE | PCI_COMMAND_MEM_SPACE),
        );

        self.write32(addr, reg, 0xFFFF_FFFF);
        let mask_low = self.read32(addr, reg) & !0xF;
        let mask_high = if is_64bit {
            self.write32(addr, reg + 4, 0xFFFF_FFFF);
            self.read32(addr, reg + 4)
        } else {
            0xFFFF_FFFF
        };

        // Restore original BAR and Command register.
        self.write32(addr, reg, orig_low);
        if is_64bit {
            self.write32(addr, reg + 4, orig_high);
        }
        self.write16(addr, PCI_COMMAND_OFFSET, orig_cmd);

        let size = if is_64bit {
            let full_mask = ((mask_high as u64) << 32) | (mask_low as u64);
            if full_mask == 0 {
                return None;
            }
            (!full_mask).wrapping_add(1)
        } else {
            if mask_low == 0 {
                return None;
            }
            (!mask_low).wrapping_add(1) as u64
        };
        if size == 0 {
            return None;
        }

        Some(PciBar {
            index,
            addr: base,
            size,
            is_64bit,
            prefetchable,
            is_io: false,
        })
    }

    /// Walk reachable PCI functions on this ECAM segment and assign physical
    /// addresses to any unmapped (`0x0`) memory BARs from `mmio32` / `mmio64`.
    ///
    /// Intended for firmware-less direct-boot environments (such as QEMU `virt`
    /// AArch64 `-kernel`) where no UEFI/U-Boot PCI enumerator ran before the
    /// kernel. Skips I/O BARs, already-mapped BARs, unimplemented BARs, and the
    /// upper 32-bit slot of 64-bit BARs. Allocates each unmapped memory BAR with
    /// natural power-of-two alignment, writes the assigned base while preserving
    /// read-only BAR attribute bits, and enables `COMMAND` Memory Space + Bus
    /// Master on every device that received at least one BAR assignment.
    ///
    /// Returns the total number of BARs assigned.
    pub fn assign_unmapped_bars(
        &self,
        mmio32: core::ops::Range<u64>,
        mmio64: core::ops::Range<u64>,
    ) -> usize {
        let mut cur32 = mmio32.start;
        let end32 = mmio32.end.min(1u64 << 32);
        let mut cur64 = mmio64.start;
        let end64 = mmio64.end;
        let mut assigned_total = 0usize;

        self.for_each_device(|dev| {
            let max_bars = match dev.header_type & PCI_HEADER_TYPE_MASK {
                0x00 => 6u8,
                0x01 => 2u8,
                _ => return,
            };

            let mut assigned_on_dev = false;
            let mut idx = 0u8;
            while idx < max_bars {
                let reg = PCI_BAR0_OFFSET + (idx as u16) * 4;
                let orig_low = self.read32(dev.addr, reg);
                let slot = classify_bar_slot(orig_low, idx, max_bars);
                let is_64bit = match slot {
                    BarSlot::Skip(step) => {
                        idx = idx.saturating_add(step);
                        continue;
                    }
                    BarSlot::Mem32 => false,
                    BarSlot::Mem64 => true,
                };
                let step = if is_64bit { 2u8 } else { 1u8 };

                let orig_high = if is_64bit {
                    self.read32(dev.addr, reg + 4)
                } else {
                    0
                };
                let existing_base = ((orig_high as u64) << 32) | ((orig_low & !0xF) as u64);
                if existing_base != 0 {
                    idx += step;
                    continue;
                }

                // Temporarily disable decode while sizing the unmapped BAR.
                let orig_cmd = self.read16(dev.addr, PCI_COMMAND_OFFSET);
                self.write16(
                    dev.addr,
                    PCI_COMMAND_OFFSET,
                    orig_cmd & !(PCI_COMMAND_IO_SPACE | PCI_COMMAND_MEM_SPACE),
                );

                self.write32(dev.addr, reg, 0xFFFF_FFFF);
                let mask_low = self.read32(dev.addr, reg) & !0xF;
                let size_opt = if is_64bit {
                    self.write32(dev.addr, reg + 4, 0xFFFF_FFFF);
                    let mask_high = self.read32(dev.addr, reg + 4);
                    decode_bar_size_64(mask_low, mask_high)
                } else {
                    decode_bar_size_32(mask_low)
                };

                let assigned = size_opt.and_then(|size| {
                    if is_64bit {
                        alloc_aligned(&mut cur64, end64, size)
                    } else {
                        alloc_aligned(&mut cur32, end32, size)
                    }
                });

                if let Some(new_base) = assigned {
                    self.write32(dev.addr, reg, ((new_base as u32) & !0xF) | (orig_low & 0xF));
                    if is_64bit {
                        self.write32(dev.addr, reg + 4, (new_base >> 32) as u32);
                    }
                    assigned_on_dev = true;
                    assigned_total += 1;
                } else {
                    self.write32(dev.addr, reg, orig_low);
                    if is_64bit {
                        self.write32(dev.addr, reg + 4, orig_high);
                    }
                }

                self.write16(dev.addr, PCI_COMMAND_OFFSET, orig_cmd);
                idx += step;
            }

            if assigned_on_dev {
                self.enable_mmio_and_bus_master(dev.addr);
            }
        });

        assigned_total
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BarSlot {
    Mem32,
    Mem64,
    Skip(u8),
}

#[inline]
fn classify_bar_slot(orig_low: u32, idx: u8, max_bars: u8) -> BarSlot {
    if orig_low == 0xFFFF_FFFF {
        return BarSlot::Skip(1);
    }
    if (orig_low & 0x1) != 0 {
        // I/O space BAR: skip without assigning MMIO.
        return BarSlot::Skip(1);
    }
    match (orig_low >> 1) & 0x3 {
        0x0 => BarSlot::Mem32,
        0x2 if idx + 1 < max_bars => BarSlot::Mem64,
        _ => BarSlot::Skip(1),
    }
}

#[inline]
fn decode_bar_size_32(mask_low: u32) -> Option<u64> {
    let masked = mask_low & !0xF;
    if masked == 0 {
        return None;
    }
    let size = (!masked).wrapping_add(1) as u64;
    if size.is_power_of_two() {
        Some(size)
    } else {
        None
    }
}

#[inline]
fn decode_bar_size_64(mask_low: u32, mask_high: u32) -> Option<u64> {
    let full_mask = ((mask_high as u64) << 32) | ((mask_low & !0xF) as u64);
    if full_mask == 0 {
        return None;
    }
    let size = (!full_mask).wrapping_add(1);
    if size.is_power_of_two() {
        Some(size)
    } else {
        None
    }
}

#[inline]
fn alloc_aligned(cursor: &mut u64, end: u64, size: u64) -> Option<u64> {
    if size == 0 || !size.is_power_of_two() {
        return None;
    }
    let mask = size - 1;
    let aligned = cursor.checked_add(mask)? & !mask;
    let next = aligned.checked_add(size)?;
    if next > end {
        return None;
    }
    *cursor = next;
    Some(aligned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bar_slot_classification_skips_io_reserved_and_last_64bit_slot() {
        assert_eq!(classify_bar_slot(0x0000_0000, 0, 6), BarSlot::Mem32);
        assert_eq!(classify_bar_slot(0x0000_000C, 4, 6), BarSlot::Mem64);
        // 64-bit BAR cannot start at the final BAR slot (no upper dword slot).
        assert_eq!(classify_bar_slot(0x0000_0004, 5, 6), BarSlot::Skip(1));
        assert_eq!(classify_bar_slot(0x0000_0004, 1, 2), BarSlot::Skip(1));
        // I/O BARs and invalid/reserved BAR types are skipped.
        assert_eq!(classify_bar_slot(0x0000_0001, 0, 6), BarSlot::Skip(1));
        assert_eq!(classify_bar_slot(0x0000_0002, 0, 6), BarSlot::Skip(1));
        assert_eq!(classify_bar_slot(0x0000_0006, 0, 6), BarSlot::Skip(1));
        assert_eq!(classify_bar_slot(0xFFFF_FFFF, 0, 6), BarSlot::Skip(1));
    }

    #[test]
    fn bar_size_decoding_and_natural_alignment() {
        assert_eq!(decode_bar_size_32(0), None);
        assert_eq!(decode_bar_size_32(0xFFFF_F000), Some(0x1000));
        assert_eq!(decode_bar_size_32(0xFFF0_0000), Some(0x0010_0000));
        assert_eq!(decode_bar_size_64(0, 0), None);
        assert_eq!(decode_bar_size_64(0xFFFF_C000, 0xFFFF_FFFF), Some(0x4000));
        assert_eq!(
            decode_bar_size_64(0x0000_0000, 0xFFFF_FFFC),
            Some(16 * 1024 * 1024 * 1024)
        );

        let mut cur32 = 0x1000_0000u64;
        let end32 = 0x1002_0000u64;
        assert_eq!(alloc_aligned(&mut cur32, end32, 0x1000), Some(0x1000_0000));
        // Next 64 KiB BAR must naturally align up to 0x1001_0000.
        assert_eq!(alloc_aligned(&mut cur32, end32, 0x1_0000), Some(0x1001_0000));
        assert_eq!(cur32, 0x1002_0000);
        // Exhausted range returns None without advancing cursor.
        assert_eq!(alloc_aligned(&mut cur32, end32, 0x1000), None);
        assert_eq!(cur32, 0x1002_0000);

        let mut cur64 = 0x80_0000_0000u64;
        let end64 = 0x80_0001_0000u64;
        assert_eq!(
            alloc_aligned(&mut cur64, end64, 0x4000),
            Some(0x80_0000_0000)
        );
        assert_eq!(
            alloc_aligned(&mut cur64, end64, 0x8000),
            Some(0x80_0000_8000)
        );
        assert_eq!(alloc_aligned(&mut cur64, end64, 0x1000), None);
    }
}
