//! Clean-room Synopsys DWMAC 4.20a / Rockchip RK3588 GMAC Ethernet driver (`feature = "dwmac"`).
//!
//! Drives standard DesignWare EQoS MAC/MTL/DMA registers with 16-byte normal
//! descriptors over `chaos_dma::DmaAllocator` and explicit AArch64 cache
//! maintenance (`DmaBuf::{clean_for_device, invalidate_for_cpu}`), implementing
//! both `smoltcp::phy::Device` + `ipv6::PollNetDevice` and `l2::RawFrameDevice`.

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};

#[cfg(feature = "ipv6")]
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
#[cfg(feature = "ipv6")]
use smoltcp::time::Instant;

// Standard Synopsys DWMAC 4.x (EQoS) register offsets
pub const MAC_CONFIG: usize = 0x0000;
pub const MAC_PACKET_FILTER: usize = 0x0008;
pub const MAC_VERSION: usize = 0x0110;
pub const MAC_MDIO_ADDR: usize = 0x0200;
pub const MAC_MDIO_DATA: usize = 0x0204;
pub const MAC_ADDRESS0_HIGH: usize = 0x0300;
pub const MAC_ADDRESS0_LOW: usize = 0x0304;

pub const MTL_OMR: usize = 0x0C00;
pub const MTL_TXQ0_OMR: usize = 0x0D00;
pub const MTL_RXQ0_OMR: usize = 0x0D30;

pub const DMA_BUS_MODE: usize = 0x1000;
pub const DMA_SYSBUS_MODE: usize = 0x1004;
pub const DMA_CH0_CONTROL: usize = 0x1100;
pub const DMA_CH0_TX_CONTROL: usize = 0x1104;
pub const DMA_CH0_RX_CONTROL: usize = 0x1108;
pub const DMA_CH0_TXDESC_LIST_HADDR: usize = 0x1110;
pub const DMA_CH0_TXDESC_LIST_ADDR: usize = 0x1114;
pub const DMA_CH0_RXDESC_LIST_HADDR: usize = 0x1118;
pub const DMA_CH0_RXDESC_LIST_ADDR: usize = 0x111C;
pub const DMA_CH0_TXDESC_TAIL_PTR: usize = 0x1120;
pub const DMA_CH0_RXDESC_TAIL_PTR: usize = 0x1128;
pub const DMA_CH0_TXDESC_RING_LEN: usize = 0x112C;
pub const DMA_CH0_RXDESC_RING_LEN: usize = 0x1130;
pub const DMA_CH0_STATUS: usize = 0x1160;

// MAC_CONFIG bits
const MAC_CFG_RE: u32 = 1 << 0;
const MAC_CFG_TE: u32 = 1 << 1;
const MAC_CFG_DM: u32 = 1 << 13; // Full duplex
const MAC_CFG_FES: u32 = 1 << 14; // 100 Mbps (when PS=1)
const MAC_CFG_PS: u32 = 1 << 15; // Port select: 0 = 1000 Mbps GMII, 1 = 10/100 MII
const MAC_CFG_ACS: u32 = 1 << 20; // Automatic pad/CRC stripping
const MAC_CFG_CST: u32 = 1 << 21; // CRC stripping for Type frames

// MAC_MDIO_ADDR bits (Clause-22)
const MDIO_GB: u32 = 1 << 0; // Busy
const MDIO_GOC_WRITE: u32 = 1 << 2; // GOC[1:0] = 0b01
const MDIO_GOC_READ: u32 = 3 << 2; // GOC[1:0] = 0b11
const MDIO_CR_DIV_102: u32 = 4 << 8; // CSR clock 150-250 MHz -> MDC ~2 MHz

// Standard IEEE 802.3 MII PHY registers
const MII_BMSR: u8 = 1;
const MII_BMSR_LSTATUS: u16 = 1 << 2;

// DMA_BUS_MODE / Channel control bits
const DMA_MODE_SWR: u32 = 1 << 0;
const DMA_SYSBUS_AAL: u32 = 1 << 12;
const DMA_SYSBUS_FB: u32 = 1 << 0;
const DMA_CH_TX_ST: u32 = 1 << 0;
const DMA_CH_RX_ST: u32 = 1 << 0;
const DMA_CH_PBL_16: u32 = 16 << 16;

// MTL queue enable bits (Store-and-Forward + 4 KiB queue size)
const MTL_TXQ_TSF: u32 = 1 << 1;
const MTL_TXQ_TXQEN: u32 = 2 << 2;
const MTL_TXQ_TQS_4K: u32 = 15 << 16; // (15 + 1) * 256 B = 4 KiB
const MTL_RXQ_RSF: u32 = 1 << 5;
const MTL_RXQ_RQS_4K: u32 = 15 << 20;

// Normal descriptor bits (DWMAC 4.x)
pub const DESC_OWN: u32 = 1 << 31;
pub const TDES3_FD: u32 = 1 << 29;
pub const TDES3_LD: u32 = 1 << 28;
pub const RDES3_BUF1V: u32 = 1 << 24;
pub const RDES3_FD: u32 = 1 << 29;
pub const RDES3_LD: u32 = 1 << 28;
pub const RDES3_ES: u32 = 1 << 15;
pub const RDES3_PL_MASK: u32 = 0x7FFF;

pub const RING_SIZE: usize = 32;
pub const SLOT_SIZE: usize = 2048;
pub const DEFAULT_IP_MTU: usize = 1500;
#[cfg(feature = "ipv6")]
const ETH_HDR_LEN: usize = 14;
const POLL_MAX_SPINS: u32 = 200_000;

#[inline]
fn mmio_read32(base: usize, off: usize) -> u32 {
    unsafe { core::ptr::read_volatile((base + off) as *const u32) }
}

#[inline]
fn mmio_write32(base: usize, off: usize, val: u32) {
    unsafe { core::ptr::write_volatile((base + off) as *mut u32, val) }
}

#[inline]
fn dsb_sy() {
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// 16-byte DWMAC 4.x normal DMA descriptor (TX read / RX read / write-back).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DwmacDesc {
    pub des0: u32,
    pub des1: u32,
    pub des2: u32,
    pub des3: u32,
}

impl DwmacDesc {
    /// Encode a single-descriptor TX frame buffer (`OWN | FD | LD`).
    #[inline]
    pub const fn tx_encode(phys_addr: u64, len: usize) -> Self {
        let len_u32 = (len as u32) & 0x3FFF;
        Self {
            des0: phys_addr as u32,
            des1: (phys_addr >> 32) as u32,
            des2: len_u32,
            des3: DESC_OWN | TDES3_FD | TDES3_LD | ((len as u32) & 0x7FFF),
        }
    }

    /// Arm an RX descriptor pointing to `phys_addr` (`OWN | BUF1V`).
    #[inline]
    pub const fn rx_arm(phys_addr: u64) -> Self {
        Self {
            des0: phys_addr as u32,
            des1: (phys_addr >> 32) as u32,
            des2: 0,
            des3: DESC_OWN | RDES3_BUF1V,
        }
    }

    /// Decode a completed RX write-back descriptor.
    ///
    /// Returns `None` while still owned by DMA, `Some(Ok(len))` on a valid
    /// single-descriptor frame, or `Some(Err(()))` on error/truncated frame.
    #[inline]
    pub const fn rx_decode(&self) -> Option<Result<usize, ()>> {
        if (self.des3 & DESC_OWN) != 0 {
            return None;
        }
        let ok_bounds = (self.des3 & RDES3_FD) != 0 && (self.des3 & RDES3_LD) != 0;
        let has_err = (self.des3 & RDES3_ES) != 0;
        if !ok_bounds || has_err {
            return Some(Err(()));
        }
        Some(Ok((self.des3 & RDES3_PL_MASK) as usize))
    }
}

/// Encode `MAC_MDIO_ADDR` for a Clause-22 PHY read or write.
#[inline]
pub const fn mdio_addr_encode(phy_addr: u8, reg: u8, is_write: bool) -> u32 {
    let op = if is_write {
        MDIO_GOC_WRITE
    } else {
        MDIO_GOC_READ
    };
    (((phy_addr as u32) & 0x1F) << 21)
        | (((reg as u32) & 0x1F) << 16)
        | MDIO_CR_DIV_102
        | op
        | MDIO_GB
}

struct DwmacRxRing {
    base: usize,
    descs: DmaBuf,
    pool: DmaBuf,
    head: usize,
}

impl DwmacRxRing {
    #[inline]
    fn desc_ptr(&self, idx: usize) -> *mut DwmacDesc {
        unsafe { (self.descs.ptr() as *mut DwmacDesc).add(idx) }
    }

    #[inline]
    fn slot_phys(&self, idx: usize) -> u64 {
        self.pool.phys() + (idx * SLOT_SIZE) as u64
    }

    #[inline]
    fn slot(&self, idx: usize) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.pool.ptr().add(idx * SLOT_SIZE), SLOT_SIZE) }
    }

    fn has_ready(&self) -> bool {
        self.descs.invalidate_for_cpu();
        let desc = unsafe { self.desc_ptr(self.head).read_volatile() };
        (desc.des3 & DESC_OWN) == 0
    }

    fn recycle(&mut self, idx: usize) {
        let phys = self.slot_phys(idx);
        unsafe {
            self.desc_ptr(idx).write_volatile(DwmacDesc::rx_arm(phys));
        }
        self.descs.clean_for_device();
        dsb_sy();
        let tail_phys = self.descs.phys() + (idx * core::mem::size_of::<DwmacDesc>()) as u64;
        mmio_write32(self.base, DMA_CH0_RXDESC_TAIL_PTR, tail_phys as u32);
    }
}

struct DwmacTxRing {
    base: usize,
    descs: DmaBuf,
    pool: DmaBuf,
    head: usize,
}

impl DwmacTxRing {
    #[inline]
    fn desc_ptr(&self, idx: usize) -> *mut DwmacDesc {
        unsafe { (self.descs.ptr() as *mut DwmacDesc).add(idx) }
    }

    #[inline]
    fn slot_phys(&self, idx: usize) -> u64 {
        self.pool.phys() + (idx * SLOT_SIZE) as u64
    }

    #[inline]
    fn slot_mut(&mut self, idx: usize) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.pool.ptr().add(idx * SLOT_SIZE), SLOT_SIZE) }
    }

    fn can_send(&self) -> bool {
        self.descs.invalidate_for_cpu();
        let cur = unsafe { self.desc_ptr(self.head).read_volatile() };
        (cur.des3 & DESC_OWN) == 0
    }

    fn send_with<F>(&mut self, write_frame: F) -> bool
    where
        F: FnOnce(&mut [u8]) -> Option<usize>,
    {
        if !self.can_send() {
            return false;
        }
        let idx = self.head;
        let Some(len) = write_frame(self.slot_mut(idx)) else {
            return false;
        };
        if len == 0 || len > SLOT_SIZE {
            return false;
        }
        let phys = self.slot_phys(idx);
        unsafe {
            self.desc_ptr(idx)
                .write_volatile(DwmacDesc::tx_encode(phys, len));
        }
        self.pool.clean_for_device();
        self.descs.clean_for_device();
        dsb_sy();

        self.head = (idx + 1) % RING_SIZE;
        let tail_phys = self.descs.phys() + (self.head * core::mem::size_of::<DwmacDesc>()) as u64;
        mmio_write32(self.base, DMA_CH0_TXDESC_TAIL_PTR, tail_phys as u32);
        true
    }
}

/// Polling Synopsys DWMAC 4.20a / RK3588 GMAC Ethernet driver.
pub struct DwmacDriver {
    base: usize,
    mac: [u8; 6],
    ip_mtu: usize,
    rx: DwmacRxRing,
    tx: DwmacTxRing,
}

impl DwmacDriver {
    /// Read the hardware version register (`MAC_VERSION`).
    pub fn hw_version(&self) -> u32 {
        mmio_read32(self.base, MAC_VERSION)
    }

    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    pub fn ip_mtu(&self) -> usize {
        self.ip_mtu
    }

    /// Clause-22 MDIO PHY register read.
    pub fn mdio_read(&self, phy_addr: u8, reg: u8) -> Option<u16> {
        self.wait_mdio_ready()?;
        mmio_write32(
            self.base,
            MAC_MDIO_ADDR,
            mdio_addr_encode(phy_addr, reg, false),
        );
        self.wait_mdio_ready()?;
        Some((mmio_read32(self.base, MAC_MDIO_DATA) & 0xFFFF) as u16)
    }

    /// Clause-22 MDIO PHY register write.
    pub fn mdio_write(&self, phy_addr: u8, reg: u8, val: u16) -> bool {
        if self.wait_mdio_ready().is_none() {
            return false;
        }
        mmio_write32(self.base, MAC_MDIO_DATA, val as u32);
        mmio_write32(
            self.base,
            MAC_MDIO_ADDR,
            mdio_addr_encode(phy_addr, reg, true),
        );
        self.wait_mdio_ready().is_some()
    }

    /// Poll IEEE 802.3 BMSR (`reg 1`) twice (latched-low link bit) and return `true` if link is up.
    pub fn poll_phy_link(&self, phy_addr: u8) -> bool {
        let _ = self.mdio_read(phy_addr, MII_BMSR);
        self.mdio_read(phy_addr, MII_BMSR)
            .is_some_and(|bmsr| (bmsr & MII_BMSR_LSTATUS) != 0)
    }

    fn wait_mdio_ready(&self) -> Option<()> {
        for _ in 0..POLL_MAX_SPINS {
            if (mmio_read32(self.base, MAC_MDIO_ADDR) & MDIO_GB) == 0 {
                return Some(());
            }
            core::hint::spin_loop();
        }
        None
    }

    /// Probe and initialize a DWMAC controller from the FDT (`rockchip,rk3588-gmac` / `snps,dwmac-4.20a`).
    #[cfg(feature = "fdt")]
    pub fn init_from_fdt(
        fdt: &crate::fdt::FdtInfo,
        mac: [u8; 6],
        dma: &mut DmaAllocator,
    ) -> Option<Self> {
        let range = fdt.dwmac?;
        if range.base == 0 || range.size < 0x2000 {
            return None;
        }
        if !unsafe { crate::paging::ensure_identity_mapped_mmio(range.base, range.size) } {
            return None;
        }
        unsafe { Self::init(range.base as usize, mac, dma) }
    }

    /// Reset and initialize a DWMAC 4.20a controller at identity-mapped `base`.
    ///
    /// # Safety
    /// `base..base + 0x2000` must be identity-mapped as Device-nGnRnE MMIO pointing
    /// to a DWMAC 4.x controller whose clocks/resets/RGMII pinmux are active.
    pub unsafe fn init(base: usize, mac: [u8; 6], dma: &mut DmaAllocator) -> Option<Self> {
        if base == 0 {
            return None;
        }
        let ring_bytes = RING_SIZE * core::mem::size_of::<DwmacDesc>();
        let tx_descs = dma.alloc_zeroed(ring_bytes, PAGE_SIZE).ok()?;
        let rx_descs = dma.alloc_zeroed(ring_bytes, PAGE_SIZE).ok()?;
        let tx_pool = dma.alloc_zeroed(RING_SIZE * SLOT_SIZE, PAGE_SIZE).ok()?;
        let rx_pool = dma.alloc_zeroed(RING_SIZE * SLOT_SIZE, PAGE_SIZE).ok()?;

        let drv = Self {
            base,
            mac,
            ip_mtu: DEFAULT_IP_MTU,
            rx: DwmacRxRing {
                base,
                descs: rx_descs,
                pool: rx_pool,
                head: 0,
            },
            tx: DwmacTxRing {
                base,
                descs: tx_descs,
                pool: tx_pool,
                head: 0,
            },
        };

        // 1. Software reset DMA engine.
        mmio_write32(base, DMA_BUS_MODE, DMA_MODE_SWR);
        let mut reset_ok = false;
        for _ in 0..POLL_MAX_SPINS {
            if (mmio_read32(base, DMA_BUS_MODE) & DMA_MODE_SWR) == 0 {
                reset_ok = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !reset_ok {
            return None;
        }

        // 2. Program MAC address 0 and multicast-pass filter for IPv6 NDP.
        let mac_hi = (mac[4] as u32) | ((mac[5] as u32) << 8) | (1 << 31);
        let mac_lo = (mac[0] as u32)
            | ((mac[1] as u32) << 8)
            | ((mac[2] as u32) << 16)
            | ((mac[3] as u32) << 24);
        mmio_write32(base, MAC_ADDRESS0_HIGH, mac_hi);
        mmio_write32(base, MAC_ADDRESS0_LOW, mac_lo);
        mmio_write32(base, MAC_PACKET_FILTER, 1 << 4);

        // 3. Configure AXI/sysbus + MTL store-and-forward queues.
        mmio_write32(base, DMA_SYSBUS_MODE, DMA_SYSBUS_AAL | DMA_SYSBUS_FB);
        mmio_write32(base, MTL_OMR, 0);
        mmio_write32(
            base,
            MTL_TXQ0_OMR,
            MTL_TXQ_TSF | MTL_TXQ_TXQEN | MTL_TXQ_TQS_4K,
        );
        mmio_write32(base, MTL_RXQ0_OMR, MTL_RXQ_RSF | MTL_RXQ_RQS_4K);

        // 4. Arm all RX descriptors and flush descriptor/buffer rings to DRAM.
        for i in 0..RING_SIZE {
            let buf_phys = drv.rx.slot_phys(i);
            unsafe {
                drv.rx.desc_ptr(i).write_volatile(DwmacDesc::rx_arm(buf_phys));
            }
        }
        drv.rx.pool.clean_for_device();
        drv.rx.descs.clean_for_device();
        drv.tx.descs.clean_for_device();
        dsb_sy();

        // 5. Program DMA channel 0 ring bases, lengths, and burst sizes.
        let tx_phys = drv.tx.descs.phys();
        let rx_phys = drv.rx.descs.phys();
        mmio_write32(base, DMA_CH0_CONTROL, 0);
        mmio_write32(base, DMA_CH0_TXDESC_LIST_HADDR, (tx_phys >> 32) as u32);
        mmio_write32(base, DMA_CH0_TXDESC_LIST_ADDR, tx_phys as u32);
        mmio_write32(base, DMA_CH0_RXDESC_LIST_HADDR, (rx_phys >> 32) as u32);
        mmio_write32(base, DMA_CH0_RXDESC_LIST_ADDR, rx_phys as u32);
        mmio_write32(base, DMA_CH0_TXDESC_RING_LEN, (RING_SIZE - 1) as u32);
        mmio_write32(base, DMA_CH0_RXDESC_RING_LEN, (RING_SIZE - 1) as u32);

        // Start DMA TX + RX and arm RX tail pointer across the full ring.
        mmio_write32(base, DMA_CH0_TX_CONTROL, DMA_CH_PBL_16 | DMA_CH_TX_ST);
        mmio_write32(
            base,
            DMA_CH0_RX_CONTROL,
            DMA_CH_PBL_16 | ((SLOT_SIZE as u32) << 1) | DMA_CH_RX_ST,
        );
        let rx_tail = rx_phys + (RING_SIZE * core::mem::size_of::<DwmacDesc>()) as u64;
        mmio_write32(base, DMA_CH0_RXDESC_TAIL_PTR, rx_tail as u32);

        // 6. Enable MAC TX + RX (1000 Mbps full duplex, auto CRC strip).
        let cfg = (MAC_CFG_RE | MAC_CFG_TE | MAC_CFG_DM | MAC_CFG_ACS | MAC_CFG_CST)
            & !(MAC_CFG_PS | MAC_CFG_FES);
        mmio_write32(base, MAC_CONFIG, cfg);
        mmio_write32(base, DMA_CH0_STATUS, 0xFFFF_FFFF);

        Some(drv)
    }

    /// Return `true` when the head RX descriptor has been handed back by DMA.
    pub fn has_rx_ready(&self) -> bool {
        self.rx.has_ready()
    }

    /// Enqueue one Ethernet frame into the next free TX descriptor and ring the TX tail doorbell.
    pub fn tx_send_with<F>(&mut self, write_frame: F) -> bool
    where
        F: FnOnce(&mut [u8]) -> Option<usize>,
    {
        self.tx.send_with(write_frame)
    }

    /// Poll completed RX descriptors and invoke `on_frame` for each valid Ethernet frame.
    pub fn poll_rx<F>(&mut self, mut on_frame: F) -> usize
    where
        F: FnMut(&[u8]),
    {
        self.rx.descs.invalidate_for_cpu();
        let mut count = 0usize;
        for _ in 0..RING_SIZE {
            let idx = self.rx.head;
            let desc = unsafe { self.rx.desc_ptr(idx).read_volatile() };
            let Some(res) = desc.rx_decode() else {
                break;
            };
            self.rx.head = (idx + 1) % RING_SIZE;
            if let Ok(len) = res {
                let frame_len = len.min(SLOT_SIZE);
                self.rx.pool.invalidate_for_cpu();
                on_frame(&self.rx.slot(idx)[..frame_len]);
                count += 1;
            }
            self.rx.recycle(idx);
        }
        count
    }
}

#[cfg(feature = "l2-fabric")]
impl crate::l2::RawFrameDevice for DwmacDriver {
    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn ip_mtu(&self) -> usize {
        self.ip_mtu
    }

    fn has_rx_ready(&self) -> bool {
        DwmacDriver::has_rx_ready(self)
    }

    fn tx_enqueue_with<F>(&mut self, write_frame: F) -> bool
    where
        F: FnOnce(&mut [u8]) -> Option<usize>,
    {
        self.tx_send_with(write_frame)
    }

    fn flush_tx(&mut self) {}

    fn poll_rx_frames<F>(&mut self, on_raw_frame: F) -> usize
    where
        F: FnMut(&[u8]),
    {
        self.poll_rx(on_raw_frame)
    }
}

#[cfg(feature = "ipv6")]
pub struct DwmacRxToken<'a> {
    rx: &'a mut DwmacRxRing,
    idx: usize,
    frame_len: usize,
    consumed: bool,
}

#[cfg(feature = "ipv6")]
impl Drop for DwmacRxToken<'_> {
    fn drop(&mut self) {
        if !self.consumed {
            self.rx.recycle(self.idx);
        }
    }
}

#[cfg(feature = "ipv6")]
impl RxToken for DwmacRxToken<'_> {
    fn consume<R, F>(mut self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        self.consumed = true;
        self.rx.pool.invalidate_for_cpu();
        let len = self.frame_len.min(SLOT_SIZE);
        let res = f(&self.rx.slot(self.idx)[..len]);
        self.rx.recycle(self.idx);
        res
    }
}

#[cfg(feature = "ipv6")]
pub struct DwmacTxToken<'a> {
    tx: &'a mut DwmacTxRing,
}

#[cfg(feature = "ipv6")]
impl TxToken for DwmacTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        assert!(len <= SLOT_SIZE);
        let mut out: Option<R> = None;
        let _ = self.tx.send_with(|buf| {
            out = Some(f(&mut buf[..len]));
            Some(len)
        });
        out.expect("dwmac tx ring full after pre-check")
    }
}

#[cfg(feature = "ipv6")]
impl Device for DwmacDriver {
    type RxToken<'a>
        = DwmacRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = DwmacTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        if !self.tx.can_send() {
            return None;
        }
        self.rx.descs.invalidate_for_cpu();
        loop {
            let idx = self.rx.head;
            let desc = unsafe { self.rx.desc_ptr(idx).read_volatile() };
            let res = desc.rx_decode()?;
            self.rx.head = (idx + 1) % RING_SIZE;
            match res {
                Ok(len) => {
                    return Some((
                        DwmacRxToken {
                            rx: &mut self.rx,
                            idx,
                            frame_len: len,
                            consumed: false,
                        },
                        DwmacTxToken { tx: &mut self.tx },
                    ));
                }
                Err(()) => {
                    self.rx.recycle(idx);
                }
            }
        }
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        if !self.tx.can_send() {
            return None;
        }
        Some(DwmacTxToken { tx: &mut self.tx })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = ETH_HDR_LEN + self.ip_mtu;
        caps.max_burst_size = Some(16);
        caps
    }
}

#[cfg(feature = "ipv6")]
impl crate::ipv6::PollNetDevice for DwmacDriver {
    fn has_rx_ready(&self) -> bool {
        DwmacDriver::has_rx_ready(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dwmac_descriptor_and_mdio_encodings_match_spec() {
        assert_eq!(core::mem::size_of::<DwmacDesc>(), 16);
        assert_eq!(core::mem::align_of::<DwmacDesc>(), 16);

        let tx = DwmacDesc::tx_encode(0x0000_0001_2345_6780, 1514);
        assert_eq!(tx.des0, 0x2345_6780);
        assert_eq!(tx.des1, 0x0000_0001);
        assert_eq!(tx.des2, 1514);
        assert_eq!(tx.des3, DESC_OWN | TDES3_FD | TDES3_LD | 1514);

        let rx_armed = DwmacDesc::rx_arm(0x0000_0000_4800_1000);
        assert_eq!(rx_armed.des0, 0x4800_1000);
        assert_eq!(rx_armed.des1, 0);
        assert_eq!(rx_armed.des3, DESC_OWN | RDES3_BUF1V);
        assert_eq!(rx_armed.rx_decode(), None);

        let rx_ok = DwmacDesc {
            des0: 0,
            des1: 0,
            des2: 0,
            des3: RDES3_FD | RDES3_LD | 64,
        };
        assert_eq!(rx_ok.rx_decode(), Some(Ok(64)));

        let rx_err = DwmacDesc {
            des0: 0,
            des1: 0,
            des2: 0,
            des3: RDES3_FD | RDES3_LD | RDES3_ES | 64,
        };
        assert_eq!(rx_err.rx_decode(), Some(Err(())));

        // Clause-22 MDIO read PHY=1, reg=1 (BMSR)
        let rd = mdio_addr_encode(1, 1, false);
        assert_eq!((rd >> 21) & 0x1F, 1);
        assert_eq!((rd >> 16) & 0x1F, 1);
        assert_eq!((rd >> 2) & 0x3, 3); // READ
        assert_eq!(rd & 1, 1); // GB

        // Clause-22 MDIO write PHY=3, reg=0 (BMCR)
        let wr = mdio_addr_encode(3, 0, true);
        assert_eq!((wr >> 21) & 0x1F, 3);
        assert_eq!((wr >> 16) & 0x1F, 0);
        assert_eq!((wr >> 2) & 0x3, 1); // WRITE
        assert_eq!(wr & 1, 1); // GB
    }
}
