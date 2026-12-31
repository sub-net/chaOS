//! Clean-room Synopsys DWMAC 4.20a / Rockchip RK3588 GMAC Ethernet driver (`feature = "dwmac"`).
//!
//! Drives standard DesignWare EQoS MAC/MTL/DMA registers with:
//! - `MAC_RXQ_CTRL0` (`0x00A0`) RX Queue 0 DCB/Generic enable
//! - 64-byte cache-line-isolated normal descriptor slots (16-byte hardware
//!   descriptor + 48-byte skip programmed via `DMA_CH0_CONTROL.DSL`)
//! - Strict Non-Cacheable descriptor rings on AArch64 (`paging::ensure_identity_mapped_nc`,
//!   failing closed if NC remap fails) and outer-shareable DMA barriers (`dmb osh`/`dmb oshst`/`dmb oshld`)
//! - Per-slot buffer cache maintenance (`DmaBuf::{clean_range, invalidate_range}`)
//! - Hardware `MAC_HW_FEATURE1` (`0x0120`) `ADDR64` capability check with conditional
//!   `DMA_SYSBUS_MODE.EAME` and 4 GiB boundary validation on all rings/buffers
//! - Clause-22 MDIO PHY auto-negotiation / forced-mode speed & duplex detection,
//!   deferred MAC `RE`/`TE` enable until link is valid, rate-limited runtime
//!   `poll_link()` resynchronization, and an optional RGMII speed-clock divider hook.

use chaos_dma::{DmaAllocator, DmaBuf, PAGE_SIZE};

#[cfg(feature = "ipv6")]
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
#[cfg(feature = "ipv6")]
use smoltcp::time::Instant;

// Standard Synopsys DWMAC 4.x (EQoS) register offsets
pub const MAC_CONFIG: usize = 0x0000;
pub const MAC_PACKET_FILTER: usize = 0x0008;
pub const MAC_RXQ_CTRL0: usize = 0x00A0;
pub const MAC_VERSION: usize = 0x0110;
pub const MAC_HW_FEATURE1: usize = 0x0120;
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
pub const MAC_CFG_RE: u32 = 1 << 0;
pub const MAC_CFG_TE: u32 = 1 << 1;
pub const MAC_CFG_DM: u32 = 1 << 13; // Full duplex
pub const MAC_CFG_FES: u32 = 1 << 14; // 100 Mbps (when PS=1)
pub const MAC_CFG_PS: u32 = 1 << 15; // Port select: 0 = 1000 Mbps GMII, 1 = 10/100 MII
pub const MAC_CFG_ACS: u32 = 1 << 20; // Automatic pad/CRC stripping
pub const MAC_CFG_CST: u32 = 1 << 21; // CRC stripping for Type frames

// MAC_RXQ_CTRL0 bits (DWMAC 4.20a resets RXQ0EN to 0b00, dropping all RX frames before MTL)
pub const MAC_RXQ_CTRL0_RXQ0EN_MASK: u32 = 0b11;
pub const MAC_RXQ_CTRL0_RXQ0EN_AV: u32 = 0b01;
pub const MAC_RXQ_CTRL0_RXQ0EN_DCB: u32 = 0b10;

// MAC_HW_FEATURE1 (`0x0120`) DMA address-width field (`ADDR64`, bits [15:14])
pub const MAC_HW_FEAT1_ADDR64_SHIFT: u32 = 14;
pub const MAC_HW_FEAT1_ADDR64_MASK: u32 = 0b11 << MAC_HW_FEAT1_ADDR64_SHIFT;

// MAC_MDIO_ADDR bits (Clause-22)
const MDIO_GB: u32 = 1 << 0; // Busy
const MDIO_GOC_WRITE: u32 = 1 << 2; // GOC[1:0] = 0b01
const MDIO_GOC_READ: u32 = 3 << 2; // GOC[1:0] = 0b11
const MDIO_CR_DIV_102: u32 = 4 << 8; // CSR clock 150-250 MHz -> MDC ~2 MHz

// Standard IEEE 802.3 Clause-22 MII PHY registers
pub const MII_BMCR: u8 = 0x00;
pub const MII_BMSR: u8 = 0x01;
pub const MII_PHYSID1: u8 = 0x02;
pub const MII_PHYSID2: u8 = 0x03;
pub const MII_ANAR: u8 = 0x04;
pub const MII_ANLPAR: u8 = 0x05;
pub const MII_GBCR: u8 = 0x09;
pub const MII_GBSR: u8 = 0x0A;

pub const MII_BMCR_SPEED1000: u16 = 1 << 6;
pub const MII_BMCR_FULLDPLX: u16 = 1 << 8;
pub const MII_BMCR_ANENABLE: u16 = 1 << 12;
pub const MII_BMCR_SPEED100: u16 = 1 << 13;
pub const MII_BMCR_RESET: u16 = 1 << 15;

pub const MII_BMSR_LSTATUS: u16 = 1 << 2;
pub const MII_BMSR_ANEGCOMPLETE: u16 = 1 << 5;
pub const MII_BMSR_ESTATEN: u16 = 1 << 8;

pub const MII_ADVERTISE_10HALF: u16 = 1 << 5;
pub const MII_ADVERTISE_10FULL: u16 = 1 << 6;
pub const MII_ADVERTISE_100HALF: u16 = 1 << 7;
pub const MII_ADVERTISE_100FULL: u16 = 1 << 8;

pub const MII_GBCR_1000HALF: u16 = 1 << 8;
pub const MII_GBCR_1000FULL: u16 = 1 << 9;
pub const MII_GBSR_1000HALF: u16 = 1 << 10;
pub const MII_GBSR_1000FULL: u16 = 1 << 11;

// DMA_BUS_MODE / DMA_SYSBUS_MODE / Channel control bits
const DMA_MODE_SWR: u32 = 1 << 0;
pub const DMA_SYSBUS_FB: u32 = 1 << 0;
pub const DMA_SYSBUS_EAME: u32 = 1 << 11; // Enhanced Address Mode Enable (>32-bit DMA)
pub const DMA_SYSBUS_AAL: u32 = 1 << 12;

pub const DMA_CH_CTRL_DSL_SHIFT: u32 = 18;
pub const DMA_CH_CTRL_DSL_MASK: u32 = 0x7 << DMA_CH_CTRL_DSL_SHIFT;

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
pub const DESC_HW_SIZE: usize = 16;
pub const DESC_STRIDE: usize = 64;
pub const DESC_SKIP_BYTES: usize = DESC_STRIDE - DESC_HW_SIZE; // 48 B skip -> 64 B cache-line stride
pub const SLOT_SIZE: usize = 2048;
pub const SLOT_STRIDE: usize = SLOT_SIZE;
pub const DEFAULT_IP_MTU: usize = 1500;
#[cfg(feature = "ipv6")]
const ETH_HDR_LEN: usize = 14;
const POLL_MAX_SPINS: u32 = 200_000;
const INIT_LINK_POLL_ITERS: u32 = 256;
#[cfg(feature = "time")]
const INIT_LINK_POLL_TIMEOUT_NS: u64 = 50_000_000; // 50 ms bounded boot wait
#[cfg(not(feature = "time"))]
const LINK_POLL_STRIDE: u32 = 4096;

/// Compute the 500 ms runtime PHY link poll interval in raw monotonic counter ticks.
#[inline]
pub const fn link_poll_interval_ticks(tsc_hz: u64) -> u64 {
    let half = tsc_hz / 2;
    if half == 0 { 1 } else { half }
}

/// Return `true` when monotonic tick counter `now` has reached `deadline`
/// (wrap-safe for intervals `< 2^63` ticks).
#[inline]
pub const fn tick_deadline_reached(now: u64, deadline: u64) -> bool {
    (now.wrapping_sub(deadline) as i64) >= 0
}

/// Synthesized AXI/AHB data bus width of the DWMAC 4.20a core.
///
/// Per the Synopsys DWC_ether_qos databook, `DMA_CH0_CONTROL.DSL` (bits `[20:18]`,
/// 3-bit value `0..=7`) counts skipped **bus-width words** between consecutive
/// 16-byte descriptors in ring mode:
/// - `Bits32`: 4 B/unit (max skip 28 B — cannot encode a 48 B skip / 64 B stride)
/// - `Bits64`: 8 B/unit (`DSL = 6` -> 48 B skip -> 64 B stride; RK3588 GMAC AXI)
/// - `Bits128`: 16 B/unit (`DSL = 3` -> 48 B skip -> 64 B stride)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum AxiBusWidth {
    Bits32 = 4,
    Bits64 = 8,
    Bits128 = 16,
}

/// RK3588 GMAC0/GMAC1 (`snps,dwmac-4.20a`) synthesizes a 64-bit AXI data bus.
pub const DEFAULT_AXI_BUS_WIDTH: AxiBusWidth = AxiBusWidth::Bits64;

/// Encode `DMA_CH0_CONTROL.DSL` (bits `[20:18]`) for `skip_bytes` on `bus_width`.
///
/// Returns `None` if `skip_bytes` is not an exact multiple of the bus-width skip
/// unit or exceeds the 3-bit `DSL` range (`0..=7` units).
#[inline]
pub const fn dma_ch_control_dsl(skip_bytes: usize, bus_width: AxiBusWidth) -> Option<u32> {
    let unit = bus_width as usize;
    if !skip_bytes.is_multiple_of(unit) {
        return None;
    }
    let units = skip_bytes / unit;
    if units > 7 {
        return None;
    }
    Some(((units as u32) << DMA_CH_CTRL_DSL_SHIFT) & DMA_CH_CTRL_DSL_MASK)
}

/// Decode the hardware-implemented DMA address width in bits from
/// `MAC_HW_FEATURE1` (`0x0120`) `ADDR64` bits `[15:14]`.
///
/// - `0b00` => 32-bit (RK3588 GMAC0/GMAC1)
/// - `0b01` => 40-bit
/// - `0b10` => 48-bit
/// - `0b11` => reserved (conservatively 32-bit)
#[inline]
pub const fn decode_dma_addr_bits(hw_feat1: u32) -> u32 {
    match (hw_feat1 & MAC_HW_FEAT1_ADDR64_MASK) >> MAC_HW_FEAT1_ADDR64_SHIFT {
        1 => 40,
        2 => 48,
        _ => 32,
    }
}

/// Compute `DMA_SYSBUS_MODE` (`0x1004`), setting `EAME` (bit 11) ONLY when
/// hardware advertises `> 32`-bit DMA addressing (`ADDR64 != 0`).
#[inline]
pub const fn dma_sysbus_mode_for_addr_bits(dma_addr_bits: u32) -> u32 {
    let base = DMA_SYSBUS_AAL | DMA_SYSBUS_FB;
    if dma_addr_bits > 32 {
        base | DMA_SYSBUS_EAME
    } else {
        base
    }
}

/// Validate that a physical DMA buffer span `[phys, phys + len)` fits strictly
/// below `1u64 << dma_addr_bits` and does not cross a 4 GiB boundary.
#[inline]
pub const fn dma_span_valid(phys: u64, len: usize, dma_addr_bits: u32) -> bool {
    if len == 0 || dma_addr_bits < 32 || dma_addr_bits > 64 {
        return false;
    }
    let Some(end_excl) = phys.checked_add(len as u64) else {
        return false;
    };
    let last = end_excl - 1;
    if dma_addr_bits < 64 {
        let limit = 1u64 << dma_addr_bits;
        if end_excl > limit {
            return false;
        }
    }
    (phys >> 32) == (last >> 32)
}

/// Validate a descriptor ring allocation `[phys, phys + alloc_len)` against
/// `dma_addr_bits` AND verify the one-past-end tail pointer `rx_init_tail_ptr(phys)`
/// stays in the same 4 GiB window as `DMA_CH0_{TX,RX}DESC_LIST_HADDR`.
#[inline]
pub const fn dma_ring_valid(phys: u64, alloc_len: usize, dma_addr_bits: u32) -> bool {
    if alloc_len < RING_SIZE * DESC_STRIDE || !dma_span_valid(phys, alloc_len, dma_addr_bits) {
        return false;
    }
    let Some(tail_excl) = phys.checked_add((RING_SIZE * DESC_STRIDE) as u64) else {
        return false;
    };
    if dma_addr_bits < 64 && tail_excl >= (1u64 << dma_addr_bits) {
        return false;
    }
    (tail_excl >> 32) == (phys >> 32)
}

/// Compute the one-past-end RX descriptor tail pointer (`ring_phys + RING_SIZE * DESC_STRIDE`).
///
/// DWMAC 4.20a treats `RXDESC_TAIL_PTR` as exclusive. Keeping it at one-past-end
/// leaves the entire ring open (DMA suspends only on `OWN == 0`) and rewriting
/// the same sentinel on `recycle()` acts as the `OWN == 0` resume kick without
/// pulling the exclusive tail pointer onto an in-ring slot.
#[inline]
pub const fn rx_init_tail_ptr(ring_phys: u64) -> u64 {
    ring_phys + (RING_SIZE * DESC_STRIDE) as u64
}

/// Compute `DMA_CH0_TXDESC_TAIL_PTR` for the next free TX descriptor index `next_head`.
#[inline]
pub const fn tx_tail_ptr(ring_phys: u64, next_head: usize) -> u64 {
    ring_phys + ((next_head % RING_SIZE) * DESC_STRIDE) as u64
}

/// Negotiated Ethernet link speed decoded from IEEE 802.3 Clause-22 PHY registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkSpeed {
    Mbps10,
    Mbps100,
    Mbps1000,
}

/// Negotiated Ethernet duplex mode decoded from IEEE 802.3 Clause-22 PHY registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkDuplex {
    Half,
    Full,
}

/// Negotiated PHY link speed + duplex pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhyLinkMode {
    pub speed: LinkSpeed,
    pub duplex: LinkDuplex,
}

/// Optional platform hook invoked whenever the active Ethernet link speed/duplex
/// changes (e.g. to reprogram the RK3588 CRU/GRF RGMII 125/25/2.5 MHz clock divider).
pub type SpeedClkHook = fn(PhyLinkMode);

/// Rockchip RK3588 `PHP_GRF` physical MMIO base (`0xFD5B_0000`) and `CLK_CON1` offset (`0x0070`).
pub const RK3588_PHP_GRF_BASE: u64 = 0xFD5B_0000;
pub const RK3588_PHP_GRF_CLK_CON1_OFF: usize = 0x0070;
pub const RK3588_PHP_GRF_CLK_CON1: u64 = RK3588_PHP_GRF_BASE + RK3588_PHP_GRF_CLK_CON1_OFF as u64;
pub const RK3588_GMAC0_BASE: u64 = 0xFE1B_0000;
pub const RK3588_GMAC1_BASE: u64 = 0xFE1C_0000;

/// Rockchip RK3588 GMAC instance (`GMAC0` at `0xFE1B_0000`, `GMAC1` at `0xFE1C_0000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Rk3588GmacId {
    Gmac0 = 0,
    Gmac1 = 1,
}

impl Rk3588GmacId {
    /// Identify an RK3588 GMAC controller from its canonical MMIO base address.
    #[inline]
    pub const fn from_mmio_base(base: u64) -> Option<Self> {
        match base {
            RK3588_GMAC0_BASE => Some(Self::Gmac0),
            RK3588_GMAC1_BASE => Some(Self::Gmac1),
            _ => None,
        }
    }
}

/// Encode the Rockchip hiword write-mask register value for `PHP_GRF_CLK_CON1`
/// (`0xFD5B_0070`) selecting the RK3588 RGMII speed-dependent clock divider:
/// - `1000 Mbps` (`125 MHz`, DIV1): `0b00`
/// - `100 Mbps` (`25 MHz`, DIV5): `0b11`
/// - `10 Mbps` (`2.5 MHz`, DIV50): `0b10`
///
/// Register layout (`PHP_GRF_CLK_CON1`, RK3588 TRM):
/// - `Gmac0`: bits `[3:2]`, hiword write-mask bits `[19:18]` (`shift = 2`)
/// - `Gmac1`: bits `[8:7]`, hiword write-mask bits `[24:23]` (`shift = 7`)
#[inline]
pub const fn rk3588_clk_con1_rgmii_speed(id: Rk3588GmacId, speed: LinkSpeed) -> u32 {
    let shift = 2u32 + 5u32 * (id as u32);
    let div_val: u32 = match speed {
        LinkSpeed::Mbps1000 => 0b00, // DIV1  -> 125 MHz
        LinkSpeed::Mbps100 => 0b11,  // DIV5  -> 25 MHz
        LinkSpeed::Mbps10 => 0b10,   // DIV50 -> 2.5 MHz
    };
    const FIELD_MASK: u32 = 0b11;
    (FIELD_MASK << (shift + 16)) | (div_val << shift)
}

fn rk3588_apply_rgmii_clk(id: Rk3588GmacId, mode: PhyLinkMode) {
    if !unsafe { crate::paging::ensure_identity_mapped_mmio(RK3588_PHP_GRF_BASE, PAGE_SIZE as u64) }
    {
        return;
    }
    let val = rk3588_clk_con1_rgmii_speed(id, mode.speed);
    mmio_write32(
        RK3588_PHP_GRF_BASE as usize,
        RK3588_PHP_GRF_CLK_CON1_OFF,
        val,
    );
    dsb_sy();
}

/// Default RK3588 GMAC0 (`0xFE1B_0000`) RGMII clock-divider hook for `PHP_GRF_CLK_CON1`.
pub fn rk3588_gmac0_speed_clk_hook(mode: PhyLinkMode) {
    rk3588_apply_rgmii_clk(Rk3588GmacId::Gmac0, mode);
}

/// Default RK3588 GMAC1 (`0xFE1C_0000`) RGMII clock-divider hook for `PHP_GRF_CLK_CON1`.
pub fn rk3588_gmac1_speed_clk_hook(mode: PhyLinkMode) {
    rk3588_apply_rgmii_clk(Rk3588GmacId::Gmac1, mode);
}

/// Return the default RK3588 RGMII `SpeedClkHook` when `mmio_base` matches
/// RK3588 GMAC0 (`0xFE1B_0000`) or GMAC1 (`0xFE1C_0000`).
#[inline]
pub const fn rk3588_default_speed_clk_hook(mmio_base: u64) -> Option<SpeedClkHook> {
    match Rk3588GmacId::from_mmio_base(mmio_base) {
        Some(Rk3588GmacId::Gmac0) => Some(rk3588_gmac0_speed_clk_hook),
        Some(Rk3588GmacId::Gmac1) => Some(rk3588_gmac1_speed_clk_hook),
        None => None,
    }
}

/// Decode Ethernet speed and duplex from Clause-22 MII registers
/// (`BMCR`, `BMSR`, `ANAR`, `ANLPAR`, `GBCR`, `GBSR`).
///
/// - When `BMCR.ANENABLE == 1`: requires BOTH `BMSR.LSTATUS` and `BMSR.ANEGCOMPLETE`
///   and resolves priority per IEEE 802.3 Annex 28B.3
///   (`1000FD > 1000HD > 100FD > 100HD > 10FD > 10HD`).
/// - When `BMCR.ANENABLE == 0`: requires `BMSR.LSTATUS` and decodes the forced
///   speed/duplex bits from `BMCR`.
/// - Returns `None` when PHY is in reset, link is down, auto-negotiation is still
///   in progress, MDIO reads float (`0xFFFF`), or no common mode matches.
#[inline]
pub const fn decode_phy_link_mode(
    bmcr: u16,
    bmsr: u16,
    anar: u16,
    anlpar: u16,
    gbcr: u16,
    gbsr: u16,
) -> Option<PhyLinkMode> {
    if bmcr == 0xFFFF || bmsr == 0xFFFF || (bmcr & MII_BMCR_RESET) != 0 {
        return None;
    }
    if (bmsr & MII_BMSR_LSTATUS) == 0 {
        return None;
    }

    // Forced-speed mode (auto-negotiation disabled in BMCR).
    if (bmcr & MII_BMCR_ANENABLE) == 0 {
        let speed = match (
            (bmcr & MII_BMCR_SPEED1000) != 0,
            (bmcr & MII_BMCR_SPEED100) != 0,
        ) {
            (true, false) => LinkSpeed::Mbps1000,
            (false, true) => LinkSpeed::Mbps100,
            (false, false) => LinkSpeed::Mbps10,
            (true, true) => return None,
        };
        let duplex = if (bmcr & MII_BMCR_FULLDPLX) != 0 {
            LinkDuplex::Full
        } else {
            LinkDuplex::Half
        };
        return Some(PhyLinkMode { speed, duplex });
    }

    // Auto-negotiation enabled: require ANEGCOMPLETE before reading ANLPAR/GBSR.
    if (bmsr & MII_BMSR_ANEGCOMPLETE) == 0 {
        return None;
    }

    if (bmsr & MII_BMSR_ESTATEN) != 0 && gbcr != 0xFFFF && gbsr != 0xFFFF {
        if (gbcr & MII_GBCR_1000FULL) != 0 && (gbsr & MII_GBSR_1000FULL) != 0 {
            return Some(PhyLinkMode {
                speed: LinkSpeed::Mbps1000,
                duplex: LinkDuplex::Full,
            });
        }
        if (gbcr & MII_GBCR_1000HALF) != 0 && (gbsr & MII_GBSR_1000HALF) != 0 {
            return Some(PhyLinkMode {
                speed: LinkSpeed::Mbps1000,
                duplex: LinkDuplex::Half,
            });
        }
    }
    if anar == 0xFFFF || anlpar == 0xFFFF {
        return None;
    }
    let common = anar & anlpar;
    if (common & MII_ADVERTISE_100FULL) != 0 {
        Some(PhyLinkMode {
            speed: LinkSpeed::Mbps100,
            duplex: LinkDuplex::Full,
        })
    } else if (common & MII_ADVERTISE_100HALF) != 0 {
        Some(PhyLinkMode {
            speed: LinkSpeed::Mbps100,
            duplex: LinkDuplex::Half,
        })
    } else if (common & MII_ADVERTISE_10FULL) != 0 {
        Some(PhyLinkMode {
            speed: LinkSpeed::Mbps10,
            duplex: LinkDuplex::Full,
        })
    } else if (common & MII_ADVERTISE_10HALF) != 0 {
        Some(PhyLinkMode {
            speed: LinkSpeed::Mbps10,
            duplex: LinkDuplex::Half,
        })
    } else {
        None
    }
}

/// Update `MAC_CONFIG` `PS` (bit 15), `FES` (bit 14), and `DM` (bit 13) bits to
/// match `mode`, preserving all other control bits in `base_cfg`.
#[inline]
pub const fn mac_config_for_link(base_cfg: u32, mode: PhyLinkMode) -> u32 {
    let cleared = base_cfg & !(MAC_CFG_PS | MAC_CFG_FES | MAC_CFG_DM);
    let speed_bits = match mode.speed {
        LinkSpeed::Mbps1000 => 0,
        LinkSpeed::Mbps100 => MAC_CFG_PS | MAC_CFG_FES,
        LinkSpeed::Mbps10 => MAC_CFG_PS,
    };
    let duplex_bit = match mode.duplex {
        LinkDuplex::Full => MAC_CFG_DM,
        LinkDuplex::Half => 0,
    };
    cleared | speed_bits | duplex_bit
}

#[inline]
fn mmio_read32(base: usize, off: usize) -> u32 {
    unsafe { core::ptr::read_volatile((base + off) as *const u32) }
}

#[inline]
fn mmio_write32(base: usize, off: usize, val: u32) {
    unsafe { core::ptr::write_volatile((base + off) as *mut u32, val) }
}

/// Outer-Shareable store barrier (`dmb oshst` on AArch64) ordered before writing
/// TX `DESC_OWN = 1` so DMA engines never observe ownership before address/length fields.
#[inline]
fn dma_wmb() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dmb oshst", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
}

/// Outer-Shareable full memory barrier (`dmb osh` on AArch64) ordered before writing
/// RX `DESC_OWN = 1` so all prior CPU payload loads AND `des0..des2` stores complete
/// before DMA can overwrite the recycled RX buffer slot.
#[inline]
fn dma_mb() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dmb osh", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
}

/// Outer-Shareable load barrier (`dmb oshld` on AArch64) ordered after observing
/// `DESC_OWN == 0` so DMA write-back status/length words are read consistently.
#[inline]
fn dma_rmb() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dmb oshld", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
}

/// Full system completion barrier (`dsb sy` on AArch64) ordered before MMIO doorbells.
#[inline]
fn dsb_sy() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
}

/// 64-byte cache-line-isolated DWMAC 4.x normal DMA descriptor slot
/// (16-byte hardware descriptor + 48-byte padding skipped via `DMA_CH0_CONTROL.DSL`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DwmacDesc {
    pub des0: u32,
    pub des1: u32,
    pub des2: u32,
    pub des3: u32,
    _pad: [u32; 12],
}

const _: () = {
    assert!(core::mem::size_of::<DwmacDesc>() == DESC_STRIDE);
    assert!(core::mem::align_of::<DwmacDesc>() == DESC_STRIDE);
};

impl DwmacDesc {
    /// Construct a descriptor slot from raw hardware descriptor words (`des0..des3`).
    #[inline]
    pub const fn from_raw(des0: u32, des1: u32, des2: u32, des3: u32) -> Self {
        Self {
            des0,
            des1,
            des2,
            des3,
            _pad: [0; 12],
        }
    }

    /// Encode a single-descriptor TX frame buffer (`OWN | FD | LD`).
    #[inline]
    pub const fn tx_encode(phys_addr: u64, len: usize) -> Self {
        let len_u32 = (len as u32) & 0x3FFF;
        Self::from_raw(
            phys_addr as u32,
            (phys_addr >> 32) as u32,
            len_u32,
            DESC_OWN | TDES3_FD | TDES3_LD | ((len as u32) & 0x7FFF),
        )
    }

    /// Arm an RX descriptor pointing to `phys_addr` (`OWN | BUF1V`).
    #[inline]
    pub const fn rx_arm(phys_addr: u64) -> Self {
        Self::from_raw(
            phys_addr as u32,
            (phys_addr >> 32) as u32,
            0,
            DESC_OWN | RDES3_BUF1V,
        )
    }

    /// Read only the hardware status/ownership word (`des3`) with a single volatile
    /// 32-bit load and no barrier. Callers must issue [`dma_rmb()`] after observing
    /// `DESC_OWN == 0` before reading any other descriptor fields or DMA payload.
    #[inline]
    pub fn read_des3_volatile(&self) -> u32 {
        unsafe { Self::read_des3_ptr(self as *const Self) }
    }

    /// Volatile 32-bit read of `des3` from a raw descriptor pointer (no barrier).
    #[inline]
    unsafe fn read_des3_ptr(src: *const Self) -> u32 {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!((*src).des3)) }
    }

    /// Decode a completed RX write-back status word (`des3`).
    ///
    /// Returns `None` while still owned by DMA, `Some(Ok(len))` on a valid
    /// single-descriptor frame (`1..=SLOT_SIZE`), or `Some(Err(()))` on error,
    /// multi-descriptor/truncated, zero-length, or oversized (`> SLOT_SIZE`) frame.
    #[inline]
    pub const fn rx_decode_des3(des3: u32) -> Option<Result<usize, ()>> {
        if (des3 & DESC_OWN) != 0 {
            return None;
        }
        let ok_bounds = (des3 & RDES3_FD) != 0 && (des3 & RDES3_LD) != 0;
        let has_err = (des3 & RDES3_ES) != 0;
        let len = (des3 & RDES3_PL_MASK) as usize;
        if !ok_bounds || has_err || len == 0 || len > SLOT_SIZE {
            return Some(Err(()));
        }
        Some(Ok(len))
    }

    /// Decode a completed RX write-back descriptor.
    ///
    /// Returns `None` while still owned by DMA, `Some(Ok(len))` on a valid
    /// single-descriptor frame (`1..=SLOT_SIZE`), or `Some(Err(()))` on error,
    /// multi-descriptor/truncated, zero-length, or oversized (`> SLOT_SIZE`) frame.
    #[inline]
    pub const fn rx_decode(&self) -> Option<Result<usize, ()>> {
        Self::rx_decode_des3(self.des3)
    }

    /// Write the 4 TX hardware descriptor words (`des0..des2`, `dmb oshst`, then `des3`)
    /// so an active DMA engine never sees TX `DESC_OWN = 1` before address/length fields land.
    #[inline]
    unsafe fn write_tx_hw(dst: *mut Self, desc: Self) {
        let words = dst as *mut u32;
        unsafe {
            words.add(0).write_volatile(desc.des0);
            words.add(1).write_volatile(desc.des1);
            words.add(2).write_volatile(desc.des2);
            dma_wmb();
            words.add(3).write_volatile(desc.des3);
        }
    }

    /// Write the 4 RX hardware descriptor words (`des0..des2`, `dmb osh`, then `des3`)
    /// so all prior CPU payload loads from the slot AND `des0..des2` stores complete
    /// before an active DMA engine observes RX `DESC_OWN = 1`.
    #[inline]
    unsafe fn write_rx_hw(dst: *mut Self, desc: Self) {
        let words = dst as *mut u32;
        unsafe {
            words.add(0).write_volatile(desc.des0);
            words.add(1).write_volatile(desc.des1);
            words.add(2).write_volatile(desc.des2);
            dma_mb();
            words.add(3).write_volatile(desc.des3);
        }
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
    descs_nc: bool,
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
        self.pool.phys() + (idx * SLOT_STRIDE) as u64
    }

    #[inline]
    fn slot(&self, idx: usize) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.pool.ptr().add(idx * SLOT_STRIDE), SLOT_SIZE) }
    }

    #[inline]
    fn invalidate_slot(&self, idx: usize, frame_len: usize) {
        let len = frame_len.min(SLOT_STRIDE);
        self.pool.invalidate_range(idx * SLOT_STRIDE, len);
    }

    #[inline]
    fn has_ready(&self) -> bool {
        let des3 = unsafe { DwmacDesc::read_des3_ptr(self.desc_ptr(self.head)) };
        (des3 & DESC_OWN) == 0
    }

    /// Re-arm RX descriptor `idx` without ringing the RX tail doorbell yet.
    /// Callers must issue [`Self::ring_doorbell`] once after a burst of recycles.
    #[inline]
    fn recycle_no_doorbell(&mut self, idx: usize) {
        let phys = self.slot_phys(idx);
        unsafe {
            DwmacDesc::write_rx_hw(self.desc_ptr(idx), DwmacDesc::rx_arm(phys));
        }
        if !self.descs_nc {
            self.descs.clean_range(idx * DESC_STRIDE, DESC_STRIDE);
        }
    }

    /// Complete descriptor writes (`dsb sy`) and kick the RX DMA engine once by
    /// rewriting the one-past-end sentinel to `DMA_CH0_RXDESC_TAIL_PTR`.
    #[inline]
    fn ring_doorbell(&self) {
        // On AArch64, `clean_range` already ends with `dsb sy` when `!descs_nc`,
        // while NC rings (required on AArch64) issue `dsb_sy()` once per burst here.
        #[cfg(target_arch = "aarch64")]
        if self.descs_nc {
            dsb_sy();
        }
        #[cfg(not(target_arch = "aarch64"))]
        dsb_sy();
        // Rewrite the one-past-end sentinel to wake DMA if it suspended on OWN=0
        // without retracting the exclusive tail pointer onto an in-ring slot.
        let tail_phys = rx_init_tail_ptr(self.descs.phys());
        mmio_write32(self.base, DMA_CH0_RXDESC_TAIL_PTR, tail_phys as u32);
    }

    #[cfg(feature = "ipv6")]
    #[inline]
    fn recycle(&mut self, idx: usize) {
        self.recycle_no_doorbell(idx);
        self.ring_doorbell();
    }
}

struct DwmacTxRing {
    base: usize,
    descs: DmaBuf,
    descs_nc: bool,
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
        self.pool.phys() + (idx * SLOT_STRIDE) as u64
    }

    #[inline]
    fn slot_mut(&mut self, idx: usize) -> &mut [u8] {
        unsafe {
            core::slice::from_raw_parts_mut(self.pool.ptr().add(idx * SLOT_STRIDE), SLOT_SIZE)
        }
    }

    #[inline]
    fn sync_desc_before_doorbell(&self, idx: usize) {
        if self.descs_nc {
            dsb_sy();
        } else {
            self.descs.clean_range(idx * DESC_STRIDE, DESC_STRIDE);
        }
    }

    #[inline]
    fn can_send(&self) -> bool {
        let des3 = unsafe { DwmacDesc::read_des3_ptr(self.desc_ptr(self.head)) };
        (des3 & DESC_OWN) == 0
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
        // Push ONLY this TX slot to PoC (`dsb sy; dc cvac; dsb sy`) BEFORE publishing OWN=1.
        self.pool.clean_range(idx * SLOT_STRIDE, len);
        let phys = self.slot_phys(idx);
        unsafe {
            DwmacDesc::write_tx_hw(self.desc_ptr(idx), DwmacDesc::tx_encode(phys, len));
        }
        self.sync_desc_before_doorbell(idx);

        self.head = (idx + 1) % RING_SIZE;
        let tail_phys = tx_tail_ptr(self.descs.phys(), self.head);
        mmio_write32(self.base, DMA_CH0_TXDESC_TAIL_PTR, tail_phys as u32);
        true
    }
}

/// Polling Synopsys DWMAC 4.20a / RK3588 GMAC Ethernet driver.
pub struct DwmacDriver {
    base: usize,
    mac: [u8; 6],
    ip_mtu: usize,
    dma_addr_bits: u32,
    phy_addr: Option<u8>,
    link_mode: Option<PhyLinkMode>,
    speed_clk_hook: Option<SpeedClkHook>,
    #[cfg(feature = "time")]
    next_link_poll_ticks: u64,
    #[cfg(feature = "time")]
    link_poll_interval_ticks: u64,
    #[cfg(not(feature = "time"))]
    link_poll_ticks: u32,
    rx: DwmacRxRing,
    tx: DwmacTxRing,
}

/// Convenience alias for [`DwmacDriver`].
pub type DwmacDevice = DwmacDriver;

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

    /// Hardware-advertised DMA address width in bits (`32`, `40`, or `48`).
    pub fn dma_addr_bits(&self) -> u32 {
        self.dma_addr_bits
    }

    pub fn phy_addr(&self) -> Option<u8> {
        self.phy_addr
    }

    /// Currently active negotiated link mode, or `None` while link is down / negotiating.
    pub fn link_mode(&self) -> Option<PhyLinkMode> {
        self.link_mode
    }

    /// Register an optional platform RGMII speed-clock divider hook (e.g. RK3588 CRU/GRF).
    ///
    /// If a link mode is already active, the hook is invoked immediately so platform
    /// clocks match the active MAC speed.
    pub fn set_speed_clk_hook(&mut self, hook: Option<SpeedClkHook>) {
        self.speed_clk_hook = hook;
        if let (Some(h), Some(mode)) = (hook, self.link_mode) {
            h(mode);
        }
    }

    /// Return `true` when both TX and RX descriptor rings are mapped Non-Cacheable.
    pub fn descriptors_non_cacheable(&self) -> bool {
        self.tx.descs_nc && self.rx.descs_nc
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

    /// Scan Clause-22 MDIO addresses (`1..=31`, then fallback `0`) for a responding PHY.
    pub fn probe_phy_addr(&self) -> Option<u8> {
        for addr in (1u8..=31).chain(core::iter::once(0u8)) {
            let Some(id1) = self.mdio_read(addr, MII_PHYSID1) else {
                continue;
            };
            let Some(id2) = self.mdio_read(addr, MII_PHYSID2) else {
                continue;
            };
            let valid1 = id1 != 0x0000 && id1 != 0xFFFF;
            let valid2 = id2 != 0x0000 && id2 != 0xFFFF;
            if valid1 || valid2 {
                return Some(addr);
            }
        }
        None
    }

    /// Poll IEEE 802.3 BMSR (`reg 1`) twice (latched-low link bit) and return `true` if link is up.
    pub fn poll_phy_link(&self, phy_addr: u8) -> bool {
        let _ = self.mdio_read(phy_addr, MII_BMSR);
        self.mdio_read(phy_addr, MII_BMSR)
            .is_some_and(|bmsr| bmsr != 0xFFFF && (bmsr & MII_BMSR_LSTATUS) != 0)
    }

    /// Read Clause-22 PHY registers (`BMCR`, `BMSR`, `ANAR`, `ANLPAR`, `GBCR`, `GBSR`) and
    /// decode the negotiated (or forced) link speed and duplex.
    pub fn read_phy_link_mode(&self, phy_addr: u8) -> Option<PhyLinkMode> {
        let bmcr = self.mdio_read(phy_addr, MII_BMCR)?;
        let _ = self.mdio_read(phy_addr, MII_BMSR)?;
        let bmsr = self.mdio_read(phy_addr, MII_BMSR)?;
        if bmcr == 0xFFFF
            || bmsr == 0xFFFF
            || (bmcr & MII_BMCR_RESET) != 0
            || (bmsr & MII_BMSR_LSTATUS) == 0
        {
            return None;
        }
        if (bmcr & MII_BMCR_ANENABLE) == 0 {
            return decode_phy_link_mode(bmcr, bmsr, 0, 0, 0, 0);
        }
        if (bmsr & MII_BMSR_ANEGCOMPLETE) == 0 {
            return None;
        }
        let anar = self.mdio_read(phy_addr, MII_ANAR)?;
        let anlpar = self.mdio_read(phy_addr, MII_ANLPAR)?;
        let (gbcr, gbsr) = if (bmsr & MII_BMSR_ESTATEN) != 0 {
            (
                self.mdio_read(phy_addr, MII_GBCR).unwrap_or(0),
                self.mdio_read(phy_addr, MII_GBSR).unwrap_or(0),
            )
        } else {
            (0, 0)
        };
        decode_phy_link_mode(bmcr, bmsr, anar, anlpar, gbcr, gbsr)
    }

    /// Program `MAC_CONFIG` `PS`/`FES`/`DM` bits for `mode`, invoke any installed
    /// `speed_clk_hook`, and enable MAC TX/RX (`RE | TE`).
    pub fn apply_link_mode(&mut self, mode: PhyLinkMode) {
        if let Some(hook) = self.speed_clk_hook {
            hook(mode);
        }
        let cur = mmio_read32(self.base, MAC_CONFIG);
        let cfg = mac_config_for_link(
            cur | MAC_CFG_RE | MAC_CFG_TE | MAC_CFG_ACS | MAC_CFG_CST,
            mode,
        );
        mmio_write32(self.base, MAC_CONFIG, cfg);
        self.link_mode = Some(mode);
    }

    /// Disable MAC TX/RX (`RE = 0, TE = 0`) when PHY link drops.
    fn disable_mac_link(&mut self) {
        if self.link_mode.take().is_some() {
            let cur = mmio_read32(self.base, MAC_CONFIG);
            mmio_write32(self.base, MAC_CONFIG, cur & !(MAC_CFG_RE | MAC_CFG_TE));
        }
    }

    /// Read negotiated link speed/duplex from `phy_addr` and update `MAC_CONFIG` (and
    /// any `speed_clk_hook`). Disables MAC `RE`/`TE` if link has dropped.
    pub fn sync_phy_link(&mut self, phy_addr: u8) -> Option<PhyLinkMode> {
        self.phy_addr = Some(phy_addr);
        match self.read_phy_link_mode(phy_addr) {
            Some(mode) => {
                if self.link_mode != Some(mode) {
                    self.apply_link_mode(mode);
                }
                Some(mode)
            }
            None => {
                self.disable_mac_link();
                None
            }
        }
    }

    /// Rate-limited runtime PHY link resynchronization (called from `NetStack::poll()`).
    ///
    /// Probes for a PHY if none was found at boot, polls BMSR/autoneg every ~500 ms,
    /// and dynamically updates `MAC_CONFIG` `PS`/`FES`/`DM` + `RE`/`TE` + `speed_clk_hook`
    /// whenever link comes up, drops, or renegotiates speed/duplex.
    pub fn poll_link(&mut self) {
        #[cfg(feature = "time")]
        {
            let now = crate::arch::rdtsc();
            if !tick_deadline_reached(now, self.next_link_poll_ticks) {
                return;
            }
            self.next_link_poll_ticks = now.wrapping_add(self.link_poll_interval_ticks);
        }
        #[cfg(not(feature = "time"))]
        {
            self.link_poll_ticks = self.link_poll_ticks.wrapping_add(1);
            if !self.link_poll_ticks.is_multiple_of(LINK_POLL_STRIDE) {
                return;
            }
        }

        let Some(phy_addr) = self.phy_addr.or_else(|| self.probe_phy_addr()) else {
            self.disable_mac_link();
            return;
        };
        let _ = self.sync_phy_link(phy_addr);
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

    /// Bounded boot-time poll waiting for Clause-22 PHY link + auto-negotiation completion.
    fn poll_initial_link_mode(&self, phy_addr: u8) -> Option<PhyLinkMode> {
        #[cfg(feature = "time")]
        let start_ns = crate::time::now_ns();
        for _ in 0..INIT_LINK_POLL_ITERS {
            if let Some(mode) = self.read_phy_link_mode(phy_addr) {
                return Some(mode);
            }
            #[cfg(feature = "time")]
            if crate::time::now_ns().saturating_sub(start_ns) >= INIT_LINK_POLL_TIMEOUT_NS {
                break;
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

    /// Reset and initialize a DWMAC 4.20a controller at identity-mapped `base`
    /// using [`DEFAULT_AXI_BUS_WIDTH`] (64-bit AXI on RK3588 GMAC).
    ///
    /// # Safety
    /// `base..base + 0x2000` must be identity-mapped as Device-nGnRnE MMIO pointing
    /// to a DWMAC 4.x controller whose clocks/resets/RGMII pinmux are active.
    pub unsafe fn init(base: usize, mac: [u8; 6], dma: &mut DmaAllocator) -> Option<Self> {
        unsafe { Self::init_with_bus_width(base, mac, dma, DEFAULT_AXI_BUS_WIDTH) }
    }

    /// Reset and initialize a DWMAC 4.20a controller with an explicit AXI data bus width
    /// for `DMA_CH0_CONTROL.DSL` encoding.
    ///
    /// # Safety
    /// `base..base + 0x2000` must be identity-mapped as Device-nGnRnE MMIO pointing
    /// to a DWMAC 4.x controller whose clocks/resets/RGMII pinmux are active.
    pub unsafe fn init_with_bus_width(
        base: usize,
        mac: [u8; 6],
        dma: &mut DmaAllocator,
        bus_width: AxiBusWidth,
    ) -> Option<Self> {
        if base == 0 {
            return None;
        }
        let dsl_reg = dma_ch_control_dsl(DESC_SKIP_BYTES, bus_width)?;

        // Query hardware DMA address width from MAC_HW_FEATURE1 (0x0120) ADDR64 [15:14].
        // Real RK3588 GMAC0/GMAC1 synthesize 32-bit DMA (ADDR64 = 0b00).
        let dma_addr_bits = decode_dma_addr_bits(mmio_read32(base, MAC_HW_FEATURE1));

        // Allocate each descriptor ring as whole 4 KiB page(s) so flipping them
        // Non-Cacheable via `ensure_identity_mapped_nc` never aliases adjacent RAM.
        let ring_alloc_bytes = (RING_SIZE * DESC_STRIDE).next_multiple_of(PAGE_SIZE);
        let tx_descs = dma.alloc_zeroed(ring_alloc_bytes, PAGE_SIZE).ok()?;
        let rx_descs = dma.alloc_zeroed(ring_alloc_bytes, PAGE_SIZE).ok()?;
        let tx_pool = dma.alloc_zeroed(RING_SIZE * SLOT_STRIDE, PAGE_SIZE).ok()?;
        let rx_pool = dma.alloc_zeroed(RING_SIZE * SLOT_STRIDE, PAGE_SIZE).ok()?;

        // Fail closed if ANY ring or buffer pool exceeds hardware DMA address width
        // or crosses a 4 GiB boundary (32-bit tail pointers share LIST_HADDR).
        if !dma_ring_valid(tx_descs.phys(), tx_descs.len(), dma_addr_bits)
            || !dma_ring_valid(rx_descs.phys(), rx_descs.len(), dma_addr_bits)
            || !dma_span_valid(tx_pool.phys(), tx_pool.len(), dma_addr_bits)
            || !dma_span_valid(rx_pool.phys(), rx_pool.len(), dma_addr_bits)
        {
            return None;
        }

        // On AArch64, REQUIRE Non-Cacheable descriptor rings (fail closed if remap fails)
        // so non-coherent DMA engines never race CPU cache lines on descriptor OWN bits.
        #[cfg(target_arch = "aarch64")]
        let (tx_descs_nc, rx_descs_nc) = {
            tx_descs.invalidate_for_cpu();
            rx_descs.invalidate_for_cpu();
            let tx_nc = unsafe {
                crate::paging::ensure_identity_mapped_nc(tx_descs.phys(), tx_descs.len() as u64)
            };
            let rx_nc = unsafe {
                crate::paging::ensure_identity_mapped_nc(rx_descs.phys(), rx_descs.len() as u64)
            };
            if !tx_nc || !rx_nc {
                return None;
            }
            tx_descs.invalidate_for_cpu();
            rx_descs.invalidate_for_cpu();
            (true, true)
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (tx_descs_nc, rx_descs_nc) = (false, false);

        #[cfg(feature = "time")]
        let link_poll_interval_ticks = link_poll_interval_ticks(crate::time::tsc_hz());
        #[cfg(feature = "time")]
        let next_link_poll_ticks = crate::arch::rdtsc().wrapping_add(link_poll_interval_ticks);

        let mut drv = Self {
            base,
            mac,
            ip_mtu: DEFAULT_IP_MTU,
            dma_addr_bits,
            phy_addr: None,
            link_mode: None,
            speed_clk_hook: rk3588_default_speed_clk_hook(base as u64),
            #[cfg(feature = "time")]
            next_link_poll_ticks,
            #[cfg(feature = "time")]
            link_poll_interval_ticks,
            #[cfg(not(feature = "time"))]
            link_poll_ticks: 0,
            rx: DwmacRxRing {
                base,
                descs: rx_descs,
                descs_nc: rx_descs_nc,
                pool: rx_pool,
                head: 0,
            },
            tx: DwmacTxRing {
                base,
                descs: tx_descs,
                descs_nc: tx_descs_nc,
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

        // 3. Configure AXI/sysbus (enabling EAME only when ADDR64 > 32-bit), MTL queues,
        //    and MAC RX Queue 0 DCB/Generic enable (DWMAC 4.20a resets RXQ0EN=0).
        mmio_write32(
            base,
            DMA_SYSBUS_MODE,
            dma_sysbus_mode_for_addr_bits(dma_addr_bits),
        );
        mmio_write32(base, MTL_OMR, 0);
        mmio_write32(
            base,
            MTL_TXQ0_OMR,
            MTL_TXQ_TSF | MTL_TXQ_TXQEN | MTL_TXQ_TQS_4K,
        );
        mmio_write32(base, MTL_RXQ0_OMR, MTL_RXQ_RSF | MTL_RXQ_RQS_4K);
        mmio_write32(base, MAC_RXQ_CTRL0, MAC_RXQ_CTRL0_RXQ0EN_DCB);

        // 4. Flush/invalidate initial zeroed RX pool, arm all RX descriptors, and
        //    ensure descriptor rings are visible at PoC before DMA starts.
        drv.rx.pool.invalidate_for_cpu();
        for i in 0..RING_SIZE {
            let buf_phys = drv.rx.slot_phys(i);
            unsafe {
                DwmacDesc::write_rx_hw(drv.rx.desc_ptr(i), DwmacDesc::rx_arm(buf_phys));
            }
        }
        if !drv.rx.descs_nc {
            drv.rx.descs.clean_for_device();
        }
        if !drv.tx.descs_nc {
            drv.tx.descs.clean_for_device();
        }
        dsb_sy();

        // 5. Program DMA channel 0 DSL (64 B descriptor stride), ring bases, lengths,
        //    and initial TX (empty = base) / RX (full = one-past-end) tail pointers
        //    BEFORE starting TX/RX DMA channels.
        let tx_phys = drv.tx.descs.phys();
        let rx_phys = drv.rx.descs.phys();
        mmio_write32(base, DMA_CH0_CONTROL, dsl_reg);
        mmio_write32(base, DMA_CH0_TXDESC_LIST_HADDR, (tx_phys >> 32) as u32);
        mmio_write32(base, DMA_CH0_TXDESC_LIST_ADDR, tx_phys as u32);
        mmio_write32(base, DMA_CH0_RXDESC_LIST_HADDR, (rx_phys >> 32) as u32);
        mmio_write32(base, DMA_CH0_RXDESC_LIST_ADDR, rx_phys as u32);
        mmio_write32(base, DMA_CH0_TXDESC_RING_LEN, (RING_SIZE - 1) as u32);
        mmio_write32(base, DMA_CH0_RXDESC_RING_LEN, (RING_SIZE - 1) as u32);
        mmio_write32(base, DMA_CH0_TXDESC_TAIL_PTR, tx_tail_ptr(tx_phys, 0) as u32);
        mmio_write32(
            base,
            DMA_CH0_RXDESC_TAIL_PTR,
            rx_init_tail_ptr(rx_phys) as u32,
        );
        dsb_sy();

        mmio_write32(base, DMA_CH0_TX_CONTROL, DMA_CH_PBL_16 | DMA_CH_TX_ST);
        mmio_write32(
            base,
            DMA_CH0_RX_CONTROL,
            DMA_CH_PBL_16 | ((SLOT_SIZE as u32) << 1) | DMA_CH_RX_ST,
        );

        // 6. Probe PHY and perform a bounded wait for link + auto-negotiation completion.
        //    Leave MAC RE/TE disabled until a valid link mode is known; runtime `poll_link()`
        //    will program PS/FES/DM, speed clock hook, and enable RE/TE once link comes up.
        let phy_addr = drv.probe_phy_addr();
        drv.phy_addr = phy_addr;
        let base_cfg = MAC_CFG_ACS | MAC_CFG_CST;
        if let Some(mode) = phy_addr.and_then(|addr| drv.poll_initial_link_mode(addr)) {
            if let Some(hook) = drv.speed_clk_hook {
                hook(mode);
            }
            drv.link_mode = Some(mode);
            mmio_write32(
                base,
                MAC_CONFIG,
                mac_config_for_link(base_cfg | MAC_CFG_RE | MAC_CFG_TE, mode),
            );
        } else {
            mmio_write32(base, MAC_CONFIG, base_cfg);
        }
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
        if self.link_mode.is_none() {
            return false;
        }
        self.tx.send_with(write_frame)
    }

    /// Poll completed RX descriptors and invoke `on_frame` for each valid Ethernet frame.
    pub fn poll_rx<F>(&mut self, mut on_frame: F) -> usize
    where
        F: FnMut(&[u8]),
    {
        self.poll_link();
        let mut count = 0usize;
        let mut recycled = 0usize;
        for _ in 0..RING_SIZE {
            let idx = self.rx.head;
            let des3 = unsafe { DwmacDesc::read_des3_ptr(self.rx.desc_ptr(idx)) };
            if (des3 & DESC_OWN) != 0 {
                break;
            }
            dma_rmb();
            let Some(res) = DwmacDesc::rx_decode_des3(des3) else {
                break;
            };
            self.rx.head = (idx + 1) % RING_SIZE;
            if let Ok(len) = res {
                debug_assert!((1..=SLOT_SIZE).contains(&len));
                self.rx.invalidate_slot(idx, len);
                on_frame(&self.rx.slot(idx)[..len]);
                count += 1;
            }
            self.rx.recycle_no_doorbell(idx);
            recycled += 1;
        }
        if recycled > 0 {
            self.rx.ring_doorbell();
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
        debug_assert!((1..=SLOT_SIZE).contains(&self.frame_len));
        let len = self.frame_len;
        self.rx.invalidate_slot(self.idx, len);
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
        if self.link_mode.is_none() || !self.tx.can_send() {
            return None;
        }
        loop {
            let idx = self.rx.head;
            let des3 = unsafe { DwmacDesc::read_des3_ptr(self.rx.desc_ptr(idx)) };
            if (des3 & DESC_OWN) != 0 {
                return None;
            }
            dma_rmb();
            let res = DwmacDesc::rx_decode_des3(des3)?;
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
        if self.link_mode.is_none() || !self.tx.can_send() {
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

    fn poll_link(&mut self) {
        DwmacDriver::poll_link(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dwmac_mac_rxq_ctrl0_and_conditional_eame_match_spec() {
        // Blocker 1: MAC_RXQ_CTRL0 at 0x00A0, RXQ0EN = 0b10 (DCB/Generic).
        assert_eq!(MAC_RXQ_CTRL0, 0x00A0);
        assert_eq!(MAC_RXQ_CTRL0_RXQ0EN_DCB & MAC_RXQ_CTRL0_RXQ0EN_MASK, 0b10);

        // MAC_HW_FEATURE1 (0x0120) ADDR64 [15:14] decoding + conditional EAME.
        assert_eq!(MAC_HW_FEATURE1, 0x0120);
        assert_eq!(DMA_SYSBUS_MODE, 0x1004);
        assert_eq!(DMA_SYSBUS_EAME, 1 << 11);

        assert_eq!(decode_dma_addr_bits(0 << 14), 32);
        assert_eq!(decode_dma_addr_bits(1 << 14), 40);
        assert_eq!(decode_dma_addr_bits(2 << 14), 48);
        assert_eq!(decode_dma_addr_bits(3 << 14), 32);

        // 32-bit DMA (RK3588 GMAC0/GMAC1): EAME MUST stay cleared.
        let mode_32 = dma_sysbus_mode_for_addr_bits(32);
        assert_eq!(mode_32 & DMA_SYSBUS_EAME, 0);
        assert_ne!(mode_32 & DMA_SYSBUS_AAL, 0);
        assert_ne!(mode_32 & DMA_SYSBUS_FB, 0);

        // 40-bit and 48-bit DMA: EAME is enabled.
        assert_ne!(dma_sysbus_mode_for_addr_bits(40) & DMA_SYSBUS_EAME, 0);
        assert_ne!(dma_sysbus_mode_for_addr_bits(48) & DMA_SYSBUS_EAME, 0);
    }

    #[test]
    fn dwmac_64b_descriptor_stride_dsl_and_dma_address_bounds() {
        // Blocker 2: 64-byte cache-line-isolated descriptor slot with 48 B skip.
        assert_eq!(core::mem::size_of::<DwmacDesc>(), 64);
        assert_eq!(core::mem::align_of::<DwmacDesc>(), 64);
        assert_eq!(DESC_SKIP_BYTES, 48);

        // 64-bit AXI bus (RK3588 GMAC): 6 * 8 B = 48 B skip -> DSL = 6 << 18.
        assert_eq!(
            dma_ch_control_dsl(DESC_SKIP_BYTES, AxiBusWidth::Bits64),
            Some(6 << 18)
        );
        // 128-bit AXI bus: 3 * 16 B = 48 B skip -> DSL = 3 << 18.
        assert_eq!(
            dma_ch_control_dsl(DESC_SKIP_BYTES, AxiBusWidth::Bits128),
            Some(3 << 18)
        );
        // 32-bit bus max skip is 7 * 4 = 28 B, so 48 B cannot fit in 3-bit DSL.
        assert_eq!(
            dma_ch_control_dsl(DESC_SKIP_BYTES, AxiBusWidth::Bits32),
            None
        );
        assert_eq!(dma_ch_control_dsl(0, AxiBusWidth::Bits32), Some(0));

        // 64-bit physical addresses populate both des0 (low) and des1 (high).
        let tx = DwmacDesc::tx_encode(0x0000_0001_2345_6780, 1514);
        assert_eq!(tx.des0, 0x2345_6780);
        assert_eq!(tx.des1, 0x0000_0001);
        assert_eq!(tx.des2, 1514);
        assert_eq!(tx.des3, DESC_OWN | TDES3_FD | TDES3_LD | 1514);

        let rx_armed = DwmacDesc::rx_arm(0x0000_0002_4800_1000);
        assert_eq!(rx_armed.des0, 0x4800_1000);
        assert_eq!(rx_armed.des1, 0x0000_0002);
        assert_eq!(rx_armed.des3, DESC_OWN | RDES3_BUF1V);
        assert_eq!(rx_armed.rx_decode(), None);

        let rx_ok = DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | 64);
        assert_eq!(rx_ok.rx_decode(), Some(Ok(64)));

        let rx_err = DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | RDES3_ES | 64);
        assert_eq!(rx_err.rx_decode(), Some(Err(())));

        // DMA span & 4 GiB boundary validation.
        assert!(dma_span_valid(0x4000_0000, 65536, 32));
        assert!(!dma_span_valid(0x1_0000_0000, 4096, 32)); // > 4 GiB on 32-bit DMA
        assert!(dma_span_valid(0x1_0000_0000, 65536, 40)); // OK on 40-bit DMA
        assert!(!dma_span_valid(0xFFFF_F000, 8192, 40)); // crosses 4 GiB boundary
        assert!(!dma_span_valid(0x100_0000_0000, 4096, 40)); // >= 1 TiB on 40-bit DMA
        assert!(dma_span_valid(0x100_0000_0000, 4096, 48)); // OK on 48-bit DMA
        assert!(!dma_span_valid(0x4000_0000, 0, 32)); // zero-length rejected
    }

    #[test]
    fn dwmac_rx_one_past_end_tail_pointer_and_4gib_ring_guard() {
        let ring_phys: u64 = 0x0000_0000_4000_0000;
        // One-past-end sentinel sits strictly past slot RING_SIZE - 1 (RING_SIZE * 64 = 2048 B).
        assert_eq!(
            rx_init_tail_ptr(ring_phys),
            ring_phys + (RING_SIZE * DESC_STRIDE) as u64
        );
        // Never collides with any in-ring descriptor slot 0..RING_SIZE.
        for i in 0..RING_SIZE {
            assert_ne!(
                rx_init_tail_ptr(ring_phys),
                ring_phys + (i * DESC_STRIDE) as u64
            );
        }

        // Ring validation rejects a ring whose one-past-end tail would cross 4 GiB.
        assert!(dma_ring_valid(0xFFFF_F000, 4096, 32)); // tail = 0xFFFF_F800 (same 4 GiB)
        assert!(!dma_ring_valid(0xFFFF_F800, 2048, 40)); // tail = 0x1_0000_0000 (crosses 4 GiB!)
        assert!(!dma_ring_valid(0x1_4000_0000, 4096, 32)); // above 32-bit DMA limit
        assert!(dma_ring_valid(0x1_4000_0000, 4096, 40)); // valid on 40-bit DMA

        // TX tail pointer wraps cleanly over 0..RING_SIZE.
        assert_eq!(tx_tail_ptr(ring_phys, 0), ring_phys);
        assert_eq!(tx_tail_ptr(ring_phys, 3), ring_phys + 3 * 64);
        assert_eq!(tx_tail_ptr(ring_phys, RING_SIZE), ring_phys);
    }

    #[test]
    fn dwmac_mdio_and_phy_speed_duplex_decode() {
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

        let bmcr_an = MII_BMCR_ANENABLE;
        let bmsr_up_1g = MII_BMSR_LSTATUS | MII_BMSR_ANEGCOMPLETE | MII_BMSR_ESTATEN;
        let bmsr_up_100 = MII_BMSR_LSTATUS | MII_BMSR_ANEGCOMPLETE;
        let all_10_100 = MII_ADVERTISE_100FULL
            | MII_ADVERTISE_100HALF
            | MII_ADVERTISE_10FULL
            | MII_ADVERTISE_10HALF;
        let base_cfg = MAC_CFG_RE | MAC_CFG_TE | MAC_CFG_ACS | MAC_CFG_CST;

        // Auto-negotiation in progress (LSTATUS=1, ANEGCOMPLETE=0) MUST return None.
        assert_eq!(
            decode_phy_link_mode(
                bmcr_an,
                MII_BMSR_LSTATUS | MII_BMSR_ESTATEN,
                all_10_100,
                all_10_100,
                MII_GBCR_1000FULL,
                MII_GBSR_1000FULL,
            ),
            None
        );

        // 1000 Mbps Full Duplex: PS=0, FES=0, DM=1.
        let m_1000fd = decode_phy_link_mode(
            bmcr_an,
            bmsr_up_1g,
            all_10_100,
            all_10_100,
            MII_GBCR_1000FULL | MII_GBCR_1000HALF,
            MII_GBSR_1000FULL,
        )
        .unwrap();
        assert_eq!(
            m_1000fd,
            PhyLinkMode {
                speed: LinkSpeed::Mbps1000,
                duplex: LinkDuplex::Full,
            }
        );
        let cfg = mac_config_for_link(base_cfg | MAC_CFG_PS | MAC_CFG_FES, m_1000fd);
        assert_eq!(cfg & (MAC_CFG_PS | MAC_CFG_FES | MAC_CFG_DM), MAC_CFG_DM);

        // 100 Mbps Full Duplex: PS=1, FES=1, DM=1 (even if 100M PHY returns 0xFFFF for GBCR/GBSR).
        let m_100fd = decode_phy_link_mode(
            bmcr_an,
            bmsr_up_100,
            all_10_100,
            MII_ADVERTISE_100FULL | MII_ADVERTISE_100HALF,
            0xFFFF,
            0xFFFF,
        )
        .unwrap();
        assert_eq!(
            m_100fd,
            PhyLinkMode {
                speed: LinkSpeed::Mbps100,
                duplex: LinkDuplex::Full,
            }
        );
        let cfg = mac_config_for_link(base_cfg, m_100fd);
        assert_eq!(
            cfg & (MAC_CFG_PS | MAC_CFG_FES | MAC_CFG_DM),
            MAC_CFG_PS | MAC_CFG_FES | MAC_CFG_DM
        );

        // 100 Mbps Half Duplex: PS=1, FES=1, DM=0.
        let m_100hd = decode_phy_link_mode(
            bmcr_an,
            bmsr_up_1g,
            all_10_100,
            MII_ADVERTISE_100HALF | MII_ADVERTISE_10FULL,
            MII_GBCR_1000FULL,
            0,
        )
        .unwrap();
        assert_eq!(
            m_100hd,
            PhyLinkMode {
                speed: LinkSpeed::Mbps100,
                duplex: LinkDuplex::Half,
            }
        );
        let cfg = mac_config_for_link(base_cfg | MAC_CFG_DM, m_100hd);
        assert_eq!(
            cfg & (MAC_CFG_PS | MAC_CFG_FES | MAC_CFG_DM),
            MAC_CFG_PS | MAC_CFG_FES
        );

        // 10 Mbps Full Duplex: PS=1, FES=0, DM=1.
        let m_10fd = decode_phy_link_mode(
            bmcr_an,
            bmsr_up_100,
            all_10_100,
            MII_ADVERTISE_10FULL | MII_ADVERTISE_10HALF,
            0,
            0,
        )
        .unwrap();
        assert_eq!(
            m_10fd,
            PhyLinkMode {
                speed: LinkSpeed::Mbps10,
                duplex: LinkDuplex::Full,
            }
        );
        let cfg = mac_config_for_link(base_cfg | MAC_CFG_FES, m_10fd);
        assert_eq!(
            cfg & (MAC_CFG_PS | MAC_CFG_FES | MAC_CFG_DM),
            MAC_CFG_PS | MAC_CFG_DM
        );

        // 10 Mbps Half Duplex: PS=1, FES=0, DM=0.
        let m_10hd = decode_phy_link_mode(
            bmcr_an,
            bmsr_up_100,
            all_10_100,
            MII_ADVERTISE_10HALF,
            0,
            0,
        )
        .unwrap();
        assert_eq!(
            m_10hd,
            PhyLinkMode {
                speed: LinkSpeed::Mbps10,
                duplex: LinkDuplex::Half,
            }
        );
        let cfg = mac_config_for_link(base_cfg | MAC_CFG_FES | MAC_CFG_DM, m_10hd);
        assert_eq!(cfg & (MAC_CFG_PS | MAC_CFG_FES | MAC_CFG_DM), MAC_CFG_PS);

        // Forced mode (BMCR.ANENABLE == 0) decodes BMCR speed/duplex without ANEGCOMPLETE.
        let forced_100fd = decode_phy_link_mode(
            MII_BMCR_SPEED100 | MII_BMCR_FULLDPLX,
            MII_BMSR_LSTATUS,
            0,
            0,
            0,
            0,
        )
        .unwrap();
        assert_eq!(
            forced_100fd,
            PhyLinkMode {
                speed: LinkSpeed::Mbps100,
                duplex: LinkDuplex::Full,
            }
        );

        // Link down, PHY in reset, or absent PHY returns None.
        assert_eq!(
            decode_phy_link_mode(bmcr_an, 0, all_10_100, all_10_100, 0, 0),
            None
        );
        assert_eq!(
            decode_phy_link_mode(
                bmcr_an | MII_BMCR_RESET,
                bmsr_up_1g,
                all_10_100,
                all_10_100,
                MII_GBCR_1000FULL,
                MII_GBSR_1000FULL,
            ),
            None
        );
        assert_eq!(
            decode_phy_link_mode(0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF),
            None
        );
    }

    #[test]
    fn rk3588_php_grf_clk_con1_rgmii_speed_dividers_match_trm() {
        assert_eq!(RK3588_PHP_GRF_CLK_CON1, 0xFD5B_0070);
        assert_eq!(
            Rk3588GmacId::from_mmio_base(RK3588_GMAC0_BASE),
            Some(Rk3588GmacId::Gmac0)
        );
        assert_eq!(
            Rk3588GmacId::from_mmio_base(RK3588_GMAC1_BASE),
            Some(Rk3588GmacId::Gmac1)
        );
        assert_eq!(Rk3588GmacId::from_mmio_base(0x0900_0000), None);
        assert!(rk3588_default_speed_clk_hook(RK3588_GMAC0_BASE).is_some());
        assert!(rk3588_default_speed_clk_hook(RK3588_GMAC1_BASE).is_some());
        assert!(rk3588_default_speed_clk_hook(0x0900_0000).is_none());

        // GMAC0: bits [3:2], hiword write-mask bits [19:18] (0x000C_0000).
        // 1000 Mbps -> DIV1 (125 MHz, 0b00)
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac0, LinkSpeed::Mbps1000),
            0b11 << 18
        );
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac0, LinkSpeed::Mbps1000),
            0x000C_0000
        );
        // 100 Mbps -> DIV5 (25 MHz, 0b11)
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac0, LinkSpeed::Mbps100),
            (0b11 << 18) | (0b11 << 2)
        );
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac0, LinkSpeed::Mbps100),
            0x000C_000C
        );
        // 10 Mbps -> DIV50 (2.5 MHz, 0b10)
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac0, LinkSpeed::Mbps10),
            (0b11 << 18) | (0b10 << 2)
        );
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac0, LinkSpeed::Mbps10),
            0x000C_0008
        );

        // GMAC1: bits [8:7], hiword write-mask bits [24:23] (0x0180_0000).
        // 1000 Mbps -> DIV1 (125 MHz, 0b00)
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac1, LinkSpeed::Mbps1000),
            0b11 << 23
        );
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac1, LinkSpeed::Mbps1000),
            0x0180_0000
        );
        // 100 Mbps -> DIV5 (25 MHz, 0b11)
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac1, LinkSpeed::Mbps100),
            (0b11 << 23) | (0b11 << 7)
        );
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac1, LinkSpeed::Mbps100),
            0x0180_0180
        );
        // 10 Mbps -> DIV50 (2.5 MHz, 0b10)
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac1, LinkSpeed::Mbps10),
            (0b11 << 23) | (0b10 << 7)
        );
        assert_eq!(
            rk3588_clk_con1_rgmii_speed(Rk3588GmacId::Gmac1, LinkSpeed::Mbps10),
            0x0180_0100
        );
    }

    #[test]
    fn dwmac_des3_fast_poll_and_tick_deadline_helpers() {
        let armed = DwmacDesc::rx_arm(0x4000_1000);
        assert_eq!(armed.read_des3_volatile(), DESC_OWN | RDES3_BUF1V);
        assert_eq!(DwmacDesc::rx_decode_des3(armed.read_des3_volatile()), None);

        let done = DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | 128);
        assert_eq!(
            DwmacDesc::rx_decode_des3(done.read_des3_volatile()),
            Some(Ok(128))
        );

        let err = DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | RDES3_ES | 64);
        assert_eq!(
            DwmacDesc::rx_decode_des3(err.read_des3_volatile()),
            Some(Err(()))
        );

        // Zero-length (PL == 0) and oversized (PL > SLOT_SIZE) frames MUST be rejected as errors.
        let min_ok = DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | 1);
        assert_eq!(min_ok.rx_decode(), Some(Ok(1)));
        let max_ok = DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | (SLOT_SIZE as u32));
        assert_eq!(max_ok.rx_decode(), Some(Ok(SLOT_SIZE)));

        let zero_len = DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD);
        assert_eq!(
            DwmacDesc::rx_decode_des3(zero_len.read_des3_volatile()),
            Some(Err(()))
        );
        assert_eq!(zero_len.rx_decode(), Some(Err(())));

        let oversized = DwmacDesc::from_raw(
            0,
            0,
            0,
            RDES3_FD | RDES3_LD | ((SLOT_SIZE + 1) as u32),
        );
        assert_eq!(SLOT_SIZE + 1, 2049);
        assert_eq!(
            DwmacDesc::rx_decode_des3(oversized.read_des3_volatile()),
            Some(Err(()))
        );
        assert_eq!(oversized.rx_decode(), Some(Err(())));

        let max_pl = DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | RDES3_PL_MASK);
        assert_eq!(max_pl.rx_decode(), Some(Err(())));

        // 500 ms interval in raw ticks (with >= 1 floor).
        assert_eq!(link_poll_interval_ticks(24_000_000), 12_000_000);
        assert_eq!(link_poll_interval_ticks(62_500_000), 31_250_000);
        assert_eq!(link_poll_interval_ticks(0), 1);
        assert_eq!(link_poll_interval_ticks(1), 1);

        // Monotonic tick deadline check, including u64::MAX wraparound.
        assert!(!tick_deadline_reached(999, 1_000));
        assert!(tick_deadline_reached(1_000, 1_000));
        assert!(tick_deadline_reached(1_500, 1_000));
        let wrap_start = u64::MAX - 100;
        let wrap_deadline = wrap_start.wrapping_add(500);
        assert!(!tick_deadline_reached(wrap_start, wrap_deadline));
        assert!(!tick_deadline_reached(wrap_deadline.wrapping_sub(1), wrap_deadline));
        assert!(tick_deadline_reached(wrap_deadline, wrap_deadline));
        assert!(tick_deadline_reached(wrap_deadline.wrapping_add(42), wrap_deadline));
    }

    #[test]
    fn dwmac_poll_rx_batches_doorbell_and_skips_when_idle() {
        extern crate alloc;
        use alloc::alloc::{Layout, alloc_zeroed, dealloc};

        let mmio_layout = Layout::from_size_align(0x2000, PAGE_SIZE).unwrap();
        let arena_bytes = 256 * 1024;
        let arena_layout = Layout::from_size_align(arena_bytes, PAGE_SIZE).unwrap();
        let mmio_raw = unsafe { alloc_zeroed(mmio_layout) };
        let arena_raw = unsafe { alloc_zeroed(arena_layout) };

        let mut dma = unsafe { DmaAllocator::new(arena_raw as u64, arena_bytes as u64) };
        let ring_bytes = (RING_SIZE * DESC_STRIDE).next_multiple_of(PAGE_SIZE);
        let rx_descs = dma.alloc_zeroed(ring_bytes, PAGE_SIZE).unwrap();
        let tx_descs = dma.alloc_zeroed(ring_bytes, PAGE_SIZE).unwrap();
        let rx_pool = dma.alloc_zeroed(RING_SIZE * SLOT_STRIDE, PAGE_SIZE).unwrap();
        let tx_pool = dma.alloc_zeroed(RING_SIZE * SLOT_STRIDE, PAGE_SIZE).unwrap();

        let mut drv = DwmacDriver {
            base: mmio_raw as usize,
            mac: [0x02, 0x00, 0x00, 0x00, 0x00, 0x01],
            ip_mtu: DEFAULT_IP_MTU,
            dma_addr_bits: 32,
            phy_addr: Some(1),
            link_mode: Some(PhyLinkMode {
                speed: LinkSpeed::Mbps1000,
                duplex: LinkDuplex::Full,
            }),
            speed_clk_hook: None,
            #[cfg(feature = "time")]
            next_link_poll_ticks: crate::arch::rdtsc().wrapping_add(1u64 << 40),
            #[cfg(feature = "time")]
            link_poll_interval_ticks: 1u64 << 40,
            #[cfg(not(feature = "time"))]
            link_poll_ticks: 0,
            rx: DwmacRxRing {
                base: mmio_raw as usize,
                descs: rx_descs,
                descs_nc: true,
                pool: rx_pool,
                head: 0,
            },
            tx: DwmacTxRing {
                base: mmio_raw as usize,
                descs: tx_descs,
                descs_nc: true,
                pool: tx_pool,
                head: 0,
            },
        };

        // Arm all RX descriptors, then mark slots:
        // 0: valid 64 B, 1: RDES3_ES error, 2: PL == 0 (invalid), 3: PL == 2049 (oversized), 4: valid 96 B.
        for i in 0..RING_SIZE {
            let phys = drv.rx.slot_phys(i);
            unsafe {
                DwmacDesc::write_rx_hw(drv.rx.desc_ptr(i), DwmacDesc::rx_arm(phys));
            }
        }
        unsafe {
            core::ptr::write_bytes(drv.rx.pool.ptr(), 0xAA, 64);
            core::ptr::write_bytes(drv.rx.pool.ptr().add(4 * SLOT_STRIDE), 0xBB, 96);
            DwmacDesc::write_rx_hw(
                drv.rx.desc_ptr(0),
                DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | 64),
            );
            DwmacDesc::write_rx_hw(
                drv.rx.desc_ptr(1),
                DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | RDES3_ES | 64),
            );
            DwmacDesc::write_rx_hw(
                drv.rx.desc_ptr(2),
                DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD),
            );
            DwmacDesc::write_rx_hw(
                drv.rx.desc_ptr(3),
                DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | ((SLOT_SIZE + 1) as u32)),
            );
            DwmacDesc::write_rx_hw(
                drv.rx.desc_ptr(4),
                DwmacDesc::from_raw(0, 0, 0, RDES3_FD | RDES3_LD | 96),
            );
        }

        let mut seen = [0usize; 4];
        let mut seen_n = 0usize;
        let rx_count = drv.poll_rx(|frame| {
            seen[seen_n] = frame.len();
            seen_n += 1;
        });
        assert_eq!(rx_count, 2);
        assert_eq!(&seen[..2], &[64, 96]);
        assert_eq!(drv.rx.head, 5);

        // All 5 consumed descriptors (including ES, PL==0, and PL==2049) were re-armed and doorbell rang once.
        for i in 0..5 {
            let des3 = unsafe { DwmacDesc::read_des3_ptr(drv.rx.desc_ptr(i)) };
            assert_eq!(des3, DESC_OWN | RDES3_BUF1V);
        }
        let expected_tail = rx_init_tail_ptr(drv.rx.descs.phys()) as u32;
        assert_eq!(mmio_read32(drv.base, DMA_CH0_RXDESC_TAIL_PTR), expected_tail);

        // Idle poll must not ring the RX doorbell.
        mmio_write32(drv.base, DMA_CH0_RXDESC_TAIL_PTR, 0);
        assert_eq!(drv.poll_rx(|_| panic!("unexpected frame")), 0);
        assert_eq!(mmio_read32(drv.base, DMA_CH0_RXDESC_TAIL_PTR), 0);

        unsafe {
            dealloc(arena_raw, arena_layout);
            dealloc(mmio_raw, mmio_layout);
        }
    }
}
