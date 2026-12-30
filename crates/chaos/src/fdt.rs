//! Zero-allocation Devicetree (FDT/DTB) parser for bare-metal AArch64 (`feature = "fdt"`).
//!
//! Validates a big-endian Flattened Device Tree blob (`0xD00D_FEED`) and extracts
//! memory ranges, `/reserved-memory` & `mem_rsvmap` exclusions, `/chosen`
//! (`bootargs`, `stdout-path`), `/psci/method`, PCIe ECAM window, GICv3 bases,
//! ARM Generic Timer presence, and `/cpus` MPIDR topology.

const FDT_MAGIC: u32 = 0xD00D_FEED;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;

const MAX_MEM_RANGES: usize = 8;
const MAX_RESERVED_RANGES: usize = 32;
const MAX_CPUS: usize = 32;
const MAX_DEPTH: usize = 8;

/// Physical `[base, base + size)` region parsed from an FDT `reg` or `mem_rsvmap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysRange {
    pub base: u64,
    pub size: u64,
}

impl PhysRange {
    const EMPTY: Self = Self { base: 0, size: 0 };
}

/// PSCI conduit method discovered from `/psci` `method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsciMethod {
    Smc,
    Hvc,
}

/// PCIe ECAM window discovered from a `pci-host-ecam-generic` node or an explicit
/// `reg-names = "config"` entry on a DesignWare PCIe controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdtPcieInfo {
    pub ecam_base: u64,
    pub ecam_size: u64,
    pub start_bus: u8,
    pub end_bus: u8,
    /// `true` when discovered from `pci-host-ecam-generic` (e.g. QEMU `virt` GPEX).
    pub is_generic_ecam: bool,
}

/// GICv3 Distributor and Redistributor apertures discovered from `arm,gic-v3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdtGicInfo {
    pub gicd_base: u64,
    pub gicd_size: u64,
    pub gicr_base: u64,
    pub gicr_size: u64,
}

/// UART hardware kind discovered from FDT (`arm,pl011` or `snps,dw-apb-uart`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FdtUartKind {
    Pl011,
    Dw8250,
}

/// Serial UART node parameters discovered from FDT (`/chosen/stdout-path` or first UART).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdtUartInfo {
    pub kind: FdtUartKind,
    pub base: u64,
    pub reg_shift: u8,
    pub reg_io_width: u8,
}

/// Hardware topology and boot metadata parsed from a Flattened Device Tree.
#[derive(Debug, Clone, Copy)]
pub struct FdtInfo {
    pub dtb_paddr: u64,
    pub total_size: usize,
    pub cmdline: Option<&'static str>,
    pub stdout_path: Option<&'static str>,
    pub uart: Option<FdtUartInfo>,
    pub psci_method: Option<PsciMethod>,
    pub pcie: Option<FdtPcieInfo>,
    pub dwmac: Option<PhysRange>,
    pub gic: Option<FdtGicInfo>,
    pub has_armv8_timer: bool,
    /// Set when `mem_rsvmap` + `/reserved-memory` exceeded `MAX_RESERVED_RANGES`
    /// or contained an overflowing/malformed span. Callers must fail closed.
    pub rsv_overflow: bool,
    memory: [PhysRange; MAX_MEM_RANGES],
    memory_count: usize,
    reserved: [PhysRange; MAX_RESERVED_RANGES],
    reserved_count: usize,
    cpu_mpidrs: [u64; MAX_CPUS],
    cpu_count: usize,
}

impl FdtInfo {
    pub fn memory_ranges(&self) -> &[PhysRange] {
        &self.memory[..self.memory_count]
    }

    pub fn reserved_ranges(&self) -> &[PhysRange] {
        &self.reserved[..self.reserved_count]
    }

    pub fn cpu_mpidrs(&self) -> &[u64] {
        &self.cpu_mpidrs[..self.cpu_count]
    }

    /// Select the largest usable RAM span at or above `low_floor` that does not
    /// overlap the DTB blob itself, `mem_rsvmap`, `/reserved-memory`, or `extra_exclusions`.
    ///
    /// Returns `(0, 0)` (fail closed) if [`Self::rsv_overflow`] is set.
    pub fn select_largest_ram_window(
        &self,
        low_floor: u64,
        extra_exclusions: &[PhysRange],
    ) -> (u64, u64) {
        self.select_largest_ram_window_below(low_floor, u64::MAX, extra_exclusions)
    }

    /// Select the largest usable RAM span inside `[low_floor, max_end)` (e.g.
    /// `max_end = 0x1_0000_0000` for DMA32-safe `< 4 GiB` pools) excluding DTB,
    /// `mem_rsvmap`, `/reserved-memory`, and `extra_exclusions`.
    ///
    /// Returns `(0, 0)` (fail closed) if [`Self::rsv_overflow`] is set or any
    /// exclusion overflows internal table capacity.
    pub fn select_largest_ram_window_below(
        &self,
        low_floor: u64,
        max_end: u64,
        extra_exclusions: &[PhysRange],
    ) -> (u64, u64) {
        if self.rsv_overflow {
            return (0, 0);
        }

        const MAX_EXCL: usize = MAX_RESERVED_RANGES + 16;
        const MAX_SEGS: usize = MAX_EXCL + 8;

        let mut exclusions = [(0u64, 0u64); MAX_EXCL];
        let mut n_excl = 0usize;
        let mut add_excl = |start: u64, len: u64| -> bool {
            if len == 0 {
                return true;
            }
            if n_excl >= exclusions.len() {
                return false;
            }
            let s = start & !0xFFF;
            let Some(e_raw) = start.checked_add(len).and_then(|v| v.checked_add(0xFFF)) else {
                return false;
            };
            exclusions[n_excl] = (s, e_raw & !0xFFF);
            n_excl += 1;
            true
        };

        if self.dtb_paddr != 0
            && self.total_size > 0
            && !add_excl(self.dtb_paddr, self.total_size as u64)
        {
            return (0, 0);
        }
        for r in self.reserved_ranges() {
            if !add_excl(r.base, r.size) {
                return (0, 0);
            }
        }
        for r in extra_exclusions {
            if !add_excl(r.base, r.size) {
                return (0, 0);
            }
        }

        let mut best_base = 0u64;
        let mut best_len = 0u64;

        for mem in self.memory_ranges() {
            if mem.size == 0 {
                continue;
            }
            let Some(mem_end) = mem.base.checked_add(mem.size) else {
                continue;
            };
            let Some(s0_raw) = mem.base.max(low_floor).checked_add(0xFFF) else {
                continue;
            };
            let s0 = s0_raw & !0xFFF;
            let e0 = mem_end.min(max_end) & !0xFFF;
            if e0 <= s0 {
                continue;
            }

            let mut segs = [(0u64, 0u64); MAX_SEGS];
            segs[0] = (s0, e0);
            let mut n_segs = 1usize;

            for &(ex_s, ex_e) in &exclusions[..n_excl] {
                let mut next = [(0u64, 0u64); MAX_SEGS];
                let mut n_next = 0usize;
                for &(s, end) in &segs[..n_segs] {
                    if ex_e <= s || ex_s >= end {
                        if n_next < next.len() {
                            next[n_next] = (s, end);
                            n_next += 1;
                        }
                    } else {
                        if ex_s > s && n_next < next.len() {
                            next[n_next] = (s, ex_s);
                            n_next += 1;
                        }
                        if ex_e < end && n_next < next.len() {
                            next[n_next] = (ex_e, end);
                            n_next += 1;
                        }
                    }
                }
                segs = next;
                n_segs = n_next;
            }

            for &(s, end) in &segs[..n_segs] {
                let len = end - s;
                if len > best_len {
                    best_base = s;
                    best_len = len;
                }
            }
        }

        (best_base, best_len)
    }
}

#[inline]
fn read_be32(buf: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_be_bytes(bytes))
}

#[inline]
fn read_be64(buf: &[u8], off: usize) -> Option<u64> {
    let bytes: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_be_bytes(bytes))
}

#[inline]
fn read_cells(buf: &[u8], off: usize, cells: u32) -> Option<u64> {
    match cells {
        1 => read_be32(buf, off).map(|v| v as u64),
        2 => read_be64(buf, off),
        _ => None,
    }
}

fn cstr_from_slice(bytes: &[u8]) -> Option<&str> {
    let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    if nul == 0 {
        return None;
    }
    core::str::from_utf8(&bytes[..nul]).ok()
}

fn string_list_contains(prop: &[u8], needle: &str) -> bool {
    find_string_list_index(prop, needle).is_some()
}

fn find_string_list_index(prop: &[u8], needle: &str) -> Option<usize> {
    let mut rest = prop;
    let mut idx = 0usize;
    while !rest.is_empty() {
        let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        if let Ok(s) = core::str::from_utf8(&rest[..nul])
            && s == needle
        {
            return Some(idx);
        }
        if nul >= rest.len() {
            break;
        }
        rest = &rest[nul + 1..];
        idx += 1;
    }
    None
}

/// Parse an identity-mapped Flattened Device Tree at `dtb_paddr`.
///
/// # Safety
/// If `dtb_paddr != 0`, it must point to a readable, identity-mapped FDT blob
/// whose contents remain valid for `'static` (e.g. excluded from heap/DMA).
pub unsafe fn parse_from_addr(dtb_paddr: u64) -> Option<FdtInfo> {
    if dtb_paddr == 0 {
        return None;
    }
    let hdr = unsafe { core::slice::from_raw_parts(dtb_paddr as *const u8, 40) };
    if read_be32(hdr, 0)? != FDT_MAGIC {
        return None;
    }
    let total_size = read_be32(hdr, 4)? as usize;
    if !(40..=16 * 1024 * 1024).contains(&total_size) {
        return None;
    }
    let blob = unsafe { core::slice::from_raw_parts(dtb_paddr as *const u8, total_size) };
    parse_slice(blob, dtb_paddr)
}

/// Parse a static FDT byte slice (usable both on bare-metal and in host unit tests).
pub fn parse_slice(blob: &'static [u8], dtb_paddr: u64) -> Option<FdtInfo> {
    if blob.len() < 40 || read_be32(blob, 0)? != FDT_MAGIC {
        return None;
    }
    let total_size = read_be32(blob, 4)? as usize;
    if total_size < 40 || total_size > blob.len() {
        return None;
    }
    let off_dt_struct = read_be32(blob, 8)? as usize;
    let off_dt_strings = read_be32(blob, 12)? as usize;
    let off_mem_rsvmap = read_be32(blob, 16)? as usize;
    let size_dt_strings = read_be32(blob, 32)? as usize;
    let size_dt_struct = read_be32(blob, 36)? as usize;

    let dt_struct = blob.get(off_dt_struct..off_dt_struct.checked_add(size_dt_struct)?)?;
    let dt_strings = blob.get(off_dt_strings..off_dt_strings.checked_add(size_dt_strings)?)?;

    let mut info = FdtInfo {
        dtb_paddr,
        total_size,
        cmdline: None,
        stdout_path: None,
        uart: None,
        psci_method: None,
        pcie: None,
        dwmac: None,
        gic: None,
        has_armv8_timer: false,
        rsv_overflow: false,
        memory: [PhysRange::EMPTY; MAX_MEM_RANGES],
        memory_count: 0,
        reserved: [PhysRange::EMPTY; MAX_RESERVED_RANGES],
        reserved_count: 0,
        cpu_mpidrs: [0; MAX_CPUS],
        cpu_count: 0,
    };

    // Parse mem_rsvmap entries (16-byte big-endian (address, size) pairs terminated by (0, 0)).
    if off_mem_rsvmap < total_size {
        let mut rsv_off = off_mem_rsvmap;
        while rsv_off + 16 <= total_size {
            let addr = read_be64(blob, rsv_off)?;
            let size = read_be64(blob, rsv_off + 8)?;
            if addr == 0 && size == 0 {
                break;
            }
            if size > 0 {
                if addr.checked_add(size).is_none() || info.reserved_count >= MAX_RESERVED_RANGES {
                    info.rsv_overflow = true;
                } else {
                    info.reserved[info.reserved_count] = PhysRange { base: addr, size };
                    info.reserved_count += 1;
                }
            }
            rsv_off += 16;
        }
    }

    #[derive(Clone, Copy)]
    struct NodeFrame<'a> {
        name: &'a str,
        addr_cells: u32,
        size_cells: u32,
        status_disabled: bool,
        is_memory: bool,
        is_chosen: bool,
        is_aliases: bool,
        is_psci: bool,
        is_reserved_child: bool,
        is_cpu: bool,
        is_pcie_ecam_generic: bool,
        is_dwmac: bool,
        is_gic: bool,
        is_timer: bool,
        uart_kind: Option<FdtUartKind>,
        reg_shift: Option<u8>,
        reg_io_width: Option<u8>,
        reg_prop: Option<&'a [u8]>,
        reg_names_prop: Option<&'a [u8]>,
        bus_range: Option<(u8, u8)>,
    }

    impl<'a> NodeFrame<'a> {
        const EMPTY: Self = Self {
            name: "",
            addr_cells: 2,
            size_cells: 2,
            status_disabled: false,
            is_memory: false,
            is_chosen: false,
            is_aliases: false,
            is_psci: false,
            is_reserved_child: false,
            is_cpu: false,
            is_pcie_ecam_generic: false,
            is_dwmac: false,
            is_gic: false,
            is_timer: false,
            uart_kind: None,
            reg_shift: None,
            reg_io_width: None,
            reg_prop: None,
            reg_names_prop: None,
            bus_range: None,
        };
    }

    const MAX_UARTS: usize = 16;
    const MAX_ALIASES: usize = 48;
    let mut uarts: [(&str, FdtUartInfo); MAX_UARTS] = [(
        "",
        FdtUartInfo {
            kind: FdtUartKind::Pl011,
            base: 0,
            reg_shift: 0,
            reg_io_width: 4,
        },
    ); MAX_UARTS];
    let mut uart_count = 0usize;
    let mut aliases: [(&str, &str); MAX_ALIASES] = [("", ""); MAX_ALIASES];
    let mut alias_count = 0usize;

    let mut stack = [NodeFrame::EMPTY; MAX_DEPTH];
    let mut depth = 0usize;
    let mut pos = 0usize;

    while pos + 4 <= dt_struct.len() {
        let token = read_be32(dt_struct, pos)?;
        pos += 4;
        match token {
            FDT_NOP => continue,
            FDT_END => break,
            FDT_BEGIN_NODE => {
                let start = pos;
                while pos < dt_struct.len() && dt_struct[pos] != 0 {
                    pos += 1;
                }
                let name = core::str::from_utf8(&dt_struct[start..pos]).unwrap_or("");
                if pos < dt_struct.len() {
                    pos += 1; // skip NUL
                }
                pos = (pos + 3) & !3;

                let (parent_name, parent_is_rsv, parent_is_cpus, parent_disabled) =
                    if depth > 0 && depth <= MAX_DEPTH {
                        let p = stack[depth - 1];
                        (
                            p.name,
                            p.name == "reserved-memory",
                            p.name == "cpus",
                            p.status_disabled,
                        )
                    } else {
                        ("", false, false, false)
                    };

                if depth < MAX_DEPTH {
                    let mut frame = NodeFrame::EMPTY;
                    frame.name = name;
                    frame.status_disabled = parent_disabled;
                    if depth == 1 {
                        frame.is_memory = name == "memory" || name.starts_with("memory@");
                        frame.is_chosen = name == "chosen";
                        frame.is_aliases = name == "aliases";
                        frame.is_psci = name == "psci";
                    }
                    frame.is_reserved_child = parent_is_rsv;
                    frame.is_cpu =
                        parent_is_cpus && (name == "cpu" || name.starts_with("cpu@"));
                    let _ = parent_name;
                    stack[depth] = frame;
                }
                depth += 1;
            }
            FDT_END_NODE => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
                if depth < MAX_DEPTH {
                    let node = stack[depth];
                    if node.status_disabled {
                        continue;
                    }
                    if node.is_timer {
                        info.has_armv8_timer = true;
                    }
                    let (p_addr_cells, p_size_cells) = if depth > 0 {
                        (stack[depth - 1].addr_cells, stack[depth - 1].size_cells)
                    } else {
                        (2, 2)
                    };

                    if let Some(reg) = node.reg_prop {
                        let addr_bytes = p_addr_cells.checked_mul(4).unwrap_or(0) as usize;
                        let stride = p_addr_cells
                            .checked_add(p_size_cells)
                            .and_then(|c| c.checked_mul(4))
                            .unwrap_or(0) as usize;
                        if node.is_memory && stride > 0 {
                            let mut off = 0usize;
                            while off + stride <= reg.len() && info.memory_count < MAX_MEM_RANGES {
                                if let (Some(base), Some(size)) = (
                                    read_cells(reg, off, p_addr_cells),
                                    read_cells(reg, off + addr_bytes, p_size_cells),
                                ) && size > 0
                                    && base.checked_add(size).is_some()
                                {
                                    info.memory[info.memory_count] = PhysRange { base, size };
                                    info.memory_count += 1;
                                }
                                off += stride;
                            }
                        } else if node.is_reserved_child && stride > 0 {
                            let mut off = 0usize;
                            while off + stride <= reg.len() {
                                if let (Some(base), Some(size)) = (
                                    read_cells(reg, off, p_addr_cells),
                                    read_cells(reg, off + addr_bytes, p_size_cells),
                                ) && size > 0
                                {
                                    if base.checked_add(size).is_none()
                                        || info.reserved_count >= MAX_RESERVED_RANGES
                                    {
                                        info.rsv_overflow = true;
                                    } else {
                                        info.reserved[info.reserved_count] =
                                            PhysRange { base, size };
                                        info.reserved_count += 1;
                                    }
                                }
                                off += stride;
                            }
                        } else if node.is_cpu
                            && info.cpu_count < MAX_CPUS
                            && let Some(mpidr) = read_cells(reg, 0, p_addr_cells)
                        {
                            info.cpu_mpidrs[info.cpu_count] = mpidr;
                            info.cpu_count += 1;
                        } else if node.is_pcie_ecam_generic
                            && info.pcie.is_none()
                            && stride > 0
                        {
                            // Strictly accept only `pci-host-ecam-generic`. DesignWare PCIe
                            // (`rockchip,rk3588-pcie`, `snps,dw-pcie`) uses iATU windows, not ECAM.
                            let cfg_idx = node
                                .reg_names_prop
                                .and_then(|rn| find_string_list_index(rn, "config"))
                                .unwrap_or(0);
                            if let Some(off) = cfg_idx.checked_mul(stride)
                                && off.checked_add(stride).is_some_and(|e| e <= reg.len())
                                && let (Some(base), Some(size)) = (
                                    read_cells(reg, off, p_addr_cells),
                                    read_cells(reg, off + addr_bytes, p_size_cells),
                                )
                                && base != 0
                                && size > 0
                                && base.checked_add(size).is_some()
                            {
                                let max_buses = (size >> 20).clamp(1, 256) as u32;
                                let (start_bus, end_bus) = match node.bus_range {
                                    Some((lo, hi)) => {
                                        let max_hi = lo.saturating_add((max_buses - 1) as u8);
                                        (lo, hi.min(max_hi))
                                    }
                                    None => (0, (max_buses - 1) as u8),
                                };
                                info.pcie = Some(FdtPcieInfo {
                                    ecam_base: base,
                                    ecam_size: size,
                                    start_bus,
                                    end_bus,
                                    is_generic_ecam: true,
                                });
                            }
                        } else if node.is_dwmac
                            && info.dwmac.is_none()
                            && stride > 0
                            && reg.len() >= stride
                            && let (Some(base), Some(size)) = (
                                read_cells(reg, 0, p_addr_cells),
                                read_cells(reg, (p_addr_cells * 4) as usize, p_size_cells),
                            )
                            && base != 0
                            && size > 0
                        {
                            info.dwmac = Some(PhysRange { base, size });
                        } else if let Some(kind) = node.uart_kind
                            && uart_count < MAX_UARTS
                            && stride > 0
                            && reg.len() >= stride
                            && let Some(base) = read_cells(reg, 0, p_addr_cells)
                            && base != 0
                        {
                            let default_shift = match kind {
                                FdtUartKind::Pl011 => 0,
                                FdtUartKind::Dw8250 => 2,
                            };
                            uarts[uart_count] = (
                                node.name,
                                FdtUartInfo {
                                    kind,
                                    base,
                                    reg_shift: node.reg_shift.unwrap_or(default_shift),
                                    reg_io_width: node.reg_io_width.unwrap_or(4),
                                },
                            );
                            uart_count += 1;
                        } else if node.is_gic
                            && info.gic.is_none()
                            && stride > 0
                            && reg.len() >= stride * 2
                            && let (Some(d_base), Some(d_size), Some(r_base), Some(r_size)) = (
                                read_cells(reg, 0, p_addr_cells),
                                read_cells(reg, (p_addr_cells * 4) as usize, p_size_cells),
                                read_cells(reg, stride, p_addr_cells),
                                read_cells(reg, stride + (p_addr_cells * 4) as usize, p_size_cells),
                            )
                        {
                            info.gic = Some(FdtGicInfo {
                                gicd_base: d_base,
                                gicd_size: d_size,
                                gicr_base: r_base,
                                gicr_size: r_size,
                            });
                        }
                    }
                }
            }
            FDT_PROP => {
                let len = read_be32(dt_struct, pos)? as usize;
                let nameoff = read_be32(dt_struct, pos + 4)? as usize;
                pos += 8;
                let prop_val = dt_struct.get(pos..pos.checked_add(len)?)?;
                pos = (pos + len + 3) & !3;

                let prop_name = dt_strings
                    .get(nameoff..)
                    .and_then(cstr_from_slice)
                    .unwrap_or("");

                if depth > 0 && depth <= MAX_DEPTH {
                    let cur = &mut stack[depth - 1];
                    match prop_name {
                        "#address-cells" => {
                            if let Some(v) = read_be32(prop_val, 0) {
                                cur.addr_cells = v;
                            }
                        }
                        "#size-cells" => {
                            if let Some(v) = read_be32(prop_val, 0) {
                                cur.size_cells = v;
                            }
                        }
                        "device_type" => {
                            if cstr_from_slice(prop_val) == Some("memory") {
                                cur.is_memory = true;
                            }
                        }
                        "status" => {
                            if let Some(s) = cstr_from_slice(prop_val)
                                && s != "okay"
                                && s != "ok"
                            {
                                cur.status_disabled = true;
                            }
                        }
                        "compatible" => {
                            if string_list_contains(prop_val, "pci-host-ecam-generic") {
                                cur.is_pcie_ecam_generic = true;
                            }
                            if string_list_contains(prop_val, "rockchip,rk3588-gmac")
                                || string_list_contains(prop_val, "snps,dwmac-4.20a")
                            {
                                cur.is_dwmac = true;
                            }
                            if string_list_contains(prop_val, "arm,pl011") {
                                cur.uart_kind = Some(FdtUartKind::Pl011);
                            } else if string_list_contains(prop_val, "snps,dw-apb-uart") {
                                cur.uart_kind = Some(FdtUartKind::Dw8250);
                            }
                            if string_list_contains(prop_val, "arm,gic-v3") {
                                cur.is_gic = true;
                            }
                            if string_list_contains(prop_val, "arm,armv8-timer") {
                                cur.is_timer = true;
                            }
                        }
                        "reg-shift" => {
                            if let Some(v) = read_be32(prop_val, 0)
                                && v <= 4
                            {
                                cur.reg_shift = Some(v as u8);
                            }
                        }
                        "reg-io-width" => {
                            if let Some(v) = read_be32(prop_val, 0)
                                && matches!(v, 1 | 2 | 4)
                            {
                                cur.reg_io_width = Some(v as u8);
                            }
                        }
                        _ if cur.is_aliases && alias_count < MAX_ALIASES => {
                            if let Some(target) = cstr_from_slice(prop_val) {
                                aliases[alias_count] = (prop_name, target);
                                alias_count += 1;
                            }
                        }
                        "reg" => {
                            cur.reg_prop = Some(prop_val);
                        }
                        "reg-names" => {
                            cur.reg_names_prop = Some(prop_val);
                        }
                        "bus-range" => {
                            if let (Some(lo), Some(hi)) =
                                (read_be32(prop_val, 0), read_be32(prop_val, 4))
                                && lo <= 255
                                && hi <= 255
                                && lo <= hi
                            {
                                cur.bus_range = Some((lo as u8, hi as u8));
                            }
                        }
                        "bootargs" if cur.is_chosen => {
                            info.cmdline = cstr_from_slice(prop_val);
                        }
                        "stdout-path" if cur.is_chosen => {
                            info.stdout_path = cstr_from_slice(prop_val);
                        }
                        "method" if cur.is_psci => {
                            match cstr_from_slice(prop_val) {
                                Some("smc") => info.psci_method = Some(PsciMethod::Smc),
                                Some("hvc") => info.psci_method = Some(PsciMethod::Hvc),
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => return None,
        }
    }

    // Match `/chosen/stdout-path` (resolving `/aliases` and stripping `:options`) to a UART node.
    if uart_count > 0 {
        let mut selected = uarts[0].1;
        if let Some(stdout) = info.stdout_path {
            let raw_path = stdout.split(':').next().unwrap_or(stdout);
            let resolved = if raw_path.starts_with('/') {
                raw_path
            } else {
                aliases[..alias_count]
                    .iter()
                    .find_map(|&(k, v)| (k == raw_path).then_some(v))
                    .unwrap_or(raw_path)
            };
            let leaf = resolved.rsplit('/').next().unwrap_or(resolved);
            if let Some(&(_, u)) = uarts[..uart_count].iter().find(|&&(name, _)| name == leaf) {
                selected = u;
            }
        }
        info.uart = Some(selected);
    }

    Some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::vec::Vec;

    fn push_be32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_be_bytes());
    }

    fn push_be64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_be_bytes());
    }

    fn align4(v: &mut Vec<u8>) {
        while !v.len().is_multiple_of(4) {
            v.push(0);
        }
    }

    fn add_str(strings: &mut Vec<u8>, s: &str) -> u32 {
        let off = strings.len() as u32;
        strings.extend_from_slice(s.as_bytes());
        strings.push(0);
        off
    }

    fn begin_node(st: &mut Vec<u8>, name: &str) {
        push_be32(st, FDT_BEGIN_NODE);
        st.extend_from_slice(name.as_bytes());
        st.push(0);
        align4(st);
    }

    fn end_node(st: &mut Vec<u8>) {
        push_be32(st, FDT_END_NODE);
    }

    fn prop(st: &mut Vec<u8>, strings: &mut Vec<u8>, name: &str, val: &[u8]) {
        let nameoff = add_str(strings, name);
        push_be32(st, FDT_PROP);
        push_be32(st, val.len() as u32);
        push_be32(st, nameoff);
        st.extend_from_slice(val);
        align4(st);
    }

    #[test]
    fn parses_virt_like_fdt_and_excludes_reserved_ram() {
        let mut st = Vec::new();
        let mut strings = Vec::new();

        begin_node(&mut st, "");
        prop(&mut st, &mut strings, "#address-cells", &2u32.to_be_bytes());
        prop(&mut st, &mut strings, "#size-cells", &2u32.to_be_bytes());

        begin_node(&mut st, "aliases");
        prop(&mut st, &mut strings, "serial2", b"/serial@feb50000\0");
        end_node(&mut st);

        begin_node(&mut st, "chosen");
        prop(&mut st, &mut strings, "bootargs", b"fault=da\0");
        prop(&mut st, &mut strings, "stdout-path", b"serial2:1500000n8\0");
        end_node(&mut st);

        begin_node(&mut st, "serial@feb50000");
        prop(&mut st, &mut strings, "compatible", b"snps,dw-apb-uart\0");
        let mut uart_reg = Vec::new();
        push_be64(&mut uart_reg, 0xFEB5_0000);
        push_be64(&mut uart_reg, 0x100);
        prop(&mut st, &mut strings, "reg", &uart_reg);
        prop(&mut st, &mut strings, "reg-shift", &2u32.to_be_bytes());
        prop(&mut st, &mut strings, "reg-io-width", &4u32.to_be_bytes());
        end_node(&mut st);

        begin_node(&mut st, "ethernet@fe1b0000");
        prop(
            &mut st,
            &mut strings,
            "compatible",
            b"rockchip,rk3588-gmac\0snps,dwmac-4.20a\0",
        );
        let mut gmac_reg = Vec::new();
        push_be64(&mut gmac_reg, 0xFE1B_0000);
        push_be64(&mut gmac_reg, 0x10000);
        prop(&mut st, &mut strings, "reg", &gmac_reg);
        end_node(&mut st);

        begin_node(&mut st, "psci");
        prop(&mut st, &mut strings, "method", b"smc\0");
        end_node(&mut st);

        begin_node(&mut st, "memory@40000000");
        let mut mem_reg = Vec::new();
        push_be64(&mut mem_reg, 0x4000_0000);
        push_be64(&mut mem_reg, 0x2000_0000); // 512 MiB
        prop(&mut st, &mut strings, "reg", &mem_reg);
        end_node(&mut st);

        begin_node(&mut st, "pcie@10000000");
        prop(&mut st, &mut strings, "compatible", b"pci-host-ecam-generic\0");
        let mut pcie_reg = Vec::new();
        push_be64(&mut pcie_reg, 0x40_1000_0000);
        push_be64(&mut pcie_reg, 0x1000_0000);
        prop(&mut st, &mut strings, "reg", &pcie_reg);
        let mut br = Vec::new();
        push_be32(&mut br, 0);
        push_be32(&mut br, 255);
        prop(&mut st, &mut strings, "bus-range", &br);
        end_node(&mut st);

        begin_node(&mut st, "timer");
        prop(&mut st, &mut strings, "compatible", b"arm,armv8-timer\0");
        end_node(&mut st);

        end_node(&mut st);
        push_be32(&mut st, FDT_END);

        let off_rsv = 40u32;
        let mut rsv = Vec::new();
        push_be64(&mut rsv, 0x5F00_0000);
        push_be64(&mut rsv, 0x0100_0000); // 16 MiB reserved at top
        push_be64(&mut rsv, 0);
        push_be64(&mut rsv, 0);

        let off_struct = off_rsv as usize + rsv.len();
        let off_strings = off_struct + st.len();
        let total = off_strings + strings.len();

        let mut blob = Vec::with_capacity(total);
        push_be32(&mut blob, FDT_MAGIC);
        push_be32(&mut blob, total as u32);
        push_be32(&mut blob, off_struct as u32);
        push_be32(&mut blob, off_strings as u32);
        push_be32(&mut blob, off_rsv);
        push_be32(&mut blob, 17);
        push_be32(&mut blob, 16);
        push_be32(&mut blob, 0);
        push_be32(&mut blob, strings.len() as u32);
        push_be32(&mut blob, st.len() as u32);
        blob.extend_from_slice(&rsv);
        blob.extend_from_slice(&st);
        blob.extend_from_slice(&strings);

        let leaked: &'static [u8] = alloc::boxed::Box::leak(blob.into_boxed_slice());
        let info = parse_slice(leaked, 0x4000_0000).expect("valid synthetic FDT");
        assert_eq!(info.cmdline, Some("fault=da"));
        assert_eq!(info.stdout_path, Some("serial2:1500000n8"));
        assert_eq!(
            info.uart,
            Some(FdtUartInfo {
                kind: FdtUartKind::Dw8250,
                base: 0xFEB5_0000,
                reg_shift: 2,
                reg_io_width: 4,
            })
        );
        assert_eq!(
            info.dwmac,
            Some(PhysRange {
                base: 0xFE1B_0000,
                size: 0x10000,
            })
        );
        assert_eq!(info.psci_method, Some(PsciMethod::Smc));
        assert!(info.has_armv8_timer);
        assert_eq!(
            info.pcie,
            Some(FdtPcieInfo {
                ecam_base: 0x40_1000_0000,
                ecam_size: 0x1000_0000,
                start_bus: 0,
                end_bus: 255,
                is_generic_ecam: true,
            })
        );
        let (base, len) = info.select_largest_ram_window(0x4100_0000, &[]);
        assert_eq!(base, 0x4100_0000);
        assert_eq!(len, 0x5F00_0000 - 0x4100_0000);
    }

    fn build_fdt_blob(st: &[u8], strings: &[u8]) -> &'static [u8] {
        let off_rsv = 40u32;
        let mut rsv = Vec::new();
        push_be64(&mut rsv, 0);
        push_be64(&mut rsv, 0);

        let off_struct = off_rsv as usize + rsv.len();
        let off_strings = off_struct + st.len();
        let total = off_strings + strings.len();

        let mut blob = Vec::with_capacity(total);
        push_be32(&mut blob, FDT_MAGIC);
        push_be32(&mut blob, total as u32);
        push_be32(&mut blob, off_struct as u32);
        push_be32(&mut blob, off_strings as u32);
        push_be32(&mut blob, off_rsv);
        push_be32(&mut blob, 17);
        push_be32(&mut blob, 16);
        push_be32(&mut blob, 0);
        push_be32(&mut blob, strings.len() as u32);
        push_be32(&mut blob, st.len() as u32);
        blob.extend_from_slice(&rsv);
        blob.extend_from_slice(st);
        blob.extend_from_slice(strings);
        alloc::boxed::Box::leak(blob.into_boxed_slice())
    }

    #[test]
    fn rk3588_many_aliases_uarts_disabled_status_and_dw_pcie_dbi_rejection() {
        use alloc::format;

        let mut st = Vec::new();
        let mut strings = Vec::new();

        begin_node(&mut st, "");
        prop(&mut st, &mut strings, "#address-cells", &2u32.to_be_bytes());
        prop(&mut st, &mut strings, "#size-cells", &2u32.to_be_bytes());

        // 24 aliases where `serial2` sits past the old 8-alias cap.
        begin_node(&mut st, "aliases");
        for i in 0..20usize {
            let k = format!("i2c{i}");
            let v = format!("/i2c@{:x}\0", 0xfec0_0000u64 + (i as u64) * 0x1000);
            prop(&mut st, &mut strings, &k, v.as_bytes());
        }
        prop(&mut st, &mut strings, "serial0", b"/serial@fd890000\0");
        prop(&mut st, &mut strings, "serial1", b"/serial@feb40000\0");
        prop(&mut st, &mut strings, "serial2", b"/serial@feb50000\0");
        prop(&mut st, &mut strings, "ethernet0", b"/ethernet@fe1c0000\0");
        end_node(&mut st);

        begin_node(&mut st, "chosen");
        prop(&mut st, &mut strings, "stdout-path", b"serial2:1500000n8\0");
        end_node(&mut st);

        // 12 UART nodes: first 10 enabled (past old 8-UART cap), 11th is serial2 (`0xfeb50000`),
        // plus one disabled UART that must be skipped.
        for i in 0..10usize {
            let addr = 0xfea0_0000u64 + (i as u64) * 0x10000;
            let name = format!("serial@{addr:x}");
            begin_node(&mut st, &name);
            prop(&mut st, &mut strings, "compatible", b"snps,dw-apb-uart\0");
            prop(&mut st, &mut strings, "status", b"okay\0");
            let mut reg = Vec::new();
            push_be64(&mut reg, addr);
            push_be64(&mut reg, 0x100);
            prop(&mut st, &mut strings, "reg", &reg);
            end_node(&mut st);
        }
        begin_node(&mut st, "serial@feb40000");
        prop(&mut st, &mut strings, "compatible", b"snps,dw-apb-uart\0");
        prop(&mut st, &mut strings, "status", b"disabled\0");
        let mut reg_dis = Vec::new();
        push_be64(&mut reg_dis, 0xFEB4_0000);
        push_be64(&mut reg_dis, 0x100);
        prop(&mut st, &mut strings, "reg", &reg_dis);
        end_node(&mut st);

        begin_node(&mut st, "serial@feb50000");
        prop(&mut st, &mut strings, "compatible", b"snps,dw-apb-uart\0");
        prop(&mut st, &mut strings, "status", b"ok\0");
        let mut reg_s2 = Vec::new();
        push_be64(&mut reg_s2, 0xFEB5_0000);
        push_be64(&mut reg_s2, 0x100);
        prop(&mut st, &mut strings, "reg", &reg_s2);
        end_node(&mut st);

        // Disabled GMAC0 (must be skipped) followed by enabled GMAC1.
        begin_node(&mut st, "ethernet@fe1b0000");
        prop(&mut st, &mut strings, "compatible", b"rockchip,rk3588-gmac\0");
        prop(&mut st, &mut strings, "status", b"disabled\0");
        let mut g0 = Vec::new();
        push_be64(&mut g0, 0xFE1B_0000);
        push_be64(&mut g0, 0x10000);
        prop(&mut st, &mut strings, "reg", &g0);
        end_node(&mut st);

        begin_node(&mut st, "ethernet@fe1c0000");
        prop(&mut st, &mut strings, "compatible", b"rockchip,rk3588-gmac\0");
        prop(&mut st, &mut strings, "status", b"okay\0");
        let mut g1 = Vec::new();
        push_be64(&mut g1, 0xFE1C_0000);
        push_be64(&mut g1, 0x10000);
        prop(&mut st, &mut strings, "reg", &g1);
        end_node(&mut st);

        // RK3588 DesignWare PCIe with reg[0] = 0xfe150000 (DBI, NOT ECAM) and no "config" reg-name.
        begin_node(&mut st, "pcie@fe150000");
        prop(
            &mut st,
            &mut strings,
            "compatible",
            b"rockchip,rk3588-pcie\0snps,dw-pcie\0",
        );
        prop(&mut st, &mut strings, "status", b"okay\0");
        prop(&mut st, &mut strings, "reg-names", b"pcie-dbi\0pcie-apb\0");
        let mut dw_reg = Vec::new();
        push_be64(&mut dw_reg, 0xFE15_0000);
        push_be64(&mut dw_reg, 0x10000);
        push_be64(&mut dw_reg, 0xFE16_0000);
        push_be64(&mut dw_reg, 0x10000);
        prop(&mut st, &mut strings, "reg", &dw_reg);
        end_node(&mut st);

        end_node(&mut st);
        push_be32(&mut st, FDT_END);

        let blob = build_fdt_blob(&st, &strings);
        let info = parse_slice(blob, 0x1000_0000).expect("valid RK3588 FDT");
        assert_eq!(
            info.uart,
            Some(FdtUartInfo {
                kind: FdtUartKind::Dw8250,
                base: 0xFEB5_0000,
                reg_shift: 2,
                reg_io_width: 4,
            })
        );
        assert_eq!(
            info.dwmac,
            Some(PhysRange {
                base: 0xFE1C_0000,
                size: 0x10000,
            })
        );
        assert_eq!(info.pcie, None);
    }

    #[test]
    fn dw_pcie_is_rejected_even_with_config_reg_name() {
        let mut st = Vec::new();
        let mut strings = Vec::new();

        begin_node(&mut st, "");
        prop(&mut st, &mut strings, "#address-cells", &2u32.to_be_bytes());
        prop(&mut st, &mut strings, "#size-cells", &2u32.to_be_bytes());

        // RK3588 DesignWare PCIe has a 1 MiB iATU "config" window (NOT ECAM) -> must be rejected.
        begin_node(&mut st, "pcie@fe150000");
        prop(
            &mut st,
            &mut strings,
            "compatible",
            b"rockchip,rk3588-pcie\0snps,dw-pcie\0",
        );
        prop(&mut st, &mut strings, "reg-names", b"dbi\0apb\0config\0");
        let mut reg = Vec::new();
        push_be64(&mut reg, 0xFE15_0000);
        push_be64(&mut reg, 0x10000);
        push_be64(&mut reg, 0xFE16_0000);
        push_be64(&mut reg, 0x10000);
        push_be64(&mut reg, 0xF300_0000);
        push_be64(&mut reg, 0x0010_0000);
        prop(&mut st, &mut strings, "reg", &reg);
        let mut br = Vec::new();
        push_be32(&mut br, 0x30);
        push_be32(&mut br, 0x3F);
        prop(&mut st, &mut strings, "bus-range", &br);
        end_node(&mut st);

        end_node(&mut st);
        push_be32(&mut st, FDT_END);

        let blob = build_fdt_blob(&st, &strings);
        let info = parse_slice(blob, 0x1000_0000).expect("valid FDT");
        assert_eq!(info.pcie, None);
    }

    #[test]
    fn rsv_overflow_fails_closed_and_dma32_window_prefers_below_4gib() {
        use alloc::format;

        // 1. Over 32 reservations => rsv_overflow = true => select_largest_ram_window returns (0, 0).
        let mut st = Vec::new();
        let mut strings = Vec::new();
        begin_node(&mut st, "");
        prop(&mut st, &mut strings, "#address-cells", &2u32.to_be_bytes());
        prop(&mut st, &mut strings, "#size-cells", &2u32.to_be_bytes());
        begin_node(&mut st, "memory@0");
        let mut mem = Vec::new();
        push_be64(&mut mem, 0x0000_0000);
        push_be64(&mut mem, 0xF000_0000);
        push_be64(&mut mem, 0x1_0000_0000);
        push_be64(&mut mem, 0x3_0000_0000); // 12 GiB above 4 GiB
        prop(&mut st, &mut strings, "reg", &mem);
        end_node(&mut st);
        begin_node(&mut st, "reserved-memory");
        prop(&mut st, &mut strings, "#address-cells", &2u32.to_be_bytes());
        prop(&mut st, &mut strings, "#size-cells", &2u32.to_be_bytes());
        for i in 0..33usize {
            let name = format!("rsv@{:x}", 0x0100_0000u64 + (i as u64) * 0x10000);
            begin_node(&mut st, &name);
            let mut r = Vec::new();
            push_be64(&mut r, 0x0100_0000u64 + (i as u64) * 0x10000);
            push_be64(&mut r, 0x10000);
            prop(&mut st, &mut strings, "reg", &r);
            end_node(&mut st);
        }
        end_node(&mut st);
        end_node(&mut st);
        push_be32(&mut st, FDT_END);

        let info_ovf = parse_slice(build_fdt_blob(&st, &strings), 0x0020_0000).expect("valid FDT");
        assert!(info_ovf.rsv_overflow);
        assert_eq!(info_ovf.select_largest_ram_window(0x0100_0000, &[]), (0, 0));

        // 2. Non-overflowing RK3588-style 16 GiB map: full window is >4 GiB, while
        //    `select_largest_ram_window_below(..., 0x1_0000_0000, &[])` returns strictly <4 GiB.
        let mut st2 = Vec::new();
        let mut strings2 = Vec::new();
        begin_node(&mut st2, "");
        prop(&mut st2, &mut strings2, "#address-cells", &2u32.to_be_bytes());
        prop(&mut st2, &mut strings2, "#size-cells", &2u32.to_be_bytes());
        begin_node(&mut st2, "memory@0");
        prop(&mut st2, &mut strings2, "reg", &mem);
        end_node(&mut st2);
        end_node(&mut st2);
        push_be32(&mut st2, FDT_END);

        let info_rk = parse_slice(build_fdt_blob(&st2, &strings2), 0x0020_0000).expect("valid FDT");
        assert!(!info_rk.rsv_overflow);
        let (full_base, _) = info_rk.select_largest_ram_window(0x0100_0000, &[]);
        assert_eq!(full_base, 0x1_0000_0000);
        let (dma32_base, dma32_len) =
            info_rk.select_largest_ram_window_below(0x0100_0000, 0x1_0000_0000, &[]);
        assert_eq!(dma32_base, 0x0100_0000);
        assert_eq!(dma32_len, 0xF000_0000 - 0x0100_0000);
        assert!(dma32_base + dma32_len <= 0x1_0000_0000);
    }
}
