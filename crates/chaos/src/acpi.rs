//! ACPI RSDP -> XSDT/RSDT table discovery and MCFG parser.

use r_efi::efi;

const ACPI_20_TABLE_GUID: efi::Guid = efi::Guid::from_fields(
    0x8868_e871,
    0xe4f1,
    0x11d3,
    0xbc,
    0x22,
    &[0x00, 0x80, 0xc7, 0x3c, 0x88, 0x81],
);

const ACPI_10_TABLE_GUID: efi::Guid = efi::Guid::from_fields(
    0xeb9d_2d30,
    0x2d88,
    0x11d3,
    0x9a,
    0x16,
    &[0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d],
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McfgWindow {
    pub base: u64,
    pub start_bus: u8,
    pub end_bus: u8,
}

#[repr(C, packed)]
struct Rsdp {
    signature: [u8; 8],
    checksum: u8,
    oem_id: [u8; 6],
    revision: u8,
    rsdt_address: u32,
    length: u32,
    xsdt_address: u64,
    extended_checksum: u8,
    reserved: [u8; 3],
}

#[repr(C, packed)]
pub(crate) struct SdtHeader {
    pub signature: [u8; 4],
    pub length: u32,
    pub revision: u8,
    pub checksum: u8,
    pub oem_id: [u8; 6],
    pub oem_table_id: [u8; 8],
    pub oem_revision: u32,
    pub creator_id: u32,
    pub creator_revision: u32,
}

#[repr(C, packed)]
struct McfgEntry {
    base_address: u64,
    segment_group: u16,
    start_bus: u8,
    end_bus: u8,
    reserved: u32,
}

/// Handle to ACPI root descriptor tables (XSDT/RSDT) discovered from UEFI.
#[derive(Debug, Clone, Copy)]
pub struct AcpiTables {
    xsdt_addr: Option<usize>,
    rsdt_addr: Option<usize>,
}

impl AcpiTables {
    /// Locate the ACPI RSDP in the UEFI Configuration Table.
    ///
    /// Must be called before `ExitBootServices()`.
    ///
    /// # Safety
    /// `system_table` must point to a valid UEFI `SystemTable` with readable configuration tables.
    pub unsafe fn from_system_table(system_table: *const efi::SystemTable) -> Option<Self> {
        let st = unsafe { &*system_table };
        if st.configuration_table.is_null() {
            return None;
        }

        let entries = unsafe {
            core::slice::from_raw_parts(st.configuration_table, st.number_of_table_entries)
        };

        let mut rsdp_ptr: *const Rsdp = core::ptr::null();
        for entry in entries {
            if entry.vendor_guid == ACPI_20_TABLE_GUID {
                rsdp_ptr = entry.vendor_table as *const Rsdp;
                break;
            }
            if entry.vendor_guid == ACPI_10_TABLE_GUID && rsdp_ptr.is_null() {
                rsdp_ptr = entry.vendor_table as *const Rsdp;
            }
        }
        if rsdp_ptr.is_null() {
            return None;
        }

        unsafe { Self::from_rsdp_addr(rsdp_ptr as usize) }
    }

    /// Construct [`AcpiTables`] directly from a physical RSDP address (e.g. PVH `hvm_start_info.rsdp_paddr`).
    ///
    /// # Safety
    /// `rsdp_addr` must point to a readable identity-mapped ACPI RSDP structure.
    pub unsafe fn from_rsdp_addr(rsdp_addr: usize) -> Option<Self> {
        if rsdp_addr == 0 {
            return None;
        }
        let rsdp = unsafe { core::ptr::read_unaligned(rsdp_addr as *const Rsdp) };
        if &rsdp.signature != b"RSD PTR " {
            return None;
        }

        let xsdt_addr = if rsdp.revision >= 2 && rsdp.xsdt_address != 0 {
            Some(rsdp.xsdt_address as usize)
        } else {
            None
        };
        let rsdt_addr = if rsdp.rsdt_address != 0 {
            Some(rsdp.rsdt_address as usize)
        } else {
            None
        };

        if xsdt_addr.is_none() && rsdt_addr.is_none() {
            return None;
        }

        Some(Self {
            xsdt_addr,
            rsdt_addr,
        })
    }

    /// Locate a raw ACPI SDT table by its 4-byte ASCII signature (e.g. `*b"MCFG"`, `*b"NFIT"`, `*b"APIC"`).
    ///
    /// # Safety
    /// The ACPI XSDT/RSDT and target SDT tables must remain identity-mapped and readable for `'static`.
    pub unsafe fn find_table(&self, sig: [u8; 4]) -> Option<&'static [u8]> {
        let addr = self
            .xsdt_addr
            .and_then(|a| unsafe { find_table_xsdt(a, sig) })
            .or_else(|| {
                self.rsdt_addr
                    .and_then(|a| unsafe { find_table_rsdt(a, sig) })
            })?;

        let hdr = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
        let len = hdr.length as usize;
        if len < core::mem::size_of::<SdtHeader>() {
            return None;
        }

        Some(unsafe { core::slice::from_raw_parts(addr as *const u8, len) })
    }
}

/// Parse the first PCIe ECAM window from raw ACPI `MCFG` table bytes.
pub fn parse_mcfg(table: &[u8]) -> Option<McfgWindow> {
    if table.len() < 44 + core::mem::size_of::<McfgEntry>() || &table[..4] != b"MCFG" {
        return None;
    }
    let entry = unsafe { core::ptr::read_unaligned(table.as_ptr().add(44) as *const McfgEntry) };
    Some(McfgWindow {
        base: entry.base_address,
        start_bus: entry.start_bus,
        end_bus: entry.end_bus,
    })
}

/// Locate the first PCIe ECAM segment from UEFI's ACPI MCFG table.
///
/// Must be called before `ExitBootServices()`.
///
/// # Safety
/// `system_table` must point to a valid UEFI `SystemTable` whose ACPI tables are readable.
pub unsafe fn find_mcfg(system_table: *const efi::SystemTable) -> Option<McfgWindow> {
    let tables = unsafe { AcpiTables::from_system_table(system_table) }?;
    let raw = unsafe { tables.find_table(*b"MCFG") }?;
    parse_mcfg(raw)
}

unsafe fn find_table_xsdt(xsdt_addr: usize, sig: [u8; 4]) -> Option<usize> {
    let hdr = unsafe { core::ptr::read_unaligned(xsdt_addr as *const SdtHeader) };
    if &hdr.signature != b"XSDT" || (hdr.length as usize) < core::mem::size_of::<SdtHeader>() {
        return None;
    }
    let count = (hdr.length as usize - core::mem::size_of::<SdtHeader>()) / 8;
    let list_base = xsdt_addr + core::mem::size_of::<SdtHeader>();
    for i in 0..count {
        let addr = unsafe { core::ptr::read_unaligned((list_base + i * 8) as *const u64) } as usize;
        if addr == 0 {
            continue;
        }
        let t_hdr = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
        if t_hdr.signature == sig {
            return Some(addr);
        }
    }
    None
}

unsafe fn find_table_rsdt(rsdt_addr: usize, sig: [u8; 4]) -> Option<usize> {
    let hdr = unsafe { core::ptr::read_unaligned(rsdt_addr as *const SdtHeader) };
    if &hdr.signature != b"RSDT" || (hdr.length as usize) < core::mem::size_of::<SdtHeader>() {
        return None;
    }
    let count = (hdr.length as usize - core::mem::size_of::<SdtHeader>()) / 4;
    let list_base = rsdt_addr + core::mem::size_of::<SdtHeader>();
    for i in 0..count {
        let addr = unsafe { core::ptr::read_unaligned((list_base + i * 4) as *const u32) } as usize;
        if addr == 0 {
            continue;
        }
        let t_hdr = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
        if t_hdr.signature == sig {
            return Some(addr);
        }
    }
    None
}
