//! ACPI RSDP -> XSDT/RSDT table discovery and MCFG parser.

use core::mem::size_of;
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

const RSDP_V1_LEN: usize = 20;
const RSDP_V2_MIN_LEN: usize = 36;
const RSDP_MAX_LEN: usize = 4096;
const MAX_SDT_LEN: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McfgWindow {
    pub base: u64,
    pub start_bus: u8,
    pub end_bus: u8,
}

#[repr(C, packed)]
#[allow(dead_code)]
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
#[allow(dead_code)]
struct McfgEntry {
    base_address: u64,
    segment_group: u16,
    start_bus: u8,
    end_bus: u8,
    reserved: u32,
}

fn acpi_checksum_ok(bytes: &[u8]) -> bool {
    bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) == 0
}

/// Handle to ACPI root descriptor tables (XSDT/RSDT) discovered from UEFI or PVH.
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
        if system_table.is_null() {
            return None;
        }
        let st = unsafe { &*system_table };
        if st.configuration_table.is_null() {
            return None;
        }

        let entries = unsafe {
            core::slice::from_raw_parts(st.configuration_table, st.number_of_table_entries)
        };

        let mut rsdp_ptr: *const u8 = core::ptr::null();
        for entry in entries {
            if entry.vendor_guid == ACPI_20_TABLE_GUID {
                rsdp_ptr = entry.vendor_table as *const u8;
                break;
            }
            if entry.vendor_guid == ACPI_10_TABLE_GUID && rsdp_ptr.is_null() {
                rsdp_ptr = entry.vendor_table as *const u8;
            }
        }
        if rsdp_ptr.is_null() {
            return None;
        }

        unsafe { Self::from_rsdp_addr(rsdp_ptr as usize) }
    }

    /// Construct [`AcpiTables`] directly from a physical RSDP address (e.g. PVH `hvm_start_info.rsdp_paddr`).
    ///
    /// Reads and checksum-verifies the 20-byte ACPI 1.0 header first before accessing
    /// ACPI 2.0+ extended fields (`revision >= 2`).
    ///
    /// # Safety
    /// `rsdp_addr` must point to a readable identity-mapped ACPI RSDP structure.
    pub unsafe fn from_rsdp_addr(rsdp_addr: usize) -> Option<Self> {
        if rsdp_addr == 0 || rsdp_addr.checked_add(RSDP_V1_LEN).is_none() {
            return None;
        }
        let v1 = unsafe { core::slice::from_raw_parts(rsdp_addr as *const u8, RSDP_V1_LEN) };
        if &v1[..8] != b"RSD PTR " || !acpi_checksum_ok(v1) {
            return None;
        }

        let revision = v1[15];
        let rsdt_raw = u32::from_le_bytes(v1[16..20].try_into().unwrap());
        let rsdt_addr = if rsdt_raw != 0 {
            Some(rsdt_raw as usize)
        } else {
            None
        };

        let xsdt_addr = if revision >= 2 {
            rsdp_addr.checked_add(RSDP_V2_MIN_LEN)?;
            let v2 =
                unsafe { core::slice::from_raw_parts(rsdp_addr as *const u8, RSDP_V2_MIN_LEN) };
            let ext_len = u32::from_le_bytes(v2[20..24].try_into().unwrap()) as usize;
            if !(RSDP_V2_MIN_LEN..=RSDP_MAX_LEN).contains(&ext_len) {
                return None;
            }
            rsdp_addr.checked_add(ext_len)?;
            let ext = unsafe { core::slice::from_raw_parts(rsdp_addr as *const u8, ext_len) };
            if !acpi_checksum_ok(ext) {
                return None;
            }
            let xsdt_raw = u64::from_le_bytes(v2[24..32].try_into().unwrap());
            if xsdt_raw != 0 {
                usize::try_from(xsdt_raw).ok()
            } else {
                None
            }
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

    /// Locate and checksum-validate a raw ACPI SDT table by its 4-byte ASCII signature
    /// (e.g. `*b"MCFG"`, `*b"NFIT"`, `*b"APIC"`, `*b"FACP"`).
    ///
    /// # Safety
    /// The ACPI XSDT/RSDT and target SDT tables must remain identity-mapped and readable for `'static`.
    pub unsafe fn find_table(&self, sig: [u8; 4]) -> Option<&'static [u8]> {
        self.xsdt_addr
            .and_then(|a| unsafe { find_table_in_sdt(a, *b"XSDT", 8, sig) })
            .or_else(|| {
                self.rsdt_addr
                    .and_then(|a| unsafe { find_table_in_sdt(a, *b"RSDT", 4, sig) })
            })
    }
}

/// Validate an ACPI System Description Table header, length bounds, and 8-bit checksum.
unsafe fn validate_sdt(addr: usize, expected_sig: [u8; 4]) -> Option<&'static [u8]> {
    if addr == 0 || addr.checked_add(size_of::<SdtHeader>()).is_none() {
        return None;
    }
    let hdr = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
    if hdr.signature != expected_sig {
        return None;
    }
    let len = hdr.length as usize;
    if len < size_of::<SdtHeader>() || len > MAX_SDT_LEN {
        return None;
    }
    addr.checked_add(len)?;
    let bytes = unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
    if !acpi_checksum_ok(bytes) {
        return None;
    }
    Some(bytes)
}

unsafe fn find_table_in_sdt(
    root_addr: usize,
    root_sig: [u8; 4],
    entry_size: usize,
    sig: [u8; 4],
) -> Option<&'static [u8]> {
    let root = unsafe { validate_sdt(root_addr, root_sig) }?;
    let payload = &root[size_of::<SdtHeader>()..];
    for chunk in payload.chunks_exact(entry_size) {
        let entry_addr = match entry_size {
            8 => {
                let raw = u64::from_le_bytes(chunk.try_into().unwrap());
                match usize::try_from(raw) {
                    Ok(a) => a,
                    Err(_) => continue,
                }
            }
            4 => u32::from_le_bytes(chunk.try_into().unwrap()) as usize,
            _ => return None,
        };
        if let Some(table) = unsafe { validate_sdt(entry_addr, sig) } {
            return Some(table);
        }
    }
    None
}

/// Parse the first PCIe ECAM window from raw ACPI `MCFG` table bytes.
pub fn parse_mcfg(table: &[u8]) -> Option<McfgWindow> {
    let min_len = 44 + size_of::<McfgEntry>();
    if table.len() < min_len || &table[..4] != b"MCFG" {
        return None;
    }
    let sdt_len = u32::from_le_bytes(table[4..8].try_into().unwrap()) as usize;
    if sdt_len < min_len || sdt_len > table.len() {
        return None;
    }
    let entry = unsafe { core::ptr::read_unaligned(table.as_ptr().add(44) as *const McfgEntry) };
    if entry.base_address == 0 || entry.start_bus > entry.end_bus {
        return None;
    }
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
