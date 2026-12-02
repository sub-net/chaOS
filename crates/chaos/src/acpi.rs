//! ACPI RSDP -> XSDT/RSDT -> MCFG parser to locate the PCIe ECAM window.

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
struct SdtHeader {
    signature: [u8; 4],
    length: u32,
    revision: u8,
    checksum: u8,
    oem_id: [u8; 6],
    oem_table_id: [u8; 8],
    oem_revision: u32,
    creator_id: u32,
    creator_revision: u32,
}

#[repr(C, packed)]
struct McfgEntry {
    base_address: u64,
    segment_group: u16,
    start_bus: u8,
    end_bus: u8,
    reserved: u32,
}

/// Locate the first PCIe ECAM segment from UEFI's ACPI MCFG table.
///
/// Must be called before `ExitBootServices()`.
pub unsafe fn find_mcfg(system_table: *const efi::SystemTable) -> Option<McfgWindow> {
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

    let rsdp = unsafe { core::ptr::read_unaligned(rsdp_ptr) };
    if &rsdp.signature != b"RSD PTR " {
        return None;
    }

    let mcfg_addr = if rsdp.revision >= 2 && rsdp.xsdt_address != 0 {
        unsafe { find_table_xsdt(rsdp.xsdt_address as usize, *b"MCFG") }
    } else if rsdp.rsdt_address != 0 {
        unsafe { find_table_rsdt(rsdp.rsdt_address as usize, *b"MCFG") }
    } else {
        None
    }?;

    let hdr = unsafe { core::ptr::read_unaligned(mcfg_addr as *const SdtHeader) };
    let total_len = hdr.length as usize;
    if total_len < 44 + core::mem::size_of::<McfgEntry>() {
        return None;
    }

    let entry = unsafe { core::ptr::read_unaligned((mcfg_addr + 44) as *const McfgEntry) };
    Some(McfgWindow {
        base: entry.base_address,
        start_bus: entry.start_bus,
        end_bus: entry.end_bus,
    })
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
