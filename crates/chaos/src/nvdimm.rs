//! ACPI NFIT (NVDIMM Firmware Interface Table) aperture discovery (`feature = "nvdimm"`).
//!
//! Parses ACPI `NFIT` System Physical Address (SPA) range structures so Ring-0
//! modules can access persistent memory (or QEMU file-backed NVDIMM apertures)
//! directly with zero copies.

use crate::acpi::AcpiTables;

/// Maximum number of NFIT SPA range apertures tracked in [`NvdimmInventory`].
pub const MAX_NVDIMM_REGIONS: usize = 16;

/// ACPI NFIT header size: 36-byte SDT header + 4-byte reserved field.
const NFIT_HEADER_SIZE: usize = 40;
const NFIT_TYPE_SPA_RANGE: u16 = 0;
const NFIT_TYPE_REGION_MAPPING: u16 = 1;
const NFIT_SPA_MIN_LEN: usize = 56;
const NFIT_REGION_MAP_MIN_LEN: usize = 48;

/// Byte Addressable Persistent Memory (PM) Region GUID:
/// `66F0D379-B4F3-4074-AC43-0D3318B78CDB`
const GUID_PERSISTENT_MEMORY: [u8; 16] = [
    0x79, 0xD3, 0xF0, 0x66, 0xF3, 0xB4, 0x74, 0x40, 0xAC, 0x43, 0x0D, 0x33, 0x18, 0xB7, 0x8C, 0xDB,
];

/// Volatile Memory Region GUID:
/// `7305944F-FDDA-44E3-B16C-3F22D252E5D0`
const GUID_VOLATILE_MEMORY: [u8; 16] = [
    0x4F, 0x94, 0x05, 0x73, 0xDA, 0xFD, 0xE3, 0x44, 0xB1, 0x6C, 0x3F, 0x22, 0xD2, 0x52, 0xE5, 0xD0,
];

/// NVDIMM Control Region GUID:
/// `92F701F6-13B4-405D-910B-299367E8234C`
const GUID_CONTROL_REGION: [u8; 16] = [
    0xF6, 0x01, 0xF7, 0x92, 0xB4, 0x13, 0x5D, 0x40, 0x91, 0x0B, 0x29, 0x93, 0x67, 0xE8, 0x23, 0x4C,
];

/// NVDIMM Block Data Window Region GUID:
/// `91AF0530-5D86-470E-A6B0-0A2DB9408249`
const GUID_BLOCK_DATA_WINDOW: [u8; 16] = [
    0x30, 0x05, 0xAF, 0x91, 0x86, 0x5D, 0x0E, 0x47, 0xA6, 0xB0, 0x0A, 0x2D, 0xB9, 0x40, 0x82, 0x49,
];

/// Classification of an ACPI NFIT SPA Range structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaRangeKind {
    PersistentMemory,
    VolatileMemory,
    ControlRegion,
    BlockDataWindow,
    Other([u8; 16]),
}

impl SpaRangeKind {
    pub fn from_guid(guid: [u8; 16]) -> Self {
        match guid {
            GUID_PERSISTENT_MEMORY => Self::PersistentMemory,
            GUID_VOLATILE_MEMORY => Self::VolatileMemory,
            GUID_CONTROL_REGION => Self::ControlRegion,
            GUID_BLOCK_DATA_WINDOW => Self::BlockDataWindow,
            other => Self::Other(other),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::PersistentMemory => "PMEM",
            Self::VolatileMemory => "VOLATILE",
            Self::ControlRegion => "CTRL",
            Self::BlockDataWindow => "BDW",
            Self::Other(_) => "OTHER",
        }
    }
}

/// One ACPI NFIT System Physical Address (SPA) aperture.
///
/// `base` and `length` are kept private so safe code cannot mutate them after
/// `mapped` has been established by boot-time page-table verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvdimmRegion {
    pub spa_index: u16,
    pub kind: SpaRangeKind,
    base: u64,
    length: u64,
    pub proximity_domain: Option<u32>,
    pub memory_attributes: u64,
    mapped: bool,
}

impl NvdimmRegion {
    const EMPTY: Self = Self {
        spa_index: 0,
        kind: SpaRangeKind::Other([0; 16]),
        base: 0,
        length: 0,
        proximity_domain: None,
        memory_attributes: 0,
        mapped: false,
    };

    #[inline]
    pub const fn base(&self) -> u64 {
        self.base
    }

    #[inline]
    pub const fn length(&self) -> u64 {
        self.length
    }

    pub fn is_persistent(&self) -> bool {
        self.kind == SpaRangeKind::PersistentMemory
    }

    pub fn is_mapped(&self) -> bool {
        self.mapped
    }

    /// Return a safe zero-copy read-only view of this NVDIMM aperture once mapped at boot.
    #[inline]
    pub fn aperture(&self) -> Option<&'static [u8]> {
        if self.mapped
            && self.base != 0
            && self.length > 0
            && let Ok(len) = usize::try_from(self.length)
        {
            Some(unsafe { core::slice::from_raw_parts(self.base as *const u8, len) })
        } else {
            None
        }
    }

    /// Alias for [`Self::aperture`].
    #[inline]
    pub fn as_bytes(&self) -> Option<&'static [u8]> {
        self.aperture()
    }

    /// Return a direct read-only slice covering the physical NVDIMM aperture.
    ///
    /// # Safety
    /// Caller must ensure `base..base + length` is identity-mapped and valid for reads.
    pub unsafe fn as_slice(&self) -> &'static [u8] {
        unsafe { core::slice::from_raw_parts(self.base as *const u8, self.length as usize) }
    }

    /// Return a direct mutable slice covering the physical NVDIMM aperture.
    ///
    /// # Safety
    /// Caller must ensure `base..base + length` is identity-mapped, writable, and unaliased.
    pub unsafe fn as_mut_slice(&self) -> &'static mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.base as *mut u8, self.length as usize) }
    }
}

/// All NVDIMM apertures discovered from the ACPI `NFIT` table.
#[derive(Debug, Clone, Copy)]
pub struct NvdimmInventory {
    regions: [NvdimmRegion; MAX_NVDIMM_REGIONS],
    count: usize,
    pub region_mapping_count: usize,
    pub table_present: bool,
}

impl NvdimmInventory {
    pub const fn empty() -> Self {
        Self {
            regions: [NvdimmRegion::EMPTY; MAX_NVDIMM_REGIONS],
            count: 0,
            region_mapping_count: 0,
            table_present: false,
        }
    }

    pub fn regions(&self) -> &[NvdimmRegion] {
        &self.regions[..self.count]
    }

    pub fn persistent_regions(&self) -> impl Iterator<Item = &NvdimmRegion> {
        self.regions().iter().filter(|r| r.is_persistent())
    }

    /// Return the first Byte-Addressable Persistent Memory SPA range, if any.
    pub fn primary_pmem(&self) -> Option<&NvdimmRegion> {
        self.persistent_regions().next()
    }

    /// Return the mapped read-only `&'static [u8]` slice for the primary PMEM aperture.
    pub fn primary_aperture(&self) -> Option<&'static [u8]> {
        self.primary_pmem().and_then(NvdimmRegion::aperture)
    }

    /// Ensure all discovered persistent-memory SPA ranges are identity-mapped in `CR3`.
    ///
    /// # Safety
    /// Must be called once in Ring 0 after `ExitBootServices()` (or on PVH boot).
    pub(crate) unsafe fn map_persistent_regions(&mut self) {
        for r in &mut self.regions[..self.count] {
            if r.is_persistent() && r.base != 0 && r.length > 0 {
                r.mapped = unsafe { crate::paging::ensure_identity_mapped(r.base, r.length) };
            }
        }
    }

    pub fn total_persistent_bytes(&self) -> u64 {
        self.persistent_regions()
            .fold(0u64, |acc, r| acc.saturating_add(r.length))
    }
}

/// Discover ACPI `NFIT` apertures from ACPI root tables.
///
/// May be called after `ExitBootServices()` or during PVH boot as long as the
/// ACPI tables remain identity-mapped and readable.
///
/// # Safety
/// `tables` must reference readable, identity-mapped ACPI tables.
pub unsafe fn discover(tables: &AcpiTables) -> NvdimmInventory {
    let Some(raw) = (unsafe { tables.find_table(*b"NFIT") }) else {
        return NvdimmInventory::empty();
    };
    parse_nfit(raw).unwrap_or_else(NvdimmInventory::empty)
}

/// Parse raw ACPI `NFIT` table bytes into an [`NvdimmInventory`].
pub fn parse_nfit(table: &[u8]) -> Option<NvdimmInventory> {
    if table.len() < NFIT_HEADER_SIZE || &table[..4] != b"NFIT" {
        return None;
    }
    let sdt_len = u32::from_le_bytes(table[4..8].try_into().unwrap()) as usize;
    if sdt_len < NFIT_HEADER_SIZE || sdt_len > table.len() {
        return None;
    }
    let table = &table[..sdt_len];

    let mut inv = NvdimmInventory::empty();
    inv.table_present = true;

    let mut offset = NFIT_HEADER_SIZE;
    while offset + 4 <= table.len() {
        let kind = u16::from_le_bytes([table[offset], table[offset + 1]]);
        let len = u16::from_le_bytes([table[offset + 2], table[offset + 3]]) as usize;
        if len < 4 || offset + len > table.len() {
            break;
        }
        let sub = &table[offset..offset + len];

        match kind {
            NFIT_TYPE_SPA_RANGE if len >= NFIT_SPA_MIN_LEN => {
                if inv.count < MAX_NVDIMM_REGIONS {
                    let spa_index = u16::from_le_bytes([sub[4], sub[5]]);
                    let flags = u16::from_le_bytes([sub[6], sub[7]]);
                    let prox = u32::from_le_bytes([sub[12], sub[13], sub[14], sub[15]]);
                    let mut guid = [0u8; 16];
                    guid.copy_from_slice(&sub[16..32]);
                    let base = u64::from_le_bytes(sub[32..40].try_into().unwrap());
                    let region_len = u64::from_le_bytes(sub[40..48].try_into().unwrap());
                    let attrs = u64::from_le_bytes(sub[48..56].try_into().unwrap());

                    inv.regions[inv.count] = NvdimmRegion {
                        spa_index,
                        kind: SpaRangeKind::from_guid(guid),
                        base,
                        length: region_len,
                        proximity_domain: if (flags & 0x2) != 0 { Some(prox) } else { None },
                        memory_attributes: attrs,
                        mapped: false,
                    };
                    inv.count += 1;
                }
            }
            NFIT_TYPE_REGION_MAPPING if len >= NFIT_REGION_MAP_MIN_LEN => {
                inv.region_mapping_count += 1;
            }
            _ => {}
        }

        offset += len;
    }

    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::vec;

    #[test]
    fn parse_nfit_extracts_pmem_spa_and_mapping() {
        let total_len = NFIT_HEADER_SIZE + NFIT_SPA_MIN_LEN + NFIT_REGION_MAP_MIN_LEN;
        let mut buf = vec![0u8; total_len];
        buf[0..4].copy_from_slice(b"NFIT");
        buf[4..8].copy_from_slice(&(total_len as u32).to_le_bytes());

        // SPA Range (Type 0, len 56) at offset 40
        let spa = &mut buf[NFIT_HEADER_SIZE..NFIT_HEADER_SIZE + NFIT_SPA_MIN_LEN];
        spa[0..2].copy_from_slice(&0u16.to_le_bytes());
        spa[2..4].copy_from_slice(&(NFIT_SPA_MIN_LEN as u16).to_le_bytes());
        spa[4..6].copy_from_slice(&1u16.to_le_bytes()); // spa_index = 1
        spa[6..8].copy_from_slice(&0x2u16.to_le_bytes()); // proximity domain valid
        spa[12..16].copy_from_slice(&0u32.to_le_bytes()); // proximity domain 0
        spa[16..32].copy_from_slice(&GUID_PERSISTENT_MEMORY);
        spa[32..40].copy_from_slice(&0x1_0000_0000u64.to_le_bytes()); // 4 GiB base
        spa[40..48].copy_from_slice(&(64 * 1024 * 1024u64).to_le_bytes()); // 64 MiB
        spa[48..56].copy_from_slice(&0x0000_0008u64.to_le_bytes()); // EFI_MEMORY_WB

        // Region Mapping (Type 1, len 48)
        let rm = &mut buf[NFIT_HEADER_SIZE + NFIT_SPA_MIN_LEN..];
        rm[0..2].copy_from_slice(&1u16.to_le_bytes());
        rm[2..4].copy_from_slice(&(NFIT_REGION_MAP_MIN_LEN as u16).to_le_bytes());

        let inv = parse_nfit(&buf).expect("valid NFIT");
        assert!(inv.table_present);
        assert_eq!(inv.regions().len(), 1);
        assert_eq!(inv.region_mapping_count, 1);

        let pmem = inv.primary_pmem().expect("PMEM region");
        assert_eq!(pmem.spa_index, 1);
        assert_eq!(pmem.kind, SpaRangeKind::PersistentMemory);
        assert_eq!(pmem.base(), 0x1_0000_0000);
        assert_eq!(pmem.length(), 64 * 1024 * 1024);
        assert_eq!(pmem.proximity_domain, Some(0));
        assert_eq!(inv.total_persistent_bytes(), 64 * 1024 * 1024);
    }
}
