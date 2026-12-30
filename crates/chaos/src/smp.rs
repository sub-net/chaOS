//! Multi-core processor topology discovery (`feature = "smp"`):
//! ACPI MADT (`APIC`) on x86_64 and FDT `/cpus/cpu@*` MPIDR on AArch64.

#[cfg(feature = "acpi")]
use crate::acpi::AcpiTables;

/// Maximum number of logical CPU cores recorded from ACPI MADT.
pub const MAX_CPUS: usize = 256;
/// Maximum number of I/O APIC controllers recorded from ACPI MADT.
pub const MAX_IO_APICS: usize = 8;

/// ACPI MADT fixed header size: 36-byte SDT header + 4-byte LAPIC addr + 4-byte flags.
const MADT_HEADER_SIZE: usize = 44;
const MADT_TYPE_LOCAL_APIC: u8 = 0;
const MADT_TYPE_IO_APIC: u8 = 1;
const MADT_TYPE_LAPIC_ADDR_OVERRIDE: u8 = 5;
const MADT_TYPE_LOCAL_X2APIC: u8 = 9;

/// One logical CPU core discovered from ACPI MADT (Local APIC or Local x2APIC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuCore {
    pub apic_id: u32,
    pub acpi_uid: u32,
    pub enabled: bool,
    pub online_capable: bool,
    pub is_x2apic: bool,
    pub is_bsp: bool,
}

impl CpuCore {
    const EMPTY: Self = Self {
        apic_id: 0,
        acpi_uid: 0,
        enabled: false,
        online_capable: false,
        is_x2apic: false,
        is_bsp: false,
    };
}

/// One I/O APIC controller discovered from ACPI MADT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoApicInfo {
    pub id: u8,
    pub address: u32,
    pub gsi_base: u32,
}

impl IoApicInfo {
    const EMPTY: Self = Self {
        id: 0,
        address: 0,
        gsi_base: 0,
    };
}

/// CPU and APIC topology discovered from ACPI MADT (`APIC`).
#[derive(Debug, Clone, Copy)]
pub struct SmpTopology {
    pub local_apic_base: u64,
    pub bsp_apic_id: u32,
    pub has_legacy_pic: bool,
    cores: [CpuCore; MAX_CPUS],
    core_count: usize,
    io_apics: [IoApicInfo; MAX_IO_APICS],
    io_apic_count: usize,
}

impl SmpTopology {
    pub fn cores(&self) -> &[CpuCore] {
        &self.cores[..self.core_count]
    }

    pub fn enabled_cores(&self) -> impl Iterator<Item = &CpuCore> {
        self.cores().iter().filter(|c| c.enabled)
    }

    pub fn enabled_count(&self) -> usize {
        self.enabled_cores().count()
    }

    pub fn io_apics(&self) -> &[IoApicInfo] {
        &self.io_apics[..self.io_apic_count]
    }
}

/// Query the current CPU's Local APIC / x2APIC ID (x86_64) or MPIDR affinity (AArch64).
pub fn current_apic_id() -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{__cpuid, __cpuid_count};
        let leaf0 = __cpuid(0);
        if leaf0.eax >= 0x0B {
            let leaf_b = __cpuid_count(0x0B, 0);
            if (leaf_b.ebx & 0xFFFF) != 0 {
                return leaf_b.edx;
            }
        }
        let leaf1 = __cpuid(1);
        (leaf1.ebx >> 24) & 0xFF
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::arch::mpidr_affinity() as u32
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

/// Discover SMP topology from the ACPI MADT (`APIC`) table.
///
/// May be called after `ExitBootServices()` or during PVH boot as long as the
/// ACPI tables remain identity-mapped and readable.
///
/// # Safety
/// `tables` must reference readable, identity-mapped ACPI tables.
#[cfg(feature = "acpi")]
pub unsafe fn discover(tables: &AcpiTables) -> Option<SmpTopology> {
    let raw = unsafe { tables.find_table(*b"APIC") }?;
    parse_madt(raw, current_apic_id())
}

/// Discover SMP topology from FDT `/cpus/cpu@*` MPIDR affinities (`feature = "fdt"`).
#[cfg(feature = "fdt")]
pub fn discover_fdt(fdt: &crate::fdt::FdtInfo) -> Option<SmpTopology> {
    let mpidrs = fdt.cpu_mpidrs();
    if mpidrs.is_empty() {
        return None;
    }
    let bsp = current_apic_id();
    let mut cores = [CpuCore::EMPTY; MAX_CPUS];
    let mut core_count = 0usize;
    for (idx, &mpidr) in mpidrs.iter().enumerate() {
        if core_count >= MAX_CPUS {
            break;
        }
        let id = mpidr as u32;
        cores[core_count] = CpuCore {
            apic_id: id,
            acpi_uid: idx as u32,
            enabled: true,
            online_capable: true,
            is_x2apic: false,
            is_bsp: id == bsp,
        };
        core_count += 1;
    }
    Some(SmpTopology {
        local_apic_base: fdt.gic.map(|g| g.gicd_base).unwrap_or(0),
        bsp_apic_id: bsp,
        has_legacy_pic: false,
        cores,
        core_count,
        io_apics: [IoApicInfo::EMPTY; MAX_IO_APICS],
        io_apic_count: 0,
    })
}

/// Parse raw ACPI MADT (`APIC`) table bytes into an [`SmpTopology`].
pub fn parse_madt(table: &[u8], bsp_apic_id: u32) -> Option<SmpTopology> {
    if table.len() < MADT_HEADER_SIZE || &table[..4] != b"APIC" {
        return None;
    }
    let sdt_len = u32::from_le_bytes(table[4..8].try_into().unwrap()) as usize;
    if sdt_len < MADT_HEADER_SIZE || sdt_len > table.len() {
        return None;
    }
    let table = &table[..sdt_len];

    let mut local_apic_base = u32::from_le_bytes(table[36..40].try_into().unwrap()) as u64;
    let flags = u32::from_le_bytes(table[40..44].try_into().unwrap());
    let has_legacy_pic = (flags & 1) != 0;

    let mut cores = [CpuCore::EMPTY; MAX_CPUS];
    let mut core_count = 0usize;
    let mut io_apics = [IoApicInfo::EMPTY; MAX_IO_APICS];
    let mut io_apic_count = 0usize;

    let mut offset = MADT_HEADER_SIZE;
    while offset + 2 <= table.len() {
        let entry_type = table[offset];
        let entry_len = table[offset + 1] as usize;
        if entry_len < 2 || offset + entry_len > table.len() {
            break;
        }
        let sub = &table[offset..offset + entry_len];

        match entry_type {
            MADT_TYPE_LOCAL_APIC if entry_len >= 8 => {
                if core_count < MAX_CPUS {
                    let acpi_uid = sub[2] as u32;
                    let apic_id = sub[3] as u32;
                    let cpu_flags = u32::from_le_bytes(sub[4..8].try_into().unwrap());
                    cores[core_count] = CpuCore {
                        apic_id,
                        acpi_uid,
                        enabled: (cpu_flags & 1) != 0,
                        online_capable: (cpu_flags & 2) != 0,
                        is_x2apic: false,
                        is_bsp: apic_id == bsp_apic_id,
                    };
                    core_count += 1;
                }
            }
            MADT_TYPE_IO_APIC if entry_len >= 12 => {
                if io_apic_count < MAX_IO_APICS {
                    io_apics[io_apic_count] = IoApicInfo {
                        id: sub[2],
                        address: u32::from_le_bytes(sub[4..8].try_into().unwrap()),
                        gsi_base: u32::from_le_bytes(sub[8..12].try_into().unwrap()),
                    };
                    io_apic_count += 1;
                }
            }
            MADT_TYPE_LAPIC_ADDR_OVERRIDE if entry_len >= 12 => {
                local_apic_base = u64::from_le_bytes(sub[4..12].try_into().unwrap());
            }
            MADT_TYPE_LOCAL_X2APIC if entry_len >= 16 && core_count < MAX_CPUS => {
                let apic_id = u32::from_le_bytes(sub[4..8].try_into().unwrap());
                let cpu_flags = u32::from_le_bytes(sub[8..12].try_into().unwrap());
                let acpi_uid = u32::from_le_bytes(sub[12..16].try_into().unwrap());
                cores[core_count] = CpuCore {
                    apic_id,
                    acpi_uid,
                    enabled: (cpu_flags & 1) != 0,
                    online_capable: (cpu_flags & 2) != 0,
                    is_x2apic: true,
                    is_bsp: apic_id == bsp_apic_id,
                };
                core_count += 1;
            }
            _ => {}
        }

        offset += entry_len;
    }

    Some(SmpTopology {
        local_apic_base,
        bsp_apic_id,
        has_legacy_pic,
        cores,
        core_count,
        io_apics,
        io_apic_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::vec::Vec;

    #[test]
    fn parse_madt_discovers_cores_ioapic_and_override() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"APIC");
        buf.extend_from_slice(&0u32.to_le_bytes()); // patched below
        buf.resize(36, 0);
        buf.extend_from_slice(&0xFEE0_0000u32.to_le_bytes()); // default LAPIC
        buf.extend_from_slice(&1u32.to_le_bytes()); // PCAT_COMPAT

        // Two enabled Local APICs (IDs 0 and 1) and one disabled (ID 2)
        for (uid, apic_id, flags) in [(0u8, 0u8, 1u32), (1, 1, 1), (2, 2, 0)] {
            buf.push(MADT_TYPE_LOCAL_APIC);
            buf.push(8);
            buf.push(uid);
            buf.push(apic_id);
            buf.extend_from_slice(&flags.to_le_bytes());
        }

        // One I/O APIC
        buf.push(MADT_TYPE_IO_APIC);
        buf.push(12);
        buf.push(0); // id
        buf.push(0); // reserved
        buf.extend_from_slice(&0xFEC0_0000u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());

        // One x2APIC core (ID 256)
        buf.push(MADT_TYPE_LOCAL_X2APIC);
        buf.push(16);
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());

        let total = buf.len() as u32;
        buf[4..8].copy_from_slice(&total.to_le_bytes());

        let topo = parse_madt(&buf, 0).expect("valid MADT");
        assert_eq!(topo.local_apic_base, 0xFEE0_0000);
        assert!(topo.has_legacy_pic);
        assert_eq!(topo.cores().len(), 4);
        assert_eq!(topo.enabled_count(), 3);
        assert!(topo.cores()[0].is_bsp);
        assert!(!topo.cores()[1].is_bsp);
        assert!(topo.cores()[3].is_x2apic);
        assert_eq!(topo.cores()[3].apic_id, 256);
        assert_eq!(topo.io_apics().len(), 1);
        assert_eq!(topo.io_apics()[0].address, 0xFEC0_0000);
    }
}
