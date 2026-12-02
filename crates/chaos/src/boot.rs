//! `chaOS` Ring-0 UEFI boot orchestration.
//!
//! Initializes only the OS subsystems enabled via Cargo features, exits UEFI
//! boot services cleanly, and hands control to `M::run(&mut ctx)`.

use core::arch::asm;
use r_efi::efi;

use crate::{BootContext, Module, features, kprintln, serial};

/// Static buffer for UEFI `GetMemoryMap()` (kept in `.bss` to avoid >4 KiB stack frames).
static mut MMAP_BUF: [u64; 4096] = [0; 4096];

pub fn halt_forever() -> ! {
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

struct MmapInfo {
    desc_count: usize,
    #[cfg(feature = "dma")]
    dma_base: u64,
    #[cfg(feature = "dma")]
    dma_len: u64,
}

unsafe fn exit_boot_services(
    image_handle: efi::Handle,
    system_table: *mut efi::SystemTable,
) -> Result<MmapInfo, efi::Status> {
    let bs = unsafe { (*system_table).boot_services };
    if bs.is_null() {
        return Err(efi::Status::INVALID_PARAMETER);
    }

    let get_memory_map = unsafe { (*bs).get_memory_map };
    let exit_bs = unsafe { (*bs).exit_boot_services };

    for _ in 0..4 {
        let mut map_size = core::mem::size_of::<[u64; 4096]>();
        let mut map_key: usize = 0;
        let mut desc_size: usize = 0;
        let mut desc_version: u32 = 0;
        let buf_ptr = core::ptr::addr_of_mut!(MMAP_BUF) as *mut efi::MemoryDescriptor;

        let status = unsafe {
            get_memory_map(
                &mut map_size,
                buf_ptr,
                &mut map_key,
                &mut desc_size,
                &mut desc_version,
            )
        };
        if status != efi::Status::SUCCESS {
            return Err(status);
        }

        let status = unsafe { exit_bs(image_handle, map_key) };
        if status == efi::Status::SUCCESS {
            let desc_count = if desc_size > 0 { map_size / desc_size } else { 0 };
            #[cfg(feature = "dma")]
            let (dma_base, dma_len) = unsafe {
                find_largest_conventional_region(buf_ptr as *const u8, desc_count, desc_size)
            };
            return Ok(MmapInfo {
                desc_count,
                #[cfg(feature = "dma")]
                dma_base,
                #[cfg(feature = "dma")]
                dma_len,
            });
        }
    }
    Err(efi::Status::ABORTED)
}

#[cfg(feature = "dma")]
unsafe fn find_largest_conventional_region(
    buf: *const u8,
    desc_count: usize,
    desc_size: usize,
) -> (u64, u64) {
    const MIN_BASE: u64 = 16 * 1024 * 1024;
    let mut best_base = 0u64;
    let mut best_len = 0u64;

    for i in 0..desc_count {
        let desc = unsafe { &*(buf.add(i * desc_size) as *const efi::MemoryDescriptor) };
        if desc.r#type != efi::CONVENTIONAL_MEMORY {
            continue;
        }
        let start = desc.physical_start;
        let len = desc.number_of_pages.saturating_mul(4096);
        let end = start.saturating_add(len);
        if end <= MIN_BASE {
            continue;
        }
        let adj_start = start.max(MIN_BASE);
        let adj_len = end - adj_start;
        if adj_len > best_len {
            best_base = adj_start;
            best_len = adj_len;
        }
    }

    (best_base, best_len)
}

/// Entry point invoked by `chaos::entry!(MyModule)`.
pub fn start<M: Module>(
    image_handle: efi::Handle,
    system_table: *mut efi::SystemTable,
) -> efi::Status {
    serial::init();
    kprintln!();
    kprintln!("============================================================");
    kprintln!("  chaOS {}  |  module: {} {}", env!("CARGO_PKG_VERSION"), M::NAME, M::VERSION);
    kprintln!("  features: {}", features::Summary);
    kprintln!("============================================================");

    #[cfg(feature = "acpi")]
    let acpi_tables = unsafe { crate::acpi::AcpiTables::from_system_table(system_table) };

    #[cfg(all(feature = "acpi", feature = "pci"))]
    let ecam: Option<chaos_pci::Ecam> = match acpi_tables
        .as_ref()
        .and_then(|t| unsafe { t.find_table(*b"MCFG") })
        .and_then(crate::acpi::parse_mcfg)
    {
        Some(win) => {
            kprintln!(
                "[acpi] MCFG PCIe ECAM base={:#018x} buses={}..={}",
                win.base,
                win.start_bus,
                win.end_bus
            );
            Some(unsafe { chaos_pci::Ecam::new(win.base, win.start_bus, win.end_bus) })
        }
        None => {
            kprintln!("[acpi] MCFG not found; falling back to QEMU q35 ECAM 0xb0000000");
            Some(unsafe { chaos_pci::Ecam::new(0xB000_0000, 0, 255) })
        }
    };
    #[cfg(all(not(feature = "acpi"), feature = "pci"))]
    let ecam: Option<chaos_pci::Ecam> = Some(unsafe { chaos_pci::Ecam::new(0xB000_0000, 0, 255) });

    #[cfg(feature = "nvdimm")]
    let nvdimm = {
        let inv = acpi_tables
            .as_ref()
            .map(|t| unsafe { crate::nvdimm::discover(t) })
            .unwrap_or_else(crate::nvdimm::NvdimmInventory::empty);
        if !inv.table_present {
            kprintln!("[nfit] no ACPI NFIT table present");
        } else {
            kprintln!(
                "[nfit] NFIT discovered: {} SPA range(s), {} region mapping(s), {} MiB PMEM",
                inv.regions().len(),
                inv.region_mapping_count,
                inv.total_persistent_bytes() / (1024 * 1024),
            );
            for r in inv.regions() {
                kprintln!(
                    "[nfit]   SPA #{} {:8} base={:#018x} size={} MiB attrs={:#x}",
                    r.spa_index,
                    r.kind.label(),
                    r.base,
                    r.length / (1024 * 1024),
                    r.memory_attributes,
                );
            }
        }
        inv
    };

    #[cfg(feature = "smp")]
    let smp = {
        let topo = acpi_tables
            .as_ref()
            .and_then(|t| unsafe { crate::smp::discover(t) });
        match topo {
            Some(ref t) => {
                kprintln!(
                    "[smp]  MADT LAPIC={:#018x} cores={} (enabled={}, bsp_apic_id={}) ioapics={}",
                    t.local_apic_base,
                    t.cores().len(),
                    t.enabled_count(),
                    t.bsp_apic_id,
                    t.io_apics().len(),
                );
                for (i, c) in t.cores().iter().enumerate() {
                    if i < 16 {
                        kprintln!(
                            "[smp]    cpu={} apic_id={} acpi_uid={} enabled={} bsp={} x2apic={}",
                            i,
                            c.apic_id,
                            c.acpi_uid,
                            c.enabled,
                            c.is_bsp,
                            c.is_x2apic,
                        );
                    }
                }
                if t.cores().len() > 16 {
                    kprintln!("[smp]    ... ({} additional cores omitted)", t.cores().len() - 16);
                }
                for io in t.io_apics() {
                    kprintln!(
                        "[smp]    ioapic id={} addr={:#010x} gsi_base={}",
                        io.id,
                        io.address,
                        io.gsi_base,
                    );
                }
            }
            None => {
                kprintln!("[smp]  no ACPI MADT (APIC) table present");
            }
        }
        topo
    };

    #[cfg(feature = "esp-fs")]
    let staged_files = unsafe { crate::esp_fs::stage_files(image_handle, system_table, M::STAGED_FILES) };

    let mmap = match unsafe { exit_boot_services(image_handle, system_table) } {
        Ok(m) => {
            unsafe { asm!("cli", options(nomem, nostack)) };
            kprintln!(
                "[boot] ExitBootServices OK (entries={}, Ring 0, IRQs disabled)",
                m.desc_count
            );
            m
        }
        Err(status) => {
            kprintln!("[boot] ExitBootServices FAILED: {:#x}", status.as_usize());
            halt_forever();
        }
    };

    #[cfg(feature = "idt")]
    let idt = {
        let info = unsafe { crate::idt::init() };
        kprintln!(
            "[idt]  Ring-0 GDT/TSS/IDT active (vectors={}, idt={:#018x}, #DF IST1={:#018x})",
            info.vectors_installed,
            info.idt_base,
            info.df_ist1_top,
        );
        info
    };

    #[cfg(feature = "dma")]
    let dma = {
        let alloc = unsafe { chaos_dma::DmaAllocator::new(mmap.dma_base, mmap.dma_len) };
        kprintln!(
            "[dma]  pool base={:#018x} size={} MiB",
            mmap.dma_base,
            alloc.total_bytes() / (1024 * 1024)
        );
        alloc
    };

    // Scan PCIe bus once if `pci` is enabled and attach enabled chaOS devices.
    #[cfg(feature = "ivshmem")]
    let mut ivshmem: Option<&'static chaos_ipc::ShmLayout> = None;
    #[cfg(feature = "ipv6")]
    let mut net_dev: Option<crate::ipv6::NetDevice> = None;
    #[cfg(feature = "virtio-pmem")]
    let mut pmem_dev: Option<crate::pmem::PmemDevice> = None;

    #[cfg(feature = "pci")]
    if let Some(ref ecam_win) = ecam {
        let mut count = 0u32;
        ecam_win.for_each_device(|dev| {
            count += 1;
            kprintln!(
                "[pci]  {:02x}:{:02x}.{} {:04x}:{:04x} class={:02x}:{:02x} (hdr={:#04x})",
                dev.addr.bus,
                dev.addr.dev,
                dev.addr.func,
                dev.vendor_id,
                dev.device_id,
                dev.class_code,
                dev.subclass,
                dev.header_type
            );

            #[cfg(feature = "ivshmem")]
            if dev.is_ivshmem() && ivshmem.is_none() {
                if let Some(bar2) = ecam_win.probe_bar(dev.addr, 2) {
                    ecam_win.enable_mmio_and_bus_master(dev.addr);
                    kprintln!(
                        "[ipc]  ivshmem BAR2={:#018x} size={} MiB (64bit={}, prefetch={})",
                        bar2.addr,
                        bar2.size / (1024 * 1024),
                        bar2.is_64bit,
                        bar2.prefetchable
                    );
                    match unsafe {
                        chaos_ipc::map_layout(bar2.addr as *mut u8, bar2.size as usize)
                    } {
                        Ok(layout) => ivshmem = Some(layout),
                        Err(err) => kprintln!("[ipc]  map_layout failed: {:?}", err),
                    }
                }
            }

            #[cfg(feature = "ipv6")]
            if dev.is_virtio_net() && net_dev.is_none() {
                net_dev = Some(crate::ipv6::init_virtio_net(ecam_win, dev));
            }

            #[cfg(feature = "virtio-pmem")]
            if dev.is_virtio_pmem() && pmem_dev.is_none() {
                pmem_dev = Some(crate::pmem::init_virtio_pmem(ecam_win, dev));
            }
        });
        kprintln!("[pci]  enumeration complete ({} functions)", count);
    }

    let mut ctx = BootContext {
        mmap_entries: mmap.desc_count,
        #[cfg(feature = "idt")]
        idt,
        #[cfg(feature = "nvdimm")]
        nvdimm,
        #[cfg(feature = "smp")]
        smp,
        #[cfg(feature = "pci")]
        ecam,
        #[cfg(feature = "dma")]
        dma,
        #[cfg(feature = "esp-fs")]
        staged_files,
        #[cfg(feature = "ivshmem")]
        ivshmem,
        #[cfg(feature = "ipv6")]
        net_dev,
        #[cfg(feature = "virtio-pmem")]
        pmem_dev,
    };

    M::run(&mut ctx)
}
