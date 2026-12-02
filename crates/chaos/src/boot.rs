//! `chaOS` Ring-0 boot orchestration (UEFI `BOOTX64.EFI` and direct PVH `-kernel` ELF).
//!
//! Initializes only the OS subsystems enabled via Cargo features, ensures high
//! physical apertures are mapped, and hands control to `M::run(&mut ctx)`.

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
    #[cfg(any(feature = "alloc", feature = "dma"))]
    ram_base: u64,
    #[cfg(any(feature = "alloc", feature = "dma"))]
    ram_len: u64,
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
            let desc_count = if desc_size > 0 {
                map_size / desc_size
            } else {
                0
            };
            #[cfg(any(feature = "alloc", feature = "dma"))]
            let (ram_base, ram_len) = unsafe {
                find_largest_conventional_region(buf_ptr as *const u8, desc_count, desc_size)
            };
            return Ok(MmapInfo {
                desc_count,
                #[cfg(any(feature = "alloc", feature = "dma"))]
                ram_base,
                #[cfg(any(feature = "alloc", feature = "dma"))]
                ram_len,
            });
        }
    }
    Err(efi::Status::ABORTED)
}

#[cfg(any(feature = "alloc", feature = "dma"))]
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

struct FirmwareHandoff {
    desc_count: usize,
    #[cfg(any(feature = "alloc", feature = "dma"))]
    ram_base: u64,
    #[cfg(any(feature = "alloc", feature = "dma"))]
    ram_len: u64,
    #[cfg(feature = "acpi")]
    acpi_tables: Option<crate::acpi::AcpiTables>,
    #[cfg(feature = "esp-fs")]
    staged_files: crate::esp_fs::StagedFileTable,
    #[cfg(feature = "pvh")]
    cmdline: Option<&'static str>,
    #[cfg(feature = "pvh")]
    initrd: Option<&'static [u8]>,
}

fn print_banner<M: Module>(mode: &str) {
    kprintln!();
    kprintln!("============================================================");
    kprintln!(
        "  chaOS {} ({})  |  module: {} {}",
        env!("CARGO_PKG_VERSION"),
        mode,
        M::NAME,
        M::VERSION
    );
    kprintln!("  features: {}", features::Summary);
    kprintln!("============================================================");
}

/// UEFI entry point invoked by `chaos::entry!(MyModule)` on `x86_64-unknown-uefi`.
pub fn start<M: Module>(
    image_handle: efi::Handle,
    system_table: *mut efi::SystemTable,
) -> efi::Status {
    serial::init();
    print_banner::<M>("uefi");

    #[cfg(feature = "acpi")]
    let acpi_tables = unsafe { crate::acpi::AcpiTables::from_system_table(system_table) };

    #[cfg(feature = "esp-fs")]
    let staged_files =
        unsafe { crate::esp_fs::stage_files(image_handle, system_table, M::STAGED_FILES) };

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

    finish_ring0_boot::<M>(FirmwareHandoff {
        desc_count: mmap.desc_count,
        #[cfg(any(feature = "alloc", feature = "dma"))]
        ram_base: mmap.ram_base,
        #[cfg(any(feature = "alloc", feature = "dma"))]
        ram_len: mmap.ram_len,
        #[cfg(feature = "acpi")]
        acpi_tables,
        #[cfg(feature = "esp-fs")]
        staged_files,
        #[cfg(feature = "pvh")]
        cmdline: None,
        #[cfg(feature = "pvh")]
        initrd: None,
    })
}

/// Direct PVH ELF entry point invoked by `_pvh_start64` on `x86_64-unknown-none`.
#[cfg(feature = "pvh")]
pub fn start_pvh<M: Module>(start_info_paddr: u64) -> ! {
    serial::init();
    print_banner::<M>("pvh");

    let kernel_end = crate::pvh::kernel_end_addr();
    let Some(info) = (unsafe { crate::pvh::parse_start_info(start_info_paddr, kernel_end) }) else {
        kprintln!(
            "[pvh]  invalid hvm_start_info at {:#018x}; halting",
            start_info_paddr
        );
        halt_forever();
    };

    kprintln!(
        "[pvh]  direct Ring-0 boot OK (e820={}, rsdp={:#018x}, ram={:#018x}..+{:#x})",
        info.memmap_entries,
        info.rsdp_paddr,
        info.ram_base,
        info.ram_len,
    );
    if let Some(cmd) = info.cmdline {
        kprintln!("[pvh]  cmdline: {}", cmd);
    }
    if let Some(rd) = info.initrd {
        kprintln!("[pvh]  initrd: {} bytes", rd.len());
    }

    #[cfg(feature = "acpi")]
    let acpi_tables = unsafe { crate::acpi::AcpiTables::from_rsdp_addr(info.rsdp_paddr as usize) };

    finish_ring0_boot::<M>(FirmwareHandoff {
        desc_count: info.memmap_entries,
        #[cfg(any(feature = "alloc", feature = "dma"))]
        ram_base: info.ram_base,
        #[cfg(any(feature = "alloc", feature = "dma"))]
        ram_len: info.ram_len,
        #[cfg(feature = "acpi")]
        acpi_tables,
        #[cfg(feature = "esp-fs")]
        staged_files: crate::esp_fs::StagedFileTable::empty(),
        cmdline: info.cmdline,
        initrd: info.initrd,
    })
}

fn finish_ring0_boot<M: Module>(hw: FirmwareHandoff) -> ! {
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

    #[cfg(all(feature = "acpi", feature = "time"))]
    let acpi_pm_timer = hw
        .acpi_tables
        .as_ref()
        .and_then(|t| unsafe { t.find_table(*b"FACP") })
        .and_then(crate::time::parse_fadt_pm_timer);
    #[cfg(all(not(feature = "acpi"), feature = "time"))]
    let acpi_pm_timer = None;

    #[cfg(all(feature = "acpi", feature = "pci"))]
    let ecam: Option<chaos_pci::Ecam> = match hw
        .acpi_tables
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
            #[cfg(any(feature = "nvdimm", feature = "virtio-pmem", feature = "pvh"))]
            unsafe {
                let len = ((win.end_bus as u64).saturating_sub(win.start_bus as u64) + 1) << 20;
                let _ = crate::paging::ensure_identity_mapped(win.base, len);
            }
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
        let mut inv = hw
            .acpi_tables
            .as_ref()
            .map(|t| unsafe { crate::nvdimm::discover(t) })
            .unwrap_or_else(crate::nvdimm::NvdimmInventory::empty);
        if !inv.table_present {
            kprintln!("[nfit] no ACPI NFIT table present");
        } else {
            unsafe { inv.map_persistent_regions() };
            kprintln!(
                "[nfit] NFIT discovered: {} SPA range(s), {} region mapping(s), {} MiB PMEM",
                inv.regions().len(),
                inv.region_mapping_count,
                inv.total_persistent_bytes() / (1024 * 1024),
            );
            for r in inv.regions() {
                kprintln!(
                    "[nfit]   SPA #{} {:8} base={:#018x} size={} MiB mapped={} attrs={:#x}",
                    r.spa_index,
                    r.kind.label(),
                    r.base,
                    r.length / (1024 * 1024),
                    r.is_mapped(),
                    r.memory_attributes,
                );
            }
        }
        inv
    };

    #[cfg(feature = "smp")]
    let smp = {
        let topo = hw
            .acpi_tables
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
                    kprintln!(
                        "[smp]    ... ({} additional cores omitted)",
                        t.cores().len() - 16
                    );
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

    // Partition harvested RAM cleanly between `alloc` heap and `dma` pool.
    #[cfg(all(feature = "alloc", feature = "dma"))]
    let (heap_base, heap_len, dma_base, dma_len) = {
        const MAX_HEAP_BYTES: u64 = 64 * 1024 * 1024;
        let heap_sz = ((hw.ram_len / 2).min(MAX_HEAP_BYTES)) & !0xFFF;
        (
            hw.ram_base,
            heap_sz,
            hw.ram_base.saturating_add(heap_sz),
            hw.ram_len.saturating_sub(heap_sz),
        )
    };
    #[cfg(all(feature = "alloc", not(feature = "dma")))]
    let (heap_base, heap_len) = {
        const MAX_HEAP_BYTES: u64 = 128 * 1024 * 1024;
        let heap_sz = hw.ram_len.min(MAX_HEAP_BYTES) & !0xFFF;
        (hw.ram_base, heap_sz)
    };
    #[cfg(all(not(feature = "alloc"), feature = "dma"))]
    let (dma_base, dma_len) = (hw.ram_base, hw.ram_len);

    #[cfg(feature = "alloc")]
    let heap = {
        let info = unsafe { crate::heap::init(heap_base, heap_len as usize) };
        kprintln!(
            "[heap] global allocator ready base={:#018x} size={} MiB",
            info.base,
            info.size / (1024 * 1024),
        );
        info
    };

    #[cfg(feature = "dma")]
    #[allow(unused_mut)]
    let mut dma = {
        let alloc = unsafe { chaos_dma::DmaAllocator::new(dma_base, dma_len) };
        kprintln!(
            "[dma]  pool base={:#018x} size={} MiB",
            dma_base,
            alloc.total_bytes() / (1024 * 1024)
        );
        alloc
    };

    #[cfg(feature = "time")]
    let clock = {
        let info = crate::time::init(acpi_pm_timer);
        kprintln!(
            "[time] monotonic clock ready: tsc_hz={} Hz (source={})",
            info.tsc_hz,
            info.source.label(),
        );
        #[cfg(feature = "idt")]
        if let Some(apic) = unsafe { crate::idt::init_lapic_timer(crate::time::now_ns) } {
            kprintln!(
                "[apic] LAPIC one-shot timer ready (mode={}, base={:#010x}, ticks/us={})",
                if apic.x2apic { "x2apic" } else { "xapic" },
                apic.base_addr,
                apic.ticks_per_us,
            );
        }
        info
    };

    #[cfg(feature = "rng")]
    #[allow(unused_mut)]
    let mut rng = {
        let info = crate::rng::init_cpu();
        kprintln!(
            "[rng]  CPU entropy probe: source={} hardware={}",
            info.source.label(),
            info.hardware_backed,
        );
        info
    };

    // Scan reachable PCIe buses recursively if `pci` is enabled.
    #[cfg(feature = "ivshmem")]
    let mut ivshmem: Option<&'static chaos_ipc::ShmLayout> = None;
    #[cfg(feature = "ipv6")]
    let mut net: Option<crate::ipv6::NetStack> = None;
    #[cfg(feature = "l2-fabric")]
    let mut l2: Option<crate::l2::L2Fabric> = None;
    #[cfg(feature = "virtio-pmem")]
    let mut pmem_dev: Option<crate::pmem::PmemDevice> = None;
    #[cfg(all(feature = "rng", feature = "pci", feature = "dma"))]
    let mut virtio_rng_attached = false;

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

            #[cfg(all(feature = "rng", feature = "dma"))]
            if dev.is_virtio_rng() && !virtio_rng_attached {
                if crate::rng::attach_virtio_rng(ecam_win, dev, &mut dma) {
                    virtio_rng_attached = true;
                    rng = crate::rng::info();
                    kprintln!(
                        "[rng]  virtio-rng {:02x}:{:02x}.{} attached (active source={})",
                        dev.addr.bus,
                        dev.addr.dev,
                        dev.addr.func,
                        rng.source.label(),
                    );
                }
            }

            #[cfg(feature = "ivshmem")]
            if dev.is_ivshmem() && ivshmem.is_none() {
                if let Some(bar2) = ecam_win.probe_bar(dev.addr, 2) {
                    ecam_win.enable_mmio_and_bus_master(dev.addr);
                    #[cfg(any(feature = "nvdimm", feature = "virtio-pmem", feature = "pvh"))]
                    unsafe {
                        let _ = crate::paging::ensure_identity_mapped(bar2.addr, bar2.size);
                    }
                    kprintln!(
                        "[ipc]  ivshmem BAR2={:#018x} size={} MiB (64bit={}, prefetch={})",
                        bar2.addr,
                        bar2.size / (1024 * 1024),
                        bar2.is_64bit,
                        bar2.prefetchable
                    );
                    match unsafe { chaos_ipc::map_layout(bar2.addr as *mut u8, bar2.size as usize) }
                    {
                        Ok(layout) => ivshmem = Some(layout),
                        Err(err) => kprintln!("[ipc]  map_layout failed: {:?}", err),
                    }
                }
            }

            #[cfg(any(feature = "ipv6", feature = "l2-fabric"))]
            if dev.is_virtio_net() {
                let mut claimed = false;
                #[cfg(feature = "ipv6")]
                if net.is_none() {
                    net = crate::ipv6::init_virtio_net(ecam_win, dev, &mut dma);
                    claimed = net.is_some();
                }
                #[cfg(feature = "l2-fabric")]
                if !claimed && l2.is_none() {
                    l2 = crate::l2::init_l2_fabric(ecam_win, dev, &mut dma);
                }
                let _ = claimed;
            }

            #[cfg(feature = "virtio-pmem")]
            if dev.is_virtio_pmem() && pmem_dev.is_none() {
                pmem_dev = unsafe { crate::pmem::init_virtio_pmem(ecam_win, dev) };
            }

            #[cfg(all(feature = "pvh", any(feature = "gpu-bmg", feature = "gpu-gb202")))]
            if dev.is_intel_gpu() || dev.is_nvidia_gpu() {
                if let Some(bar0) = ecam_win.probe_bar(dev.addr, 0) {
                    unsafe {
                        let _ = crate::paging::ensure_identity_mapped(bar0.addr, bar0.size);
                    }
                }
            }
        });
        kprintln!("[pci]  enumeration complete ({} functions)", count);
    }

    let mut ctx = BootContext {
        mmap_entries: hw.desc_count,
        #[cfg(feature = "pvh")]
        cmdline: hw.cmdline,
        #[cfg(feature = "pvh")]
        initrd: hw.initrd,
        #[cfg(feature = "alloc")]
        heap,
        #[cfg(feature = "time")]
        clock,
        #[cfg(feature = "rng")]
        rng,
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
        staged_files: hw.staged_files,
        #[cfg(feature = "ivshmem")]
        ivshmem,
        #[cfg(feature = "ipv6")]
        net,
        #[cfg(feature = "l2-fabric")]
        l2,
        #[cfg(feature = "virtio-pmem")]
        pmem_dev,
    };

    M::run(&mut ctx)
}
