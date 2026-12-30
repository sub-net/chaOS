//! `chaOS` Ring-0 boot orchestration (UEFI `BOOTX64.EFI` and direct PVH `-kernel` ELF).
//!
//! Initializes only the OS subsystems enabled via Cargo features, ensures high
//! physical apertures are mapped, and hands control to `M::run(&mut ctx)`.

#![cfg_attr(
    all(target_os = "none", not(feature = "pvh"), not(target_arch = "aarch64")),
    allow(dead_code)
)]

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use core::arch::asm;
#[cfg(not(target_os = "none"))]
use r_efi::efi;

use crate::{BootContext, Module, features, kprintln, serial};

/// Static buffer for UEFI `GetMemoryMap()` (kept in `.bss` to avoid >4 KiB stack frames).
/// Omitted on PVH (`target_os = "none"`) so bare-metal ELF images don't reserve 32 KiB `.bss`.
#[cfg(not(target_os = "none"))]
static mut MMAP_BUF: [u64; 4096] = [0; 4096];

pub fn halt_forever() -> ! {
    loop {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            asm!("msr daifset, #0xf", "wfi", options(nomem, nostack));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        core::hint::spin_loop();
    }
}

#[cfg(not(target_os = "none"))]
struct MmapInfo {
    desc_count: usize,
    #[cfg(any(feature = "alloc", feature = "dma"))]
    ram_base: u64,
    #[cfg(any(feature = "alloc", feature = "dma"))]
    ram_len: u64,
}

#[cfg(not(target_os = "none"))]
unsafe fn exit_boot_services(
    image_handle: efi::Handle,
    system_table: *mut efi::SystemTable,
) -> Result<MmapInfo, efi::Status> {
    if system_table.is_null() {
        return Err(efi::Status::INVALID_PARAMETER);
    }
    let bs = unsafe { (*system_table).boot_services };
    if bs.is_null() {
        return Err(efi::Status::INVALID_PARAMETER);
    }

    let get_memory_map = unsafe { (*bs).get_memory_map };
    let exit_bs = unsafe { (*bs).exit_boot_services };
    let buf_bytes = core::mem::size_of::<[u64; 4096]>();

    for _ in 0..4 {
        let mut map_size = buf_bytes;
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
        if desc_size < core::mem::size_of::<efi::MemoryDescriptor>() || map_size > buf_bytes {
            return Err(efi::Status::INVALID_PARAMETER);
        }

        let status = unsafe { exit_bs(image_handle, map_key) };
        if status == efi::Status::SUCCESS {
            let desc_count = map_size / desc_size;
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

#[cfg(all(not(target_os = "none"), any(feature = "alloc", feature = "dma")))]
unsafe fn find_largest_conventional_region(
    buf: *const u8,
    desc_count: usize,
    desc_size: usize,
) -> (u64, u64) {
    const MIN_BASE: u64 = 16 * 1024 * 1024;
    let mut best_base = 0u64;
    let mut best_len = 0u64;

    for i in 0..desc_count {
        let desc =
            unsafe { core::ptr::read_unaligned(buf.add(i * desc_size) as *const efi::MemoryDescriptor) };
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
    #[allow(dead_code)]
    acpi_tables: Option<crate::acpi::AcpiTables>,
    #[cfg(feature = "esp-fs")]
    staged_files: crate::esp_fs::StagedFileTable,
    #[cfg(any(feature = "pvh", feature = "fdt"))]
    cmdline: Option<&'static str>,
    #[cfg(feature = "pvh")]
    initrd: Option<&'static [u8]>,
    #[cfg(feature = "fdt")]
    fdt: Option<crate::fdt::FdtInfo>,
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
///
/// # Safety
/// Must be invoked once by UEFI firmware with valid `image_handle` and `system_table` pointers.
#[cfg(not(target_os = "none"))]
pub unsafe fn start<M: Module>(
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
            #[cfg(target_arch = "x86_64")]
            unsafe {
                asm!("cli", options(nomem, nostack));
            }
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
        #[cfg(any(feature = "pvh", feature = "fdt"))]
        cmdline: None,
        #[cfg(feature = "pvh")]
        initrd: None,
        #[cfg(feature = "fdt")]
        fdt: None,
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
        #[cfg(feature = "fdt")]
        fdt: None,
    })
}

/// Query the PSCI `AFFINITY_INFO` (`0xC400_0004`) power state of `target_mpidr`.
///
/// Returns `0` (`ON`), `1` (`OFF`), `2` (`ON_PENDING`), or a negative PSCI error code.
/// Calling with `lowest_affinity_level == 0` releases `SECONDARY_BUSY` once `OFF` (`1`) is observed.
#[cfg(target_arch = "aarch64")]
pub fn psci_affinity_info(target_mpidr: u64, lowest_affinity_level: u64) -> i64 {
    crate::arch::psci_affinity_info(target_mpidr, lowest_affinity_level)
}

/// Return `true` if the most recent AArch64 secondary core failed `gicv3::init_secondary()`.
#[cfg(target_arch = "aarch64")]
pub fn secondary_gic_failed() -> bool {
    crate::arch::secondary_gic_failed()
}

/// Direct bare-metal AArch64 EL1 entry point invoked by `_aarch64_start` on `aarch64-unknown-none`.
#[cfg(target_arch = "aarch64")]
pub fn start_aarch64<M: Module>(dtb_paddr: u64, boot_el: u64) -> ! {
    // Default PSCI conduit from boot EL: EL2 drop (`virtualization=on` / BL31) => SMC; EL1 => HVC.
    crate::arch::set_psci_conduit(boot_el == 2);
    let ram_base_cfg = crate::arch::ram_base_addr();
    let is_qemu_virt = ram_base_cfg == 0x4000_0000;

    #[cfg(feature = "fdt")]
    let fdt = if dtb_paddr != 0
        && unsafe { crate::paging::ensure_identity_mapped(dtb_paddr, 4096) }
    {
        // Map the first 4 KiB header page before dereferencing DTB, validate FDT magic
        // and totalsize, then identity-map the full blob (e.g. U-Boot DTB placed outside
        // the static early-boot identity map).
        let hdr = unsafe { core::slice::from_raw_parts(dtb_paddr as *const u8, 8) };
        let magic = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let total_size = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as u64;
        if magic == 0xD00D_FEED
            && (40..=16 * 1024 * 1024).contains(&total_size)
            && unsafe { crate::paging::ensure_identity_mapped(dtb_paddr, total_size) }
        {
            unsafe { crate::fdt::parse_from_addr(dtb_paddr) }
        } else {
            None
        }
    } else {
        None
    };

    #[cfg(feature = "serial")]
    let mut uart_configured = false;
    #[cfg(feature = "fdt")]
    if let Some(ref f) = fdt {
        if let Some(method) = f.psci_method {
            crate::arch::set_psci_conduit(method == crate::fdt::PsciMethod::Smc);
        }
        #[cfg(feature = "serial")]
        if let Some(u) = f.uart
            && unsafe { crate::paging::ensure_identity_mapped_mmio(u.base, 4096) }
        {
            let kind = match u.kind {
                crate::fdt::FdtUartKind::Pl011 => crate::serial::Aarch64Uart::Pl011 {
                    base: u.base as usize,
                },
                crate::fdt::FdtUartKind::Dw8250 => crate::serial::Aarch64Uart::Dw8250 {
                    base: u.base as usize,
                    reg_shift: u.reg_shift,
                    reg_io_width: u.reg_io_width,
                },
            };
            crate::serial::configure_aarch64_uart(kind);
            uart_configured = true;
        }
    }
    // Strictly gate QEMU `virt` PL011 fallback (0x0900_0000) off RK3588 where 0x0900_0000 is DRAM.
    #[cfg(feature = "serial")]
    if !uart_configured
        && is_qemu_virt
        && unsafe {
            crate::paging::ensure_identity_mapped_mmio(
                crate::serial::QEMU_VIRT_PL011_BASE as u64,
                4096,
            )
        }
    {
        crate::serial::configure_aarch64_uart(crate::serial::Aarch64Uart::Pl011 {
            base: crate::serial::QEMU_VIRT_PL011_BASE,
        });
    }

    serial::init();
    let board_label = if is_qemu_virt {
        "aarch64-virt"
    } else {
        "aarch64-rk3588"
    };
    print_banner::<M>(board_label);

    let cur_el = crate::arch::current_el();
    let cpacr_fpen = (crate::arch::cpacr_el1() >> 20) & 0x3;
    let mmu_on = (crate::arch::sctlr_el1() & 1) != 0;
    kprintln!(
        "[boot] EL{}->EL{} OK (MMU={}, CPACR_EL1.FPEN={}, dtb={:#018x}, psci={})",
        boot_el,
        cur_el,
        if mmu_on { "on" } else { "off" },
        cpacr_fpen,
        dtb_paddr,
        if crate::arch::psci_uses_smc() {
            "smc"
        } else {
            "hvc"
        },
    );

    let kernel_end = crate::arch::kernel_end_addr();
    let min_floor = ram_base_cfg.saturating_add(16 * 1024 * 1024);
    let low_floor = kernel_end.max(min_floor).saturating_add(0xFFF) & !0xFFF;
    let default_ram_end = ram_base_cfg.saturating_add(512 * 1024 * 1024);

    #[cfg(feature = "fdt")]
    let (desc_count, ram_base, ram_len, cmdline) = if let Some(ref f) = fdt {
        kprintln!(
            "[fdt]  DTB parsed ({} B, mem_ranges={}, rsv={}, rsv_ovf={}, cpus={}, timer={})",
            f.total_size,
            f.memory_ranges().len(),
            f.reserved_ranges().len(),
            f.rsv_overflow,
            f.cpu_mpidrs().len(),
            f.has_armv8_timer,
        );
        if let Some(cmd) = f.cmdline {
            kprintln!("[fdt]  cmdline: {}", cmd);
        }
        // Prefer a < 4 GiB (DMA32) usable RAM window so 32-bit DMA engines such as
        // RK3588 GMAC0/GMAC1 always receive < 4 GiB rings and buffers.
        let (b, l) = if f.rsv_overflow {
            kprintln!("[fdt]  FAIL-CLOSED: reserved-memory table overflowed; refusing RAM harvest");
            (0, 0)
        } else {
            let (b32, l32) = f.select_largest_ram_window_below(low_floor, 0x1_0000_0000, &[]);
            if l32 > 0 {
                (b32, l32)
            } else {
                f.select_largest_ram_window(low_floor, &[])
            }
        };
        let (b, l) = if l > 0 {
            (b, l)
        } else if is_qemu_virt && !f.rsv_overflow {
            (low_floor, default_ram_end.saturating_sub(low_floor))
        } else {
            // On RK3588 (ram_base == 0), never invent a fallback RAM window on missing/empty FDT RAM.
            (0, 0)
        };
        (f.memory_ranges().len(), b, l, f.cmdline)
    } else if is_qemu_virt {
        kprintln!(
            "[fdt]  no valid DTB at {:#018x}; using QEMU virt 512 MiB default window",
            dtb_paddr
        );
        (
            1,
            low_floor,
            default_ram_end.saturating_sub(low_floor),
            None,
        )
    } else {
        kprintln!(
            "[fdt]  FAIL-CLOSED: no valid DTB at {:#018x} on non-virt board; refusing fallback RAM",
            dtb_paddr
        );
        (0, 0, 0, None)
    };
    #[cfg(not(feature = "fdt"))]
    let (desc_count, ram_base, ram_len) = if is_qemu_virt {
        (1, low_floor, default_ram_end.saturating_sub(low_floor))
    } else {
        (0, 0, 0)
    };

    #[cfg(not(any(feature = "alloc", feature = "dma")))]
    let _ = (ram_base, ram_len);

    finish_ring0_boot::<M>(FirmwareHandoff {
        desc_count,
        #[cfg(any(feature = "alloc", feature = "dma"))]
        ram_base,
        #[cfg(any(feature = "alloc", feature = "dma"))]
        ram_len,
        #[cfg(feature = "acpi")]
        acpi_tables: None,
        #[cfg(feature = "esp-fs")]
        staged_files: crate::esp_fs::StagedFileTable::empty(),
        #[cfg(any(feature = "pvh", feature = "fdt"))]
        cmdline: {
            #[cfg(feature = "fdt")]
            {
                cmdline
            }
            #[cfg(not(feature = "fdt"))]
            {
                None
            }
        },
        #[cfg(feature = "pvh")]
        initrd: None,
        #[cfg(feature = "fdt")]
        fdt,
    })
}

#[cfg(feature = "idt")]
fn init_idt(hw: &FirmwareHandoff) -> crate::idt::IdtInfo {
    let info = unsafe { crate::idt::init() };
    #[cfg(target_arch = "aarch64")]
    {
        kprintln!(
            "[idt]  VBAR_EL1 active (vectors={}, vbar={:#018x})",
            info.vectors_installed,
            info.idt_base,
        );
        let is_qemu_virt = crate::arch::ram_base_addr() == 0x4000_0000;
        #[cfg(feature = "fdt")]
        let gic_cfg = match hw.fdt.and_then(|f| f.gic) {
            Some(g) => Some((g.gicd_base, g.gicr_base, g.gicr_size)),
            None if is_qemu_virt => Some((
                crate::gicv3::QEMU_VIRT_GICD_BASE,
                crate::gicv3::QEMU_VIRT_GICR_BASE,
                crate::gicv3::QEMU_VIRT_GICR_SIZE,
            )),
            None => None,
        };
        #[cfg(not(feature = "fdt"))]
        let gic_cfg = {
            let _ = hw;
            if is_qemu_virt {
                Some((
                    crate::gicv3::QEMU_VIRT_GICD_BASE,
                    crate::gicv3::QEMU_VIRT_GICR_BASE,
                    crate::gicv3::QEMU_VIRT_GICR_SIZE,
                ))
            } else {
                None
            }
        };
        if let Some((gicd, gicr, gicr_size)) = gic_cfg {
            if let Some(g) = unsafe { crate::gicv3::init(gicd, gicr, gicr_size) } {
                kprintln!(
                    "[gicv3] ready (gicd={:#010x}, gicr={:#010x}, aff={:#010x}, ppi=27,30)",
                    g.gicd_base,
                    g.gicr_base,
                    g.mpidr_affinity,
                );
            } else {
                kprintln!(
                    "[gicv3] init failed (gicd={:#010x}, gicr={:#010x})",
                    gicd,
                    gicr,
                );
            }
        } else {
            kprintln!("[gicv3] skipped (no enabled FDT arm,gic-v3 node on non-virt board)");
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = hw;
        kprintln!(
            "[idt]  Ring-0 GDT/TSS/IDT active (vectors={}, idt={:#018x}, #DF IST1={:#018x})",
            info.vectors_installed,
            info.idt_base,
            info.df_ist1_top,
        );
    }
    if let Some(apic) = unsafe { crate::idt::init_lapic() } {
        kprintln!(
            "[apic] LAPIC ready (mode={}, base={:#010x}, id={})",
            if apic.x2apic { "x2apic" } else { "xapic" },
            apic.base_addr,
            apic.apic_id,
        );
    }
    info
}

#[cfg(feature = "pci")]
fn init_ecam(hw: &FirmwareHandoff) -> Option<chaos_pci::Ecam> {
    #[cfg(target_arch = "aarch64")]
    let (base, start_bus, end_bus, map_len, allow_qemu_gpex_bars) = {
        let is_qemu_virt = crate::arch::ram_base_addr() == 0x4000_0000;
        #[cfg(feature = "fdt")]
        let from_fdt = hw.fdt.and_then(|f| f.pcie);
        #[cfg(not(feature = "fdt"))]
        let from_fdt: Option<()> = {
            let _ = hw;
            None
        };
        #[cfg(feature = "fdt")]
        let ram_overlaps_gpex = hw.fdt.is_some_and(|f| {
            f.memory_ranges().iter().any(|r| {
                let r_end = r.base.saturating_add(r.size);
                r.base < 0x3EFF_0000 && r_end > 0x1000_0000
            })
        });
        #[cfg(not(feature = "fdt"))]
        let ram_overlaps_gpex = !is_qemu_virt;

        #[cfg(feature = "fdt")]
        if let Some(pcie) = from_fdt {
            if !pcie.is_generic_ecam || pcie.ecam_size < (1 << 20) {
                return None;
            }
            // Clamp end_bus to what ecam_size actually maps, and verify bus-indexed
            // `chaos_pci::Ecam` offsets stay strictly within `[ecam_base, ecam_base + ecam_size)`.
            let max_buses = (pcie.ecam_size >> 20).min(256) as u32;
            let req_buses = (pcie.end_bus as u32).saturating_sub(pcie.start_bus as u32) + 1;
            let eff_buses = req_buses.min(max_buses);
            let eff_end_bus = pcie.start_bus.saturating_add((eff_buses - 1) as u8);
            let needed_span = ((eff_end_bus as u64) + 1) << 20;
            if needed_span > pcie.ecam_size {
                kprintln!(
                    "[fdt]  PCIe ECAM base={:#018x} size={:#x} too small for buses={}..={}; skipping",
                    pcie.ecam_base,
                    pcie.ecam_size,
                    pcie.start_bus,
                    eff_end_bus,
                );
                return None;
            }
            kprintln!(
                "[fdt]  PCIe ECAM base={:#018x} size={:#x} buses={}..={}",
                pcie.ecam_base,
                pcie.ecam_size,
                pcie.start_bus,
                eff_end_bus,
            );
            let is_qemu_virt_gpex = pcie.is_generic_ecam
                && pcie.ecam_base == 0x0040_1000_0000
                && is_qemu_virt
                && !ram_overlaps_gpex;
            (
                pcie.ecam_base,
                pcie.start_bus,
                eff_end_bus,
                pcie.ecam_size,
                is_qemu_virt_gpex,
            )
        } else if !is_qemu_virt {
            // RK3588 / non-ECAM SoCs have no generic ECAM node; never probe QEMU virt ECAM.
            return None;
        } else {
            kprintln!("[fdt]  PCIe node not found; falling back to QEMU virt ECAM 0x4010000000");
            (0x0040_1000_0000u64, 0u8, 255u8, 256u64 << 20, !ram_overlaps_gpex)
        }
        #[cfg(not(feature = "fdt"))]
        {
            let _ = from_fdt;
            if !is_qemu_virt {
                return None;
            }
            (0x0040_1000_0000u64, 0u8, 255u8, 256u64 << 20, !ram_overlaps_gpex)
        }
    };

    #[cfg(not(target_arch = "aarch64"))]
    let (base, start_bus, end_bus, map_len) = {
        #[cfg(feature = "acpi")]
        let (b, sb, eb) = match hw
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
                (win.base, win.start_bus, win.end_bus)
            }
            None => {
                kprintln!("[acpi] MCFG not found; falling back to QEMU q35 ECAM 0xb0000000");
                (0xB000_0000, 0, 255)
            }
        };
        #[cfg(not(feature = "acpi"))]
        let (b, sb, eb) = {
            let _ = hw;
            (0xB000_0000u64, 0u8, 255u8)
        };
        let len = ((eb as u64).saturating_sub(sb as u64) + 1) << 20;
        (b, sb, eb, len)
    };

    if !unsafe { crate::paging::ensure_identity_mapped_mmio(base, map_len) } {
        kprintln!(
            "[pci]  failed to identity-map ECAM base={:#018x} len={:#x}",
            base,
            map_len
        );
        return None;
    }
    let ecam = unsafe { chaos_pci::Ecam::new(base, start_bus, end_bus) };
    #[cfg(target_arch = "aarch64")]
    if allow_qemu_gpex_bars {
        // Direct `-kernel` boot on QEMU `virt` leaves GPEX PCIe BARs unassigned (0x0).
        // Strictly gated off RK3588 where 0x1000_0000..0x3EFF_0000 overlaps DRAM.
        let assigned = ecam.assign_unmapped_bars(
            0x1000_0000..0x3EFF_0000,
            0x0080_0000_0000..0x0081_0000_0000,
        );
        kprintln!(
            "[pci]  assigned {} unmapped PCIe BAR(s) from GPEX MMIO windows",
            assigned,
        );
    }
    Some(ecam)
}

#[cfg(feature = "nvdimm")]
fn init_nvdimm(hw: &FirmwareHandoff) -> crate::nvdimm::NvdimmInventory {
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
                r.base(),
                r.length() / (1024 * 1024),
                r.is_mapped(),
                r.memory_attributes,
            );
        }
    }
    inv
}

#[cfg(feature = "smp")]
fn init_smp(hw: &FirmwareHandoff) -> Option<crate::smp::SmpTopology> {
    #[allow(unused_mut)]
    let mut topo: Option<crate::smp::SmpTopology> = None;
    #[cfg(feature = "acpi")]
    if topo.is_none() {
        topo = hw
            .acpi_tables
            .as_ref()
            .and_then(|t| unsafe { crate::smp::discover(t) });
    }
    #[cfg(feature = "fdt")]
    if topo.is_none() {
        topo = hw.fdt.as_ref().and_then(crate::smp::discover_fdt);
    }
    #[cfg(not(any(feature = "acpi", feature = "fdt")))]
    let _ = hw;

    match topo {
        Some(ref t) => {
            kprintln!(
                "[smp]  topology ready base={:#018x} cores={} (enabled={}, bsp_id={}) ioapics={}",
                t.local_apic_base,
                t.cores().len(),
                t.enabled_count(),
                t.bsp_apic_id,
                t.io_apics().len(),
            );
            for (i, c) in t.cores().iter().enumerate() {
                if i < 16 {
                    kprintln!(
                        "[smp]    cpu={} id={} uid={} enabled={} bsp={} x2apic={}",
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
            kprintln!("[smp]  no MADT/FDT CPU topology present");
        }
    }
    topo
}

#[cfg(feature = "alloc")]
fn init_heap(heap_base: u64, heap_len: u64) -> crate::heap::HeapInfo {
    if heap_base == 0 || heap_len == 0 {
        kprintln!("[heap] no conventional RAM available for heap");
        return crate::heap::HeapInfo { base: 0, size: 0 };
    }
    if !unsafe { crate::paging::ensure_identity_mapped(heap_base, heap_len) } {
        kprintln!(
            "[heap] failed to identity-map heap base={:#018x} size={}",
            heap_base,
            heap_len
        );
        return crate::heap::HeapInfo { base: 0, size: 0 };
    }
    let size = usize::try_from(heap_len).unwrap_or(usize::MAX);
    let info = unsafe { crate::heap::init(heap_base, size) };
    kprintln!(
        "[heap] global allocator ready base={:#018x} size={} MiB",
        info.base,
        info.size / (1024 * 1024),
    );
    info
}

#[cfg(feature = "dma")]
fn init_dma(dma_base: u64, dma_len: u64) -> chaos_dma::DmaAllocator {
    let (base, len) = if dma_base != 0
        && dma_len > 0
        && unsafe { crate::paging::ensure_identity_mapped(dma_base, dma_len) }
    {
        (dma_base, dma_len)
    } else {
        if dma_base != 0 && dma_len > 0 {
            kprintln!(
                "[dma]  failed to identity-map pool base={:#018x} size={}",
                dma_base,
                dma_len
            );
        }
        (0, 0)
    };
    let alloc = unsafe { chaos_dma::DmaAllocator::new(base, len) };
    kprintln!(
        "[dma]  pool base={:#018x} size={} MiB",
        base,
        alloc.total_bytes() / (1024 * 1024)
    );
    alloc
}

#[cfg(feature = "time")]
fn init_clock(hw: &FirmwareHandoff) -> crate::time::ClockInfo {
    #[cfg(feature = "acpi")]
    let acpi_pm_timer = hw
        .acpi_tables
        .as_ref()
        .and_then(|t| unsafe { t.find_table(*b"FACP") })
        .and_then(crate::time::parse_fadt_pm_timer);
    #[cfg(not(feature = "acpi"))]
    let acpi_pm_timer = {
        let _ = hw;
        None
    };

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
}

#[cfg(feature = "rng")]
fn init_rng() -> crate::rng::RngInfo {
    let info = crate::rng::init_cpu();
    kprintln!(
        "[rng]  CPU entropy probe: source={} hardware={}",
        info.source.label(),
        info.hardware_backed,
    );
    info
}

#[cfg(feature = "pci")]
struct PciDevices {
    #[cfg(feature = "ivshmem")]
    ivshmem: Option<&'static chaos_ipc::ShmLayout>,
    #[cfg(feature = "ipv6")]
    net: Option<crate::ipv6::NetStack>,
    #[cfg(feature = "l2-fabric")]
    l2: Option<crate::l2::L2Fabric>,
    #[cfg(feature = "virtio-pmem")]
    pmem_dev: Option<crate::pmem::PmemDevice>,
}

#[cfg(feature = "pci")]
fn probe_pci_devices(
    ecam: Option<&chaos_pci::Ecam>,
    #[cfg(feature = "dma")] dma: &mut chaos_dma::DmaAllocator,
    #[cfg(feature = "rng")] rng: &mut crate::rng::RngInfo,
) -> PciDevices {
    #[cfg(feature = "ivshmem")]
    let mut ivshmem: Option<&'static chaos_ipc::ShmLayout> = None;
    #[cfg(feature = "ipv6")]
    let mut net: Option<crate::ipv6::NetStack> = None;
    #[cfg(feature = "l2-fabric")]
    let mut l2: Option<crate::l2::L2Fabric> = None;
    #[cfg(feature = "virtio-pmem")]
    let mut pmem_dev: Option<crate::pmem::PmemDevice> = None;
    #[cfg(all(feature = "rng", feature = "dma"))]
    let mut virtio_rng_attached = false;

    #[cfg(all(feature = "dma", not(any(feature = "rng", feature = "ipv6", feature = "l2-fabric"))))]
    let _ = dma;
    #[cfg(all(feature = "rng", not(feature = "dma")))]
    let _ = rng;

    if let Some(ecam_win) = ecam {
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
            if dev.is_virtio_rng()
                && !virtio_rng_attached
                && crate::rng::attach_virtio_rng(ecam_win, dev, dma)
            {
                virtio_rng_attached = true;
                *rng = crate::rng::info();
                kprintln!(
                    "[rng]  virtio-rng {:02x}:{:02x}.{} attached (active source={})",
                    dev.addr.bus,
                    dev.addr.dev,
                    dev.addr.func,
                    rng.source.label(),
                );
            }

            #[cfg(feature = "ivshmem")]
            if dev.is_ivshmem()
                && ivshmem.is_none()
                && let Some(bar2) = ecam_win.probe_bar(dev.addr, 2)
                && !bar2.is_io
                && bar2.addr != 0
                && bar2.size > 0
            {
                ecam_win.enable_mmio_and_bus_master(dev.addr);
                let mapped = unsafe {
                    if bar2.prefetchable {
                        crate::paging::ensure_identity_mapped(bar2.addr, bar2.size)
                    } else {
                        crate::paging::ensure_identity_mapped_mmio(bar2.addr, bar2.size)
                    }
                };
                if !mapped {
                    kprintln!(
                        "[ipc]  failed to identity-map ivshmem BAR2={:#018x} size={:#x}",
                        bar2.addr,
                        bar2.size
                    );
                } else {
                    kprintln!(
                        "[ipc]  ivshmem BAR2={:#018x} size={} MiB (64bit={}, prefetch={})",
                        bar2.addr,
                        bar2.size / (1024 * 1024),
                        bar2.is_64bit,
                        bar2.prefetchable
                    );
                    match usize::try_from(bar2.size) {
                        Ok(size) => {
                            match unsafe { chaos_ipc::map_layout(bar2.addr as *mut u8, size) } {
                                Ok(layout) => ivshmem = Some(layout),
                                Err(err) => kprintln!("[ipc]  map_layout failed: {:?}", err),
                            }
                        }
                        Err(_) => kprintln!("[ipc]  ivshmem BAR2 size overflows usize"),
                    }
                }
            }

            #[cfg(any(feature = "ipv6", feature = "l2-fabric"))]
            if dev.is_virtio_net() {
                #[allow(unused_mut)]
                let mut claimed = false;
                #[cfg(feature = "ipv6")]
                if net.is_none() {
                    net = crate::ipv6::init_virtio_net(ecam_win, dev, dma);
                    claimed = net.is_some();
                }
                #[cfg(feature = "l2-fabric")]
                if !claimed && l2.is_none() {
                    l2 = crate::l2::init_l2_fabric(ecam_win, dev, dma);
                }
                let _ = claimed;
            }

            #[cfg(feature = "virtio-pmem")]
            if dev.is_virtio_pmem() && pmem_dev.is_none() {
                pmem_dev = unsafe { crate::pmem::init_virtio_pmem(ecam_win, dev) };
            }

            #[cfg(any(feature = "gpu-bmg", feature = "gpu-gb202"))]
            if dev.is_intel_gpu() || dev.is_nvidia_gpu() {
                for bar_idx in [0u8, 1, 2] {
                    if let Some(bar) = ecam_win.probe_bar(dev.addr, bar_idx)
                        && !bar.is_io
                        && bar.addr != 0
                        && bar.size > 0
                    {
                        let mapped = unsafe {
                            if bar.prefetchable {
                                crate::paging::ensure_identity_mapped(bar.addr, bar.size)
                            } else {
                                crate::paging::ensure_identity_mapped_mmio(bar.addr, bar.size)
                            }
                        };
                        if !mapped {
                            kprintln!(
                                "[gpu]  failed to identity-map {:02x}:{:02x}.{} BAR{}={:#018x} size={:#x}",
                                dev.addr.bus,
                                dev.addr.dev,
                                dev.addr.func,
                                bar_idx,
                                bar.addr,
                                bar.size,
                            );
                        }
                    }
                }
            }
        });
        kprintln!("[pci]  enumeration complete ({} functions)", count);
    }

    PciDevices {
        #[cfg(feature = "ivshmem")]
        ivshmem,
        #[cfg(feature = "ipv6")]
        net,
        #[cfg(feature = "l2-fabric")]
        l2,
        #[cfg(feature = "virtio-pmem")]
        pmem_dev,
    }
}

fn finish_ring0_boot<M: Module>(hw: FirmwareHandoff) -> ! {
    #[cfg(feature = "idt")]
    let idt = init_idt(&hw);

    #[cfg(feature = "pci")]
    let ecam = init_ecam(&hw);

    #[cfg(feature = "nvdimm")]
    let nvdimm = init_nvdimm(&hw);

    #[cfg(feature = "smp")]
    let smp = init_smp(&hw);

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
    let heap = init_heap(heap_base, heap_len);

    #[cfg(feature = "dma")]
    #[allow(unused_mut)]
    let mut dma = init_dma(dma_base, dma_len);

    #[cfg(feature = "time")]
    let clock = init_clock(&hw);

    #[cfg(feature = "rng")]
    #[allow(unused_mut)]
    let mut rng = init_rng();

    #[cfg(feature = "pci")]
    let pci_devs = probe_pci_devices(
        ecam.as_ref(),
        #[cfg(feature = "dma")]
        &mut dma,
        #[cfg(feature = "rng")]
        &mut rng,
    );

    #[cfg(feature = "ipv6")]
    #[allow(unused_mut)]
    let mut net = pci_devs.net;

    #[cfg(all(feature = "ipv6", feature = "dwmac", feature = "fdt"))]
    if net.is_none()
        && let Some(ref fdt) = hw.fdt
        && fdt.dwmac.is_some()
    {
        net = crate::ipv6::init_dwmac_net(fdt, &mut dma);
    }

    let mut ctx = BootContext {
        mmap_entries: hw.desc_count,
        #[cfg(any(feature = "pvh", feature = "fdt"))]
        cmdline: hw.cmdline,
        #[cfg(feature = "pvh")]
        initrd: hw.initrd,
        #[cfg(feature = "fdt")]
        fdt: hw.fdt,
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
        ivshmem: pci_devs.ivshmem,
        #[cfg(feature = "ipv6")]
        net,
        #[cfg(feature = "l2-fabric")]
        l2: pci_devs.l2,
        #[cfg(feature = "virtio-pmem")]
        pmem_dev: pci_devs.pmem_dev,
    };

    M::run(&mut ctx)
}
