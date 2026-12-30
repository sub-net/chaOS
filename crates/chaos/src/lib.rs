#![no_std]

//! # chaOS
//!
//! Modular bare-metal Ring-0 Rust unikernel OS with compile-time Cargo feature
//! selection. Applications implement [`Module`] and invoke [`entry!`], pulling
//! in only the OS subsystems they enable (`serial`, `acpi`, `pvh`, `alloc`,
//! `time`, `rng`, `idt`, `nvdimm`, `smp`, `pci`, `dma`, `esp-fs`, `ivshmem`,
//! `ipv6`, `udp`, `virtio-pmem`, `gpu-gb202`, `gpu-bmg`).

#[cfg(feature = "alloc")]
pub extern crate alloc as rust_alloc;

#[cfg(feature = "acpi")]
pub mod acpi;
mod arch;
pub mod boot;
#[cfg(feature = "dwmac")]
pub mod dwmac;
#[cfg(feature = "esp-fs")]
pub mod esp_fs;
#[cfg(feature = "fdt")]
pub mod fdt;
#[cfg(feature = "idt")]
pub mod gicv3;
#[cfg(feature = "alloc")]
pub mod heap;
#[cfg(feature = "idt")]
pub mod idt;
#[cfg(feature = "ipv6")]
pub mod ipv6;
#[cfg(feature = "l2-fabric")]
pub mod l2;
#[cfg(feature = "nfsv3")]
pub mod nfsv3;
#[cfg(feature = "nvdimm")]
pub mod nvdimm;
#[cfg(any(
    feature = "nvdimm",
    feature = "virtio-pmem",
    feature = "pvh",
    feature = "fdt",
    feature = "pci",
    feature = "idt",
    feature = "alloc",
    feature = "dma",
    feature = "dwmac"
))]
pub mod paging;
#[cfg(feature = "virtio-pmem")]
pub mod pmem;
#[cfg(feature = "pvh")]
pub mod pvh;
#[cfg(feature = "rng")]
pub mod rng;
pub mod serial;
#[cfg(feature = "smp")]
pub mod smp;
#[cfg(feature = "time")]
pub mod time;
#[cfg(any(
    feature = "ipv6",
    feature = "l2-fabric",
    feature = "virtio-pmem",
    all(feature = "rng", feature = "pci", feature = "dma")
))]
pub mod virtio;

pub use chaos_crc32 as crc32;
#[cfg(feature = "dma")]
pub use chaos_dma as dma;
#[cfg(feature = "gpu-bmg")]
pub use chaos_drv_bmg as bmg;
#[cfg(feature = "gpu-ga102")]
pub use chaos_drv_ga102 as ga102;
#[cfg(feature = "gpu-gb202")]
pub use chaos_drv_gb202 as gb202;
#[cfg(feature = "ivshmem")]
pub use chaos_ipc as ipc;
#[cfg(feature = "pci")]
pub use chaos_pci as pci;
pub use r_efi;

/// Compile-time feature flags active in this `chaOS` build.
pub mod features {
    pub const SERIAL: bool = cfg!(feature = "serial");
    pub const ACPI: bool = cfg!(feature = "acpi");
    pub const PVH: bool = cfg!(feature = "pvh");
    pub const FDT: bool = cfg!(feature = "fdt");
    pub const ALLOC: bool = cfg!(feature = "alloc");
    pub const TIME: bool = cfg!(feature = "time");
    pub const RNG: bool = cfg!(feature = "rng");
    pub const IDT: bool = cfg!(feature = "idt");
    pub const NVDIMM: bool = cfg!(feature = "nvdimm");
    pub const SMP: bool = cfg!(feature = "smp");
    pub const PCI: bool = cfg!(feature = "pci");
    pub const DMA: bool = cfg!(feature = "dma");
    pub const ESP_FS: bool = cfg!(feature = "esp-fs");
    pub const IVSHMEM: bool = cfg!(feature = "ivshmem");
    pub const IPV6: bool = cfg!(feature = "ipv6");
    pub const UDP: bool = cfg!(feature = "udp");
    pub const NFSV3: bool = cfg!(feature = "nfsv3");
    pub const L2_FABRIC: bool = cfg!(feature = "l2-fabric");
    pub const DWMAC: bool = cfg!(feature = "dwmac");
    pub const VIRTIO_PMEM: bool = cfg!(feature = "virtio-pmem");
    pub const GPU_GB202: bool = cfg!(feature = "gpu-gb202");
    pub const GPU_GA102: bool = cfg!(feature = "gpu-ga102");
    pub const GPU_BMG: bool = cfg!(feature = "gpu-bmg");

    /// Printable summary of compiled-in features shown at boot.
    pub struct Summary;

    impl core::fmt::Display for Summary {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            let yn = |b: bool| if b { "on" } else { "off" };
            write!(
                f,
                "serial={} acpi={} pvh={} fdt={} alloc={} time={} rng={} idt={} nvdimm={} smp={} pci={} dma={} esp-fs={} ivshmem={} ipv6={} udp={} nfsv3={} l2={} dwmac={} pmem={} gb202={} ga102={} bmg={}",
                yn(SERIAL),
                yn(ACPI),
                yn(PVH),
                yn(FDT),
                yn(ALLOC),
                yn(TIME),
                yn(RNG),
                yn(IDT),
                yn(NVDIMM),
                yn(SMP),
                yn(PCI),
                yn(DMA),
                yn(ESP_FS),
                yn(IVSHMEM),
                yn(IPV6),
                yn(UDP),
                yn(NFSV3),
                yn(L2_FABRIC),
                yn(DWMAC),
                yn(VIRTIO_PMEM),
                yn(GPU_GB202),
                yn(GPU_GA102),
                yn(GPU_BMG),
            )
        }
    }
}

/// Hardware and memory handles constructed by `chaOS` and handed to [`Module::run`].
pub struct BootContext {
    pub mmap_entries: usize,
    #[cfg(any(feature = "pvh", feature = "fdt"))]
    pub cmdline: Option<&'static str>,
    #[cfg(feature = "pvh")]
    pub initrd: Option<&'static [u8]>,
    #[cfg(feature = "fdt")]
    pub fdt: Option<fdt::FdtInfo>,
    #[cfg(feature = "alloc")]
    pub heap: heap::HeapInfo,
    #[cfg(feature = "time")]
    pub clock: time::ClockInfo,
    #[cfg(feature = "rng")]
    pub rng: rng::RngInfo,
    #[cfg(feature = "idt")]
    pub idt: idt::IdtInfo,
    #[cfg(feature = "nvdimm")]
    pub nvdimm: nvdimm::NvdimmInventory,
    #[cfg(feature = "smp")]
    pub smp: Option<smp::SmpTopology>,
    #[cfg(feature = "pci")]
    pub ecam: Option<chaos_pci::Ecam>,
    #[cfg(feature = "dma")]
    pub dma: chaos_dma::DmaAllocator,
    #[cfg(feature = "esp-fs")]
    pub(crate) staged_files: esp_fs::StagedFileTable,
    #[cfg(feature = "ivshmem")]
    pub ivshmem: Option<&'static chaos_ipc::ShmLayout>,
    #[cfg(feature = "ipv6")]
    pub net: Option<ipv6::NetStack<ipv6::NetDevice>>,
    #[cfg(feature = "l2-fabric")]
    pub l2: Option<l2::L2Fabric>,
    #[cfg(feature = "virtio-pmem")]
    pub pmem_dev: Option<pmem::PmemDevice>,
}

impl BootContext {
    /// Return a `core::fmt::Write` sink backed by COM1 (or a no-op if `serial` is off).
    pub fn log_writer(&self) -> serial::LogWriter {
        serial::LogWriter
    }

    /// Retrieve a file staged from the UEFI ESP before `ExitBootServices()`.
    #[cfg(feature = "esp-fs")]
    pub fn staged_file(&self, path: &str) -> Option<&'static [u8]> {
        self.staged_files.get(path)
    }

    #[cfg(feature = "esp-fs")]
    pub fn staged_file_count(&self) -> usize {
        self.staged_files.count()
    }
}

/// Trait implemented by every application unikernel module running on `chaOS`.
pub trait Module {
    /// Short module name displayed in the boot banner.
    const NAME: &'static str;
    /// Module version string.
    const VERSION: &'static str = "0.1.0";
    /// Optional UEFI ESP paths (`\EFI\...`) staged into RAM before `ExitBootServices()`.
    const STAGED_FILES: &'static [&'static str] = &[];

    /// Main Ring-0 entry point executed after `chaOS` initializes enabled features.
    fn run(ctx: &mut BootContext) -> !;
}

/// Halt the CPU cleanly with interrupts disabled.
pub fn halt() -> ! {
    boot::halt_forever()
}

/// Power off the machine cleanly (PSCI `SYSTEM_OFF` on AArch64; halts on other targets).
pub fn shutdown() -> ! {
    #[cfg(target_arch = "aarch64")]
    {
        arch::psci_system_off()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        boot::halt_forever()
    }
}

/// Rust callback invoked on a secondary AArch64 CPU after EL1/MMU/stack/`VBAR_EL1` setup.
#[cfg(target_arch = "aarch64")]
pub use arch::SecondaryEntryFn;

/// Register the Rust callback invoked when a secondary AArch64 core enters [`secondary_entry_paddr`].
#[cfg(target_arch = "aarch64")]
pub fn set_secondary_entry(cb: SecondaryEntryFn) {
    arch::set_secondary_entry(cb);
}

/// Return the physical entry address of the AArch64 secondary-core boot trampoline
/// for passing to [`psci_cpu_on`].
#[cfg(target_arch = "aarch64")]
pub fn secondary_entry_paddr() -> u64 {
    arch::secondary_entry_paddr()
}

/// Power on a secondary AArch64 CPU core via PSCI `CPU_ON` (`0xC400_0003`).
///
/// Returns `0` (`PSCI_SUCCESS`) on success or a negative PSCI error code.
#[cfg(target_arch = "aarch64")]
pub fn psci_cpu_on(target_mpidr: u64, entry_paddr: u64, context_id: u64) -> i64 {
    arch::psci_cpu_on(target_mpidr, entry_paddr, context_id)
}

/// Power off the calling AArch64 CPU core cleanly via PSCI `CPU_OFF` (`0x8400_0002`).
#[cfg(target_arch = "aarch64")]
pub fn psci_cpu_off() -> ! {
    arch::psci_cpu_off()
}

/// Sleep the CPU in Ring-0 `hlt` for up to `us` microseconds via the Local APIC one-shot timer.
///
/// Falls back to `core::hint::spin_loop()` when `idt` or the LAPIC timer is unavailable.
#[inline]
pub fn idle_us(us: u64) -> bool {
    #[cfg(feature = "idt")]
    {
        idt::idle_wait_us(us)
    }
    #[cfg(not(feature = "idt"))]
    {
        let _ = us;
        core::hint::spin_loop();
        false
    }
}

/// Bind a [`Module`] implementation as either UEFI (`BOOTX64.EFI`) or direct PVH (`-kernel chaos.elf`).
#[macro_export]
macro_rules! entry {
    ($module_ty:ty) => {
        #[cfg(any(target_os = "uefi", target_os = "none"))]
        #[panic_handler]
        fn __chaos_panic(info: &core::panic::PanicInfo) -> ! {
            $crate::kprintln!("[chaOS PANIC] {}", info);
            $crate::halt()
        }

        #[cfg(target_os = "uefi")]
        #[unsafe(no_mangle)]
        pub unsafe extern "efiapi" fn efi_main(
            image_handle: $crate::r_efi::efi::Handle,
            system_table: *mut $crate::r_efi::efi::SystemTable,
        ) -> $crate::r_efi::efi::Status {
            unsafe { $crate::boot::start::<$module_ty>(image_handle, system_table) }
        }

        #[cfg(all(target_arch = "x86_64", target_os = "none", feature = "pvh"))]
        #[unsafe(no_mangle)]
        pub extern "sysv64" fn __chaos_pvh_main(start_info_paddr: u64) -> ! {
            $crate::boot::start_pvh::<$module_ty>(start_info_paddr)
        }

        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        #[unsafe(no_mangle)]
        pub extern "C" fn __chaos_aarch64_main(dtb_paddr: u64, boot_el: u64) -> ! {
            $crate::boot::start_aarch64::<$module_ty>(dtb_paddr, boot_el)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::features;

    extern crate alloc;
    use alloc::format;

    #[test]
    fn feature_summary_reflects_compile_flags() {
        let s = format!("{}", features::Summary);
        assert!(s.contains(if features::PVH { "pvh=on" } else { "pvh=off" }));
        assert!(s.contains(if features::ALLOC {
            "alloc=on"
        } else {
            "alloc=off"
        }));
        assert!(s.contains(if features::TIME {
            "time=on"
        } else {
            "time=off"
        }));
        assert!(s.contains(if features::RNG { "rng=on" } else { "rng=off" }));
        assert!(s.contains(if features::IDT { "idt=on" } else { "idt=off" }));
        assert!(s.contains(if features::NVDIMM {
            "nvdimm=on"
        } else {
            "nvdimm=off"
        }));
        assert!(s.contains(if features::SMP { "smp=on" } else { "smp=off" }));
        assert!(s.contains(if features::IPV6 {
            "ipv6=on"
        } else {
            "ipv6=off"
        }));
        assert!(s.contains(if features::UDP { "udp=on" } else { "udp=off" }));
        assert!(s.contains(if features::NFSV3 {
            "nfsv3=on"
        } else {
            "nfsv3=off"
        }));
        assert!(s.contains(if features::GPU_GB202 {
            "gb202=on"
        } else {
            "gb202=off"
        }));
        assert!(s.contains(if features::GPU_GA102 {
            "ga102=on"
        } else {
            "ga102=off"
        }));
        assert!(s.contains(if features::GPU_BMG {
            "bmg=on"
        } else {
            "bmg=off"
        }));
    }
}
