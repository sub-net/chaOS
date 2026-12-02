# chaOS

Modular bare-metal Ring-0 Rust unikernel OS with compile-time feature selection.

Each application is a separate Rust module repository. You pick the `chaOS` Cargo features your appliance needs (for example `idt`, `nvdimm`, `smp`, `ipv6` on or off, `ivshmem`, `gpu-gb202`, `virtio-pmem`), implement `chaos::Module`, and compile one self-contained `BOOTX64.EFI` binary.

## Feature Flags

| Feature | Default | Subsystem |
| :--- | :--- | :--- |
| `serial` | yes | COM1 (`0x3F8`) 16550 UART logger (`chaos::kprintln!`) |
| `acpi` | yes | ACPI RSDP, XSDT/RSDT, and MCFG table discovery |
| `idt` | no | Ring-0 x86_64 GDT, TSS (IST1 `#DF` stack), and `#PF`/`#GP`/`#UD`/`#DF` COM1 fault handler |
| `nvdimm` | no | ACPI `NFIT` System Physical Address (SPA) persistent-memory aperture discovery |
| `smp` | no | ACPI `MADT` (`APIC`) Local APIC / x2APIC / I/O APIC multi-core topology discovery |
| `pci` | no | PCIe ECAM enumeration, 64-bit BAR prober, and MMIO regions |
| `dma` | no | Physical DMA bump allocator harvested from UEFI RAM and Radix-3 page tables |
| `esp-fs` | no | Generic pre-`ExitBootServices()` UEFI ESP file staging |
| `ivshmem` | no | QEMU `ivshmem-plain` discovery and lock-free SPSC IPC (`chaos-ipc`) |
| `ipv6` | no | Opt-in IPv6-first networking hook (`virtio-net` discovery) |
| `virtio-pmem` | no | Opt-in zero-copy host weight/file mapping hook |
| `gpu-gb202` | no | Clean-room MIT NVIDIA Blackwell GB202 driver (`chaos-drv-gb202`: FSP COT, GSP-RM MSGQ, LIBOS logs) |

## Write a Module

```toml
[dependencies]
chaos = { git = "https://github.com/sub-net/chaOS", default-features = false, features = ["serial", "acpi", "idt", "nvdimm", "smp"] }
```

```rust
#![no_std]
#![no_main]

struct MyAppliance;

impl chaos::Module for MyAppliance {
    const NAME: &'static str = "my-appliance";

    fn run(ctx: &mut chaos::BootContext) -> ! {
        chaos::kprintln!("running on chaOS (ipv6={})", chaos::features::IPV6);
        chaos::halt()
    }
}

chaos::entry!(MyAppliance);
```

## Workspace Crates

- `crates/chaos` — core UEFI Ring-0 runtime, `Module` trait, `BootContext`, IDT/NFIT/MADT subsystems, and `entry!` macro.
- `crates/chaos-ipc` — `no_std` lock-free SPSC shared-memory protocol shared with host tools.
- `crates/chaos-pci` — `no_std` PCIe ECAM scanner, 64-bit BAR prober, and volatile MMIO wrapper.
- `crates/chaos-dma` — `no_std` physical DMA allocator and Radix-3 page-table builder.
- `crates/chaos-drv-gb202` — clean-room MIT NVIDIA Blackwell GB202 driver (no proprietary firmware committed).

## Test Feature Combinations

```bash
cargo test --workspace --all-features
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,idt,nvdimm,smp"
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,pci,dma,esp-fs,ivshmem,gpu-gb202"
./scripts/qemu-proof.sh
```
