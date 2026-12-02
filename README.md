# chaOS

Modular bare-metal Ring-0 Rust unikernel OS with compile-time feature selection.

Each application is a separate Rust module repository. You pick the `chaOS` Cargo features your appliance needs (for example `alloc`, `time`, `rng`, `idt`, `nvdimm`, `smp`, `ipv6`, `ivshmem`, `gpu-gb202`, `virtio-pmem`), implement `chaos::Module`, and compile one self-contained `BOOTX64.EFI` binary.

## Feature Flags

| Feature | Default | Subsystem |
| :--- | :--- | :--- |
| `serial` | yes | COM1 (`0x3F8`) 16550 UART logger (`chaos::kprintln!`) |
| `acpi` | yes | ACPI RSDP, XSDT/RSDT, MCFG, NFIT, MADT, and FADT discovery |
| `alloc` | no | Opt-in Ring-0 `#[global_allocator]` (`linked_list_allocator`) over harvested UEFI RAM (`Vec`, `HashMap`, socket buffers) |
| `time` | no | Calibrated monotonic nanosecond clock (`chaos::time::now_ns()`, CPUID `0x15` / KVM / ACPI PM timer / `0x16` / PIT) |
| `rng` | no | Hardware entropy (`RDSEED`, `RDRAND`, `virtio-rng`) for TCP ISNs and keyed hash maps |
| `idt` | no | Ring-0 x86_64 GDT, TSS (IST1 `#DF` stack), and `#PF`/`#GP`/`#UD`/`#DF` COM1 fault handler |
| `nvdimm` | no | ACPI `NFIT` SPA persistent-memory discovery with mapped `&'static [u8]` zero-copy aperture |
| `smp` | no | ACPI `MADT` (`APIC`) Local APIC / x2APIC / I/O APIC multi-core topology discovery |
| `pci` | no | PCIe ECAM enumeration, 64-bit BAR prober, and MMIO regions |
| `dma` | no | Physical DMA bump allocator harvested from UEFI RAM and Radix-3 page tables |
| `esp-fs` | no | Generic pre-`ExitBootServices()` UEFI ESP file staging |
| `ivshmem` | no | QEMU `ivshmem-plain` discovery and lock-free SPSC IPC (`chaos-ipc`) |
| `ipv6` | no | VirtIO-net 1.0 RX/TX virtqueues (MTU 1500..=9000) over `chaos-dma` + `smoltcp` IPv6 (EUI-64, static CIDR / NDP / SLAAC, plain TCP) |
| `udp` | no | Opt-in IPv6 UDP sockets (`smoltcp/socket-udp`) for QUIC, DNS, or custom UDP game netcode |
| `virtio-pmem` | no | `virtio-pmem` zero-copy mapped `&'static [u8]` host aperture driver |
| `gpu-gb202` | no | Clean-room MIT NVIDIA Blackwell GB202 driver (`chaos-drv-gb202`: FSP COT, GSP-RM MSGQ, LIBOS logs) |
| `gpu-bmg` | no | Clean-room MIT Intel Arc Battlemage Xe2-HPG / BMG-G31 driver (`chaos-drv-bmg`: `GMD_ID`, Forcewake, GuC WOPCM/DMA, CTB) |

## Write a Module

```toml
[dependencies]
chaos = { git = "https://github.com/sub-net/chaOS", default-features = false, features = ["serial", "acpi", "alloc", "time", "rng", "idt", "virtio-pmem", "ipv6"] }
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

- `crates/chaos` — core UEFI Ring-0 runtime, `Module` trait, `BootContext`, heap/time/rng/IDT/NFIT/MADT/VirtIO-net (`smoltcp`)/VirtIO-pmem subsystems, and `entry!` macro.
- `crates/chaos-ipc` — `no_std` lock-free SPSC shared-memory protocol shared with host tools.
- `crates/chaos-pci` — `no_std` PCIe ECAM scanner, 64-bit BAR prober, and volatile MMIO wrapper.
- `crates/chaos-dma` — `no_std` physical DMA allocator and Radix-3 page-table builder.
- `crates/chaos-drv-gb202` — clean-room MIT NVIDIA Blackwell GB202 driver (no proprietary firmware committed).

## Test Feature Combinations & Live QEMU Proofs

```bash
cargo test --workspace --all-features
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,alloc,time,rng,idt,nvdimm,smp,virtio-pmem,ipv6"
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,pci,dma,esp-fs,ivshmem,gpu-gb202"
./scripts/qemu-proof.sh
./scripts/qemu-blobd-proof.sh
```
