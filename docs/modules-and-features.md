---
title: "Modules and Cargo Feature Matrix"
summary: "Complete 23-flag Cargo feature matrix for crates/chaos, dependency edges, and example build targets."
nav_group: "Core Runtime"
nav_order: 30
tags: ["chaos", "features", "cargo", "modules"]
slug: "modules-and-features"
---

# Modules and Cargo Feature Matrix

Every chaOS application disables default features when needed and opts into exact subsystems from `crates/chaos/Cargo.toml`.

## Complete Feature Matrix (23 Flags)

| Feature | Default | Implied Dependencies | Subsystem |
| :--- | :---: | :--- | :--- |
| `serial` | yes | — | UART serial logger (`chaos::kprintln!`): x86_64 COM1 (`0x3F8`) 16550, aarch64 PL011 / DW8250 |
| `acpi` | yes | — | ACPI `RSDP` -> `XSDT`/`RSDT` -> `MCFG`, `NFIT`, `MADT`, and `FADT` discovery |
| `alloc` | no | `linked_list_allocator`, `smoltcp?/alloc` | Opt-in Ring-0 `#[global_allocator]` over harvested RAM (`Vec`, `HashMap`, socket buffers) |
| `time` | no | — | Calibrated monotonic clock (`chaos::time::now_ns()`): x86_64 `RDTSC` or aarch64 `CNTVCT_EL0` / `CNTFRQ_EL0` |
| `rng` | no | — | Hardware entropy (`RDSEED`, `RDRAND`, `virtio-rng`) for TCP ISNs and keyed hash maps |
| `pvh` | no | — | Direct `x86_64` PVH ELF boot (`-kernel chaos.elf`, `1 GiB` huge-page identity map, `-append`, `-initrd`) |
| `fdt` | no | — | Devicetree (FDT/DTB) discovery for bare-metal `aarch64` (`-kernel Image`) |
| `idt` | no | — | Exception/IRQ handling: x86_64 GDT, TSS (`IST1 #DF`), IDT (`#PF`/`#GP`/`#UD`/`#DF`) or aarch64 `VBAR_EL1` + GICv3 |
| `nvdimm` | no | `acpi` | ACPI `NFIT` persistent-memory SPA discovery with mapped `&'static [u8]` aperture |
| `smp` | no | — | Multi-core topology: x86_64 ACPI `MADT` or aarch64 FDT `/cpus` + PSCI `CPU_ON` |
| `dwmac` | no | `dma` | Synopsys DWMAC 4.20a / Rockchip RK3588 GMAC Ethernet driver (`smoltcp` + `l2-fabric`) |
| `pci` | no | `chaos-pci` | Recursive PCIe ECAM enumeration, 64-bit BAR prober, and MMIO wrappers |
| `dma` | no | `chaos-dma` | Physical DMA bump allocator and Radix-3 page tables |
| `esp-fs` | no | — | Pre-`ExitBootServices()` UEFI ESP file staging |
| `ivshmem` | no | `pci`, `chaos-ipc` | QEMU `ivshmem-plain` discovery and lock-free SPSC IPC |
| `ipv6` | no | `pci`, `dma`, `time`, `rng`, `smoltcp` | VirtIO-net 1.0 RX/TX virtqueues (MTU `1500..=9000`) + `smoltcp` IPv6/NDP/SLAAC/TCP |
| `udp` | no | `ipv6`, `smoltcp/socket-udp` | Opt-in IPv6 UDP sockets for QUIC, DNS, or game netcode |
| `nfsv3` | no | `ipv6`, `alloc`, `chaos-nfsv3` | Pure-Rust IPv6 TCP NFSv3 client (RPCBIND v3, MOUNT v3, pipelined `stream_file`) |
| `l2-fabric` | no | `pci`, `dma` | Zero-IP raw Layer-2 Ethernet fabric over VirtIO-net 1.0 (EtherType `0x88B5`, MTU `1500..=9000`) |
| `virtio-pmem` | no | `pci` | `virtio-pmem` zero-copy mapped `&'static [u8]` host aperture driver |
| `gpu-gb202` | no | `pci`, `dma`, `chaos-drv-gb202` | Clean-room MITNC-1.1 NVIDIA Blackwell GB202 driver |
| `gpu-ga102` | no | `pci`, `dma`, `chaos-drv-ga102` | Clean-room MITNC-1.1 NVIDIA Ampere GA102 driver |
| `gpu-bmg` | no | `pci`, `dma`, `chaos-drv-bmg` | Clean-room MITNC-1.1 Intel Arc Battlemage (`BMG-G31` / `BMG-G21`) driver |

## Representative Appliance Profiles

- **GPU inference (`ivshmem-only`, zero guest IPv6):** `serial,acpi,pvh,pci,dma,ivshmem,gpu-gb202` (or `gpu-ga102` / `gpu-bmg`). Disabling `ipv6` removes the entire TCP/IP attack surface from the GPU VM.
- **IPv6 stateful appliance (`chaOS-kv`, `chaOS-anubis`):** `serial,acpi,pvh,alloc,time,rng,idt,nvdimm,virtio-pmem,ipv6,l2-fabric`.
- **AArch64 QEMU `virt`:** `serial,fdt,alloc,time,rng,idt,smp,pci,dma,ipv6,udp`.
- **AArch64 RK3588:** `serial,fdt,alloc,time,rng,idt,smp,dma,ipv6,udp,dwmac`.

## Compile-Check Matrix

```bash
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,alloc,time,rng,idt,nvdimm,smp,virtio-pmem,ipv6"
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,pci,dma,esp-fs,ivshmem,gpu-gb202"
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,pci,dma,esp-fs,ivshmem,gpu-ga102"
cargo check -p chaos --target aarch64-unknown-none --no-default-features --features "serial,fdt,alloc,time,rng,idt,smp,pci,dma,ipv6,udp"
cargo check -p chaos --target aarch64-unknown-none --no-default-features --features "serial,fdt,alloc,time,rng,idt,smp,dma,ipv6,udp,dwmac"
```
