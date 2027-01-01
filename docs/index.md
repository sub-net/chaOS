---
title: "chaOS Ring-0 Rust Unikernel"
summary: "Modular bare-metal Ring-0 / EL1 Rust unikernel OS with compile-time Cargo feature selection, zero syscalls, and PVH/UEFI/AArch64 boot."
nav_group: "Core Runtime"
nav_order: 10
tags: ["chaos", "unikernel", "no_std", "rust", "ring-0"]
slug: "overview"
---

# chaOS Ring-0 Rust Unikernel

**chaOS** is a modular `#![no_std]` bare-metal Ring-0 (`x86_64`) and EL1 (`aarch64`) Rust unikernel workspace. Each appliance compiles as its own module repository, enables only the Cargo features it needs, and implements `chaos::Module`.

## Design Summary

- **Zero guest OS overhead:** No Linux kernel, no libc, no syscall boundary, and no dynamic linker inside the guest VM.
- **Compile-time surface:** 23 Cargo feature flags in the `chaos` crate select hardware discovery, memory allocators, networking, persistent memory, IPC, and GPU drivers.
- **Workspace crates (10):** `chaos`, `chaos-crc32`, `chaos-ipc`, `chaos-pci`, `chaos-dma`, `chaos-drv-nvgsp`, `chaos-drv-gb202`, `chaos-drv-ga102`, `chaos-drv-bmg`, and `chaos-nfsv3`.
- **Boot targets:**
  - `x86_64-unknown-none` direct PVH ELF (`-kernel chaos.elf`, `~57-61 ms` cold KVM boot, `1 GiB` huge pages).
  - `x86_64-unknown-uefi` (`BOOTX64.EFI` for OVMF, IPv6 HTTP Boot, and PXE6).
  - `aarch64-unknown-none` EL1 bare-metal `Image` for QEMU `virt` and Rockchip RK3588.

## Workspace Map

| Crate | Responsibility |
| :--- | :--- |
| `crates/chaos` | UEFI, PVH, and AArch64 EL1 runtime, `Module` trait, `BootContext`, `fdt`, `gicv3`, `dwmac`, heap, clocks, RNG, interrupts, NFIT/MADT, VirtIO-net (`smoltcp`), VirtIO-pmem, raw `l2/` fabric, and `entry!` macro |
| `crates/chaos-crc32` | `no_std` IEEE 802.3 CRC32 (PCLMULQDQ/AVX-512, AArch64 `FEAT_CRC32`, slice-by-8 fallback) and CRC-32/MPEG-2 |
| `crates/chaos-ipc` | Lock-free SPSC shared-memory protocol and seqlock telemetry header shared with Linux host proxies over `ivshmem-plain` |
| `crates/chaos-pci` | Recursive PCIe ECAM bridge scanner, 64-bit BAR prober, firmware-less BAR assignment (`assign_unmapped_bars`), and volatile MMIO helpers |
| `crates/chaos-dma` | Physical DMA allocator, Radix-3 page-table builder, and AArch64 cache maintenance |
| `crates/chaos-drv-nvgsp` | Shared clean-room MITNC-1.1 NVIDIA GSP-RM core (`msgq`, `gsp_session`, `sequencer`, `rm_client`, `telemetry`, `vram`, `gpu`) |
| `crates/chaos-drv-gb202` | Clean-room MITNC-1.1 NVIDIA Blackwell GB202 driver (no firmware committed) |
| `crates/chaos-drv-ga102` | Clean-room MITNC-1.1 NVIDIA Ampere GA102 driver (no firmware committed) |
| `crates/chaos-drv-bmg` | Clean-room MITNC-1.1 Intel Arc Battlemage `BMG-G31` / `BMG-G21` driver (no firmware committed) |
| `crates/chaos-nfsv3` | Pure `no_std` + `alloc` ONC-RPC v2, RPCBIND v3/v4, MOUNT v3, and pipelined NFSv3 client over IPv6 TCP |

## Public Ecosystem

- **GPU inference engines:** [chaOS-sn-mc-blackwell](/chaos/blackwell), [chaOS-sn-mc-ampere](/chaos/ampere), and [chaOS-sn-mc-battlemage](/chaos/battlemage).
- **Network appliances:** [chaOS-kv](/chaos/kv) (IPv6 RESP2 + NVDIMM WAL + raw L2 replication) and [chaOS-anubis](/chaos/anubis) (HAProxy SPOE v2.0 PoW gate).
- **Benchmarks and deployment:** [chaos-llm-bench](/chaos/llm-bench) and [chaOS-ansible-snippets](/infra/ansible-snippets).
- **Deep dives:** [Boot](/chaos/boot-and-memory), [Features](/chaos/modules-and-features), [IPC](/chaos/ipc-and-dataplanes), [L2 & NFSv3](/chaos/l2-fabric-and-nfsv3), [GPU Stack](/chaos/gpu-driver-stack).
- **Robotics:** [chaOS-as2-movesets](/robotics/as2-movesets) (Unitree AS2 RL movesets and MuJoCo WASM proving ground).

## Minimal Module Example

```toml
[dependencies]
chaos = { git = "https://git.exil.es/chaos/chaOS", default-features = false, features = ["serial", "acpi", "alloc", "time", "rng", "idt", "virtio-pmem", "ipv6"] }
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

## Verification Commands

```bash
cargo test --workspace --all-features
./scripts/qemu-proof.sh
./scripts/qemu-blobd-proof.sh
./scripts/qemu-pvh-proof.sh
./scripts/qemu-aarch64-selftest.sh
```

Portal: [https://chaos.sub-net.at/os](https://chaos.sub-net.at/os)
