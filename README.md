# chaOS

Modular bare-metal Ring-0 / EL1 Rust unikernel OS with compile-time feature selection.

Community portal: [https://chaos.exil.es](https://chaos.exil.es) (chaOS modules, Unitree AS2 movesets, AI / `Sub*` algorithms).

Each application is a separate Rust module repository. Pick the `chaOS` Cargo features your appliance needs and implement `chaos::Module`. Compile for `x86_64` (UEFI `BOOTX64.EFI` or direct-boot PVH `-kernel chaos.elf`) or `aarch64` (bare-metal EL1 `-kernel Image`).

## Public chaOS Projects

### Appliances & GPU Modules

- [chaOS-sn-mc-blackwell](https://git.exil.es/chaos/chaOS-sn-mc-blackwell) — Ring-0 LLM and vision engine for NVIDIA Blackwell (`GB202`, RTX 5090 / RTX PRO 6000), no CUDA.
- [chaOS-sn-mc-ampere](https://git.exil.es/chaos/chaOS-sn-mc-ampere) — Ring-0 LLM engine for NVIDIA Ampere (`GA102`, RTX 3080 / RTX 3090), no CUDA.
- [chaOS-sn-mc-battlemage](https://git.exil.es/chaos/chaOS-sn-mc-battlemage) — Ring-0 GPU module for Intel Arc Pro B70 / Battlemage (`BMG-G31` / Xe2-HPG) on Proxmox VE.
- [chaOS-kv](https://git.exil.es/chaos/chaOS-kv) — Ring-0 IPv6 RESP2 (Redis-compatible) in-memory and NVDIMM-persistent KV store.
- [chaOS-anubis](https://git.exil.es/chaos/chaOS-anubis) — Ring-0 PVH unikernel anti-bot proof-of-work gate with HAProxy SPOE v2.0 and raw L2 replay.

### Benchmarks & Deployment

- [chaos-llm-bench](https://git.exil.es/chaos/chaos-llm-bench) — Zero-dependency OpenAI-compatible LLM benchmark, `tok/s/W` power telemetry, and parity kit.
- [chaOS-ansible-snippets](https://git.exil.es/chaos/chaOS-ansible-snippets) — MITNC-1.1 Ansible snippets for IPv6 UEFI HTTP/PXE boot, Proxmox VFIO, NVDIMM, and `ivshmem-plain`.

### Robotics & RL

- [chaOS-as2-movesets](https://git.exil.es/chaos/chaOS-as2-movesets) — Open Apache-2.0 library of 16 verified Unitree AS2 locomotion, recovery, climb, posture, and acrobatic RL movesets (`ONNX` + FP16 `.mlp.bin`), with an interactive MuJoCo WASM browser playground at [otb6.at/lab](https://otb6.at/lab/).

## Feature Flags

| Feature | Default | Subsystem |
| :--- | :--- | :--- |
| `serial` | yes | UART serial logger (`chaos::kprintln!`): x86_64 COM1 (`0x3F8`) 16550, aarch64 PL011 (DW8250 on RK3588) |
| `acpi` | yes | ACPI RSDP, XSDT/RSDT, MCFG, NFIT, MADT, and FADT discovery |
| `pvh` | no | Direct `x86_64`-only PVH ELF boot (`-kernel`, `x86_64-unknown-none`) with 1 GiB huge-page identity map, `-append` cmdline, and `-initrd` payload |
| `fdt` | no | Devicetree (FDT/DTB) hardware discovery for bare-metal `aarch64` (`-kernel Image`: memory, `/chosen/bootargs`, PSCI, PCIe, GICv3, CPUs) |
| `alloc` | no | Opt-in Ring-0 `#[global_allocator]` (`linked_list_allocator`) over harvested RAM (`Vec`, `HashMap`, socket buffers) |
| `time` | no | Calibrated monotonic nanosecond clock (`chaos::time::now_ns()`): x86_64 `RDTSC` (CPUID/KVM/ACPI PM/PIT) or aarch64 `CNTVCT_EL0` / `CNTFRQ_EL0` |
| `rng` | no | Hardware entropy (`RDSEED`, `RDRAND`, `virtio-rng`) for TCP ISNs and keyed hash maps |
| `idt` | no | Exception and IRQ handling: x86_64 GDT/TSS/IDT (`#PF`/`#GP`/`#UD`/`#DF`) or aarch64 `VBAR_EL1`, GICv3, and Generic Timer PPI |
| `nvdimm` | no | ACPI `NFIT` SPA persistent-memory discovery with mapped `&'static [u8]` zero-copy aperture |
| `smp` | no | Multi-core topology: x86_64 ACPI `MADT` (LAPIC/x2APIC/I/O APIC) or aarch64 FDT `/cpus` + PSCI `CPU_ON` |
| `dwmac` | no | Synopsys DWMAC 4.20a / Rockchip RK3588 GMAC Ethernet driver (Clause-22 MDIO, `smoltcp` + `l2-fabric`) |
| `pci` | no | Recursive PCIe ECAM bridge enumeration, 64-bit BAR prober, and MMIO regions |
| `dma` | no | Physical DMA bump allocator harvested from RAM and Radix-3 page tables |
| `esp-fs` | no | Generic pre-`ExitBootServices()` UEFI ESP file staging |
| `ivshmem` | no | QEMU `ivshmem-plain` discovery and lock-free SPSC IPC (`chaos-ipc`) |
| `ipv6` | no | VirtIO-net 1.0 RX/TX virtqueues (MTU 1500..=9000) over `chaos-dma` + `smoltcp` IPv6 (EUI-64, static CIDR / NDP / SLAAC, plain TCP) |
| `udp` | no | Opt-in IPv6 UDP sockets (`smoltcp/socket-udp`) for QUIC, DNS, or custom UDP game netcode |
| `nfsv3` | no | Pure-Rust IPv6 TCP NFSv3 client (`chaos-nfsv3`: RPCBIND v3 `tcp6`, MOUNT v3, privileged ports `< 1024`, symlink-aware `lookup_path`, `READDIRPLUS`, and pipelined `stream_file` for multi-GiB LLM weight loading) |
| `l2-fabric` | no | Zero-IP raw Layer-2 Ethernet fabric over VirtIO-net 1.0 (EtherType `0x88B5`, CRC32, MTU 1500..=9000, up to 8,980 B/frame) for dedicated switch-ASIC L2 VLAN replication/RPC |
| `virtio-pmem` | no | `virtio-pmem` zero-copy mapped `&'static [u8]` host aperture driver |
| `gpu-gb202` | no | Clean-room MITNC-1.1 NVIDIA Blackwell GB202 driver (`chaos-drv-gb202`: FSP COT, GSP-RM MSGQ, async Copy Engine `0xCAB5`, Compute `0xCEC0`, 8,192-slot GDDR7 SKED-chained QMD v5.0 graphs) |
| `gpu-ga102` | no | Clean-room MITNC-1.1 NVIDIA Ampere GA102 driver (`chaos-drv-ga102`: BAR0 PRAMIN, 5-level MMU V2, SM Speed-Select probe, `0xC7C0` QMD v3.0 descriptors) |
| `gpu-bmg` | no | Clean-room MITNC-1.1 Intel Arc Battlemage Xe2-HPG / BMG-G31 driver (`chaos-drv-bmg`: `GMD_ID`, Forcewake, GuC WOPCM/DMA, CTB) |

## Write a Module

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

## Direct PVH Boot (~60 ms Cold VM Boot + 1 GiB Huge Pages)

Enable the `pvh` feature and build for `x86_64-unknown-none` using `crates/chaos/pvh.ld` to skip OVMF/UEFI and FAT32 ESP staging completely:

- **Cold boot:** ~57–61 ms on QEMU KVM Q35 + SeaBIOS (`-kernel`, `-vga none`, `romfile=`, `+invtsc`) vs. 1.2–2.2 s on OVMF.
- **Runtime TLB:** `_pvh_start` builds a **1 GiB huge-page identity map** covering 0..512 GiB (1 TLB entry per GiB; automatic 2 MiB fallback when `pdpe1gb` is absent), with full Q35 64-bit PCIe/VFIO BAR allocation intact.
- **Payloads without ESP:** Pass kernel parameters via `-append` (`ctx.cmdline`) and firmware/config blobs via `-initrd` (`ctx.initrd`).

```bash
rustup target add x86_64-unknown-none
RUSTFLAGS="-C link-arg=-Tcrates/chaos/pvh.ld -C relocation-model=static -C llvm-args=-align-all-functions=5" \
  cargo build --release -p chaos --example pvh_bench \
    --target x86_64-unknown-none --no-default-features \
    --features "serial,acpi,pvh,alloc,time,rng,idt,nvdimm,smp,pci,dma,ivshmem,virtio-pmem,ipv6"
```

On Proxmox VE, keep `bios: seabios`, `machine: q35`, `vga: none`, `cpu: host,flags=+invtsc`, and launch via `args: -kernel /path/to/chaos.elf -initrd /path/to/payload.bin -append "..."`.

## AArch64 Direct Boot (QEMU virt & Bare-Metal EL1)

Enable `fdt` and build for `aarch64-unknown-none` to emit a bare-metal ARM64 `Image`.

- **Boot path:** Drops from EL2 to EL1, enables FP/NEON (`CPACR_EL1`), installs 4-level identity MMU tables, and parses the DTB in `x0`.
- **QEMU `virt` (`crates/chaos/aarch64-virt.ld`):** Links at `0x4020_0000` with PL011 UART, GICv3, GPEX PCIe VirtIO, and PSCI `SYSTEM_OFF`.
- **Rockchip RK3588 (`crates/chaos/aarch64-rk3588.ld`):** Links at `0x0040_0000` for U-Boot `booti`, auto-selecting DW8250 UART from `/chosen/stdout-path`, GICv3, and `dwmac`.

```bash
rustup target add aarch64-unknown-none
# QEMU virt (PL011, GICv3, SMP, VirtIO-net/rng)
RUSTFLAGS="-C link-arg=-Tcrates/chaos/aarch64-virt.ld -C relocation-model=static" \
  cargo build --release -p chaos --example aarch64_selftest \
    --target aarch64-unknown-none --no-default-features \
    --features "serial,fdt,alloc,time,rng,idt,smp,pci,dma,ipv6,udp"
llvm-objcopy -O binary target/aarch64-unknown-none/release/examples/aarch64_selftest chaos-virt.bin
# Rockchip RK3588 (U-Boot booti, DW8250, GICv3, DWMAC GMAC)
RUSTFLAGS="-C link-arg=-Tcrates/chaos/aarch64-rk3588.ld -C relocation-model=static" \
  cargo build --release -p chaos --example aarch64_selftest \
    --target aarch64-unknown-none --no-default-features \
    --features "serial,fdt,alloc,time,rng,idt,smp,dma,ipv6,udp,dwmac"
llvm-objcopy -O binary target/aarch64-unknown-none/release/examples/aarch64_selftest chaos-rk3588.bin
```

## Workspace Crates

- `crates/chaos` — multi-arch `arch::{x86_64, aarch64}` UEFI, PVH, and AArch64 EL1 runtime, `Module` trait, `BootContext`, `fdt`, `gicv3`, `dwmac`, heap/time/rng/IDT/VBAR/NFIT/MADT/VirtIO-net (`smoltcp`)/VirtIO-pmem subsystems, `l2/` raw fabric, and `entry!` macro.
- `crates/chaos-crc32` — `no_std` IEEE 802.3 CRC32 (x86_64 PCLMULQDQ/AVX-512, AArch64 `FEAT_CRC32`, slice-by-8 fallback) and CRC-32/MPEG-2 (`crc32_mpeg2_words`).
- `crates/chaos-ipc` — `no_std` lock-free SPSC shared-memory protocol shared with host tools.
- `crates/chaos-pci` — `no_std` recursive PCIe ECAM bridge scanner, 64-bit BAR prober, firmware-less BAR assignment (`assign_unmapped_bars`), and volatile MMIO wrapper.
- `crates/chaos-dma` — `no_std` physical DMA allocator, Radix-3 page-table builder (`simd_x86_64.rs`, NEON `simd_aarch64.rs`), and AArch64 cache maintenance.
- `crates/chaos-drv-nvgsp` — shared clean-room MITNC-1.1 NVIDIA GSP-RM core (`msgq`, `gsp_session`, `sequencer`, `rm_client`, `telemetry`, `vram`, `gpu`) used by both `chaos-drv-gb202` and `chaos-drv-ga102`.
- `crates/chaos-drv-gb202` — clean-room MITNC-1.1 NVIDIA Blackwell GB202 driver (no proprietary firmware committed).
- `crates/chaos-drv-ga102` — clean-room MITNC-1.1 NVIDIA Ampere GA102 driver (no proprietary firmware committed).
- `crates/chaos-drv-bmg` — clean-room MITNC-1.1 Intel Arc Battlemage Xe2-HPG / BMG-G31 driver (no proprietary firmware committed).
- `crates/chaos-nfsv3` — pure `no_std` + `alloc` ONC-RPC v2, RPCBIND v3/v4, MOUNT v3, and pipelined NFSv3 client (`nfs/{mod,types,pipeline,readdir}.rs`).

## Test Feature Combinations & Live QEMU Proofs

```bash
cargo test --workspace --all-features
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,alloc,time,rng,idt,nvdimm,smp,virtio-pmem,ipv6"
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,pci,dma,esp-fs,ivshmem,gpu-gb202"
cargo check -p chaos --target x86_64-unknown-uefi --no-default-features --features "serial,acpi,pci,dma,esp-fs,ivshmem,gpu-ga102"
cargo check -p chaos --target aarch64-unknown-none --no-default-features --features "serial,fdt,alloc,time,rng,idt,smp,pci,dma,ipv6,udp"
cargo check -p chaos --target aarch64-unknown-none --no-default-features --features "serial,fdt,alloc,time,rng,idt,smp,dma,ipv6,udp,dwmac"
./scripts/qemu-proof.sh
./scripts/qemu-blobd-proof.sh
./scripts/qemu-pvh-proof.sh
./scripts/qemu-aarch64-selftest.sh
```

> **Contributing:** Development happens on [git.exil.es](https://git.exil.es) (GitHub is a mirror). If you want to contribute to this project, email **florian.berthold@sub-net.at** to request a `git.exil.es` account.
