---
title: "Boot Modes and Memory Maps"
summary: "Direct x86_64 PVH ELF boot (1 GiB huge pages), UEFI firmware handoff, AArch64 EL1 boot, and linker script layouts."
nav_group: "Core Runtime"
nav_order: 20
tags: ["chaos", "pvh", "uefi", "aarch64", "memory-map", "linker"]
slug: "boot-and-memory"
---

# Boot Modes and Memory Maps

chaOS supports three bare-metal boot paths from a single workspace (`crates/chaos/src/boot.rs`).

## 1. Direct `x86_64` PVH ELF (`feature = "pvh"`)

PVH skips OVMF, `efidisk0`, and FAT32 ESP staging completely. QEMU or Proxmox VE (`bios: seabios`, `machine: q35`, `vga: none`) loads the `x86_64-unknown-none` ELF straight at physical `0x0010_0000` (`1 MiB`) using `crates/chaos/pvh.ld`.

- **Cold boot:** `~57-61 ms` on QEMU KVM Q35 with `+invtsc` (compared to `1.2-2.2 s` on OVMF).
- **Identity page tables (`crates/chaos/src/pvh.rs`):**
  - `_pvh_start` probes `CPUID 0x80000001 EDX` bit `26` (`pdpe1gb`).
  - **Fast path:** Maps `512 x 1 GiB` huge pages covering `0..512 GiB` (`1` TLB entry per GiB).
  - **Fallback path:** Maps `2048 x 2 MiB` huge pages covering `0..4 GiB` when `pdpe1gb` is absent.
- **Stack and page-table placement (`pvh.ld`):**
  - `.pvh_boot (NOLOAD)` reserves a `256 KiB` boot stack below `__chaos_pvh_pml4`, `__chaos_pvh_pdpt`, and `4 x 4 KiB` `__chaos_pvh_pd0`.
  - Both stack and page tables sit outside `.bss` so `.bss` zeroing never clears live `CR3` or `RSP`.
- **Runtime payloads without ESP:** Kernel arguments arrive via `-append` (`ctx.cmdline`) and binary payloads/firmware via `-initrd` (`ctx.initrd`).

```bash
rustup target add x86_64-unknown-none
RUSTFLAGS="-C link-arg=-Tcrates/chaos/pvh.ld -C relocation-model=static -C llvm-args=-align-all-functions=5" \
  cargo build --release -p chaos --example pvh_bench \
    --target x86_64-unknown-none --no-default-features \
    --features "serial,acpi,pvh,alloc,time,rng,idt,nvdimm,smp,pci,dma,ivshmem,virtio-pmem,ipv6"
```

## 2. `x86_64` UEFI (`BOOTX64.EFI`)

When building for `x86_64-unknown-uefi` without `pvh`, chaOS uses a separate firmware handoff path:

1. Optional `esp-fs` stages files from the FAT32 EFI System Partition before `ExitBootServices()`.
2. `exit_boot_services()` calls `GetMemoryMap()` into a static `32 KiB` `MMAP_BUF` (`[u64; 4096]`), retries up to `4` times on map-key changes, and exits boot services.
3. When `alloc` or `dma` is enabled, `find_largest_conventional_region()` selects the largest `CONVENTIONAL_MEMORY` span at or above `16 MiB` (`MIN_BASE = 16 * 1024 * 1024`).

UEFI boot is independent from the PVH `0..512 GiB` static identity table.

## 3. Bare-Metal AArch64 EL1 (`feature = "fdt"`)

AArch64 builds target `aarch64-unknown-none`, drop from EL2 to EL1, enable FP/NEON (`CPACR_EL1`), install 4-level identity MMU tables, and parse the Devicetree blob (DTB) passed in register `x0`.

| Target | Linker Script | RAM Base | Load Offset (`text_offset`) | Key Peripherals |
| :--- | :--- | :--- | :--- | :--- |
| QEMU `virt` | `crates/chaos/aarch64-virt.ld` | `0x4000_0000` | `0x4020_0000` (`+2 MiB`) | Leaves `2 MiB` for QEMU FDT; PL011 UART, GICv3, GPEX PCIe VirtIO, PSCI `SYSTEM_OFF` |
| Rockchip RK3588 | `crates/chaos/aarch64-rk3588.ld` | `0x0000_0000` | `0x0040_0000` (`+4 MiB`) | Sits above TF-A BL31 (`0x0004_0000..0x0020_0000`); DW8250 UART from `/chosen/stdout-path`, GICv3, `dwmac`, isolates `0xF000_0000..0xFFFF_FFFF` Device MMIO |

Both AArch64 linker scripts reserve a `256 KiB` primary boot stack plus `8` secondary CPU stacks (`64 KiB + 4 KiB` guard each) below the `L0`/`L1`/`L2` boot page tables inside `.aarch64_boot (NOLOAD)`.

## `chaos::BootContext` Fields

Depending on enabled features, `M::run(ctx: &mut chaos::BootContext)` receives:

- Firmware descriptor count and conventional RAM span (`alloc` / `dma`).
- Parsed ACPI tables (`RSDP`, `XSDT`/`RSDT`, `MCFG`, `NFIT`, `MADT`, `FADT`) when `acpi` is enabled.
- Staged ESP files (`esp-fs`).
- Command-line string `ctx.cmdline` (`pvh` or `fdt`).
- Initial ramdisk slice `ctx.initrd` (`pvh`).
- Parsed Devicetree metadata `ctx.fdt` (`fdt`).
