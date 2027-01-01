---
title: "PCIe, DMA, and GPU Driver Stack"
summary: "How chaos-pci, chaos-dma, and the shared MITNC-1.1 NVIDIA GSP-RM and Intel Battlemage drivers initialize bare-metal GPUs."
nav_group: "Core Runtime"
nav_order: 60
tags: ["chaos", "pci", "dma", "nvgsp", "gb202", "ga102", "bmg"]
slug: "gpu-driver-stack"
---

# PCIe, DMA, and GPU Driver Stack

chaOS exposes bare-metal PCIe discovery, physical DMA allocation, and clean-room GPU drivers as standalone `#![no_std]` crates. Each GPU module enables only the driver crate for its target card and keeps guest IPv6 disabled.

## PCIe Discovery and MMIO (`chaos-pci`)

`crates/chaos-pci/src/pci.rs` provides recursive ECAM enumeration, 64-bit BAR probing, and firmware-less BAR assignment (`assign_unmapped_bars`). `crates/chaos-pci/src/mmio.rs` wraps volatile register reads and writes in `MmioRegion`.

Recognized device constants in `chaos-pci` include:

- **VirtIO and IPC:** Vendor `0x1AF4`, device `0x1110` (`PCI_DEVICE_IVSHMEM`), VirtIO-net legacy/modern (`0x1000` / `0x1041`), VirtIO-rng (`0x1005` / `0x1044`), and VirtIO-pmem (`0x105B`).
- **NVIDIA Blackwell (`0x10DE`):** RTX 5090 (`0x2B85`), RTX PRO 6000 WS (`0x2BB1`, `0x2BB2`), RTX PRO 6000D MaxQ (`0x2BB4`), and Server (`0x2BB5`).
- **NVIDIA Ampere (`0x10DE`):** RTX 3090 Ti (`0x2203`), RTX 3090 (`0x2204`), RTX 3080 (`0x2206`, `0x220A`, `0x2216`), RTX 3080 Ti (`0x2208`), and workstation cards (`0x2230`, `0x2231`, `0x2232`, `0x2235`, `0x2236`).
- **Intel (`0x8086`):** Arc Battlemage devices probed via `GMD_ID` (`0x0D8C`) inside `chaos-drv-bmg`.

## DMA Allocator and Radix-3 Tables (`chaos-dma`)

`crates/chaos-dma/src/lib.rs` defines a physical bump allocator (`DmaAllocator`) over harvested RAM.

- **Alignment constants:** `PAGE_SIZE = 4096` bytes and `WPR_ALIGN = 128 KiB`.
- **Buffers (`DmaBuf`):** Carry both physical address (`phys()`) and mapped pointer (`ptr()`). On AArch64, `clean_range`, `invalidate_range`, `clean_for_device`, and `invalidate_for_cpu` maintain cache coherency.
- **Radix-3 builder:** `build_radix3(data_phys, data_len)` constructs the 3-level page-table structure used to hand large firmware images to NVIDIA GSP-RM.

## Clean-Room Driver Crates

All four driver crates carry MITNC-1.1 source code only. Proprietary firmware blobs, compiled kernels, and model weights stay outside Git and arrive at boot via `-initrd` or the UEFI ESP.

| Crate | Cargo Feature | Shared / Target Modules | Key Hardware Interfaces |
| :--- | :--- | :--- | :--- |
| `chaos-drv-nvgsp` | (internal dep) | `ce_channel`, `channel`, `firmware`, `gpu`, `gr_ctx`, `gsp_abi`, `gsp_diag`, `gsp_session`, `msgq`, `rm_client`, `rpc`, `sequencer`, `telemetry`, `vram` | Shared NVIDIA GSP-RM RPC, MSGQ, telemetry, and VRAM allocator |
| `chaos-drv-gb202` | `gpu-gb202` | Adds `fsp`, `exec`, `mmu_v3`, `qmd`, `runtime`, `vaspace` | Blackwell `NV_PMC_BOOT_0/42`, FSP MCTP/NVDM COT, MMU V3, QMD v5.0 |
| `chaos-drv-ga102` | `gpu-ga102` | Adds `mmu_v2`, `qmd_v3`, `runtime`, `speed_select`, `tensor_unlock`, `vaspace`, `vbios_sec2` | Ampere BAR0 PRAMIN, 5-level MMU V2, `0xC7C0` QMD v3.0, Speed-Select |
| `chaos-drv-bmg` | `gpu-bmg` | `ccs`, `ctb`, `firmware`, `forcewake`, `ggtt`, `gpu`, `guc`, `lrc`, `ppgtt`, `submit` | `GMD_ID`, Forcewake, `bmg_guc_70.bin` CSS parser, CTB, 4-level PPGTT, BCS0/CCS0 |

## Separation of Concerns

`chaos-drv-nvgsp` owns the common NVIDIA session lifecycle so Blackwell and Ampere drivers do not duplicate MSGQ or RM client logic. Model-specific execution graphs, kernels, and host HTTP proxies live in separate module repositories:

- [chaOS-sn-mc-blackwell (GB202)](/chaos/blackwell)
- [chaOS-sn-mc-ampere (GA102)](/chaos/ampere)
- [chaOS-sn-mc-battlemage (BMG-G31 / G21)](/chaos/battlemage)
