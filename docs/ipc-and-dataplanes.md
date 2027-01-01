---
title: "IPC Wire Layout and Data Planes"
summary: "Two isolated chaOS data planes: lock-free ivshmem-plain SPSC rings (chaos-ipc) vs smoltcp IPv6 and raw Layer-2 0x88B5."
nav_group: "Core Runtime"
nav_order: 40
tags: ["chaos", "ipc", "ivshmem", "spsc", "ipv6", "l2-fabric"]
slug: "ipc-and-dataplanes"
---

# IPC Wire Layout and Data Planes

chaOS separates workloads into two distinct data planes so GPU inference guests carry zero network stack while edge appliances keep small, bounded socket pools.

| Data Plane | Workloads | Transport | Guest IPv6 |
| :--- | :--- | :--- | :---: |
| **Shared-memory IPC plane** | Blackwell, Ampere, Battlemage GPU unikernels | QEMU `ivshmem-plain` BAR2 (`chaos-ipc`) + optional Linux `host-proxy` | Disabled |
| **Network appliance plane** | `chaOS-kv`, `chaOS-anubis` | VirtIO-net 1.0 + `smoltcp` IPv6 (`MTU 1500..=9000`) + optional raw L2 `0x88B5` replication NIC | Enabled |

## `chaos-ipc` Shared-Memory Layout (`crates/chaos-ipc/src/lib.rs`)

`ShmLayout` is mapped at byte offset `0` of the Write-Back coherent `ivshmem-plain` BAR2 aperture (`4096`-byte aligned):

- **Control header (`ShmHeader`, `4096` B at offset `0`):**
  - `magic`: `u64` ASCII `"CHAOSIPC"` big-endian (published last with `Release` ordering on `init_guest()`).
  - `version`: `u32` (`SHM_VERSION = 1`).
  - `guest_state` (`Offline=0`, `Booting=1`, `Ready=2`, `Faulted=3`) and `host_state` (`Offline=0`, `Ready=1`).
  - `guest_boot_count`, `ring_capacity` (`1024`), `gsp_state` (`Skipped=0`, `Booting=1`, `Ready=2`, `Failed=3`), `dma_pool_mib`.
  - GPU identity: `gpu_vendor_id`, `gpu_device_id`, `gpu_pmc_boot_0`, `gpu_pmc_boot_42`, `gpu_bar0_addr`, `gpu_bar1_addr`, `gpu_bar1_size`, `gpu_vram_bytes`.
  - Seqlock telemetry (`gpu_telemetry_seq` odd during writes, even when consistent): `gpu_temp_mc`, `gpu_mem_temp_mc`, `gpu_power_mw`, `gpu_power_limit_mw`, `gpu_gpc_mhz`, `gpu_mclk_mhz`, `gpu_fan_rpm`, `gpu_throttle_mask`, `gpu_pstate`, `gpu_vram_used_mib`.
- **Two SPSC rings (`h2g` host-to-guest, `g2h` guest-to-host):**
  - `RING_CAPACITY = 1024` slots per ring (power of two).
  - `head` at offset `0` (`64`-byte cache line), `tail` at offset `64` (`64`-byte cache line), `slots` at offset `128`.
  - Producer owns `head` (`Release` store after slot write); consumer owns `tail` (`Acquire` load on `head`, `Release` store on `tail` after slot read).
- **Bulk transfer window:**
  - `MIN_SHM_SIZE = 1 MiB` reserved for `ShmLayout` control plane.
  - `BULK_OFFSET = 1 MiB`.
  - `BULK_CHUNK_MAX = 8 MiB` single bulk chunk (fits inside a `16 MiB` `ivshmem-plain` mapping).

## `Message` Envelope (`64` B, `align(64)`)

| Field | Type | Offset | Notes |
| :--- | :--- | ---: | :--- |
| `msg_type` | `u32` | `0` | Discriminant (`MsgType`) |
| `flags` | `u32` | `4` | Payload byte length clamped to `0..=48` |
| `seq` | `u64` | `8` | Caller-assigned sequence number |
| `payload` | `[u8; 48]` | `16` | Inline zero-padded bytes |

Defined `MsgType` discriminants: `Invalid (0)`, `Ping (1)`, `Pong (2)`, `InfoRequest (3)`, `InfoResponse (4)`, `PromptToken (10)`, `OutputToken (11)`, `EndOfStream (12)`, `ModelInit (20)`, `ModelAck (21)`, `ModelChunk (22)`, `ModelFinalize (23)`, `SessionReset (24)`, `TokenStep (25)`, `ErrorResponse (26)`, `Shutdown (0xFF)`.

## Raw Layer-2 Fabric (`feature = "l2-fabric"`)

For inter-VM replication without IP or TCP overhead, attach a second `virtio-net-pci` NIC on a dedicated VLAN with `MTU 9000`:

- EtherType `0x88B5` (IEEE local experimental Ethernet).
- CRC32-verified frames up to `8,980 B` payload per Ethernet frame.
- Used by `chaOS-kv` for primary-to-replica mutation streaming and by `chaOS-anubis` for replay-nonce, honeypot, and clock sync.
