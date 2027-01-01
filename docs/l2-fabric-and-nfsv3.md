---
title: "Raw Layer-2 Fabric and NFSv3 Client"
summary: "Wire layout of the 0x88B5 raw Ethernet fabric with CRC32 SIMD acceleration and the pure no_std IPv6 NFSv3 streaming client."
nav_group: "Core Runtime"
nav_order: 50
tags: ["chaos", "l2-fabric", "ethernet", "crc32", "nfsv3", "ipv6"]
slug: "l2-fabric-and-nfsv3"
---

# Raw Layer-2 Fabric and NFSv3 Client

chaOS supplies two low-overhead data transports outside the standard TCP server path. Use the raw Layer-2 fabric (`feature = "l2-fabric"`) for inter-VM replication on a dedicated VLAN. Use the NFSv3 client (`feature = "nfsv3"`) to stream large read-only assets over IPv6 TCP.

## Raw Layer-2 Ethernet Fabric (`0x88B5`)

The `l2-fabric` module (`crates/chaos/src/l2/mod.rs`) sends IEEE 802 Local Experimental EtherType `0x88B5` frames directly over VirtIO-net 1.0 DMA rings. It removes IP, ARP, and TCP processing from the replication path.

### Frame Envelope

Each frame uses a 16-byte header (`FABRIC_HDR_LEN = 16`) and a trailing 4-byte IEEE 802.3 CRC32 (`FABRIC_CRC_LEN = 4`). Minimum Ethernet frame size is `34` bytes (`MIN_FRAME_LEN = 34`, excluding payload).

| Field | Size | Value / Purpose |
| :--- | ---: | :--- |
| Destination MAC | `6 B` | Peer MAC or broadcast (`ff:ff:ff:ff:ff:ff`) |
| Source MAC | `6 B` | Sender VirtIO-net MAC |
| EtherType | `2 B` | `0x88B5` (big-endian) |
| `magic` | `2 B` | ASCII `"CF"` (`FABRIC_MAGIC`) |
| `version` | `1 B` | `1` (`FABRIC_VERSION`) |
| `msg_type` | `1 B` | Application message discriminant |
| `cluster_id` | `2 B` | Cluster filter ID (little-endian) |
| `payload_len` | `2 B` | Payload length in bytes (little-endian) |
| `seq` | `8 B` | Caller sequence number (little-endian) |
| `payload` | `0..N B` | Up to `mtu - 20` bytes (`8,980 B` on MTU `9000`) |
| `crc32` | `4 B` | Trailing IEEE 802.3 CRC32 integrity tag |

`L2Fabric::max_payload_len()` computes `ip_mtu.saturating_sub(FABRIC_HDR_LEN + FABRIC_CRC_LEN)`. On a jumbo-frame VLAN (`MTU 9000`), one frame carries up to `8,980` payload bytes.

### CRC32 Dispatch Tiers

`crates/chaos/src/l2/crc32_simd.rs` selects the fastest safe CRC32 tier at runtime on `x86_64`:

1. **Tier 3 (AVX-512 VPCLMULQDQ):** Requires AVX2, AVX-512F/DQ/BW/VL/VBMI, VPCLMULQDQ, and `XCR0` mask `0xE6`. Uses `encode_fused_avx512` for single-pass header, payload copy, and CRC32 generation.
2. **Tier 2 (SSE4.1 PCLMULQDQ):** Requires SSE2, SSSE3, SSE4.1, and PCLMULQDQ for payloads of `16` bytes or more.
3. **Scalar fallback:** Uses a 1 KiB lookup table (`CRC32_T0`, polynomial `0xEDB8_8320`) for tails below `16` bytes or CPUs without PCLMULQDQ.

`L2Fabric` also exposes `send_queued`, `broadcast_queued`, `flush_tx`, and `poll_recv`. Applications can arm RX interrupts with `set_rx_irq(true)` when `rx_irq_capable()` returns `true`.

## Pure `no_std` IPv6 NFSv3 Client (`chaos-nfsv3`)

The `chaos-nfsv3` crate (`crates/chaos-nfsv3/src/`) implements ONC-RPC v2, RPCBIND v3/v4, MOUNT v3, and NFSv3 over `#![no_std]` plus `alloc`. The runtime adapter in `crates/chaos/src/nfsv3.rs` binds that client to `smoltcp` IPv6 TCP sockets.

- **Server config (`NfsClientConfig`):** Specify the IPv6 address (for example `2001:db8:100::10`), export path (for example `"/exports/models"`), RPCBIND port (`111`), and an optional fixed `mountd` port.
- **Privileged source ports:** Linux `knfsd` `secure` exports require client ports below `1024`. The adapter allocates monotonic ports from `700..=1019`, seeded once from `chaos::rng`. Ephemeral ports use `49152..=65000`.
- **XDR limits:** `NFS3_FHSIZE = 64` bytes for opaque `fhandle3` handles. `MAX_XDR_OPAQUE_LEN = 16 MiB` guards opaque decoding.
- **Operations:** `null`, `getattr`, `fsinfo`, `lookup`, `readlink`, `lookup_path`, `read`, `read_all`, `read_into_pipelined`, and `stream_file_pipelined`.

Use `stream_file_pipelined` to stream multi-GiB model shards into DMA or staging buffers over `MTU 9000` IPv6 links without buffering the whole file in heap memory.

## Related Pages

- [chaOS Ring-0 Rust Unikernel](/chaos/overview)
- [IPC Wire Layout and Data Planes](/chaos/ipc-and-dataplanes)
- [chaOS-kv WAL and Replication](/chaos/kv-wal-and-replication)
- [chaOS-anubis SPOE and Pmem Protocol](/chaos/anubis-protocol)
