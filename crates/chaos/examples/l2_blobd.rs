#![cfg_attr(any(target_os = "uefi", target_os = "none"), no_std)]
#![cfg_attr(any(target_os = "uefi", target_os = "none"), no_main)]

//! Generic zero-IP, zero-TCP, zero-HTTP content-addressed blob server example on `chaOS`.
//!
//! Demonstrates:
//! - Direct x86_64 PVH ELF boot (`-kernel`, 1 GiB huge pages, no OVMF)
//! - Zero-copy host-appended `virtio-pmem` sparse log (`CHABLOG1`, `share=on`) with an
//!   `AtomicU64 head_offset` publish (`Release`/`Acquire`) for live hot-publishes with zero VM restart
//! - Raw Layer-2 Ethernet fabric (`0x88B5`, MTU 9000 jumbo frames, IEEE 802.3 CRC32) serving
//!   up to 8,960 bytes of zero-copy payload per Ethernet frame
//!
//! Build & run via `./scripts/qemu-l2-blobd-example.sh`.

/// Generic L2 fabric cluster ID (`"CB"`).
const CLUSTER_ID: u16 = 0x4342;
/// Append-only `virtio-pmem` log magic (`"CHABLOG1"`).
const LOG_MAGIC: [u8; 8] = *b"CHABLOG1";
const LOG_VERSION: u32 = 1;
const LOG_HEADER_BYTES: usize = 64;
const REC_MAGIC: u32 = 0x4241_4843; // "CHAB" LE
const REC_HEADER_BYTES: usize = 48;

const MSG_STAT_REQ: u8 = 0x01;
const MSG_STAT_RESP: u8 = 0x02;
const MSG_GET_CHUNK_REQ: u8 = 0x03;
const MSG_GET_CHUNK_RESP: u8 = 0x04;
const MSG_PING_REQ: u8 = 0x05;
const MSG_PING_RESP: u8 = 0x06;

const STATUS_OK: u8 = 0;
const STATUS_NOT_FOUND: u8 = 1;
#[cfg(any(target_os = "uefi", target_os = "none"))]
const STATUS_BAD_OFFSET: u8 = 2;

const GET_CHUNK_RESP_HDR_BYTES: usize = 20;

#[inline]
const fn align_up_8(n: usize) -> usize {
    (n + 7) & !7
}

#[cfg(any(target_os = "uefi", target_os = "none"))]
mod guest {
    extern crate alloc;

    use alloc::collections::BTreeMap;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicU64, Ordering};

    use chaos::{BootContext, Module, kprintln};

    use super::*;

    #[repr(C, align(64))]
    struct LogSuperblock {
        magic: [u8; 8],
        version: u32,
        flags: u32,
        head_offset: AtomicU64,
        record_count: AtomicU64,
        reserved: [u8; 32],
    }

    #[derive(Clone, Copy)]
    struct BlobSpan {
        data_offset: usize,
        len: u32,
    }

    enum PendingRpc {
        Ping {
            src_mac: [u8; 6],
            req_id: u64,
        },
        Stat {
            src_mac: [u8; 6],
            req_id: u64,
            key: [u8; 32],
        },
        GetChunk {
            src_mac: [u8; 6],
            req_id: u64,
            key: [u8; 32],
            offset: u32,
            max_len: u32,
        },
    }

    struct BlobIndex {
        cursor: usize,
        published_head: usize,
        entries: BTreeMap<[u8; 32], BlobSpan>,
    }

    impl BlobIndex {
        fn new() -> Self {
            Self {
                cursor: LOG_HEADER_BYTES,
                published_head: LOG_HEADER_BYTES,
                entries: BTreeMap::new(),
            }
        }

        fn sync_tail(&mut self, aperture: &[u8]) -> usize {
            if aperture.len() < LOG_HEADER_BYTES {
                return 0;
            }
            let sb = unsafe { &*(aperture.as_ptr() as *const LogSuperblock) };
            if sb.magic != LOG_MAGIC || sb.version != LOG_VERSION {
                return 0;
            }
            let head = (sb.head_offset.load(Ordering::Acquire) as usize).min(aperture.len());
            if head <= self.cursor {
                self.published_head = head;
                return 0;
            }
            let mut added = 0usize;
            let mut pos = self.cursor;
            while pos + REC_HEADER_BYTES <= head {
                let magic = u32::from_le_bytes(aperture[pos..pos + 4].try_into().unwrap());
                if magic != REC_MAGIC {
                    break;
                }
                let payload_len = u32::from_le_bytes(aperture[pos + 4..pos + 8].try_into().unwrap());
                let mut key = [0u8; 32];
                key.copy_from_slice(&aperture[pos + 8..pos + 40]);
                let data_offset = pos + REC_HEADER_BYTES;
                let Some(data_end) = data_offset.checked_add(payload_len as usize) else {
                    break;
                };
                if data_end > head {
                    break;
                }
                let next = align_up_8(data_end);
                if next > head {
                    break;
                }
                self.entries.insert(
                    key,
                    BlobSpan {
                        data_offset,
                        len: payload_len,
                    },
                );
                pos = next;
                added += 1;
            }
            self.cursor = pos;
            self.published_head = pos;
            added
        }
    }

    struct L2BlobdExample;

    impl Module for L2BlobdExample {
        const NAME: &'static str = "chaos-l2-blobd";
        const VERSION: &'static str = "0.1.0";

        fn run(ctx: &mut BootContext) -> ! {
            let Some(pmem) = ctx.pmem_dev else {
                kprintln!("[l2-blobd] FATAL: virtio-pmem missing");
                chaos::halt();
            };
            let Some(ref mut l2) = ctx.l2 else {
                kprintln!("[l2-blobd] FATAL: l2-fabric virtio-net missing");
                chaos::halt();
            };

            let aperture = pmem.aperture();
            let mut index = BlobIndex::new();
            let initial = index.sync_tail(aperture);
            let max_payload = l2.max_payload_len();
            let max_chunk = max_payload.saturating_sub(GET_CHUNK_RESP_HDR_BYTES);
            let mac = l2.mac();

            kprintln!(
                "[l2-blobd] READY boot_us={} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} mtu={} max_chunk={} blobs={} head={}",
                chaos::time::now_us(),
                mac[0],
                mac[1],
                mac[2],
                mac[3],
                mac[4],
                mac[5],
                l2.ip_mtu(),
                max_chunk,
                initial,
                index.published_head,
            );

            let mut pending: Vec<PendingRpc> = Vec::with_capacity(64);
            let mut tx_buf = vec![0u8; max_payload];

            loop {
                let added = index.sync_tail(aperture);
                if added > 0 {
                    kprintln!(
                        "[l2-blobd] HOT_PUBLISH +{} blobs total={} head={}",
                        added,
                        index.entries.len(),
                        index.published_head,
                    );
                }

                pending.clear();
                l2.poll_recv(|frame| {
                    if frame.cluster_id != CLUSTER_ID {
                        return;
                    }
                    let p = frame.payload;
                    match frame.msg_type {
                        MSG_PING_REQ if p.len() >= 8 => {
                            let req_id = u64::from_le_bytes(p[0..8].try_into().unwrap());
                            pending.push(PendingRpc::Ping {
                                src_mac: frame.src_mac,
                                req_id,
                            });
                        }
                        MSG_STAT_REQ if p.len() >= 40 => {
                            let req_id = u64::from_le_bytes(p[0..8].try_into().unwrap());
                            let mut key = [0u8; 32];
                            key.copy_from_slice(&p[8..40]);
                            pending.push(PendingRpc::Stat {
                                src_mac: frame.src_mac,
                                req_id,
                                key,
                            });
                        }
                        MSG_GET_CHUNK_REQ if p.len() >= 48 => {
                            let req_id = u64::from_le_bytes(p[0..8].try_into().unwrap());
                            let mut key = [0u8; 32];
                            key.copy_from_slice(&p[8..40]);
                            let offset = u32::from_le_bytes(p[40..44].try_into().unwrap());
                            let max_len = u32::from_le_bytes(p[44..48].try_into().unwrap());
                            pending.push(PendingRpc::GetChunk {
                                src_mac: frame.src_mac,
                                req_id,
                                key,
                                offset,
                                max_len,
                            });
                        }
                        _ => {}
                    }
                });

                if pending.is_empty() {
                    core::hint::spin_loop();
                    continue;
                }

                let extra = index.sync_tail(aperture);
                if extra > 0 {
                    kprintln!(
                        "[l2-blobd] HOT_PUBLISH +{} blobs total={} head={}",
                        extra,
                        index.entries.len(),
                        index.published_head,
                    );
                }

                for rpc in pending.drain(..) {
                    match rpc {
                        PendingRpc::Ping { src_mac, req_id } => {
                            let mut out = [0u8; 24];
                            out[0..8].copy_from_slice(&req_id.to_le_bytes());
                            out[8..16].copy_from_slice(&(index.entries.len() as u64).to_le_bytes());
                            out[16..24].copy_from_slice(&(index.published_head as u64).to_le_bytes());
                            let _ = l2.send(src_mac, CLUSTER_ID, MSG_PING_RESP, &out);
                        }
                        PendingRpc::Stat {
                            src_mac,
                            req_id,
                            key,
                        } => {
                            let mut out = [0u8; 24];
                            out[0..8].copy_from_slice(&req_id.to_le_bytes());
                            match index.entries.get(&key) {
                                Some(span) => {
                                    out[8] = STATUS_OK;
                                    out[12..16].copy_from_slice(&span.len.to_le_bytes());
                                }
                                None => {
                                    out[8] = STATUS_NOT_FOUND;
                                }
                            }
                            out[16..24].copy_from_slice(&(index.entries.len() as u64).to_le_bytes());
                            let _ = l2.send(src_mac, CLUSTER_ID, MSG_STAT_RESP, &out);
                        }
                        PendingRpc::GetChunk {
                            src_mac,
                            req_id,
                            key,
                            offset,
                            max_len,
                        } => {
                            let (status, total_len, chunk): (u8, u32, &[u8]) =
                                match index.entries.get(&key) {
                                    None => (STATUS_NOT_FOUND, 0, &[]),
                                    Some(span) => {
                                        let off = offset as usize;
                                        let len = span.len as usize;
                                        if off > len {
                                            (STATUS_BAD_OFFSET, span.len, &[])
                                        } else {
                                            let take = (len - off)
                                                .min(max_len as usize)
                                                .min(max_chunk);
                                            let start = span.data_offset + off;
                                            (STATUS_OK, span.len, &aperture[start..start + take])
                                        }
                                    }
                                };
                            let total = GET_CHUNK_RESP_HDR_BYTES + chunk.len();
                            tx_buf[0..8].copy_from_slice(&req_id.to_le_bytes());
                            tx_buf[8] = status;
                            tx_buf[9] = 0;
                            tx_buf[10..12].copy_from_slice(&(chunk.len() as u16).to_le_bytes());
                            tx_buf[12..16].copy_from_slice(&total_len.to_le_bytes());
                            tx_buf[16..20].copy_from_slice(&offset.to_le_bytes());
                            tx_buf[20..total].copy_from_slice(chunk);
                            let _ = l2.send(src_mac, CLUSTER_ID, MSG_GET_CHUNK_RESP, &tx_buf[..total]);
                        }
                    }
                }
            }
        }
    }

    chaos::entry!(L2BlobdExample);
}

#[cfg(not(any(target_os = "uefi", target_os = "none")))]
fn main() {
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::os::unix::net::UnixDatagram;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use chaos::l2::{BROADCAST_MAC, decode_fabric_frame, encode_fabric_frame};

    fn key_for_payload(data: &[u8]) -> [u8; 32] {
        // Zero-dep deterministic 256-bit content digest (4 salted IEEE CRC32 lanes + length).
        let mut key = [0u8; 32];
        for lane in 0..8u32 {
            let mut crc = 0xFFFF_FFFFu32 ^ lane.wrapping_mul(0x9E37_79B9);
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            let val = (!crc) ^ (data.len() as u32).rotate_left(lane * 3);
            key[(lane as usize) * 4..(lane as usize + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        key
    }

    fn init_log(path: &Path, size_mib: usize) -> std::fs::File {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .expect("create pmem log");
        file.set_len((size_mib * 1024 * 1024) as u64)
            .expect("set sparse size");
        let mut hdr = [0u8; LOG_HEADER_BYTES];
        hdr[0..8].copy_from_slice(&LOG_MAGIC);
        hdr[8..12].copy_from_slice(&LOG_VERSION.to_le_bytes());
        hdr[16..24].copy_from_slice(&(LOG_HEADER_BYTES as u64).to_le_bytes());
        file.write_all_at(&hdr, 0).expect("write superblock");
        file
    }

    fn append_blob(file: &std::fs::File, payload: &[u8]) -> ([u8; 32], usize) {
        let mut head_bytes = [0u8; 8];
        file.read_exact_at(&mut head_bytes, 16)
            .expect("read head_offset");
        let cur = u64::from_le_bytes(head_bytes) as usize;
        let key = key_for_payload(payload);

        let mut rec = [0u8; REC_HEADER_BYTES];
        rec[0..4].copy_from_slice(&REC_MAGIC.to_le_bytes());
        rec[4..8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        rec[8..40].copy_from_slice(&key);

        let data_start = cur + REC_HEADER_BYTES;
        let next = align_up_8(data_start + payload.len());
        file.write_all_at(&rec, cur as u64).expect("write rec hdr");
        file.write_all_at(payload, data_start as u64)
            .expect("write rec payload");
        // Publish new head_offset into the shared page cache mapped by QEMU `share=on`.
        file.write_all_at(&(next as u64).to_le_bytes(), 16)
            .expect("publish head_offset");
        (key, next)
    }

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: {} <host.sock> <guest.sock> <pmem.bin>", args[0]);
        std::process::exit(2);
    }
    let host_sock = PathBuf::from(&args[1]);
    let guest_sock = PathBuf::from(&args[2]);
    let pmem_path = PathBuf::from(&args[3]);

    let pmem = init_log(&pmem_path, 16);
    let blob_a: Vec<u8> = (0usize..24 * 1024)
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8)
        .collect();
    let (key_a, head_a) = append_blob(&pmem, &blob_a);

    let _ = std::fs::remove_file(&host_sock);
    let sock = UnixDatagram::bind(&host_sock).expect("bind host.sock");
    sock.set_nonblocking(true).expect("set nonblocking");
    std::fs::write(format!("{}.ready", host_sock.display()), b"ok").expect("write ready");

    let guest_ready = format!("{}.ready", guest_sock.display());
    let deadline = Instant::now() + Duration::from_secs(15);
    while (!guest_sock.exists() || !Path::new(&guest_ready).exists()) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(Path::new(&guest_ready).exists(), "guest never reached READY");

    let host_mac = [0x02, 0x43, 0x48, 0x41, 0x00, 0x01];
    let mut guest_mac = BROADCAST_MAC;
    let mut seq = 0u64;
    let mut req_id = 1u64;

    let mut rpc = |msg_type: u8, expect_resp: u8, payload: &[u8]| -> Vec<u8> {
        let mut tx = [0u8; 9216];
        let mut rx = [0u8; 9216];
        seq += 1;
        let n = encode_fabric_frame(
            &mut tx, guest_mac, host_mac, CLUSTER_ID, msg_type, seq, payload,
        )
        .expect("encode L2 frame");
        sock.send_to(&tx[..n], &guest_sock).expect("send L2 frame");
        let wait = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok(got) = sock.recv(&mut rx)
                && let Some(f) = decode_fabric_frame(&rx[..got])
                && f.cluster_id == CLUSTER_ID
                && f.msg_type == expect_resp
            {
                guest_mac = f.src_mac;
                return f.payload.to_vec();
            }
            assert!(Instant::now() < wait, "timeout waiting for L2 reply");
            std::thread::sleep(Duration::from_micros(200));
        }
    };

    let fetch = |key: [u8; 32], rpc: &mut dyn FnMut(u8, u8, &[u8]) -> Vec<u8>, req_id: &mut u64| {
        let start = Instant::now();
        let mut sreq = [0u8; 40];
        sreq[0..8].copy_from_slice(&req_id.to_le_bytes());
        sreq[8..40].copy_from_slice(&key);
        *req_id += 1;
        let sresp = rpc(MSG_STAT_REQ, MSG_STAT_RESP, &sreq);
        assert_eq!(sresp[8], STATUS_OK);
        let total = u32::from_le_bytes(sresp[12..16].try_into().unwrap()) as usize;

        let mut out = Vec::with_capacity(total);
        let mut frames = 0usize;
        while out.len() < total {
            let mut greq = [0u8; 48];
            greq[0..8].copy_from_slice(&req_id.to_le_bytes());
            greq[8..40].copy_from_slice(&key);
            greq[40..44].copy_from_slice(&(out.len() as u32).to_le_bytes());
            greq[44..48].copy_from_slice(&8960u32.to_le_bytes());
            *req_id += 1;
            let gresp = rpc(MSG_GET_CHUNK_REQ, MSG_GET_CHUNK_RESP, &greq);
            assert_eq!(gresp[8], STATUS_OK);
            let clen = u16::from_le_bytes(gresp[10..12].try_into().unwrap()) as usize;
            out.extend_from_slice(&gresp[GET_CHUNK_RESP_HDR_BYTES..GET_CHUNK_RESP_HDR_BYTES + clen]);
            frames += 1;
        }
        (out, frames, start.elapsed().as_micros())
    };

    // 1. Ping
    let pr = rpc(MSG_PING_REQ, MSG_PING_RESP, &req_id.to_le_bytes());
    req_id += 1;
    let blobs1 = u64::from_le_bytes(pr[8..16].try_into().unwrap());
    let head1 = u64::from_le_bytes(pr[16..24].try_into().unwrap());
    assert_eq!(blobs1, 1);
    assert_eq!(head1 as usize, head_a);
    println!("[1/4] L2 PING OK: blobs={blobs1} head={head1}");

    // 2. Fetch pre-boot Blob A (24 KiB over MTU 9000 jumbo frames)
    let (got_a, frames_a, us_a) = fetch(key_a, &mut rpc, &mut req_id);
    assert_eq!(got_a, blob_a);
    println!("[2/4] Pre-boot Blob A ({} B) in {frames_a} MTU-9000 frames ({us_a} us) OK", got_a.len());

    // 3. LIVE HOT-PUBLISH Blob B (32 KiB) while PVH VM is running (zero restart)
    let blob_b: Vec<u8> = (0usize..32 * 1024)
        .map(|i| ((i.wrapping_mul(131) ^ 0xA5) & 0xFF) as u8)
        .collect();
    let t0 = Instant::now();
    let (key_b, head_b) = append_blob(&pmem, &blob_b);
    let (got_b, frames_b, us_b) = fetch(key_b, &mut rpc, &mut req_id);
    let e2e_us = t0.elapsed().as_micros();
    assert_eq!(got_b, blob_b);
    println!(
        "[3/4] LIVE HOT-PUBLISH Blob B ({} B) in {frames_b} MTU-9000 frames (fetch={us_b} us, e2e={e2e_us} us, head={head_b}) OK",
        got_b.len()
    );

    // 4. NotFound on unknown key
    let mut miss_req = [0u8; 40];
    miss_req[0..8].copy_from_slice(&req_id.to_le_bytes());
    miss_req[8..40].copy_from_slice(&[0xDE; 32]);
    let miss_resp = rpc(MSG_STAT_REQ, MSG_STAT_RESP, &miss_req);
    assert_eq!(miss_resp[8], STATUS_NOT_FOUND);
    println!("[4/4] Missing blob stat -> NotFound OK");
    println!("ALL 4 chaOS L2-BLOBD EXAMPLE PROOFS PASSED.");
}
