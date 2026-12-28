//! Pipelined `NFSPROC3_READ` and streaming file-read paths for [`NfsClient`].

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::rpc::{
    MAX_RPC_FRAGMENTS, MAX_RPC_RECORD_BYTES, ReadFrameTemplate, RpcTransport,
    parse_rpc_reply_header,
};
use crate::xdr::{MAX_XDR_OPAQUE_LEN, XdrDecoder, fast_copy_nonoverlapping};
use crate::{FileHandle, NfsError};

use super::NfsClient;
use super::types::{
    FATTR3_BYTES, NFS_PROG, NFS_VERS_3, NFSPROC3_READ, ReadResult, decode_fattr3_bytes,
    decode_read_reply, decode_read_reply_no_attr, decode_read_reply_range_no_attr,
    discard_tail_bytes, is_complete_record_rpc_error, parse_fast_read_prefix, read_be_u32,
    read_rm_header, recv_heap_reply_record, recv_stack_reply_record,
};

/// On-stack full-reply staging capacity for `stream_file_pipelined` (fits an 8 KiB READ chunk +
/// 128B attr + verifier in a single `recv_exact` call with zero heap allocation in-order).
const STREAM_STACK_CAP: usize = 8704;

/// Compact 4-slot inline stack for short-read retries (64B on stack, zero entry zeroing,
/// cold `Vec` spill only if > 4 concurrent retries).
struct SmallRetryStack<T: Copy> {
    inline: [MaybeUninit<T>; 4],
    inline_len: usize,
    spill: Vec<T>,
}

impl<T: Copy> SmallRetryStack<T> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            inline: [const { MaybeUninit::uninit() }; 4],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.spill.is_empty()
    }

    #[inline(always)]
    fn push(&mut self, v: T) {
        if self.inline_len < 4 {
            self.inline[self.inline_len].write(v);
            self.inline_len += 1;
        } else {
            self.push_cold(v);
        }
    }

    #[cold]
    #[inline(never)]
    fn push_cold(&mut self, v: T) {
        self.spill.push(v);
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        if !self.spill.is_empty() {
            return self.spill.pop();
        }
        if self.inline_len > 0 {
            self.inline_len -= 1;
            // SAFETY: `0..inline_len` slots were initialized by `push`.
            return Some(unsafe { self.inline[self.inline_len].assume_init() });
        }
        None
    }
}

/// Direct-mapped 16-slot stack map for in-flight pipelined RPC XIDs (`pipeline_depth <= 16`).
/// Indexed by `xid & 15` for O(1) insert and O(1) remove on both in-order and out-of-order
/// replies, with zero heap allocations and zero entry zeroing (`MaybeUninit`).
struct InFlightMap<V: Copy> {
    xids: [MaybeUninit<u32>; 16],
    vals: [MaybeUninit<V>; 16],
    occupied: u16,
    len: u8,
}

impl<V: Copy> InFlightMap<V> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            xids: [const { MaybeUninit::uninit() }; 16],
            vals: [const { MaybeUninit::uninit() }; 16],
            occupied: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.occupied = 0;
        self.len = 0;
    }

    #[inline(always)]
    fn insert(&mut self, xid: u32, val: V) {
        debug_assert!((self.len as usize) < 16);
        let h = (xid as usize) & 15;
        let slot = if (self.occupied & (1u16 << h)) == 0 {
            h
        } else {
            (!self.occupied).trailing_zeros() as usize
        };
        self.xids[slot].write(xid);
        self.vals[slot].write(val);
        self.occupied |= 1u16 << slot;
        self.len += 1;
    }

    #[inline(always)]
    fn remove(&mut self, xid: u32) -> Option<V> {
        let h = (xid as usize) & 15;
        let bit = 1u16 << h;
        if (self.occupied & bit) != 0 && unsafe { self.xids[h].assume_init() } == xid {
            self.occupied &= !bit;
            self.len -= 1;
            return Some(unsafe { self.vals[h].assume_init() });
        }
        self.remove_scan(xid)
    }

    #[cold]
    #[inline(never)]
    fn remove_scan(&mut self, xid: u32) -> Option<V> {
        let mut mask = self.occupied;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            if unsafe { self.xids[i].assume_init() } == xid {
                self.occupied &= !(1u16 << i);
                self.len -= 1;
                return Some(unsafe { self.vals[i].assume_init() });
            }
            mask &= mask - 1;
        }
        None
    }
}

struct CompletedChunk {
    off: u64,
    buf: Vec<u8>,
    data_start: usize,
    data_len: usize,
    eof: bool,
    req_len: u32,
}

#[inline]
fn insert_completed(completed: &mut VecDeque<CompletedChunk>, item: CompletedChunk) {
    if completed.is_empty() || completed.back().unwrap().off < item.off {
        completed.push_back(item);
    } else if completed.front().unwrap().off > item.off {
        completed.push_front(item);
    } else {
        let pos = completed.partition_point(|e| e.off < item.off);
        if pos < completed.len() && completed[pos].off == item.off {
            completed[pos] = item;
        } else {
            completed.insert(pos, item);
        }
    }
}

/// Inline 16-slot recycled `Vec<u8>` pool (`MaybeUninit` — zero entry zeroing, single-branch drop
/// when empty).
struct FreeBufPool {
    slots: [MaybeUninit<Vec<u8>>; 16],
    len: usize,
}

impl FreeBufPool {
    #[inline(always)]
    fn new() -> Self {
        Self {
            slots: [const { MaybeUninit::uninit() }; 16],
            len: 0,
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> Vec<u8> {
        if self.len > 0 {
            self.len -= 1;
            // SAFETY: `0..len` slots are initialized.
            unsafe { self.slots[self.len].assume_init_read() }
        } else {
            Vec::new()
        }
    }

    #[inline(always)]
    fn push(&mut self, buf: Vec<u8>) {
        if self.len < 16 {
            self.slots[self.len].write(buf);
            self.len += 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn drop_nonempty(&mut self) {
        while self.len > 0 {
            self.len -= 1;
            unsafe {
                self.slots[self.len].assume_init_drop();
            }
        }
    }
}

impl Drop for FreeBufPool {
    #[inline(always)]
    fn drop(&mut self) {
        if self.len != 0 {
            self.drop_nonempty();
        }
    }
}

impl<T: RpcTransport> NfsClient<T> {
    #[cold]
    #[inline(never)]
    fn drain_in_flight(&mut self, count: usize) {
        let _ = self.rpc.drain_replies(count, None, true);
    }

    /// `NFSPROC3_READ (6)` — perform a single READ RPC at `offset` for up to `count` bytes.
    pub fn read(
        &mut self,
        fh: &FileHandle,
        offset: u64,
        count: u32,
    ) -> Result<ReadResult, NfsError> {
        let expected_xid = self.rpc.send_call_nfs_read(
            NFS_PROG,
            NFS_VERS_3,
            NFSPROC3_READ,
            fh.as_slice(),
            offset,
            count,
        )?;

        let (last, frag_len) = read_rm_header(&mut self.rpc)?;

        if last && (44..=MAX_RPC_RECORD_BYTES).contains(&frag_len) {
            let mut hdr = [0u8; 128];
            let hdr_ptr = hdr.as_ptr();
            let initial_take = if frag_len <= 128 { frag_len } else { 44 };
            self.rpc
                .transport_mut()
                .recv_exact(&mut hdr[..initial_take])?;
            let mut hdr_take = initial_take;
            let mut remaining = frag_len - hdr_take;

            if let Some((got_xid, has_attr)) =
                unsafe { parse_fast_read_prefix(hdr_ptr, Some(frag_len)) }
                && got_xid == expected_xid
            {
                if has_attr && hdr_take < 128 {
                    self.rpc.transport_mut().recv_exact(&mut hdr[44..128])?;
                    hdr_take = 128;
                    remaining = frag_len - 128;
                }
                let data_off = if has_attr { 128 } else { 44 };
                let (cnt, eof_u32, opaque_len) = unsafe {
                    (
                        read_be_u32(hdr_ptr, data_off - 12) as usize,
                        read_be_u32(hdr_ptr, data_off - 8),
                        read_be_u32(hdr_ptr, data_off - 4) as usize,
                    )
                };
                if eof_u32 <= 1
                    && opaque_len <= MAX_XDR_OPAQUE_LEN
                    && data_off + ((opaque_len + 3) & !3) <= frag_len
                {
                    let attr = if has_attr {
                        Some(decode_fattr3_bytes(&hdr[32..32 + FATTR3_BYTES]))
                    } else {
                        None
                    };
                    let actual_len = opaque_len.min(cnt);
                    let in_hdr = hdr_take - data_off;
                    let from_hdr = actual_len.min(in_hdr);
                    let direct = actual_len - from_hdr;
                    let data = if direct == 0 {
                        let mut v = Vec::<u8>::with_capacity(actual_len);
                        if actual_len > 0 {
                            unsafe {
                                fast_copy_nonoverlapping(
                                    hdr_ptr.add(data_off),
                                    v.as_mut_ptr(),
                                    actual_len,
                                );
                                v.set_len(actual_len);
                            }
                        }
                        v
                    } else {
                        let mut v = vec![0u8; actual_len];
                        if from_hdr > 0 {
                            v[..from_hdr].copy_from_slice(&hdr[data_off..data_off + from_hdr]);
                        }
                        self.rpc.transport_mut().recv_exact(&mut v[from_hdr..])?;
                        remaining -= direct;
                        v
                    };
                    discard_tail_bytes(&mut self.rpc, remaining)?;
                    return Ok(ReadResult {
                        attr,
                        eof: eof_u32 != 0,
                        data,
                    });
                }
            }

            return self.read_single_fallback(expected_xid, &hdr[..hdr_take], frag_len, remaining);
        }

        self.read_slow(expected_xid, last, frag_len)
    }

    #[cold]
    #[inline(never)]
    fn read_single_fallback(
        &mut self,
        expected_xid: u32,
        prefix: &[u8],
        frag_len: usize,
        remaining: usize,
    ) -> Result<ReadResult, NfsError> {
        let mut buf = vec![0u8; frag_len];
        buf[..prefix.len()].copy_from_slice(prefix);
        if remaining > 0 {
            self.rpc
                .transport_mut()
                .recv_exact(&mut buf[prefix.len()..])?;
        }
        let (rxid, off) = parse_rpc_reply_header(&buf)?;
        if rxid != expected_xid {
            return Err(NfsError::XidMismatch {
                expected: expected_xid,
                got: rxid,
            });
        }
        let mut dec = XdrDecoder::new(&buf[off..]);
        let (attr, eof, slice) = decode_read_reply(&mut dec)?;
        Ok(ReadResult {
            attr,
            eof,
            data: slice.to_vec(),
        })
    }

    #[cold]
    #[inline(never)]
    fn read_slow(
        &mut self,
        expected_xid: u32,
        last: bool,
        frag_len: usize,
    ) -> Result<ReadResult, NfsError> {
        let mut buf = Vec::new();
        let (rxid, off, rec_len) = recv_heap_reply_record(&mut self.rpc, &mut buf, last, frag_len)?;
        if rxid != expected_xid {
            return Err(NfsError::XidMismatch {
                expected: expected_xid,
                got: rxid,
            });
        }
        let mut dec = XdrDecoder::new(&buf[off..rec_len]);
        let (attr, eof, slice) = decode_read_reply(&mut dec)?;
        Ok(ReadResult {
            attr,
            eof,
            data: slice.to_vec(),
        })
    }

    #[cold]
    #[inline(never)]
    fn read_into_single_fallback(
        &mut self,
        in_flight: &mut InFlightMap<(usize, usize)>,
        fallback_buf: &mut Vec<u8>,
        dst: &mut [u8],
        prefix: &[u8],
        frag_len: usize,
        remaining: usize,
    ) -> Result<(usize, usize, usize, bool), NfsError> {
        if frag_len > fallback_buf.len() {
            fallback_buf.resize(frag_len, 0);
        }
        fallback_buf[..prefix.len()].copy_from_slice(prefix);
        if remaining > 0 {
            self.rpc
                .transport_mut()
                .recv_exact(&mut fallback_buf[prefix.len()..frag_len])?;
        }
        self.decode_read_into_record(in_flight, &fallback_buf[..frag_len], dst)
    }

    #[inline]
    fn decode_read_into_record(
        &mut self,
        in_flight: &mut InFlightMap<(usize, usize)>,
        record: &[u8],
        dst: &mut [u8],
    ) -> Result<(usize, usize, usize, bool), NfsError> {
        let (xid, body_off) = match parse_rpc_reply_header(record) {
            Ok(r) => r,
            Err(e) => {
                if is_complete_record_rpc_error(&e) {
                    self.drain_in_flight(in_flight.len().saturating_sub(1));
                }
                return Err(e);
            }
        };
        let Some((rel_off, req_len)) = in_flight.remove(xid) else {
            self.drain_in_flight(in_flight.len().saturating_sub(1));
            return Err(NfsError::XidMismatch {
                expected: 0,
                got: xid,
            });
        };
        let mut dec = XdrDecoder::new(&record[body_off..]);
        let (eof, data) = match decode_read_reply_no_attr(&mut dec) {
            Ok(r) => r,
            Err(e) => {
                self.drain_in_flight(in_flight.len());
                return Err(e);
            }
        };
        let got = data.len().min(req_len);
        if got > 0 {
            dst[rel_off..rel_off + got].copy_from_slice(&data[..got]);
        }
        Ok((rel_off, req_len, got, eof))
    }

    #[inline]
    fn next_rm_fragment(
        &mut self,
        fragments: &mut usize,
        total_len: &mut usize,
    ) -> Result<(bool, usize), NfsError> {
        *fragments += 1;
        if *fragments > MAX_RPC_FRAGMENTS {
            return Err(NfsError::FrameTooLarge);
        }
        let (cur_last, fl) = read_rm_header(&mut self.rpc)?;
        if fl == 0 && !cur_last {
            return Err(NfsError::MalformedXdr);
        }
        *total_len = total_len.checked_add(fl).ok_or(NfsError::FrameTooLarge)?;
        if *total_len > MAX_RPC_RECORD_BYTES {
            return Err(NfsError::FrameTooLarge);
        }
        Ok((cur_last, fl))
    }

    /// Direct-into-`dst` multi-fragment READ reply handler for `read_into_pipelined`.
    #[inline(never)]
    fn read_into_multi_or_tiny(
        &mut self,
        in_flight: &mut InFlightMap<(usize, usize)>,
        fallback_buf: &mut Vec<u8>,
        dst: &mut [u8],
        last: bool,
        first_len: usize,
        expect_attr: &mut bool,
    ) -> Result<(usize, usize, usize, bool), NfsError> {
        if last {
            if first_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            let mut tiny = [0u8; 44];
            if first_len > 0 {
                self.rpc
                    .transport_mut()
                    .recv_exact(&mut tiny[..first_len])?;
            }
            return self.decode_read_into_record(in_flight, &tiny[..first_len], dst);
        }

        if first_len == 0 {
            return Err(NfsError::MalformedXdr);
        }
        if first_len > MAX_RPC_RECORD_BYTES {
            return Err(NfsError::FrameTooLarge);
        }

        let mut hdr = [0u8; 128];
        let mut hdr_len = 0usize;
        let mut fragments = 1usize;
        let mut total_len = first_len;
        let mut frag_rem = first_len;
        let mut cur_last = false;

        while hdr_len < 44 {
            if frag_rem > 0 {
                let take = frag_rem.min(44 - hdr_len);
                self.rpc
                    .transport_mut()
                    .recv_exact(&mut hdr[hdr_len..hdr_len + take])?;
                hdr_len += take;
                frag_rem -= take;
                if hdr_len == 44 {
                    break;
                }
            }
            if cur_last {
                break;
            }
            (cur_last, frag_rem) = self.next_rm_fragment(&mut fragments, &mut total_len)?;
        }

        if hdr_len == 44 {
            let p = hdr.as_ptr();
            if let Some((xid, has_attr)) = unsafe { parse_fast_read_prefix(p, None) } {
                *expect_attr = has_attr;
                let data_off = if has_attr { 128 } else { 44 };
                if has_attr {
                    while hdr_len < 128 {
                        if frag_rem > 0 {
                            let take = frag_rem.min(128 - hdr_len);
                            self.rpc
                                .transport_mut()
                                .recv_exact(&mut hdr[hdr_len..hdr_len + take])?;
                            hdr_len += take;
                            frag_rem -= take;
                            if hdr_len == 128 {
                                break;
                            }
                        }
                        if cur_last {
                            break;
                        }
                        (cur_last, frag_rem) =
                            self.next_rm_fragment(&mut fragments, &mut total_len)?;
                    }
                }

                if hdr_len == data_off {
                    let (cnt, eof_u32, opaque_len) = unsafe {
                        (
                            read_be_u32(p, data_off - 12) as usize,
                            read_be_u32(p, data_off - 8),
                            read_be_u32(p, data_off - 4) as usize,
                        )
                    };
                    if eof_u32 <= 1 && opaque_len <= MAX_XDR_OPAQUE_LEN {
                        let Some((rel_off, req_len)) = in_flight.remove(xid) else {
                            loop {
                                if frag_rem > 0 {
                                    self.rpc.discard_exact(frag_rem)?;
                                }
                                if cur_last {
                                    break;
                                }
                                (cur_last, frag_rem) =
                                    self.next_rm_fragment(&mut fragments, &mut total_len)?;
                            }
                            self.drain_in_flight(in_flight.len().saturating_sub(1));
                            return Err(NfsError::XidMismatch {
                                expected: 0,
                                got: xid,
                            });
                        };

                        let actual_len = opaque_len.min(cnt);
                        let got = actual_len.min(req_len);
                        let padded_end = data_off + ((opaque_len + 3) & !3);
                        let mut written = 0usize;

                        loop {
                            if frag_rem > 0 {
                                if written < got {
                                    let take = frag_rem.min(got - written);
                                    let slice = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            dst.as_mut_ptr().add(rel_off + written),
                                            take,
                                        )
                                    };
                                    self.rpc.transport_mut().recv_exact(slice)?;
                                    written += take;
                                    frag_rem -= take;
                                }
                                discard_tail_bytes(&mut self.rpc, frag_rem)?;
                            }
                            if cur_last {
                                break;
                            }
                            (cur_last, frag_rem) =
                                self.next_rm_fragment(&mut fragments, &mut total_len)?;
                        }

                        if total_len < padded_end {
                            self.drain_in_flight(in_flight.len());
                            return Err(NfsError::MalformedXdr);
                        }
                        return Ok((rel_off, req_len, got, eof_u32 != 0));
                    }
                }
            }
        }

        if total_len > fallback_buf.len() {
            fallback_buf.resize(total_len, 0);
        }
        fallback_buf[..hdr_len].copy_from_slice(&hdr[..hdr_len]);
        let mut rec_len = hdr_len;
        if frag_rem > 0 {
            self.rpc
                .transport_mut()
                .recv_exact(&mut fallback_buf[rec_len..rec_len + frag_rem])?;
            rec_len += frag_rem;
        }
        while !cur_last {
            let fl;
            (cur_last, fl) = self.next_rm_fragment(&mut fragments, &mut total_len)?;
            let new_len = rec_len.checked_add(fl).ok_or(NfsError::FrameTooLarge)?;
            if new_len > MAX_RPC_RECORD_BYTES {
                return Err(NfsError::FrameTooLarge);
            }
            if new_len > fallback_buf.len() {
                let grow = if cur_last {
                    new_len
                } else {
                    new_len
                        .max(fallback_buf.len().saturating_mul(2))
                        .min(MAX_RPC_RECORD_BYTES)
                };
                fallback_buf.resize(grow, 0);
            }
            if fl > 0 {
                self.rpc
                    .transport_mut()
                    .recv_exact(&mut fallback_buf[rec_len..new_len])?;
            }
            rec_len = new_len;
        }
        self.decode_read_into_record(in_flight, &fallback_buf[..rec_len], dst)
    }

    /// Read up to `dst.len()` bytes starting at `offset` directly into `dst`, pipelining up to
    /// `pipeline_depth` concurrent `NFSPROC3_READ` RPCs of `chunk_size` bytes on the TCP stream.
    ///
    /// Returns the total number of bytes actually written into `dst` (less than `dst.len()`
    /// only if EOF is reached). Handles short reads and out-of-order server replies cleanly.
    pub fn read_into_pipelined(
        &mut self,
        fh: &FileHandle,
        offset: u64,
        dst: &mut [u8],
        chunk_size: u32,
        pipeline_depth: usize,
    ) -> Result<usize, NfsError> {
        let dst_len = dst.len();
        if dst_len == 0 {
            return Ok(0);
        }
        let chunk = (chunk_size as usize).clamp(1, 1024 * 1024);
        let depth = pipeline_depth.clamp(1, 16);

        let mut next_pos = 0usize;
        let mut limit = dst_len;
        let no_overflow = offset.checked_add(dst_len as u64).is_some();
        let mut retries: SmallRetryStack<(usize, usize)> = SmallRetryStack::new();
        let mut in_flight: InFlightMap<(usize, usize)> = InFlightMap::new();

        let mut frame_tmpl = ReadFrameTemplate::new(
            &self.rpc,
            NFS_PROG,
            NFS_VERS_3,
            NFSPROC3_READ,
            fh.as_slice(),
        );

        let mut fallback_buf: Vec<u8> = Vec::new();
        let mut hdr = MaybeUninit::<[u8; 128]>::uninit();
        let hdr_ptr = hdr.as_mut_ptr() as *mut u8;
        // Constant 48B inline zero (3 XMM / 6 u64 stores, zero `memset` PLT call).
        unsafe {
            core::ptr::write_bytes(hdr_ptr, 0, 48);
        }
        let mut hdr_full_init = false;
        let mut expect_attr = false;
        let dst_ptr = dst.as_mut_ptr();

        loop {
            while in_flight.len() < depth {
                let (rel_off, req_len) = if !retries.is_empty() {
                    let mut picked = None;
                    while let Some((ro, rl)) = retries.pop() {
                        if ro < limit {
                            picked = Some((ro, rl.min(limit - ro)));
                            break;
                        }
                    }
                    match picked {
                        Some(r) => r,
                        None if next_pos < limit => {
                            let take = (limit - next_pos).min(chunk);
                            let ro = next_pos;
                            next_pos += take;
                            (ro, take)
                        }
                        None => break,
                    }
                } else if next_pos < limit {
                    let take = (limit - next_pos).min(chunk);
                    let ro = next_pos;
                    next_pos += take;
                    (ro, take)
                } else {
                    break;
                };

                let file_off = if no_overflow {
                    offset.wrapping_add(rel_off as u64)
                } else {
                    match offset.checked_add(rel_off as u64) {
                        Some(v) => v,
                        None => {
                            self.drain_in_flight(in_flight.len());
                            return Err(NfsError::Overflow);
                        }
                    }
                };
                let xid = match frame_tmpl.send(&mut self.rpc, file_off, req_len as u32) {
                    Ok(xid) => xid,
                    Err(e) => {
                        if matches!(e, NfsError::FrameTooLarge) {
                            self.drain_in_flight(in_flight.len());
                        }
                        return Err(e);
                    }
                };
                in_flight.insert(xid, (rel_off, req_len));
            }

            if in_flight.is_empty() {
                break;
            }

            let (last, frag_len) = read_rm_header(&mut self.rpc)?;

            let (rel_off, req_len, got, eof) = 'chunk: {
                if last && (44..=MAX_RPC_RECORD_BYTES).contains(&frag_len) {
                    let initial_take = if frag_len <= 128 {
                        frag_len
                    } else if expect_attr {
                        128
                    } else {
                        44
                    };
                    if initial_take > 48 && !hdr_full_init {
                        unsafe {
                            core::ptr::write_bytes(hdr_ptr.add(48), 0, 80);
                        }
                        hdr_full_init = true;
                    }
                    self.rpc.transport_mut().recv_exact(unsafe {
                        core::slice::from_raw_parts_mut(hdr_ptr, initial_take)
                    })?;
                    let mut hdr_take = initial_take;
                    let mut remaining = frag_len - hdr_take;

                    if let Some((xid, has_attr)) =
                        unsafe { parse_fast_read_prefix(hdr_ptr, Some(frag_len)) }
                    {
                        expect_attr = has_attr;
                        if has_attr && hdr_take < 128 {
                            if !hdr_full_init {
                                unsafe {
                                    core::ptr::write_bytes(hdr_ptr.add(48), 0, 80);
                                }
                                hdr_full_init = true;
                            }
                            self.rpc.transport_mut().recv_exact(unsafe {
                                core::slice::from_raw_parts_mut(hdr_ptr.add(44), 84)
                            })?;
                            hdr_take = 128;
                            remaining = frag_len - 128;
                        }
                        let data_off = if has_attr { 128 } else { 44 };
                        let (cnt, eof_u32, opaque_len) = unsafe {
                            (
                                read_be_u32(hdr_ptr, data_off - 12) as usize,
                                read_be_u32(hdr_ptr, data_off - 8),
                                read_be_u32(hdr_ptr, data_off - 4) as usize,
                            )
                        };
                        if eof_u32 <= 1
                            && opaque_len <= MAX_XDR_OPAQUE_LEN
                            && data_off + ((opaque_len + 3) & !3) <= frag_len
                        {
                            let Some((rel_off, req_len)) = in_flight.remove(xid) else {
                                if remaining > 0 {
                                    self.rpc.discard_exact(remaining)?;
                                }
                                self.drain_in_flight(in_flight.len().saturating_sub(1));
                                return Err(NfsError::XidMismatch {
                                    expected: 0,
                                    got: xid,
                                });
                            };
                            let actual_len = opaque_len.min(cnt);
                            let got = actual_len.min(req_len);
                            if hdr_take == data_off {
                                if got > 0 {
                                    let slice = unsafe {
                                        core::slice::from_raw_parts_mut(dst_ptr.add(rel_off), got)
                                    };
                                    self.rpc.transport_mut().recv_exact(slice)?;
                                    remaining -= got;
                                }
                            } else {
                                let in_hdr = hdr_take - data_off;
                                let from_hdr = got.min(in_hdr);
                                if from_hdr > 0 {
                                    unsafe {
                                        fast_copy_nonoverlapping(
                                            hdr_ptr.add(data_off),
                                            dst_ptr.add(rel_off),
                                            from_hdr,
                                        );
                                    }
                                }
                                let direct = got - from_hdr;
                                if direct > 0 {
                                    let slice = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            dst_ptr.add(rel_off + from_hdr),
                                            direct,
                                        )
                                    };
                                    self.rpc.transport_mut().recv_exact(slice)?;
                                    remaining -= direct;
                                }
                            }
                            discard_tail_bytes(&mut self.rpc, remaining)?;
                            break 'chunk (rel_off, req_len, got, eof_u32 != 0);
                        }
                    }

                    let prefix = unsafe { core::slice::from_raw_parts(hdr_ptr, hdr_take) };
                    self.read_into_single_fallback(
                        &mut in_flight,
                        &mut fallback_buf,
                        dst,
                        prefix,
                        frag_len,
                        remaining,
                    )?
                } else {
                    self.read_into_multi_or_tiny(
                        &mut in_flight,
                        &mut fallback_buf,
                        dst,
                        last,
                        frag_len,
                        &mut expect_attr,
                    )?
                }
            };

            if eof {
                limit = limit.min(rel_off + got);
            } else if got < req_len {
                if got == 0 {
                    limit = limit.min(rel_off);
                } else {
                    retries.push((rel_off + got, req_len - got));
                }
            }
        }

        Ok(limit)
    }

    /// Read an entire small file (such as `config.json` or `tokenizer.json`) into a `Vec<u8>`,
    /// enforcing `max_bytes` so a caller never OOMs on an unexpectedly huge file.
    pub fn read_all(
        &mut self,
        fh: &FileHandle,
        max_bytes: usize,
        chunk_size: u32,
        pipeline_depth: usize,
    ) -> Result<Vec<u8>, NfsError> {
        let attr = self.getattr(fh)?;
        if attr.size > max_bytes as u64 {
            return Err(NfsError::FileTooLarge {
                size: attr.size,
                limit: max_bytes as u64,
            });
        }
        let mut out = vec![0u8; attr.size as usize];
        let got = self.read_into_pipelined(fh, 0, &mut out, chunk_size, pipeline_depth)?;
        out.truncate(got);
        Ok(out)
    }

    /// Stream a file (for example multi-GiB `.safetensors` or `.gguf` LLM weights) in pipelined
    /// chunks without allocating the full file in heap RAM.
    ///
    /// `on_chunk(file_offset, bytes)` is always invoked strictly in ascending `file_offset` order.
    /// When `len` is `None`, queries `GETATTR` first so reads stop cleanly at EOF.
    /// Returns total bytes delivered.
    pub fn stream_file_pipelined<F>(
        &mut self,
        fh: &FileHandle,
        start_offset: u64,
        len: Option<u64>,
        chunk_size: u32,
        pipeline_depth: usize,
        mut on_chunk: F,
    ) -> Result<u64, NfsError>
    where
        F: FnMut(u64, &[u8]) -> Result<(), NfsError>,
    {
        let total_len = match len {
            Some(l) => l,
            None => {
                let attr = self.getattr(fh)?;
                attr.size.saturating_sub(start_offset)
            }
        };
        if total_len == 0 {
            return Ok(0);
        }

        let chunk = (chunk_size as u64).clamp(1, 1024 * 1024);
        let depth = pipeline_depth.clamp(1, 16);
        let end_offset = start_offset
            .checked_add(total_len)
            .ok_or(NfsError::Overflow)?;

        let mut next_submit = start_offset;
        let mut next_deliver = start_offset;
        let mut delivered = 0u64;

        let mut frame_tmpl = ReadFrameTemplate::new(
            &self.rpc,
            NFS_PROG,
            NFS_VERS_3,
            NFSPROC3_READ,
            fh.as_slice(),
        );

        let mut retries: SmallRetryStack<(u64, u32)> = SmallRetryStack::new();
        let mut in_flight: InFlightMap<(u64, u32)> = InFlightMap::new();
        let mut completed: VecDeque<CompletedChunk> = VecDeque::new();

        // Single-`recv_exact` on-stack buffer for replies <= 8704B (fits 8 KiB chunk + full header
        // with zero heap allocation on the in-order path and only 2 `recv_exact` calls per chunk).
        let mut stack_rx = MaybeUninit::<[u8; STREAM_STACK_CAP]>::uninit();
        let stack_rx_ptr = stack_rx.as_mut_ptr() as *mut u8;
        let mut stack_rx_init = 0usize;

        let mut rx_buf: Vec<u8> = Vec::new();
        let mut free_bufs = FreeBufPool::new();

        'stream: while !retries.is_empty()
            || next_submit < end_offset
            || !in_flight.is_empty()
            || !completed.is_empty()
        {
            while in_flight.len() < depth {
                let (req_off, req_len) = if let Some(retry) = retries.pop() {
                    retry
                } else if next_submit < end_offset {
                    let rl = (end_offset - next_submit).min(chunk) as u32;
                    let off = next_submit;
                    next_submit += rl as u64;
                    (off, rl)
                } else {
                    break;
                };
                let xid = match frame_tmpl.send(&mut self.rpc, req_off, req_len) {
                    Ok(xid) => xid,
                    Err(e) => {
                        if matches!(e, NfsError::FrameTooLarge) {
                            self.drain_in_flight(in_flight.len());
                        }
                        return Err(e);
                    }
                };
                in_flight.insert(xid, (req_off, req_len));
            }

            let next_ready = completed.front().is_some_and(|c| c.off == next_deliver);
            if !in_flight.is_empty() && !next_ready {
                let (last, frag_len) = read_rm_header(&mut self.rpc)?;

                if last && frag_len <= STREAM_STACK_CAP {
                    let (xid, body_off, rec_slice) = match unsafe {
                        recv_stack_reply_record(
                            &mut self.rpc,
                            stack_rx_ptr,
                            &mut stack_rx_init,
                            STREAM_STACK_CAP,
                            frag_len,
                        )
                    } {
                        Ok(r) => r,
                        Err(e) => {
                            if is_complete_record_rpc_error(&e) {
                                self.drain_in_flight(in_flight.len().saturating_sub(1));
                            }
                            return Err(e);
                        }
                    };
                    let Some((off, req_len)) = in_flight.remove(xid) else {
                        self.drain_in_flight(in_flight.len().saturating_sub(1));
                        return Err(NfsError::XidMismatch {
                            expected: 0,
                            got: xid,
                        });
                    };
                    let (eof, data_start, data_len) =
                        match decode_read_reply_range_no_attr(rec_slice, body_off) {
                            Ok(r) => r,
                            Err(e) => {
                                self.drain_in_flight(in_flight.len());
                                return Err(e);
                            }
                        };

                    let clamped_len = data_len.min(req_len as usize);
                    if off == next_deliver {
                        let slice = unsafe {
                            core::slice::from_raw_parts(stack_rx_ptr.add(data_start), clamped_len)
                        };
                        if !slice.is_empty() {
                            if let Err(e) = on_chunk(next_deliver, slice) {
                                self.drain_in_flight(in_flight.len());
                                return Err(e);
                            }
                            next_deliver += clamped_len as u64;
                            delivered += clamped_len as u64;
                        }
                        if eof || clamped_len == 0 {
                            let rem = in_flight.len();
                            in_flight.clear();
                            let reuse = if stack_rx_init >= 256 {
                                Some(unsafe {
                                    core::slice::from_raw_parts_mut(stack_rx_ptr, stack_rx_init)
                                })
                            } else {
                                None
                            };
                            self.rpc.drain_replies(rem, reuse, false)?;
                            break 'stream;
                        }
                        if (clamped_len as u32) < req_len {
                            retries.push((next_deliver, req_len - (clamped_len as u32)));
                        }
                    } else {
                        let mut owned_buf = free_bufs.pop();
                        if owned_buf.capacity() < clamped_len {
                            owned_buf = Vec::with_capacity(clamped_len);
                        }
                        if clamped_len > 0 {
                            unsafe {
                                fast_copy_nonoverlapping(
                                    stack_rx_ptr.add(data_start),
                                    owned_buf.as_mut_ptr(),
                                    clamped_len,
                                );
                                owned_buf.set_len(clamped_len);
                            }
                        } else {
                            owned_buf.clear();
                        }
                        insert_completed(
                            &mut completed,
                            CompletedChunk {
                                off,
                                buf: owned_buf,
                                data_start: 0,
                                data_len: clamped_len,
                                eof,
                                req_len,
                            },
                        );
                    }
                } else {
                    let (xid, body_off, rec_len) =
                        match recv_heap_reply_record(&mut self.rpc, &mut rx_buf, last, frag_len) {
                            Ok(r) => r,
                            Err(e) => {
                                if is_complete_record_rpc_error(&e) {
                                    self.drain_in_flight(in_flight.len().saturating_sub(1));
                                }
                                return Err(e);
                            }
                        };
                    let Some((off, req_len)) = in_flight.remove(xid) else {
                        self.drain_in_flight(in_flight.len().saturating_sub(1));
                        return Err(NfsError::XidMismatch {
                            expected: 0,
                            got: xid,
                        });
                    };
                    let (eof, data_start, data_len) =
                        match decode_read_reply_range_no_attr(&rx_buf[..rec_len], body_off) {
                            Ok(r) => r,
                            Err(e) => {
                                self.drain_in_flight(in_flight.len());
                                return Err(e);
                            }
                        };

                    if off == next_deliver {
                        let clamped_len = data_len.min(req_len as usize);
                        let slice = &rx_buf[data_start..data_start + clamped_len];
                        if !slice.is_empty() {
                            if let Err(e) = on_chunk(next_deliver, slice) {
                                self.drain_in_flight(in_flight.len());
                                return Err(e);
                            }
                            next_deliver += clamped_len as u64;
                            delivered += clamped_len as u64;
                        }
                        if eof || clamped_len == 0 {
                            let rem = in_flight.len();
                            in_flight.clear();
                            self.rpc
                                .drain_replies(rem, Some(rx_buf.as_mut_slice()), false)?;
                            break 'stream;
                        }
                        if (clamped_len as u32) < req_len {
                            retries.push((next_deliver, req_len - (clamped_len as u32)));
                        }
                    } else {
                        let spare = free_bufs.pop();
                        let owned_buf = core::mem::replace(&mut rx_buf, spare);
                        insert_completed(
                            &mut completed,
                            CompletedChunk {
                                off,
                                buf: owned_buf,
                                data_start,
                                data_len,
                                eof,
                                req_len,
                            },
                        );
                    }
                }
            } else if in_flight.is_empty() && !next_ready {
                break;
            }

            while completed.front().is_some_and(|c| c.off == next_deliver) {
                let item = completed.pop_front().unwrap();
                let clamped_len = item.data_len.min(item.req_len as usize);
                let slice = &item.buf[item.data_start..item.data_start + clamped_len];
                if !slice.is_empty() {
                    if let Err(e) = on_chunk(next_deliver, slice) {
                        self.drain_in_flight(in_flight.len());
                        return Err(e);
                    }
                    next_deliver += clamped_len as u64;
                    delivered += clamped_len as u64;
                }
                free_bufs.push(item.buf);
                if item.eof || clamped_len == 0 {
                    let rem = in_flight.len();
                    in_flight.clear();
                    let reuse = if rx_buf.len() >= 256 {
                        Some(rx_buf.as_mut_slice())
                    } else if stack_rx_init >= 256 {
                        Some(unsafe {
                            core::slice::from_raw_parts_mut(stack_rx_ptr, stack_rx_init)
                        })
                    } else {
                        None
                    };
                    self.rpc.drain_replies(rem, reuse, false)?;
                    break 'stream;
                }
                if (clamped_len as u32) < item.req_len {
                    retries.push((next_deliver, item.req_len - (clamped_len as u32)));
                }
            }
        }

        Ok(delivered)
    }
}
