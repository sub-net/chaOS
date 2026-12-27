//! Minimal RFC 4506 XDR encoder and decoder (`no_std` + `alloc`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::NfsError;

/// Maximum NFSv3 file handle length per RFC 1813 (`NFS3_FHSIZE`).
pub const NFS3_FHSIZE: usize = 64;

/// Maximum opaque/string allocation accepted from a single XDR field (16 MiB safety cap).
pub const MAX_XDR_OPAQUE_LEN: usize = 16 * 1024 * 1024;

#[inline(always)]
pub const fn xdr_pad_len(len: usize) -> usize {
    (4 - (len & 3)) & 3
}

/// Loop-free overlapping copy for small lengths (`<= 64` bytes) that avoids `memcpy` PLT calls.
#[inline(always)]
pub(crate) unsafe fn fast_copy_nonoverlapping(src: *const u8, dst: *mut u8, len: usize) {
    unsafe {
        if len <= 64 {
            if len >= 32 {
                let w0 = (src as *const u64).read_unaligned();
                let w1 = (src.add(8) as *const u64).read_unaligned();
                let w2 = (src.add(16) as *const u64).read_unaligned();
                let w3 = (src.add(24) as *const u64).read_unaligned();
                let t0 = (src.add(len - 32) as *const u64).read_unaligned();
                let t1 = (src.add(len - 24) as *const u64).read_unaligned();
                let t2 = (src.add(len - 16) as *const u64).read_unaligned();
                let t3 = (src.add(len - 8) as *const u64).read_unaligned();
                (dst as *mut u64).write_unaligned(w0);
                (dst.add(8) as *mut u64).write_unaligned(w1);
                (dst.add(16) as *mut u64).write_unaligned(w2);
                (dst.add(24) as *mut u64).write_unaligned(w3);
                (dst.add(len - 32) as *mut u64).write_unaligned(t0);
                (dst.add(len - 24) as *mut u64).write_unaligned(t1);
                (dst.add(len - 16) as *mut u64).write_unaligned(t2);
                (dst.add(len - 8) as *mut u64).write_unaligned(t3);
            } else if len >= 16 {
                let w0 = (src as *const u64).read_unaligned();
                let w1 = (src.add(8) as *const u64).read_unaligned();
                let t0 = (src.add(len - 16) as *const u64).read_unaligned();
                let t1 = (src.add(len - 8) as *const u64).read_unaligned();
                (dst as *mut u64).write_unaligned(w0);
                (dst.add(8) as *mut u64).write_unaligned(w1);
                (dst.add(len - 16) as *mut u64).write_unaligned(t0);
                (dst.add(len - 8) as *mut u64).write_unaligned(t1);
            } else if len >= 8 {
                let w0 = (src as *const u64).read_unaligned();
                let w1 = (src.add(len - 8) as *const u64).read_unaligned();
                (dst as *mut u64).write_unaligned(w0);
                (dst.add(len - 8) as *mut u64).write_unaligned(w1);
            } else if len >= 4 {
                let w0 = (src as *const u32).read_unaligned();
                let w1 = (src.add(len - 4) as *const u32).read_unaligned();
                (dst as *mut u32).write_unaligned(w0);
                (dst.add(len - 4) as *mut u32).write_unaligned(w1);
            } else if len > 0 {
                let b0 = *src;
                let b1 = *src.add(len >> 1);
                let b2 = *src.add(len - 1);
                *dst = b0;
                *dst.add(len >> 1) = b1;
                *dst.add(len - 1) = b2;
            }
        } else {
            core::ptr::copy_nonoverlapping(src, dst, len);
        }
    }
}

/// Big-endian RFC 4506 XDR encoder backed by a `Vec<u8>`.
pub struct XdrEncoder {
    buf: Vec<u8>,
}

impl XdrEncoder {
    #[inline(always)]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[cold]
    #[inline(never)]
    fn grow_cold(&mut self, additional: usize) {
        self.buf.reserve(additional);
    }

    #[inline(always)]
    pub fn put_u32(&mut self, v: u32) {
        let len = self.buf.len();
        if self.buf.capacity() - len < 4 {
            self.grow_cold(4);
        }
        // SAFETY: At least 4 bytes of spare capacity are reserved.
        unsafe {
            core::ptr::write_unaligned(self.buf.as_mut_ptr().add(len) as *mut u32, v.to_be());
            self.buf.set_len(len + 4);
        }
    }

    #[inline(always)]
    pub fn put_u64(&mut self, v: u64) {
        let len = self.buf.len();
        if self.buf.capacity() - len < 8 {
            self.grow_cold(8);
        }
        // SAFETY: At least 8 bytes of spare capacity are reserved.
        unsafe {
            core::ptr::write_unaligned(self.buf.as_mut_ptr().add(len) as *mut u64, v.to_be());
            self.buf.set_len(len + 8);
        }
    }

    #[inline(always)]
    pub fn put_bool(&mut self, v: bool) {
        self.put_u32(u32::from(v));
    }

    /// Encode fixed-length opaque bytes (no length prefix; zero-padded to 4-byte boundary).
    #[inline(always)]
    pub fn put_fixed_opaque(&mut self, data: &[u8]) {
        let dlen = data.len();
        if dlen == 0 {
            return;
        }
        let total = (dlen + 3) & !3;
        let cur = self.buf.len();
        if self.buf.capacity() - cur < total {
            self.grow_cold(total);
        }
        // SAFETY: `total >= 4` bytes are reserved; zeroing the final 4-byte word before copying
        // guarantees the 0..3 trailing pad bytes are zero without branching.
        unsafe {
            let dst = self.buf.as_mut_ptr().add(cur);
            core::ptr::write_unaligned(dst.add(total - 4) as *mut u32, 0);
            fast_copy_nonoverlapping(data.as_ptr(), dst, dlen);
            self.buf.set_len(cur + total);
        }
    }

    /// Encode variable-length opaque (`u32 len`, payload, 0..3 zero pad bytes).
    #[inline(always)]
    pub fn put_opaque(&mut self, data: &[u8]) {
        let dlen = data.len();
        let padded = (dlen + 3) & !3;
        let total = 4 + padded;
        let cur = self.buf.len();
        if self.buf.capacity() - cur < total {
            self.grow_cold(total);
        }
        // SAFETY: `total >= 4` bytes are reserved; writing 0 to the final 4-byte word guarantees
        // trailing pad bytes are zero (and is overwritten by the length word when `dlen == 0`).
        unsafe {
            let dst = self.buf.as_mut_ptr().add(cur);
            core::ptr::write_unaligned(dst.add(total - 4) as *mut u32, 0);
            core::ptr::write_unaligned(dst as *mut u32, (dlen as u32).to_be());
            if dlen != 0 {
                fast_copy_nonoverlapping(data.as_ptr(), dst.add(4), dlen);
            }
            self.buf.set_len(cur + total);
        }
    }

    /// Encode an XDR string (`opaque` UTF-8 bytes).
    #[inline(always)]
    pub fn put_string(&mut self, s: &str) {
        self.put_opaque(s.as_bytes());
    }
}

/// Copy `len >= 1` bytes from `src` into uninitialized `dst` in a single pass while returning
/// `true` iff all bytes are pure ASCII (`< 0x80`).
#[inline(always)]
unsafe fn copy_and_check_ascii(src: *const u8, dst: *mut u8, len: usize) -> bool {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let mut acc = 0u64;
    unsafe {
        if len >= 8 {
            let mut i = 0usize;
            let end16 = len & !15;
            while i < end16 {
                let w0 = (src.add(i) as *const u64).read_unaligned();
                let w1 = (src.add(i + 8) as *const u64).read_unaligned();
                (dst.add(i) as *mut u64).write_unaligned(w0);
                (dst.add(i + 8) as *mut u64).write_unaligned(w1);
                acc |= w0 | w1;
                i += 16;
            }
            if i + 8 <= len {
                let w = (src.add(i) as *const u64).read_unaligned();
                (dst.add(i) as *mut u64).write_unaligned(w);
                acc |= w;
            }
            let tail = (src.add(len - 8) as *const u64).read_unaligned();
            (dst.add(len - 8) as *mut u64).write_unaligned(tail);
            acc |= tail;
        } else if len >= 4 {
            let w0 = (src as *const u32).read_unaligned();
            let w1 = (src.add(len - 4) as *const u32).read_unaligned();
            (dst as *mut u32).write_unaligned(w0);
            (dst.add(len - 4) as *mut u32).write_unaligned(w1);
            acc = (w0 | w1) as u64;
        } else {
            let b0 = *src;
            let b1 = *src.add(len >> 1);
            let b2 = *src.add(len - 1);
            *dst = b0;
            *dst.add(len >> 1) = b1;
            *dst.add(len - 1) = b2;
            acc = (b0 | b1 | b2) as u64;
        }
    }
    (acc & HIGH_BITS) == 0
}

#[cold]
#[inline(never)]
fn finish_non_ascii_cold(v: Vec<u8>) -> String {
    match String::from_utf8(v) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }
}

/// Zero-copy big-endian RFC 4506 XDR decoder over a byte slice.
pub struct XdrDecoder<'a> {
    rest: &'a [u8],
    orig_len: usize,
}

impl<'a> XdrDecoder<'a> {
    #[inline(always)]
    pub fn new(buf: &'a [u8]) -> Self {
        Self {
            rest: buf,
            orig_len: buf.len(),
        }
    }

    #[inline(always)]
    pub fn remaining(&self) -> usize {
        self.rest.len()
    }

    #[inline(always)]
    pub fn position(&self) -> usize {
        self.orig_len - self.rest.len()
    }

    #[inline(always)]
    pub(crate) fn take_raw(&mut self, len: usize) -> Result<&'a [u8], NfsError> {
        if self.rest.len() < len {
            return Err(NfsError::MalformedXdr);
        }
        let p = self.rest.as_ptr();
        let rem = self.rest.len() - len;
        // SAFETY: `len <= self.rest.len()`.
        let slice = unsafe { core::slice::from_raw_parts(p, len) };
        self.rest = unsafe { core::slice::from_raw_parts(p.add(len), rem) };
        Ok(slice)
    }

    #[inline(always)]
    pub(crate) fn skip_raw(&mut self, len: usize) -> Result<(), NfsError> {
        if self.rest.len() < len {
            return Err(NfsError::MalformedXdr);
        }
        let p = self.rest.as_ptr();
        let rem = self.rest.len() - len;
        // SAFETY: `len <= self.rest.len()`.
        self.rest = unsafe { core::slice::from_raw_parts(p.add(len), rem) };
        Ok(())
    }

    #[inline(always)]
    pub fn get_u32(&mut self) -> Result<u32, NfsError> {
        if self.rest.len() < 4 {
            return Err(NfsError::MalformedXdr);
        }
        let p = self.rest.as_ptr();
        // SAFETY: `self.rest.len() >= 4`.
        let v = unsafe { u32::from_be((p as *const u32).read_unaligned()) };
        self.rest = unsafe { core::slice::from_raw_parts(p.add(4), self.rest.len() - 4) };
        Ok(v)
    }

    #[inline(always)]
    pub fn get_u64(&mut self) -> Result<u64, NfsError> {
        if self.rest.len() < 8 {
            return Err(NfsError::MalformedXdr);
        }
        let p = self.rest.as_ptr();
        // SAFETY: `self.rest.len() >= 8`.
        let v = unsafe { u64::from_be((p as *const u64).read_unaligned()) };
        self.rest = unsafe { core::slice::from_raw_parts(p.add(8), self.rest.len() - 8) };
        Ok(v)
    }

    #[inline(always)]
    pub fn get_bool(&mut self) -> Result<bool, NfsError> {
        if self.rest.len() < 4 {
            return Err(NfsError::MalformedXdr);
        }
        let p = self.rest.as_ptr();
        // SAFETY: `self.rest.len() >= 4`.
        let v_be = unsafe { (p as *const u32).read_unaligned() };
        self.rest = unsafe { core::slice::from_raw_parts(p.add(4), self.rest.len() - 4) };
        if v_be == 0 {
            Ok(false)
        } else if v_be == 1u32.to_be() {
            Ok(true)
        } else {
            Err(NfsError::MalformedXdr)
        }
    }

    /// Decode fixed-length opaque bytes (advancing past 4-byte XDR padding).
    #[inline(always)]
    pub fn get_fixed_opaque(&mut self, len: usize) -> Result<&'a [u8], NfsError> {
        let padded = len.checked_add(3).ok_or(NfsError::MalformedXdr)? & !3;
        if padded > self.rest.len() {
            return Err(NfsError::MalformedXdr);
        }
        let p = self.rest.as_ptr();
        let rem = self.rest.len() - padded;
        // SAFETY: `len <= padded <= self.rest.len()`.
        let slice = unsafe { core::slice::from_raw_parts(p, len) };
        self.rest = unsafe { core::slice::from_raw_parts(p.add(padded), rem) };
        Ok(slice)
    }

    /// Decode variable-length opaque slice without copying.
    #[inline(always)]
    pub fn get_opaque_slice(&mut self, max_len: usize) -> Result<&'a [u8], NfsError> {
        if self.rest.len() < 4 {
            return Err(NfsError::MalformedXdr);
        }
        let p = self.rest.as_ptr();
        // SAFETY: `self.rest.len() >= 4`.
        let len = unsafe { u32::from_be((p as *const u32).read_unaligned()) } as usize;
        let cap = max_len.min(MAX_XDR_OPAQUE_LEN);
        if len > cap {
            return Err(NfsError::MalformedXdr);
        }
        // `len <= MAX_XDR_OPAQUE_LEN` (16 MiB), so `len + 3` cannot overflow.
        let padded = (len + 3) & !3;
        let rem = self.rest.len() - 4;
        if padded > rem {
            return Err(NfsError::MalformedXdr);
        }
        // SAFETY: `4 + len <= 4 + padded <= self.rest.len()`.
        let slice = unsafe { core::slice::from_raw_parts(p.add(4), len) };
        self.rest = unsafe { core::slice::from_raw_parts(p.add(4 + padded), rem - padded) };
        Ok(slice)
    }

    /// Decode an XDR string into a UTF-8 `String` (lossy fallback for non-UTF-8 server names).
    #[inline]
    pub fn get_string(&mut self, max_len: usize) -> Result<String, NfsError> {
        let raw = self.get_opaque_slice(max_len)?;
        let len = raw.len();
        if len == 0 {
            return Ok(String::new());
        }
        let mut v = Vec::<u8>::with_capacity(len);
        // SAFETY: `v` has capacity `len >= 1`; `copy_and_check_ascii` initializes all `len` bytes.
        let is_ascii = unsafe {
            let ok = copy_and_check_ascii(raw.as_ptr(), v.as_mut_ptr(), len);
            v.set_len(len);
            ok
        };
        if is_ascii {
            // SAFETY: all bytes are `< 0x80` (valid UTF-8).
            Ok(unsafe { String::from_utf8_unchecked(v) })
        } else {
            Ok(finish_non_ascii_cold(v))
        }
    }
}
