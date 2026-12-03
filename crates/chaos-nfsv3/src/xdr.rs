//! Minimal RFC 4506 XDR encoder and decoder (`no_std` + `alloc`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::NfsError;

/// Maximum NFSv3 file handle length per RFC 1813 (`NFS3_FHSIZE`).
pub const NFS3_FHSIZE: usize = 64;

/// Maximum opaque/string allocation accepted from a single XDR field (16 MiB safety cap).
pub const MAX_XDR_OPAQUE_LEN: usize = 16 * 1024 * 1024;

#[inline]
pub const fn xdr_pad_len(len: usize) -> usize {
    (4 - (len & 3)) & 3
}

/// Big-endian RFC 4506 XDR encoder backed by a `Vec<u8>`.
pub struct XdrEncoder {
    buf: Vec<u8>,
}

impl XdrEncoder {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn put_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    #[inline]
    pub fn put_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    #[inline]
    pub fn put_bool(&mut self, v: bool) {
        self.put_u32(u32::from(v));
    }

    /// Encode fixed-length opaque bytes (no length prefix; zero-padded to 4-byte boundary).
    pub fn put_fixed_opaque(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
        let pad = xdr_pad_len(data.len());
        if pad > 0 {
            self.buf.extend_from_slice(&[0u8; 3][..pad]);
        }
    }

    /// Encode variable-length opaque (`u32 len`, payload, 0..3 zero pad bytes).
    pub fn put_opaque(&mut self, data: &[u8]) {
        self.put_u32(data.len() as u32);
        self.put_fixed_opaque(data);
    }

    /// Encode an XDR string (`opaque` UTF-8 bytes).
    #[inline]
    pub fn put_string(&mut self, s: &str) {
        self.put_opaque(s.as_bytes());
    }
}

/// Zero-copy big-endian RFC 4506 XDR decoder over a byte slice.
pub struct XdrDecoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> XdrDecoder<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn get_u32(&mut self) -> Result<u32, NfsError> {
        let end = self.pos.checked_add(4).ok_or(NfsError::MalformedXdr)?;
        let bytes = self.buf.get(self.pos..end).ok_or(NfsError::MalformedXdr)?;
        self.pos = end;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn get_u64(&mut self) -> Result<u64, NfsError> {
        let end = self.pos.checked_add(8).ok_or(NfsError::MalformedXdr)?;
        let bytes = self.buf.get(self.pos..end).ok_or(NfsError::MalformedXdr)?;
        self.pos = end;
        Ok(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    pub fn get_bool(&mut self) -> Result<bool, NfsError> {
        match self.get_u32()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(NfsError::MalformedXdr),
        }
    }

    /// Decode fixed-length opaque bytes (advancing past 4-byte XDR padding).
    pub fn get_fixed_opaque(&mut self, len: usize) -> Result<&'a [u8], NfsError> {
        let pad = xdr_pad_len(len);
        let data_end = self.pos.checked_add(len).ok_or(NfsError::MalformedXdr)?;
        let padded_end = data_end.checked_add(pad).ok_or(NfsError::MalformedXdr)?;
        if padded_end > self.buf.len() {
            return Err(NfsError::MalformedXdr);
        }
        let slice = &self.buf[self.pos..data_end];
        self.pos = padded_end;
        Ok(slice)
    }

    /// Decode variable-length opaque slice without copying.
    pub fn get_opaque_slice(&mut self, max_len: usize) -> Result<&'a [u8], NfsError> {
        let len = self.get_u32()? as usize;
        if len > max_len || len > MAX_XDR_OPAQUE_LEN {
            return Err(NfsError::MalformedXdr);
        }
        self.get_fixed_opaque(len)
    }

    /// Decode an XDR string into a UTF-8 `String` (lossy fallback for non-UTF-8 server names).
    pub fn get_string(&mut self, max_len: usize) -> Result<String, NfsError> {
        let raw = self.get_opaque_slice(max_len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }
}
