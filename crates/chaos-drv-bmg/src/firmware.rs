//! Clean-room Intel uC Firmware CSS (Code Signing Structure) header parser.
//!
//! Parses locally staged `bmg_guc_70.bin` / `bmg_huc.bin` images from the UEFI
//! ESP (`\EFI\INTEL\`) without committing any proprietary firmware blobs.

/// CSS module type identifier for Intel GuC/HuC firmware (`uc_css_header.module_type`).
pub const CSS_MODULE_TYPE: u32 = 0x0000_0006;
/// Minimum CSS header size (32 dwords = 128 bytes).
pub const CSS_MIN_HEADER_BYTES: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirmwareError {
    TooShort,
    InvalidModuleType(u32),
    InvalidHeaderLength(usize),
    InvalidPayloadBounds,
}

/// Parsed Intel uC CSS firmware image view.
#[derive(Debug, Clone, Copy)]
pub struct UcCssView<'a> {
    pub raw: &'a [u8],
    pub header_bytes: usize,
    pub rsa_bytes: usize,
    pub sw_major: u8,
    pub sw_minor: u8,
    pub sw_patch: u8,
    pub rsa_sig_offset: usize,
    pub ucode_offset: usize,
    pub ucode_size: usize,
}

impl<'a> UcCssView<'a> {
    /// Parse a standard Intel CSS firmware binary (`bmg_guc_*.bin`).
    pub fn parse(raw: &'a [u8]) -> Result<Self, FirmwareError> {
        if raw.len() < CSS_MIN_HEADER_BYTES {
            return Err(FirmwareError::TooShort);
        }

        let rd32 = |off: usize| -> u32 {
            u32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
        };

        let module_type = rd32(0x00);
        if module_type != CSS_MODULE_TYPE {
            return Err(FirmwareError::InvalidModuleType(module_type));
        }

        let header_len_dwords = rd32(0x04) as usize;
        let header_bytes = header_len_dwords.saturating_mul(4);
        if header_bytes < CSS_MIN_HEADER_BYTES || header_bytes > raw.len() {
            return Err(FirmwareError::InvalidHeaderLength(header_bytes));
        }

        let sw_ver = rd32(0x44);
        let sw_major = ((sw_ver >> 16) & 0xFF) as u8;
        let sw_minor = ((sw_ver >> 8) & 0xFF) as u8;
        let sw_patch = (sw_ver & 0xFF) as u8;

        let key_size_dwords = rd32(0x50) as usize;
        let modulus_size_dwords = rd32(0x54) as usize;
        let exponent_size_dwords = rd32(0x58) as usize;

        let rsa_bytes = key_size_dwords.saturating_mul(4);
        let ucode_offset = header_bytes;
        let ucode_size = raw.len().saturating_sub(header_bytes);
        if ucode_size == 0 {
            return Err(FirmwareError::InvalidPayloadBounds);
        }

        // RSA signature sits immediately after the fixed 128-byte header + modulus + exponent.
        let rsa_sig_offset = CSS_MIN_HEADER_BYTES
            .saturating_add(modulus_size_dwords.saturating_mul(4))
            .saturating_add(exponent_size_dwords.saturating_mul(4));
        if rsa_bytes > 0 && rsa_sig_offset.saturating_add(rsa_bytes) > header_bytes {
            return Err(FirmwareError::InvalidPayloadBounds);
        }

        Ok(Self {
            raw,
            header_bytes,
            rsa_bytes,
            sw_major,
            sw_minor,
            sw_patch,
            rsa_sig_offset,
            ucode_offset,
            ucode_size,
        })
    }

    pub fn rsa_signature(&self) -> &'a [u8] {
        if self.rsa_bytes == 0 {
            &[]
        } else {
            &self.raw[self.rsa_sig_offset..self.rsa_sig_offset + self.rsa_bytes]
        }
    }

    pub fn ucode(&self) -> &'a [u8] {
        &self.raw[self.ucode_offset..self.ucode_offset + self.ucode_size]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::vec;

    #[test]
    fn parse_synthetic_bmg_guc_css_header() {
        // 128B fixed header + 256B modulus + 4B exponent + 256B RSA-2048 sig = 644B (161 dwords)
        let header_dwords = 161usize;
        let header_bytes = header_dwords * 4;
        let mut blob = vec![0u8; header_bytes + 4096];

        blob[0x00..0x04].copy_from_slice(&CSS_MODULE_TYPE.to_le_bytes());
        blob[0x04..0x08].copy_from_slice(&(header_dwords as u32).to_le_bytes());
        // GuC version 70.36.0 -> (70 << 16) | (36 << 8) | 0
        blob[0x44..0x48].copy_from_slice(&((70u32 << 16) | (36u32 << 8)).to_le_bytes());
        blob[0x50..0x54].copy_from_slice(&64u32.to_le_bytes()); // RSA key 256B
        blob[0x54..0x58].copy_from_slice(&64u32.to_le_bytes()); // modulus 256B
        blob[0x58..0x5C].copy_from_slice(&1u32.to_le_bytes()); // exponent 4B
        blob[header_bytes..header_bytes + 4].copy_from_slice(b"GUC!");

        let view = UcCssView::parse(&blob).expect("valid CSS header");
        assert_eq!((view.sw_major, view.sw_minor, view.sw_patch), (70, 36, 0));
        assert_eq!(view.rsa_signature().len(), 256);
        assert_eq!(view.ucode().len(), 4096);
        assert_eq!(&view.ucode()[..4], b"GUC!");
    }
}
