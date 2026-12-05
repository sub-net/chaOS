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
    pub private_data_size: usize,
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
        let size_dwords = rd32(0x18) as usize;
        let key_size_dwords = rd32(0x1C) as usize;
        let modulus_size_dwords = rd32(0x20) as usize;
        let exponent_size_dwords = rd32(0x24) as usize;

        let fixed_header_dwords = header_len_dwords
            .checked_sub(
                key_size_dwords
                    .saturating_add(modulus_size_dwords)
                    .saturating_add(exponent_size_dwords),
            )
            .ok_or(FirmwareError::InvalidHeaderLength(
                header_len_dwords.saturating_mul(4),
            ))?;
        let header_bytes = fixed_header_dwords.saturating_mul(4);
        if header_bytes != CSS_MIN_HEADER_BYTES {
            return Err(FirmwareError::InvalidHeaderLength(header_bytes));
        }

        let sw_ver = rd32(0x40);
        let sw_major = ((sw_ver >> 16) & 0xFF) as u8;
        let sw_minor = ((sw_ver >> 8) & 0xFF) as u8;
        let sw_patch = (sw_ver & 0xFF) as u8;

        let ucode_dwords = size_dwords
            .checked_sub(header_len_dwords)
            .ok_or(FirmwareError::InvalidPayloadBounds)?;
        let ucode_size = ucode_dwords.saturating_mul(4);
        let rsa_bytes = key_size_dwords.saturating_mul(4);
        let ucode_offset = header_bytes;
        let rsa_sig_offset = ucode_offset.saturating_add(ucode_size);
        if ucode_size == 0 || rsa_sig_offset.saturating_add(rsa_bytes) > raw.len() {
            return Err(FirmwareError::InvalidPayloadBounds);
        }

        let private_data_size = rd32(0x78) as usize;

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
            private_data_size,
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
        // Real Intel BMG CSS layout: 128B CSS header + 4096B uCode + 384B RSA-3072 sig.
        // header_len_dwords = 32 (fixed) + 96 (key) + 96 (modulus) + 1 (exp) = 225 dwords.
        let header_dwords = 225usize;
        let ucode_bytes = 4096usize;
        let rsa_bytes = 384usize;
        let size_dwords = header_dwords + (ucode_bytes / 4);
        let mut blob = vec![0u8; CSS_MIN_HEADER_BYTES + ucode_bytes + rsa_bytes];

        blob[0x00..0x04].copy_from_slice(&CSS_MODULE_TYPE.to_le_bytes());
        blob[0x04..0x08].copy_from_slice(&(header_dwords as u32).to_le_bytes());
        blob[0x18..0x1C].copy_from_slice(&(size_dwords as u32).to_le_bytes());
        blob[0x1C..0x20].copy_from_slice(&96u32.to_le_bytes()); // RSA-3072 key 384B
        blob[0x20..0x24].copy_from_slice(&96u32.to_le_bytes()); // modulus 384B
        blob[0x24..0x28].copy_from_slice(&1u32.to_le_bytes()); // exponent 4B
        // GuC version 70.40.2 -> (70 << 16) | (40 << 8) | 2
        blob[0x40..0x44].copy_from_slice(&((70u32 << 16) | (40u32 << 8) | 2).to_le_bytes());
        blob[CSS_MIN_HEADER_BYTES..CSS_MIN_HEADER_BYTES + 4].copy_from_slice(b"GUC!");
        blob[CSS_MIN_HEADER_BYTES + ucode_bytes..CSS_MIN_HEADER_BYTES + ucode_bytes + 4]
            .copy_from_slice(b"RSA!");

        let view = UcCssView::parse(&blob).expect("valid CSS header");
        assert_eq!((view.sw_major, view.sw_minor, view.sw_patch), (70, 40, 2));
        assert_eq!(view.header_bytes, 128);
        assert_eq!(view.rsa_signature().len(), 384);
        assert_eq!(&view.rsa_signature()[..4], b"RSA!");
        assert_eq!(view.ucode().len(), 4096);
        assert_eq!(&view.ucode()[..4], b"GUC!");
    }
}
