//! Minimal `no_std` ELF64 section parser for user-supplied NVIDIA GSP firmware.
//!
//! No NVIDIA firmware binaries are stored in this repository. Users stage their
//! own locally supplied `gsp_*.bin` and FMC files on the UEFI ESP at deploy time.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElfError {
    TooShort,
    BadMagic,
    NotElf64Le,
    BadSectionTable,
    MissingSection,
}

/// Read-only view over an ELF64 little-endian firmware container (e.g. `gsp_gb20x.bin`).
pub struct Elf64View<'a> {
    data: &'a [u8],
    shoff: usize,
    shentsize: usize,
    shnum: usize,
    shstrndx: usize,
}

impl<'a> Elf64View<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, ElfError> {
        if data.len() < 64 {
            return Err(ElfError::TooShort);
        }
        if &data[0..4] != b"\x7fELF" {
            return Err(ElfError::BadMagic);
        }
        // EI_CLASS = 2 (ELFCLASS64), EI_DATA = 1 (ELFDATA2LSB)
        if data[4] != 2 || data[5] != 1 {
            return Err(ElfError::NotElf64Le);
        }

        let shoff = usize::try_from(u64::from_le_bytes(data[40..48].try_into().unwrap()))
            .map_err(|_| ElfError::BadSectionTable)?;
        let shentsize = u16::from_le_bytes(data[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(data[60..62].try_into().unwrap()) as usize;
        let shstrndx = u16::from_le_bytes(data[62..64].try_into().unwrap()) as usize;

        if shentsize < 64 || shnum == 0 || shstrndx >= shnum {
            return Err(ElfError::BadSectionTable);
        }
        let table_end = shoff
            .checked_add(shentsize.checked_mul(shnum).ok_or(ElfError::BadSectionTable)?)
            .ok_or(ElfError::BadSectionTable)?;
        if table_end > data.len() {
            return Err(ElfError::BadSectionTable);
        }

        Ok(Self {
            data,
            shoff,
            shentsize,
            shnum,
            shstrndx,
        })
    }

    fn section_header(&self, idx: usize) -> Option<(u32, usize, usize)> {
        const SHT_NOBITS: u32 = 8;
        if idx >= self.shnum {
            return None;
        }
        let off = self.shoff.checked_add(idx.checked_mul(self.shentsize)?)?;
        let h_end = off.checked_add(64)?;
        if h_end > self.data.len() {
            return None;
        }
        let h = &self.data[off..h_end];
        let sh_name = u32::from_le_bytes(h[0..4].try_into().ok()?);
        let sh_type = u32::from_le_bytes(h[4..8].try_into().ok()?);
        if sh_type == SHT_NOBITS {
            return None;
        }
        let sh_offset = usize::try_from(u64::from_le_bytes(h[24..32].try_into().ok()?)).ok()?;
        let sh_size = usize::try_from(u64::from_le_bytes(h[32..40].try_into().ok()?)).ok()?;
        let end = sh_offset.checked_add(sh_size)?;
        if end > self.data.len() {
            return None;
        }
        Some((sh_name, sh_offset, sh_size))
    }

    /// Return the raw byte slice of the named ELF section (for example `.fwimage`
    /// or `.fwsignature_gb20x`).
    pub fn section(&self, target_name: &str) -> Result<&'a [u8], ElfError> {
        let (_, str_off, str_size) = self
            .section_header(self.shstrndx)
            .ok_or(ElfError::BadSectionTable)?;
        let strtab = &self.data[str_off..str_off + str_size];

        for idx in 0..self.shnum {
            let Some((name_off, sec_off, sec_size)) = self.section_header(idx) else {
                continue;
            };
            let name_start = name_off as usize;
            if name_start >= strtab.len() {
                continue;
            }
            let tail = &strtab[name_start..];
            let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            if &tail[..nul] == target_name.as_bytes() {
                return Ok(&self.data[sec_off..sec_off + sec_size]);
            }
        }
        Err(ElfError::MissingSection)
    }
}

/// Auth metadata for an NVIDIA-signed FMC image passed to FSP in `NvdmPayloadCot`.
///
/// Exact binary layout of `/EFI/NVIDIA/fmc.auth` (816 bytes):
/// - `hash384`: 48 bytes (12 x u32)
/// - `public_key`: 384 bytes (96 x u32, RSA-3072)
/// - `signature`: 384 bytes (96 x u32, RSA-3072)
#[derive(Debug, Clone, Copy)]
pub struct FmcAuth {
    pub hash384: [u32; 12],
    pub public_key: [u32; 96],
    pub signature: [u32; 96],
}

impl FmcAuth {
    pub const BYTE_LEN: usize = (12 + 96 + 96) * 4;

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::BYTE_LEN {
            return None;
        }
        let mut hash384 = [0u32; 12];
        let mut public_key = [0u32; 96];
        let mut signature = [0u32; 96];

        let mut cursor = 0usize;
        for w in &mut hash384 {
            *w = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().ok()?);
            cursor += 4;
        }
        for w in &mut public_key {
            *w = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().ok()?);
            cursor += 4;
        }
        for w in &mut signature {
            *w = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().ok()?);
            cursor += 4;
        }

        Some(Self {
            hash384,
            public_key,
            signature,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::vec;

    #[test]
    fn parse_synthetic_elf64_fwimage() {
        // Minimal ELF64 with 3 sections: null, .shstrtab, .fwimage.
        let strtab = b"\0.shstrtab\0.fwimage\0";
        let payload = b"GSP_ELF_PAYLOAD";
        let str_off = 64usize;
        let pay_off = str_off + strtab.len();
        let sh_off = (pay_off + payload.len() + 7) & !7;
        let mut buf = vec![0u8; sh_off + 3 * 64];

        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // 64-bit
        buf[5] = 1; // little-endian
        buf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&3u16.to_le_bytes());
        buf[62..64].copy_from_slice(&1u16.to_le_bytes());

        buf[str_off..str_off + strtab.len()].copy_from_slice(strtab);
        buf[pay_off..pay_off + payload.len()].copy_from_slice(payload);

        // Section 1: .shstrtab
        let s1 = sh_off + 64;
        buf[s1..s1 + 4].copy_from_slice(&1u32.to_le_bytes());
        buf[s1 + 24..s1 + 32].copy_from_slice(&(str_off as u64).to_le_bytes());
        buf[s1 + 32..s1 + 40].copy_from_slice(&(strtab.len() as u64).to_le_bytes());

        // Section 2: .fwimage
        let s2 = sh_off + 128;
        buf[s2..s2 + 4].copy_from_slice(&11u32.to_le_bytes());
        buf[s2 + 24..s2 + 32].copy_from_slice(&(pay_off as u64).to_le_bytes());
        buf[s2 + 32..s2 + 40].copy_from_slice(&(payload.len() as u64).to_le_bytes());

        let elf = Elf64View::parse(&buf).unwrap();
        assert_eq!(elf.section(".fwimage").unwrap(), payload);
        assert_eq!(elf.section(".missing"), Err(ElfError::MissingSection));

        // SHT_NOBITS (sh_type == 8) must be skipped rather than returning file bytes.
        buf[s2 + 4..s2 + 8].copy_from_slice(&8u32.to_le_bytes());
        let elf_nobits = Elf64View::parse(&buf).unwrap();
        assert_eq!(elf_nobits.section(".fwimage"), Err(ElfError::MissingSection));
    }
}
