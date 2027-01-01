//! Ampere (`GA102`, `AMPERE_COMPUTE_B` `0xC7C0`) Queue Meta Data v3.0
//! (`NVC7C0_QMDV03_00`) clean-room MITNC-1.1 encoder.
//!
//! Bit positions match NVIDIA's published MIT-licensed `clc7c0qmd.h`
//! (`NVC7C0_QMDV03_00`, 256 bytes = 64 `u32` words, 256-byte aligned).

/// 256-byte (`64 x u32`) Ampere QMD v3.0 descriptor (`NVC7C0_QMDV03_00`).
///
/// Hardware requires the GPU virtual address passed to `SEND_PCAS_A` (`va >> 8`)
/// to be 256-byte aligned.
#[repr(C, align(256))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdV3 {
    words: [u32; 64],
}

/// Standard compute group ID (`NVC7C0_QMDV03_00_QMD_GROUP_ID`).
pub const QMD_GROUP_ID_DEFAULT: u32 = 0x3F;
/// `NVC7C0_QMDV03_00_CWD_MEMBAR_TYPE_L1_SYSMEMBAR`.
pub const CWD_MEMBAR_L1_SYSMEMBAR: u32 = 0x1;
/// `NVC7C0_QMDV03_00_CWD_MEMBAR_TYPE_L1_MEMBAR` (VRAM L2 coherent without PCIe sysmem stall).
pub const CWD_MEMBAR_L1_MEMBAR: u32 = 0x3;
/// `NVC7C0_QMDV03_00_RELEASE0_MEMBAR_TYPE_FE_SYSMEMBAR`.
pub const RELEASE_MEMBAR_FE_SYSMEMBAR: u32 = 0x1;
/// `NVC7C0_QMDV03_00_RELEASE0_STRUCTURE_SIZE_SEMAPHORE_FOUR_WORDS`.
pub const RELEASE_STRUCT_FOUR_WORDS: u32 = 0x0;
/// `NVC7C0_QMDV03_00_RELEASE0_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD`.
pub const RELEASE_STRUCT_ONE_WORD: u32 = 0x1;
/// `NVC7C0_QMDV03_00_DEPENDENT_QMD0_ACTION_QMD_SCHEDULE`.
pub const DEPENDENT_QMD_ACTION_SCHEDULE: u32 = 0x1;
/// `NVC7C0_QMDV03_00_DEPENDENT_QMD0_ACTION_QMD_INVALIDATE_COPY_SCHEDULE`.
pub const DEPENDENT_QMD_ACTION_INVALIDATE_COPY_SCHEDULE: u32 = 0x3;
/// Ampere `sm_86` SASS version byte (`NVC7C0_QMDV03_00_SASS_VERSION`).
pub const SASS_VERSION_SM86: u32 = 0x86;

impl Default for QmdV3 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl QmdV3 {
    /// Create an all-zero 256-byte QMD v3.0 buffer.
    pub const fn zeroed() -> Self {
        Self { words: [0; 64] }
    }

    /// Write an inclusive bitfield `MW(high:low)` into the 64-word QMD array.
    #[inline]
    pub fn set_bits(&mut self, low: usize, high: usize, val: u32) {
        debug_assert!(low <= high && high < 64 * 32);
        let width = high - low + 1;
        debug_assert!(width <= 32);
        let mask: u32 = if width == 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        let v = val & mask;
        let w = low / 32;
        let shift = low % 32;
        let low_bits = 32 - shift;
        if width <= low_bits {
            self.words[w] = (self.words[w] & !(mask << shift)) | (v << shift);
        } else {
            let lo_mask = (1u32 << low_bits) - 1;
            self.words[w] = (self.words[w] & !(lo_mask << shift)) | ((v & lo_mask) << shift);
            let hi_bits = width - low_bits;
            let hi_mask = (1u32 << hi_bits) - 1;
            self.words[w + 1] = (self.words[w + 1] & !hi_mask) | ((v >> low_bits) & hi_mask);
        }
    }

    /// Read an inclusive bitfield `MW(high:low)` from the 64-word QMD array.
    #[inline]
    pub fn get_bits(&self, low: usize, high: usize) -> u32 {
        debug_assert!(low <= high && high < 64 * 32);
        let width = high - low + 1;
        let mask: u32 = if width == 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        let w = low / 32;
        let shift = low % 32;
        let low_bits = 32 - shift;
        if width <= low_bits {
            (self.words[w] >> shift) & mask
        } else {
            let lo = self.words[w] >> shift;
            let hi = self.words[w + 1] << low_bits;
            (lo | hi) & mask
        }
    }

    /// Build an Ampere `QMD v3.0` CTA compute grid dispatch descriptor.
    ///
    /// - `program_va`: 16-byte-aligned GPU VA of the `sm_86` shader entry point.
    /// - `grid`: `(width, height, depth)` in CTAs (`>= 1`).
    /// - `block`: `(x, y, z)` threads per CTA (`>= 1`).
    /// - `registers`: per-thread 32-bit register count (clamped to `[8, 255]`).
    /// - `smem_bytes`: dynamic + static shared memory bytes per CTA.
    pub fn new_cta(
        program_va: u64,
        grid: [u32; 3],
        block: [u16; 3],
        registers: u16,
        smem_bytes: u32,
    ) -> Self {
        let mut q = Self::zeroed();

        // Core header & QMD v3.0 version.
        q.set_bits(128, 133, QMD_GROUP_ID_DEFAULT);
        q.set_bits(134, 134, 1); // SM_GLOBAL_CACHING_ENABLE
        q.set_bits(189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(191, 191, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        q.set_bits(368, 369, CWD_MEMBAR_L1_MEMBAR);
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT_NO_CHECK
        q.set_bits(382, 382, 0); // SAMPLER_INDEX_INDEPENDENTLY
        q.set_bits(576, 579, 0); // QMD_VERSION (minor) = 0
        q.set_bits(580, 583, 3); // QMD_MAJOR_VERSION = 3

        // Grid & block dimensions.
        q.set_bits(384, 415, grid[0].max(1));
        q.set_bits(416, 431, grid[1].max(1));
        q.set_bits(448, 463, grid[2].max(1));
        q.set_bits(592, 607, block[0].max(1) as u32);
        q.set_bits(608, 623, block[1].max(1) as u32);
        q.set_bits(624, 639, block[2].max(1) as u32);

        // Register & SM shared-memory carveout (Ampere GA102: 100 KiB max smem / 28 KiB L1).
        // Use a uniform 100 KiB carveout (code 26) across all kernels so SKED never drains SMs
        // to repartition L1/SMEM between chained kernels, and 36-46 KiB kernels (w4a16_gemm_b16,
        // nvfp4_gemm_pf, nvfp4_matvec, gqa_prefill, df_window_gqa) run at 2 CTAs/SM instead of 1.
        let regs = registers.clamp(8, 255) as u32;
        q.set_bits(648, 656, regs); // REGISTER_COUNT_V
        let smem_aligned = (smem_bytes + 255) & !255;
        q.set_bits(544, 561, smem_aligned); // SHARED_MEMORY_SIZE
        const GA102_SMEM_100K_CFG: u32 = 26;
        q.set_bits(562, 567, GA102_SMEM_100K_CFG); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(569, 574, GA102_SMEM_100K_CFG); // MAX_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(657, 662, GA102_SMEM_100K_CFG); // TARGET_SM_CONFIG_SHARED_MEM_SIZE

        // Program entry VA (49-bit).
        q.set_bits(1536, 1567, program_va as u32);
        q.set_bits(1568, 1584, (program_va >> 32) as u32);
        q.set_bits(1656, 1663, SASS_VERSION_SM86);

        q
    }

    /// Bind constant buffer slot `slot` (`0..=7`). `size_bytes` must be 16-byte aligned.
    pub fn set_const_buf(&mut self, slot: usize, gpu_va: u64, size_bytes: u32, invalidate: bool) {
        debug_assert!(slot < 8);
        self.set_bits(640 + slot, 640 + slot, 1);
        let base = 1024 + slot * 64;
        self.set_bits(base, base + 31, gpu_va as u32);
        self.set_bits(base + 32, base + 48, (gpu_va >> 32) as u32);
        self.set_bits(base + 50, base + 50, u32::from(invalidate));
        self.set_bits(base + 51, base + 63, (size_bytes + 15) >> 4);
    }

    /// Chain a dependent QMD (`next_qmd_va` must be 256-byte aligned, `< 40 bits`).
    pub fn set_dependent_qmd0(&mut self, next_qmd_va: u64, action: u32, prefetch: bool) {
        debug_assert!(next_qmd_va & 0xFF == 0);
        self.set_bits(480, 511, (next_qmd_va >> 8) as u32);
        self.set_bits(512, 512, 1); // DEPENDENT_QMD0_ENABLE
        self.set_bits(513, 515, action);
        self.set_bits(516, 516, u32::from(prefetch));
    }

    /// Configure `RELEASE0` completion semaphore (64-bit payload or 32-bit one-word).
    pub fn set_release0(
        &mut self,
        sem_va: u64,
        payload: u64,
        one_word: bool,
        sysmembar: bool,
    ) {
        self.set_bits(768, 799, sem_va as u32);
        self.set_bits(800, 807, (sem_va >> 32) as u32);
        self.set_bits(819, 819, u32::from(sysmembar));
        self.set_bits(823, 823, 1); // RELEASE0_ENABLE
        self.set_bits(829, 829, u32::from(!one_word)); // PAYLOAD64B
        self.set_bits(
            830,
            831,
            if one_word {
                RELEASE_STRUCT_ONE_WORD
            } else {
                RELEASE_STRUCT_FOUR_WORDS
            },
        );
        self.set_bits(832, 863, payload as u32);
        self.set_bits(864, 895, (payload >> 32) as u32);
    }

    /// Enable shader instruction prefetching for `program_va`.
    pub fn set_program_prefetch(&mut self, program_va: u64, size_bytes: u32) {
        let shifted = program_va >> 8;
        self.set_bits(256, 287, shifted as u32);
        self.set_bits(1632, 1640, (shifted >> 32) as u32);
        let chunks_256b = size_bytes.div_ceil(256).min(511);
        self.set_bits(1641, 1649, chunks_256b);
    }

    /// Use VRAM-only L2 membar (`CWD_MEMBAR_L1_MEMBAR`) instead of PCIe sysmembar.
    #[inline]
    pub fn set_membar_vram_only(&mut self) {
        self.set_bits(368, 369, CWD_MEMBAR_L1_MEMBAR);
    }

    /// Keep the SM constant cache warm across consecutive kernels in the same slice.
    #[inline]
    pub fn set_keep_const_cache(&mut self) {
        self.set_bits(191, 191, 0);
    }

    /// Set `NVC7C0_QMDV03_00_BARRIER_COUNT` (`MW(767:763)`).
    #[inline]
    pub fn set_barrier_count(&mut self, barriers: u8) {
        self.set_bits(763, 767, (barriers.min(16)) as u32);
    }

    /// Bind constant buffer slot `slot` (`0..=7`) with invalidation enabled.
    #[inline]
    pub fn set_cbuf(&mut self, slot: usize, gpu_va: u64, size_bytes: u32) {
        self.set_const_buf(slot, gpu_va, size_bytes, true);
    }

    /// Enable `NVC7C0_QMDV03_00_CONSTANT_BUFFER_PREFETCH_POST(slot)` (`MW(1073 + slot * 64)`)
    /// so SKED prefetches `c[slot]` into L2 for chained dependent QMDs.
    #[inline]
    pub fn set_cbuf_prefetch_post(&mut self, slot: usize, enable: bool) {
        debug_assert!(slot < 8);
        let bit = 1073 + slot * 64;
        self.set_bits(bit, bit, u32::from(enable));
    }

    /// Patch `DEPENDENT_QMD0` directly into a 256-byte little-endian serialized QMD v3.0.
    pub fn patch_dependent_qmd0_bytes(qmd_bytes: &mut [u8], next_qmd_va: u64, prefetch: bool) {
        debug_assert!(qmd_bytes.len() >= 256 && (next_qmd_va & 0xFF) == 0);
        // Word 15 (bits 511:480): DEPENDENT_QMD0_POINTER = next_qmd_va >> 8
        let ptr_word = (next_qmd_va >> 8) as u32;
        qmd_bytes[60..64].copy_from_slice(&ptr_word.to_le_bytes());
        // Word 16 (bits 543:512): bit 0 = ENABLE, bits 3:1 = ACTION (3 = INVALIDATE_COPY_SCHEDULE), bit 4 = PREFETCH
        let mut w16 = u32::from_le_bytes(qmd_bytes[64..68].try_into().unwrap());
        w16 &= !0x1F;
        w16 |= 1
            | (DEPENDENT_QMD_ACTION_INVALIDATE_COPY_SCHEDULE << 1)
            | (u32::from(prefetch) << 4);
        qmd_bytes[64..68].copy_from_slice(&w16.to_le_bytes());
    }

    /// Patch `PROGRAM_PREFETCH` directly into a 256-byte little-endian serialized QMD v3.0.
    pub fn patch_program_prefetch_bytes(qmd_bytes: &mut [u8], program_va: u64, size_bytes: u32) {
        debug_assert!(qmd_bytes.len() >= 256 && (program_va & 0xFF) == 0);
        let shifted = program_va >> 8;
        // Word 8 (bits 287:256): PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        qmd_bytes[32..36].copy_from_slice(&(shifted as u32).to_le_bytes());
        // Word 51 (bits 1663:1632): bits [8:0] = ADDR_UPPER_SHIFTED, bits [17:9] = SIZE (256B chunks)
        let mut w51 = u32::from_le_bytes(qmd_bytes[204..208].try_into().unwrap());
        let hi = ((shifted >> 32) as u32) & 0x1FF;
        let chunks = size_bytes.div_ceil(256).min(511);
        w51 &= !0x0003_FFFF;
        w51 |= hi | (chunks << 9);
        qmd_bytes[204..208].copy_from_slice(&w51.to_le_bytes());
    }

    #[inline]
    pub const fn as_words(&self) -> &[u32; 64] {
        &self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qmd_v3_encodes_version_grid_cb0_and_chain() {
        let mut q = QmdV3::new_cta(0x1_0000_2000, [108, 2, 1], [256, 1, 1], 96, 32 * 1024);
        q.set_const_buf(0, 0x1_0000_4000, 0x400, true);
        q.set_cbuf_prefetch_post(0, true);
        q.set_dependent_qmd0(0x00_2000_0100, DEPENDENT_QMD_ACTION_SCHEDULE, true);
        q.set_release0(0x00_3000_0000, 0xDEAD_BEEF_1234_5678, false, true);

        assert_eq!(core::mem::size_of::<QmdV3>(), 256);
        assert_eq!(core::mem::align_of::<QmdV3>(), 256);
        assert_eq!(q.get_bits(580, 583), 3); // major version 3
        assert_eq!(q.get_bits(576, 579), 0); // minor version 0
        assert_eq!(q.get_bits(384, 415), 108);
        assert_eq!(q.get_bits(592, 607), 256);
        assert_eq!(q.get_bits(648, 656), 96);
        assert_eq!(q.get_bits(562, 567), 26); // uniform 100 KiB SMEM carveout
        assert_eq!(q.get_bits(657, 662), 26);
        assert_eq!(q.get_bits(1656, 1663), SASS_VERSION_SM86);
        assert_eq!(q.get_bits(640, 640), 1); // CB0 valid
        assert_eq!(q.get_bits(1073, 1073), 1); // CB0 prefetch post
        assert_eq!(q.get_bits(480, 511), 0x0020_0001); // dependent QMD0 >> 8
        assert_eq!(q.get_bits(512, 512), 1);
        assert_eq!(q.get_bits(823, 823), 1); // release0 enable
        assert_eq!(q.get_bits(832, 863), 0x1234_5678);
        assert_eq!(q.get_bits(864, 895), 0xDEAD_BEEF);
    }
}
