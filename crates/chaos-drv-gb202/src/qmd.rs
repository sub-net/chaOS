//! Blackwell (`GB202`, `BLACKWELL_COMPUTE_B` `0xCEC0`) Queue Meta Data v5.0
//! (`NVCEC0_QMDV05_00`) clean-room MITNC-1.1 encoder.
//!
//! Bit positions match NVIDIA's published MIT-licensed `clcec0qmd.h` / Mesa
//! `nak/qmd.rs` (`Qmd5_0`, 384 bytes = 96 `u32` words, 256-byte aligned).

/// 384-byte (`96 x u32`) Blackwell QMD v5.0 descriptor (`NVCEC0_QMDV05_00`).
///
/// Hardware requires the GPU virtual address passed to `SEND_PCAS_A` (`va >> 8`)
/// to be 256-byte aligned.
#[repr(C, align(256))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdV5 {
    words: [u32; 96],
}

/// `NVCEC0_QMDV05_00_QMD_TYPE_GRID_CTA`.
pub const QMD_TYPE_GRID_CTA: u32 = 0x2;
/// Standard compute group ID (`NVCEC0_QMDV05_00_QMD_GROUP_ID`).
pub const QMD_GROUP_ID_DEFAULT: u32 = 0x1F;
/// `NVCEC0_QMDV05_00_CWD_MEMBAR_TYPE_L1_SYSMEMBAR`.
pub const CWD_MEMBAR_L1_SYSMEMBAR: u32 = 0x1;
/// `NVCEC0_QMDV05_00_CWD_MEMBAR_TYPE_L1_MEMBAR` (VRAM L2 coherent without PCIe sysmem stall).
pub const CWD_MEMBAR_L1_MEMBAR: u32 = 0x3;
/// `NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE_FOUR_WORDS` (16 B: payload + timestamp).
pub const RELEASE_STRUCT_FOUR_WORDS: u32 = 0x0;
/// `NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR`.
pub const RELEASE_MEMBAR_FE_SYSMEMBAR: u32 = 0x1;

/// `NVCEC0_QMDV05_00_DEPENDENT_QMD0_ACTION_QMD_SCHEDULE`.
pub const DEPENDENT_QMD_ACTION_SCHEDULE: u32 = 0x1;
/// `NVCEC0_QMDV05_00_DEPENDENT_QMD0_ACTION_QMD_INVALIDATE_COPY_SCHEDULE`.
pub const DEPENDENT_QMD_ACTION_INVALIDATE_COPY_SCHEDULE: u32 = 0x3;
/// `NVCEC0_QMDV05_00_CONSTANT_BUFFER_PREFETCH_PREFETCH_PRE`.
pub const CONSTANT_BUFFER_PREFETCH_PRE: u32 = 0x1;

impl Default for QmdV5 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl QmdV5 {
    /// Create an all-zero 384-byte QMD v5.0 buffer.
    pub const fn zeroed() -> Self {
        Self { words: [0; 96] }
    }

    /// Write an inclusive bitfield `MW(high:low)` into the 96-word QMD array.
    #[inline]
    pub fn set_bits(&mut self, low: usize, high: usize, val: u32) {
        debug_assert!(low <= high && high < 96 * 32);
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

    /// Read an inclusive bitfield `MW(high:low)` from the 96-word QMD array.
    #[inline]
    pub fn get_bits(&self, low: usize, high: usize) -> u32 {
        debug_assert!(low <= high && high < 96 * 32);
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

    /// Build a Blackwell `QMD v5.0` CTA compute grid dispatch descriptor.
    ///
    /// - `program_va`: 16-byte-aligned GPU VA of the `sm_120a` shader entry point.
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

        // Core header & QMD v5.0 version.
        q.set_bits(144, 149, QMD_GROUP_ID_DEFAULT);
        q.set_bits(151, 153, QMD_TYPE_GRID_CTA);
        q.set_bits(456, 456, 1); // API_VISIBLE_CALL_LIMIT_NO_CHECK
        q.set_bits(457, 457, 0); // SAMPLER_INDEX_INDEPENDENTLY
        q.set_bits(464, 467, 0); // QMD_MINOR_VERSION = 0
        q.set_bits(468, 471, 5); // QMD_MAJOR_VERSION = 5
        q.set_bits(475, 475, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(477, 477, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        q.set_bits(624, 625, CWD_MEMBAR_L1_SYSMEMBAR);

        // 57-bit program entry address shifted right by 4 (16-byte aligned).
        debug_assert_eq!(program_va & 0xF, 0);
        let prog_s4 = program_va >> 4;
        q.set_bits(1024, 1055, prog_s4 as u32);
        q.set_bits(1056, 1076, (prog_s4 >> 32) as u32);

        // CTA thread block dimensions & register/barrier allocation.
        q.set_bits(1088, 1103, (block[0] as u32).clamp(1, 0xFFFF));
        q.set_bits(1104, 1119, (block[1] as u32).clamp(1, 0xFFFF));
        q.set_bits(1120, 1127, (block[2] as u32).clamp(1, 0xFF));
        let regs = (registers as u32).clamp(8, 255);
        q.set_bits(1128, 1136, regs);
        q.set_bits(1137, 1141, 0); // BARRIER_COUNT = 0

        // Shared memory size (rounded to 256 B, stored >> 7) + valid Blackwell SM carveout tiers.
        // CUDA 13.5 `sm_120a` places static `__shared__` variables starting at offset `0x400`
        // (1 KiB reserved driver/CGA prefix), and Blackwell SMEM carveout enums require valid
        // hardware tiers: 0 KiB (1), 32 KiB (9), 64 KiB (17), or 100 KiB (26 / 0x1A).
        let total_smem = if smem_bytes > 0 {
            smem_bytes.saturating_add(0x400)
        } else {
            0
        };
        let smem_aligned = total_smem.saturating_add(0xFF) & !0xFF;
        q.set_bits(1152, 1162, (smem_aligned >> 7).min(0x7FF));
        // Use a uniform 64 KiB preferred SMEM carveout across all <=64 KiB kernels so
        // Blackwell CWD/SKED never drains SMs to repartition L1/SMEM between consecutive
        // PDL-chained kernels, while giving multi-CTA kernels (e.g. 9 KiB x 6 CTAs/SM)
        // full 64 KiB SMEM residency and preserving 64 KiB L1 cache per SM.
        let target_tier_kb = if smem_aligned <= 64 * 1024 { 64 } else { 100 };
        let hw_cfg = Self::smem_kb_to_hw(target_tier_kb);
        let hw_max = Self::smem_kb_to_hw(100);
        q.set_bits(1163, 1168, hw_cfg);
        q.set_bits(1169, 1174, hw_max);
        q.set_bits(1175, 1180, hw_cfg);

        // Grid dimensions.
        q.set_bits(1248, 1279, grid[0].max(1));
        q.set_bits(1280, 1295, grid[1].clamp(1, 0xFFFF));
        q.set_bits(1312, 1327, grid[2].clamp(1, 0xFFFF));

        q
    }

    /// Configure the per-CTA hardware barrier count (`NVCEC0_QMDV05_00_BARRIER_COUNT`, 0..=16).
    /// Must be `>= 1` for shaders executing `__syncthreads()` (`BAR.SYNC`).
    #[inline]
    pub fn set_barrier_count(&mut self, count: u8) {
        self.set_bits(1137, 1141, (count as u32).min(16));
    }

    /// Switch CTA completion barrier from `L1_SYSMEMBAR` to `L1_MEMBAR` for pure VRAM pipelines.
    #[inline]
    pub fn set_membar_vram_only(&mut self) {
        self.set_bits(624, 625, CWD_MEMBAR_L1_MEMBAR);
    }

    /// Keep SM constant cache warm across static VRAM-resident `c[0x0]` slots.
    #[inline]
    pub fn set_keep_const_cache(&mut self) {
        self.set_bits(477, 477, 0);
    }

    /// Enable Blackwell `CWD_MEMBAR_TASK_CHASING_ENABLE` (`MW(350:350)`) so SKED/CWD
    /// can overlap dependent QMD launch preparation with the predecessor's tail membar.
    #[inline]
    pub fn set_task_chasing(&mut self, enable: bool) {
        self.set_bits(350, 350, enable as u32);
    }

    /// Enable pre-launch prefetch (`PREFETCH_PRE`) for constant buffer `idx` (`0..8`)
    /// up to `max_size_bytes` (rounded up to 256-byte units, clamped to 16 KiB, preserving
    /// any larger prefetch limit already configured for another constant buffer).
    #[inline]
    pub fn set_cbuf_prefetch_pre(&mut self, idx: usize, max_size_bytes: u32) {
        debug_assert!(idx < 8);
        let pref_lo = 1857 + idx * 4;
        self.set_bits(pref_lo, pref_lo + 1, CONSTANT_BUFFER_PREFETCH_PRE);
        let max_s8 = max_size_bytes.div_ceil(256).clamp(1, 63);
        let cur = self.get_bits(458, 463);
        self.set_bits(458, 463, max_s8.max(cur));
    }

    /// Enable pre-launch instruction-cache prefetch (`PROGRAM_PREFETCH`) for a
    /// 256-byte-aligned shader entry point of `code_size_bytes` bytes.
    #[inline]
    pub fn set_program_prefetch(&mut self, program_va: u64, code_size_bytes: u32) {
        if code_size_bytes == 0 || (program_va & 0xFF) != 0 {
            return;
        }
        let addr_s8 = program_va >> 8;
        let sz_s8 = code_size_bytes.div_ceil(256).clamp(1, 511);
        self.set_bits(1077, 1085, sz_s8);
        self.set_bits(1086, 1087, 0); // PROGRAM_PREFETCH_TYPE_PREFETCH_LAUNCH
        self.set_bits(1888, 1919, addr_s8 as u32);
        self.set_bits(1920, 1936, (addr_s8 >> 32) as u32);
    }

    /// Patch `PROGRAM_PREFETCH` directly into an already-serialized 384-byte QMD buffer
    /// without unpacking and repacking all 96 words.
    #[inline]
    pub fn patch_program_prefetch_bytes(
        qmd_bytes: &mut [u8],
        program_va: u64,
        code_size_bytes: u32,
    ) {
        debug_assert!(qmd_bytes.len() >= 384);
        if code_size_bytes == 0 || (program_va & 0xFF) != 0 {
            return;
        }
        let addr_s8 = program_va >> 8;
        let sz_s8 = code_size_bytes.div_ceil(256).clamp(1, 511);
        // Word 33 (`1056..1087`): bits [29:21] = PROGRAM_PREFETCH_SIZE (9b), bits [31:30] = TYPE (0).
        let mut w33 = u32::from_le_bytes(qmd_bytes[132..136].try_into().unwrap());
        w33 &= !(0x7FFu32 << 21);
        w33 |= (sz_s8 & 0x1FF) << 21;
        qmd_bytes[132..136].copy_from_slice(&w33.to_le_bytes());
        // Word 59 (`1888..1919`): PROGRAM_PREFETCH_ADDR_LOWER.
        qmd_bytes[236..240].copy_from_slice(&(addr_s8 as u32).to_le_bytes());
        // Word 60 (`1920..1951`): bits [16:0] = PROGRAM_PREFETCH_ADDR_UPPER.
        let mut w60 = u32::from_le_bytes(qmd_bytes[240..244].try_into().unwrap());
        w60 &= !0x0001_FFFF;
        w60 |= ((addr_s8 >> 32) as u32) & 0x0001_FFFF;
        qmd_bytes[240..244].copy_from_slice(&w60.to_le_bytes());
    }

    /// Patch a complete Blackwell PDL producer/consumer hardware latch edge between
    /// two serialized 384-byte QMDs (`prev_qmd` -> `cur_qmd`) using `latch_id`.
    #[inline]
    pub fn patch_pdl_edge_bytes(
        prev_qmd: &mut [u8],
        cur_qmd: &mut [u8],
        latch_id: u32,
        at_last_cta_launch: bool,
    ) {
        debug_assert!(prev_qmd.len() >= 384 && cur_qmd.len() >= 384);
        // Producer: ENABLE_PROGRAM_PRE_EXIT + optional PRE_EXIT_AT_LAST_CTA_LAUNCH (word 19)
        Self::patch_program_pre_exit_bytes(prev_qmd, true, at_last_cta_launch);
        // Producer: ARRIVE_AT_LATCH_ID (word 20, bits 640..671 -> bytes 80..84)
        prev_qmd[80..84].copy_from_slice(&latch_id.to_le_bytes());
        // Producer: ARRIVE_AT_LATCH_VALID (bit 730 = word 22 bit 26) + LATCH_RELEASE_INVALIDATE_ENABLE (bit 732 = word 22 bit 28)
        let mut pw22 = u32::from_le_bytes([prev_qmd[88], prev_qmd[89], prev_qmd[90], prev_qmd[91]]);
        pw22 |= (1u32 << 26) | (1u32 << 28);
        prev_qmd[88..92].copy_from_slice(&pw22.to_le_bytes());

        // Consumer: WAIT_ON_LATCH_ID (word 21, bits 672..703 -> bytes 84..88)
        cur_qmd[84..88].copy_from_slice(&latch_id.to_le_bytes());
        // Consumer: LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE (word 14 bit 30), clear INVALIDATE_SHADER_DATA_CACHE (bit 27)
        // + WAIT_ON_LATCH_VALID (word 22 bit 27) + HOLD_MEMBAR_UNTIL_LATCH_ACQUIRE (bit 30) + PRIORITY_DEMOTE_UNTIL_LATCH_ACQUIRE (bit 31)
        Self::patch_pdl_consumer_bytes(cur_qmd, true);
        let mut cw22 = u32::from_le_bytes([cur_qmd[88], cur_qmd[89], cur_qmd[90], cur_qmd[91]]);
        cw22 |= (1u32 << 27) | (1u32 << 31);
        cur_qmd[88..92].copy_from_slice(&cw22.to_le_bytes());
    }

    /// Enable Hopper/Blackwell Programmatic Dependent Launch (PDL) producer mode
    /// (`ENABLE_PROGRAM_PRE_EXIT` = `MW(639:639)` and optional
    /// `PRE_EXIT_AT_LAST_CTA_LAUNCH` = `MW(638:638)`).
    #[inline]
    pub fn set_program_pre_exit(&mut self, enable: bool, at_last_cta_launch: bool) {
        self.set_bits(638, 638, (enable && at_last_cta_launch) as u32);
        self.set_bits(639, 639, enable as u32);
    }

    /// Enable Hopper/Blackwell PDL consumer mode (`HOLD_MEMBAR_UNTIL_LATCH_ACQUIRE`
    /// = `MW(734:734)` + `LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE` = `MW(478:478)`),
    /// deferring L1 invalidation and predecessor completion wait until `griddepcontrol.wait`.
    #[inline]
    pub fn set_pdl_consumer(&mut self, enable: bool) {
        self.set_bits(475, 475, (!enable) as u32);
        self.set_bits(478, 478, enable as u32);
        self.set_bits(734, 734, enable as u32);
    }

    /// Patch PDL producer bits (`MW(639:638)`) directly in a serialized 384-byte QMD buffer.
    #[inline]
    pub fn patch_program_pre_exit_bytes(
        qmd_bytes: &mut [u8],
        enable: bool,
        at_last_cta_launch: bool,
    ) {
        debug_assert!(qmd_bytes.len() >= 384);
        // Word 19 (`608..639`): bit 30 = PRE_EXIT_AT_LAST_CTA_LAUNCH, bit 31 = ENABLE_PROGRAM_PRE_EXIT.
        let mut w19 = u32::from_le_bytes([
            qmd_bytes[76],
            qmd_bytes[77],
            qmd_bytes[78],
            qmd_bytes[79],
        ]);
        w19 &= !(0b11u32 << 30);
        if enable {
            w19 |= 1u32 << 31;
            if at_last_cta_launch {
                w19 |= 1u32 << 30;
            }
        }
        qmd_bytes[76..80].copy_from_slice(&w19.to_le_bytes());
    }

    /// Patch PDL consumer bits (`MW(475)`, `MW(478)`, `MW(734)`) in a serialized 384-byte QMD buffer.
    #[inline]
    pub fn patch_pdl_consumer_bytes(qmd_bytes: &mut [u8], enable: bool) {
        debug_assert!(qmd_bytes.len() >= 384);
        // Word 14 (`448..479`): bit 27 = INVALIDATE_SHADER_DATA_CACHE, bit 30 = LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE.
        let mut w14 = u32::from_le_bytes([
            qmd_bytes[56],
            qmd_bytes[57],
            qmd_bytes[58],
            qmd_bytes[59],
        ]);
        w14 &= !((1u32 << 27) | (1u32 << 30));
        if enable {
            w14 |= 1u32 << 30;
        } else {
            w14 |= 1u32 << 27;
        }
        qmd_bytes[56..60].copy_from_slice(&w14.to_le_bytes());
        // Word 22 (`704..735`): bit 30 = HOLD_MEMBAR_UNTIL_LATCH_ACQUIRE.
        let mut w22 = u32::from_le_bytes([
            qmd_bytes[88],
            qmd_bytes[89],
            qmd_bytes[90],
            qmd_bytes[91],
        ]);
        w22 &= !(1u32 << 30);
        if enable {
            w22 |= 1u32 << 30;
        }
        qmd_bytes[88..92].copy_from_slice(&w22.to_le_bytes());
    }

    /// Chain a successor QMD directly inside Blackwell's hardware SKED (`DEPENDENT_QMD0`),
    /// eliminating front-end `WAIT_FOR_IDLE` stalls between dependent compute grids.
    #[inline]
    pub fn set_dependent_qmd0(&mut self, next_qmd_va: u64, prefetch: bool) {
        debug_assert_eq!(next_qmd_va & 0xFF, 0);
        self.set_bits(336, 336, 1); // DEPENDENT_QMD0_ENABLE_TRUE
        self.set_bits(337, 339, DEPENDENT_QMD_ACTION_INVALIDATE_COPY_SCHEDULE);
        self.set_bits(340, 340, prefetch as u32);
        self.set_bits(384, 415, (next_qmd_va >> 8) as u32);
    }

    /// Patch `DEPENDENT_QMD0` directly into an already-serialized 384-byte QMD buffer.
    #[inline]
    pub fn patch_dependent_qmd0_bytes(qmd_bytes: &mut [u8], next_qmd_va: u64, prefetch: bool) {
        debug_assert!(qmd_bytes.len() >= 384);
        debug_assert_eq!(next_qmd_va & 0xFF, 0);
        // Word 10 (`320..351`): bit 16 = ENABLE, bits 17..19 = ACTION, bit 20 = PREFETCH.
        let mut w10 = u32::from_le_bytes([
            qmd_bytes[40],
            qmd_bytes[41],
            qmd_bytes[42],
            qmd_bytes[43],
        ]);
        w10 &= !(0x1Fu32 << 16);
        w10 |= (1u32 << 16)
            | (DEPENDENT_QMD_ACTION_INVALIDATE_COPY_SCHEDULE << 17)
            | ((prefetch as u32) << 20);
        qmd_bytes[40..44].copy_from_slice(&w10.to_le_bytes());
        // Word 12 (`384..415`): DEPENDENT_QMD0_POINTER (`va >> 8`).
        let ptr_s8 = (next_qmd_va >> 8) as u32;
        qmd_bytes[48..52].copy_from_slice(&ptr_s8.to_le_bytes());
    }

    /// Encode Blackwell/Volta+ SM shared-memory carveout enum (`(kb / 4) + 1`).
    #[inline]
    const fn smem_kb_to_hw(kb: u32) -> u32 {
        let rounded = (kb + 3) & !3;
        (rounded / 4) + 1
    }

    /// Bind constant buffer slot `idx` (`0..8`) with 64-byte-aligned `va` and
    /// 16-byte-aligned `size_bytes` (`<= 64 KiB`).
    pub fn set_cbuf(&mut self, idx: usize, va: u64, size_bytes: u32) {
        debug_assert!(idx < 8);
        debug_assert_eq!(va & 0x3F, 0);
        debug_assert_eq!(size_bytes & 0xF, 0);
        let addr_s6 = va >> 6;
        let base = 1344 + idx * 64;
        self.set_bits(base, base + 31, addr_s6 as u32);
        self.set_bits(base + 32, base + 50, (addr_s6 >> 32) as u32);
        self.set_bits(base + 51, base + 63, size_bytes >> 4);
        let valid_bit = 1856 + idx * 4;
        self.set_bits(valid_bit, valid_bit, 1);
    }

    /// Configure QMD completion semaphore release 0 (`64-bit` payload + `FE_SYSMEMBAR`
    /// + 4-word structure `[payload_lo, payload_hi, ts_lo, ts_hi]`).
    pub fn set_release0_64(&mut self, sem_va: u64, payload: u64) {
        self.set_bits(288, 288, 1); // RELEASE_ENABLE(0)
        self.set_bits(289, 290, RELEASE_STRUCT_FOUR_WORDS);
        self.set_bits(291, 291, RELEASE_MEMBAR_FE_SYSMEMBAR);
        self.set_bits(300, 300, 1); // RELEASE_PAYLOAD64B(0)
        self.set_bits(480, 511, sem_va as u32);
        self.set_bits(512, 536, (sem_va >> 32) as u32);
        self.set_bits(544, 575, payload as u32);
        self.set_bits(576, 607, (payload >> 32) as u32);
    }

    #[inline]
    pub const fn as_words(&self) -> &[u32; 96] {
        &self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qmd_v5_bitfields_match_clcec0qmd_layout() {
        let mut q = QmdV5::new_cta(0x0000_0002_0003_0000, [4, 1, 1], [256, 1, 1], 12, 0);
        q.set_cbuf(0, 0x0000_0002_0004_0000, 0x1000);
        q.set_release0_64(0x0000_0002_0005_0000, 0xDEAD_BEEF_1234_5678);

        assert_eq!(core::mem::size_of_val(q.as_words()), 384);
        assert_eq!(core::mem::align_of::<QmdV5>(), 256);

        assert_eq!(q.get_bits(144, 149), 0x1F);
        assert_eq!(q.get_bits(151, 153), 0x2);
        assert_eq!(q.get_bits(464, 467), 0);
        assert_eq!(q.get_bits(468, 471), 5);
        assert_eq!(q.get_bits(456, 456), 1);
        assert_eq!(q.get_bits(475, 475), 1);
        assert_eq!(q.get_bits(477, 477), 1);
        assert_eq!(q.get_bits(624, 625), 1);

        let prog_s4 =
            (q.get_bits(1024, 1055) as u64) | ((q.get_bits(1056, 1076) as u64) << 32);
        assert_eq!(prog_s4 << 4, 0x0000_0002_0003_0000);
        assert_eq!(q.get_bits(1088, 1103), 256);
        assert_eq!(q.get_bits(1104, 1119), 1);
        assert_eq!(q.get_bits(1120, 1127), 1);
        assert_eq!(q.get_bits(1128, 1136), 12);
        assert_eq!(q.get_bits(1248, 1279), 4);
        assert_eq!(q.get_bits(1280, 1295), 1);
        assert_eq!(q.get_bits(1312, 1327), 1);

        let cb0_s6 =
            (q.get_bits(1344, 1375) as u64) | ((q.get_bits(1376, 1394) as u64) << 32);
        assert_eq!(cb0_s6 << 6, 0x0000_0002_0004_0000);
        assert_eq!(q.get_bits(1395, 1407) << 4, 0x1000);
        assert_eq!(q.get_bits(1856, 1856), 1);

        assert_eq!(q.get_bits(288, 288), 1);
        assert_eq!(q.get_bits(300, 300), 1);
        assert_eq!(q.get_bits(480, 511), 0x0005_0000);
        assert_eq!(q.get_bits(512, 536), 0x2);
        assert_eq!(q.get_bits(544, 575), 0x1234_5678);
        assert_eq!(q.get_bits(576, 607), 0xDEAD_BEEF);

        let mut q2 = q;
        q2.set_dependent_qmd0(0x0000_0002_0100_0200, true);
        let mut raw = [0u8; 384];
        for (i, &w) in q.as_words().iter().enumerate() {
            raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        QmdV5::patch_dependent_qmd0_bytes(&mut raw, 0x0000_0002_0100_0200, true);
        for (i, &w) in q2.as_words().iter().enumerate() {
            assert_eq!(raw[i * 4..i * 4 + 4], w.to_le_bytes());
        }

        let mut q3 = q2;
        q3.set_task_chasing(true);
        q3.set_cbuf_prefetch_pre(0, 1024);
        q3.set_cbuf_prefetch_pre(1, 300); // must not shrink existing 1024 B limit
        q3.set_program_prefetch(0x0000_0010_0001_0400, 4096);
        assert_eq!(q3.get_bits(350, 350), 1);
        assert_eq!(q3.get_bits(458, 463), 4);
        assert_eq!(q3.get_bits(1857, 1858), 1);
        assert_eq!(q3.get_bits(1861, 1862), 1);
        assert_eq!(q3.get_bits(1077, 1085), 16);
        assert_eq!(q3.get_bits(1086, 1087), 0);
        let pf_s8 = (q3.get_bits(1888, 1919) as u64) | ((q3.get_bits(1920, 1936) as u64) << 32);
        assert_eq!(pf_s8 << 8, 0x0000_0010_0001_0400);

        let mut raw_pf = [0u8; 384];
        for (i, &w) in q2.as_words().iter().enumerate() {
            raw_pf[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut q2_pf = q2;
        q2_pf.set_program_prefetch(0x0000_0010_0001_0400, 4097);
        QmdV5::patch_program_prefetch_bytes(&mut raw_pf, 0x0000_0010_0001_0400, 4097);
        for (i, &w) in q2_pf.as_words().iter().enumerate() {
            assert_eq!(raw_pf[i * 4..i * 4 + 4], w.to_le_bytes());
        }

        let mut q4 = q2;
        q4.set_program_pre_exit(true, true);
        q4.set_pdl_consumer(true);
        QmdV5::patch_program_pre_exit_bytes(&mut raw, true, true);
        QmdV5::patch_pdl_consumer_bytes(&mut raw, true);
        for (i, &w) in q4.as_words().iter().enumerate() {
            assert_eq!(raw[i * 4..i * 4 + 4], w.to_le_bytes());
        }
    }
}
