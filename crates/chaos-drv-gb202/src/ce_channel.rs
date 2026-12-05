//! Async Copy Engine (`BLACKWELL_DMA_COPY_B` `0xCAB5`) channel abstraction for
//! host <-> VRAM DMA uploads/downloads, VRAM-to-VRAM copies, and remap memsets.

use core::sync::atomic::{Ordering, fence};

use chaos_dma::DmaBuf;
use chaos_pci::MmioRegion;

use crate::channel::{
    PushBuffer, SUBCH_COPY_ENGINE, encode_gp_entry, ring_doorbell,
};
use crate::gpu::classes;
use crate::rm_client::{ExecError, rm};
use crate::vram::Bar0Vram;

/// Sysmem DMA bounce buffer size for Copy Engine host <-> VRAM transfers (8 MiB).
pub const CE_BOUNCE_BYTES: usize = 8 * 1024 * 1024;

/// Dedicated Copy Engine (`0xCAB5`) channel owning its GPFIFO, pushbuffer,
/// semaphore, and 8 MiB sysmem DMA bounce buffer.
///
/// Keeping `CeChannel` disjoint from `BlackwellRuntime`'s QMD/CB0 rings lets
/// callers upload `qmd_ring` / `cb0_ring` slices without raw-pointer aliasing workarounds.
pub(crate) struct CeChannel {
    pub(crate) runlist: u16,
    pub(crate) token: u32,
    userd_vram: u64,
    gp_put: u32,
    gpfifo_entries: u32,
    seq: u64,
    bar1_doorbell_mapped: bool,
    gpfifo: DmaBuf,
    pb: DmaBuf,
    sem: DmaBuf,
    bounce: DmaBuf,
    _mthd: [DmaBuf; 2],
    va_pb: u64,
    va_sem: u64,
    va_bounce: u64,
}

pub(crate) struct CeChannelConfig {
    pub runlist: u16,
    pub token: u32,
    pub userd_vram: u64,
    pub gpfifo_entries: u32,
    pub bar1_doorbell_mapped: bool,
    pub gpfifo: DmaBuf,
    pub pb: DmaBuf,
    pub sem: DmaBuf,
    pub bounce: DmaBuf,
    pub mthd: [DmaBuf; 2],
    pub va_pb: u64,
    pub va_sem: u64,
    pub va_bounce: u64,
}

impl CeChannel {
    pub(crate) fn new(cfg: CeChannelConfig) -> Self {
        Self {
            runlist: cfg.runlist,
            token: cfg.token,
            userd_vram: cfg.userd_vram,
            gp_put: 0,
            gpfifo_entries: cfg.gpfifo_entries,
            seq: 0,
            bar1_doorbell_mapped: cfg.bar1_doorbell_mapped,
            gpfifo: cfg.gpfifo,
            pb: cfg.pb,
            sem: cfg.sem,
            bounce: cfg.bounce,
            _mthd: cfg.mthd,
            va_pb: cfg.va_pb,
            va_sem: cfg.va_sem,
            va_bounce: cfg.va_bounce,
        }
    }

    /// Bind `BLACKWELL_DMA_COPY_B` (`0xCAB5`) on `SUBCH_COPY_ENGINE`.
    pub(crate) fn bind_object(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        let mut pb = PushBuffer::<4>::new();
        if !pb.push_set_object(SUBCH_COPY_ENGINE, classes::BLACKWELL_DMA_COPY_B) {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.submit_ce_words(bar0, bar1, pb.as_slice())
    }

    /// Upload `src` bytes from host RAM into GDDR7 VRAM at `dst_gpu_va` using async CE DMA.
    pub(crate) fn upload_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_gpu_va: u64,
        src: &[u8],
    ) -> Result<(), ExecError> {
        let mut off = 0usize;
        while off < src.len() {
            let chunk = (src.len() - off).min(CE_BOUNCE_BYTES);
            self.bounce.as_mut_slice()[..chunk].copy_from_slice(&src[off..off + chunk]);
            let dst = dst_gpu_va + off as u64;
            let mut pb = PushBuffer::<16>::new();
            if !pb.push_ce_memcopy(dst, self.va_bounce, chunk as u32) {
                return Err(ExecError::DmaOutOfMemory);
            }
            self.submit_ce_words(bar0, bar1, pb.as_slice())?;
            off += chunk;
        }
        Ok(())
    }

    /// Download `dst.len()` bytes from GDDR7 VRAM at `src_gpu_va` into host RAM using async CE DMA.
    pub(crate) fn download_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        src_gpu_va: u64,
        dst: &mut [u8],
    ) -> Result<(), ExecError> {
        let mut off = 0usize;
        while off < dst.len() {
            let chunk = (dst.len() - off).min(CE_BOUNCE_BYTES);
            let src = src_gpu_va + off as u64;
            let mut pb = PushBuffer::<16>::new();
            if !pb.push_ce_memcopy(self.va_bounce, src, chunk as u32) {
                return Err(ExecError::DmaOutOfMemory);
            }
            self.submit_ce_words(bar0, bar1, pb.as_slice())?;
            dst[off..off + chunk].copy_from_slice(&self.bounce.as_slice()[..chunk]);
            off += chunk;
        }
        Ok(())
    }

    /// Fill `len_bytes` in GDDR7 VRAM with 32-bit pattern `val` using CE remap memset.
    /// Trailing 1..3 unaligned tail bytes (when `len_bytes` is not a multiple of 4) are
    /// safely uploaded from `val.to_le_bytes()` so no tail bytes are dropped and no
    /// zero-length CE launches are emitted.
    pub(crate) fn memset_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_gpu_va: u64,
        len_bytes: u64,
        val: u32,
    ) -> Result<(), ExecError> {
        if len_bytes == 0 {
            return Ok(());
        }
        const MAX_CHUNK: u64 = 64 * 1024 * 1024;
        let aligned_len = len_bytes & !3;
        let mut off = 0u64;
        while off < aligned_len {
            let chunk = (aligned_len - off).min(MAX_CHUNK);
            let dst = dst_gpu_va + off;
            let num_u32s = (chunk / 4) as u32;
            let mut pb = PushBuffer::<16>::new();
            if !pb.push_ce_memset_u32(dst, num_u32s, val) {
                return Err(ExecError::DmaOutOfMemory);
            }
            self.submit_ce_words(bar0, bar1, pb.as_slice())?;
            off += chunk;
        }
        let rem = (len_bytes - aligned_len) as usize;
        if rem > 0 {
            let tail = val.to_le_bytes();
            self.upload_vram_dma(bar0, bar1, dst_gpu_va + aligned_len, &tail[..rem])?;
        }
        Ok(())
    }

    /// Copy `len_bytes` directly between two GDDR7 VRAM virtual addresses via async Copy Engine DMA.
    pub(crate) fn copy_vram_dma(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_gpu_va: u64,
        src_gpu_va: u64,
        len_bytes: u64,
    ) -> Result<(), ExecError> {
        if len_bytes == 0 || dst_gpu_va == src_gpu_va {
            return Ok(());
        }
        self.copy_vram_dma_batch(bar0, bar1, &[(dst_gpu_va, src_gpu_va, len_bytes)])
    }

    /// Execute a batch of `(dst_gpu_va, src_gpu_va, len_bytes)` GDDR7-to-GDDR7 Copy Engine DMA
    /// transfers with minimal doorbells (up to 96 CE launches per pushbuffer submission).
    pub(crate) fn copy_vram_dma_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        ops: &[(u64, u64, u64)],
    ) -> Result<(), ExecError> {
        const MAX_CHUNK: u64 = 64 * 1024 * 1024;
        // 4 KiB CE pushbuffer holds 1024 u32 words; 6 words for semaphore release -> 1018 words.
        // Each CE copy takes 9 words -> up to 113 copies per doorbell; cap safely at 96.
        const MAX_WORDS: usize = 96 * 9;
        let mut pb = PushBuffer::<MAX_WORDS>::new();

        for &(dst_base, src_base, total_len) in ops {
            if total_len == 0 || dst_base == src_base {
                continue;
            }
            let mut off = 0u64;
            while off < total_len {
                let chunk = (total_len - off).min(MAX_CHUNK);
                let src = src_base + off;
                let dst = dst_base + off;
                if !pb.push_ce_memcopy(dst, src, chunk as u32) {
                    self.submit_ce_words(bar0, bar1, pb.as_slice())?;
                    pb.clear();
                    if !pb.push_ce_memcopy(dst, src, chunk as u32) {
                        return Err(ExecError::DmaOutOfMemory);
                    }
                }
                off += chunk;
            }
        }
        if pb.len_words() > 0 {
            self.submit_ce_words(bar0, bar1, pb.as_slice())?;
        }
        Ok(())
    }

    pub(crate) fn submit_ce_words(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        words: &[u32],
    ) -> Result<(), ExecError> {
        let max_words = self.pb.len() / 4;
        let total_words = words
            .len()
            .checked_add(6)
            .ok_or(ExecError::DmaOutOfMemory)?;
        if total_words > max_words {
            return Err(ExecError::DmaOutOfMemory);
        }

        let seq = self.seq.wrapping_add(1);
        let mut sem_pb = PushBuffer::<6>::new();
        if !sem_pb.push_host_semaphore_release64(self.va_sem, seq) {
            return Err(ExecError::DmaOutOfMemory);
        }

        let pb_bytes = (total_words * 4) as u32;
        let gp = encode_gp_entry(self.va_pb, pb_bytes, false, 0).ok_or(ExecError::InvalidArgument)?;

        {
            let pb = self.pb.as_mut_slice();
            let mut w_idx = 0usize;
            for &w in words {
                pb[w_idx * 4..w_idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
                w_idx += 1;
            }
            for &w in sem_pb.as_slice() {
                pb[w_idx * 4..w_idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
                w_idx += 1;
            }
        }

        self.seq = seq;
        let slot = (self.gp_put as usize) & ((self.gpfifo_entries as usize) - 1);
        let gp_slice = self.gpfifo.as_mut_slice();
        gp_slice[slot * 8..slot * 8 + 4].copy_from_slice(&gp[0].to_le_bytes());
        gp_slice[slot * 8 + 4..slot * 8 + 8].copy_from_slice(&gp[1].to_le_bytes());
        self.gp_put = (self.gp_put + 1) & (self.gpfifo_entries - 1);

        let vram = Bar0Vram::new(bar0);
        fence(Ordering::Release);
        vram.wr32(self.userd_vram + rm::USERD_GP_PUT_OFFSET, self.gp_put);
        vram.fb_flush()?;
        ring_doorbell(bar0, bar1, self.bar1_doorbell_mapped, self.token);

        let sem_ptr = self.sem.ptr() as *const u64;
        for _ in 0..200_000_000u32 {
            let got = unsafe { core::ptr::read_volatile(sem_ptr) };
            if got == seq {
                fence(Ordering::Acquire);
                return Ok(());
            }
            core::hint::spin_loop();
        }
        let got = unsafe { core::ptr::read_volatile(sem_ptr) };
        Err(ExecError::SemaphoreTimeout { got, want: seq })
    }
}
