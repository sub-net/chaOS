//! Ampere (`GA102`) GR0 golden context and per-TSG context promotion adapter.

use chaos_pci::MmioRegion;

use crate::mmu_v2;
use crate::rm_client::ExecError;
use crate::vaspace::{alloc_split_vas_root, map_range_4k};
use crate::vram::{Bar0Vram, VramBumpAlloc};

pub use chaos_drv_nvgsp::gr_ctx::*;

/// MMU V2 (`GA102`) VASpace adapter for [`capture_gr_golden_context`] and [`map_and_promote_gr_ctx`].
pub struct Ga102VasOps;

impl GrVasOps for Ga102VasOps {
    fn alloc_split_vas_root(
        &self,
        vram: &Bar0Vram<'_>,
        valloc: &mut VramBumpAlloc,
        copy_pdes: &mut [u8; 0xB8],
    ) -> Result<u64, ExecError> {
        alloc_split_vas_root(vram, valloc, copy_pdes)
    }

    fn map_range_4k(
        &self,
        vram: &Bar0Vram<'_>,
        valloc: &mut VramBumpAlloc,
        root_pd: u64,
        gpu_va: u64,
        phys_addr: u64,
        size: u64,
        is_vram: bool,
        priv_mode: bool,
        read_only: bool,
    ) -> Result<(), ExecError> {
        map_range_4k(
            vram, valloc, root_pd, gpu_va, phys_addr, size, is_vram, priv_mode, read_only,
        )
    }

    fn invalidate_tlb(
        &self,
        bar0: &MmioRegion,
        root_pd: u64,
        is_sysmem: bool,
        max_polls: u32,
    ) -> bool {
        mmu_v2::invalidate_tlb(bar0, root_pd, is_sysmem, max_polls)
    }
}
