//! Ampere (`GA102`) live GSP-RM session wrapper adding clean VBIOS/SEC2 WPR2 teardown.

use core::ops::{Deref, DerefMut};

use chaos_dma::DmaAllocator;
use chaos_pci::MmioRegion;

use crate::gsp_abi::GspBootError;
use crate::rpc::GMCAPI_CMD_EXEC_HS_BINARY;
use crate::vbios_sec2;

pub use chaos_drv_nvgsp::gsp_session::{GspAsyncEvent, decode_async_event};

/// Unsolicited R620 GMCAPI callback for GA102 (`GMCAPI_CMD_EXEC_HS_BINARY`).
pub(crate) fn handle_ga102_gmcapi(
    bar0: &MmioRegion,
    command: u32,
    payload: &[u8],
    libos_dma: u64,
) -> Result<(), GspBootError> {
    if command == GMCAPI_CMD_EXEC_HS_BINARY
        && let Some(hs) = vbios_sec2::HsBinaryParams::decode(payload)
    {
        vbios_sec2::exec_hs_binary_ga102(bar0, &hs, libos_dma)?;
    }
    Ok(())
}

/// Complete live GA102 GSP-RM session delegating RPCs to `chaos_drv_nvgsp::gsp_session::GspSession`.
#[repr(transparent)]
pub struct GspSession(pub chaos_drv_nvgsp::gsp_session::GspSession);

impl Deref for GspSession {
    type Target = chaos_drv_nvgsp::gsp_session::GspSession;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for GspSession {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl GspSession {
    /// Complete GA102 clean teardown: suspend/unload GSP-RM, then run `FWSEC-SB` +
    /// SEC2 `booter_unload` so WPR2 is unlocked and the GPU can warm-reboot cleanly.
    pub fn unload_driver_clean(
        &mut self,
        bar0: &MmioRegion,
        dma: &mut DmaAllocator,
        vbios_rom: &[u8],
        booter_unload_image: &[u8],
        max_polls: u32,
    ) -> Result<(), GspBootError> {
        self.0.unload_driver(bar0, max_polls)?;
        let fwsec_loc = vbios_sec2::find_fwsec_v3(vbios_rom)?;
        let fwsec = vbios_sec2::parse_fwsec_v3(vbios_rom, &fwsec_loc)?;
        let unload_booter = vbios_sec2::parse_booter(booter_unload_image)?;
        vbios_sec2::teardown_wpr2_clean(
            bar0,
            dma,
            vbios_rom,
            &fwsec,
            booter_unload_image,
            &unload_booter,
            self.0.wpr_meta_dma,
        )?;
        Ok(())
    }
}
