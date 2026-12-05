//! `virtio-pmem` zero-copy host file aperture driver (`feature = "virtio-pmem"`).
//!
//! Reads the VirtIO 1.0 `DEVICE_CFG` (`start: u64`, `size: u64`), ensures the
//! physical aperture is identity-mapped in `CR3`, and exposes a safe read-only
//! `&'static [u8]` slice for zero-copy serving (e.g. `chaOS-blobd`).

use core::sync::atomic::{Ordering, fence};

use chaos_pci::{Ecam, PciDevice};

use crate::virtio::VirtioPciTransport;

/// Offset of `config_generation` in VirtIO 1.0 `virtio_pci_common_cfg`.
const COMMON_CONFIG_GENERATION: usize = 0x15;

/// Initialized `virtio-pmem` device with an identity-mapped read-only aperture.
#[derive(Debug, Clone, Copy)]
pub struct PmemDevice {
    pub pci: PciDevice,
    pub start: u64,
    pub size: u64,
    aperture: &'static [u8],
}

impl PmemDevice {
    /// Return the mapped read-only physical aperture for zero-copy reads.
    #[inline]
    pub fn aperture(&self) -> &'static [u8] {
        self.aperture
    }

    /// Alias for [`Self::aperture`].
    #[inline]
    pub fn as_bytes(&self) -> &'static [u8] {
        self.aperture
    }
}

/// Read `(start, size)` consistently across VirtIO 1.0 `config_generation`.
fn read_pmem_config(transport: &VirtioPciTransport) -> Option<(u64, u64)> {
    let device_cfg = transport.device_cfg?;
    if device_cfg.len() < 16 || transport.common.len() <= COMMON_CONFIG_GENERATION {
        return None;
    }

    for _ in 0..16 {
        let gen_before = transport.common.read8(COMMON_CONFIG_GENERATION);
        fence(Ordering::Acquire);
        let start = device_cfg.read64(0);
        let size = device_cfg.read64(8);
        fence(Ordering::Acquire);
        let gen_after = transport.common.read8(COMMON_CONFIG_GENERATION);
        if gen_before == gen_after {
            return Some((start, size));
        }
    }
    None
}

/// Probe and initialize a `virtio-pmem-pci` device via VirtIO 1.0 modern capabilities.
///
/// # Safety
/// Must be called in Ring 0 after `ExitBootServices()` (or on PVH boot).
pub unsafe fn init_virtio_pmem(ecam: &Ecam, pci: PciDevice) -> Option<PmemDevice> {
    let transport = VirtioPciTransport::from_pci(ecam, pci.addr)?;
    let device_cfg = transport.device_cfg?;
    if device_cfg.len() < 16 {
        crate::kprintln!(
            "[pmem] virtio-pmem DEVICE_CFG too small ({} bytes)",
            device_cfg.len()
        );
        return None;
    }

    if transport.negotiate_features(0).is_none() {
        crate::kprintln!("[pmem] virtio-pmem feature negotiation failed");
        return None;
    }

    // Read device config with `config_generation` consistency BEFORE `DRIVER_OK`.
    let Some((start, size)) = read_pmem_config(&transport) else {
        crate::kprintln!("[pmem] virtio-pmem config_generation unstable");
        return None;
    };
    let Ok(size_usize) = usize::try_from(size) else {
        crate::kprintln!("[pmem] virtio-pmem size overflows usize ({})", size);
        return None;
    };
    if start == 0 || size == 0 || start.checked_add(size).is_none() {
        crate::kprintln!(
            "[pmem] virtio-pmem invalid config start={:#018x} size={}",
            start,
            size
        );
        return None;
    }

    let mapped = unsafe { crate::paging::ensure_identity_mapped(start, size) };
    if !mapped {
        crate::kprintln!(
            "[pmem] virtio-pmem failed to map aperture base={:#018x} size={}",
            start,
            size
        );
        return None;
    }

    transport.set_driver_ok();

    let aperture = unsafe { core::slice::from_raw_parts(start as *const u8, size_usize) };
    crate::kprintln!(
        "[pmem] virtio-pmem {:02x}:{:02x}.{} aperture base={:#018x} size={} MiB mapped (&'static [u8])",
        pci.addr.bus,
        pci.addr.dev,
        pci.addr.func,
        start,
        size / (1024 * 1024),
    );

    Some(PmemDevice {
        pci,
        start,
        size,
        aperture,
    })
}
