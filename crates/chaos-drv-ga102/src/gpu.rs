//! NVIDIA Ampere (`GA102`) register probe and card identification.

use chaos_pci::pci::{
    PCI_DEVICE_RTX_3080, PCI_DEVICE_RTX_3080_12G, PCI_DEVICE_RTX_3080_LHR, PCI_DEVICE_RTX_3080_TI,
    PCI_DEVICE_RTX_3090, PCI_DEVICE_RTX_3090_TI, PCI_DEVICE_RTX_A10, PCI_DEVICE_RTX_A40,
    PCI_DEVICE_RTX_A4500, PCI_DEVICE_RTX_A5000, PCI_DEVICE_RTX_A6000,
};

pub use chaos_drv_nvgsp::gpu::*;

pub fn card_name(device_id: u16) -> &'static str {
    match device_id {
        PCI_DEVICE_RTX_3090_TI => "NVIDIA GeForce RTX 3090 Ti (GA102)",
        PCI_DEVICE_RTX_3090 => "NVIDIA GeForce RTX 3090 (GA102)",
        PCI_DEVICE_RTX_3080 => "NVIDIA GeForce RTX 3080 (GA102)",
        PCI_DEVICE_RTX_3080_TI => "NVIDIA GeForce RTX 3080 Ti (GA102)",
        PCI_DEVICE_RTX_3080_12G => "NVIDIA GeForce RTX 3080 12GB (GA102)",
        PCI_DEVICE_RTX_3080_LHR => "NVIDIA GeForce RTX 3080 LHR (GA102)",
        PCI_DEVICE_RTX_A6000 => "NVIDIA RTX A6000 (GA102GL)",
        PCI_DEVICE_RTX_A5000 => "NVIDIA RTX A5000 (GA102GL)",
        PCI_DEVICE_RTX_A4500 => "NVIDIA RTX A4500 (GA102GL)",
        PCI_DEVICE_RTX_A40 => "NVIDIA A40 (GA102GL)",
        PCI_DEVICE_RTX_A10 => "NVIDIA A10 (GA102GL)",
        _ => "NVIDIA GPU (unknown GA102 PCI device ID)",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_names_cover_3080_and_3090() {
        assert_eq!(card_name(PCI_DEVICE_RTX_3090), "NVIDIA GeForce RTX 3090 (GA102)");
        assert_eq!(card_name(PCI_DEVICE_RTX_3080_LHR), "NVIDIA GeForce RTX 3080 LHR (GA102)");
    }
}
