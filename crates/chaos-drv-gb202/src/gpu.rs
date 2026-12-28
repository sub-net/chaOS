//! NVIDIA Blackwell (`GB202`) register probe and card identification.

use chaos_pci::pci::{
    PCI_DEVICE_RTX_5090, PCI_DEVICE_RTX_PRO_6000_SERVER, PCI_DEVICE_RTX_PRO_6000_WS,
    PCI_DEVICE_RTX_PRO_6000_WS_ALT, PCI_DEVICE_RTX_PRO_6000D_MAXQ,
};

pub use chaos_drv_nvgsp::gpu::*;

pub fn card_name(device_id: u16) -> &'static str {
    match device_id {
        PCI_DEVICE_RTX_5090 => "NVIDIA GeForce RTX 5090 (GB202)",
        PCI_DEVICE_RTX_PRO_6000_WS | PCI_DEVICE_RTX_PRO_6000_WS_ALT => {
            "NVIDIA RTX PRO 6000 Blackwell Workstation (GB202GL)"
        }
        PCI_DEVICE_RTX_PRO_6000D_MAXQ => "NVIDIA RTX PRO 6000D Blackwell Max-Q (GB202GL)",
        PCI_DEVICE_RTX_PRO_6000_SERVER => "NVIDIA RTX PRO 6000 Blackwell Server (GB202GL)",
        _ => "NVIDIA GPU (unknown PCI device ID)",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_gb202_boot42_and_legacy_boot0() {
        let boot42 = (0x1B << 24) | (0x2 << 20) | (0xA << 16) | (0x1 << 12);
        let id = ChipId::decode(0, boot42);
        assert!(id.is_gb202());
        assert_eq!(
            (id.arch, id.implementation, id.major_rev, id.minor_rev),
            (0x1B, 0x02, 0xA, 0x1)
        );
        assert_eq!(card_name(PCI_DEVICE_RTX_5090), "NVIDIA GeForce RTX 5090 (GB202)");
    }
}
