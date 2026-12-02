#![no_std]

//! Clean-room MIT bare-metal Intel Arc Battlemage (Xe2-HPG / BMG-G31 / BMG-G21) driver for `chaOS`.
//!
//! Enabled via `chaos` feature `gpu-bmg`. Provides PCI BAR0 (GTTMMADR) / BAR2 (LMEMBAR)
//! probing, `GMD_ID` (`0x0D8C`) silicon identification, GT/Render Forcewake handshakes,
//! Intel uC CSS firmware header parsing (`bmg_guc_70.bin`), and GuC WOPCM/DMA bring-up +
//! CTB ring descriptors. No proprietary firmware blobs are committed.

pub mod firmware;
pub mod forcewake;
pub mod gpu;
pub mod guc;
