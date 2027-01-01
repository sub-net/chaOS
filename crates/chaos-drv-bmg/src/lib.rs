#![no_std]

//! Clean-room MITNC-1.1 bare-metal Intel Arc Battlemage (Xe2-HPG / BMG-G31 / BMG-G21) driver for `chaOS`.
//!
//! Enabled via `chaos` feature `gpu-bmg`. Provides PCI BAR0 (GTTMMADR) / BAR2 (LMEMBAR)
//! probing, `GMD_ID` (`0x0D8C`) silicon identification, GT/Render Forcewake handshakes,
//! Intel uC CSS firmware header parsing (`bmg_guc_70.bin`), GGTT + Xe2 PAT/MOCS setup,
//! submission-ready GuC ADS + DMA bring-up + CTB H2G/G2H messaging, 4-level 48-bit PPGTT,
//! Xe2 LRC + BCS0/CCS0 command submission, and CCS0 compute dispatch. No proprietary
//! firmware or shader blobs are committed.

pub mod ccs;
pub mod ctb;
pub mod firmware;
pub mod forcewake;
pub mod ggtt;
pub mod gpu;
pub mod guc;
pub mod lrc;
pub mod ppgtt;
pub mod submit;
