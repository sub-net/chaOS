#![no_std]

//! Clean-room MIT bare-metal NVIDIA Ampere (`GA102`) driver for `chaOS`.
//!
//! Enabled via `chaos` feature `gpu-ga102`. Provides `NV_PMC_BOOT_0` /
//! `NV_PMC_BOOT_42` silicon identification, BAR0 PRAMIN GDDR6X VRAM access,
//! 5-level MMU V2 page-table encoders, SM Speed-Select FP32-accumulate Tensor
//! Core probe/helper, and Ampere `AMPERE_COMPUTE_B` (`0xC7C0`) QMD v3.0
//! compute grid descriptors.

pub mod gpu;
pub mod mmu_v2;
pub mod qmd_v3;
pub mod speed_select;
pub mod vram;
