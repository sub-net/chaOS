#![no_std]

//! Clean-room MITNC-1.1 bare-metal NVIDIA Ampere (`GA102`) driver for `chaOS`.
//!
//! Enabled via `chaos` feature `gpu-ga102`. Provides `NV_PMC_BOOT_0` /
//! `NV_PMC_BOOT_42` silicon identification, BAR0 PRAMIN GDDR6X VRAM access,
//! 5-level MMU V2 page-table encoders, SM Speed-Select FP32-accumulate Tensor
//! Core probe/helper, and Ampere `AMPERE_COMPUTE_B` (`0xC7C0`) QMD v3.0
//! compute grid descriptors.

pub mod ce_channel;
pub mod channel;
pub mod firmware;
pub mod gpu;
pub mod gr_ctx;
pub mod gsp;
pub mod gsp_abi;
pub mod gsp_session;
pub mod mmu_v2;
pub mod msgq;
pub mod qmd_v3;
pub mod rm_client;
pub mod rpc;
pub mod runtime;
pub mod sequencer;
pub mod speed_select;
pub mod telemetry;
pub mod tensor_unlock;
pub mod vaspace;
pub mod vbios_sec2;
pub mod vram;
