#![no_std]

//! Clean-room MITNC-1.1 bare-metal NVIDIA Blackwell (GB202) driver for `chaOS`.
//!
//! Enabled via `chaos` feature `gpu-gb202`. Provides `NV_PMC_BOOT_0` /
//! `NV_PMC_BOOT_42` silicon identification, ELF64 firmware parsing, FSP
//! MCTP/NVDM Chain-of-Trust boot, GSP-RM MSGQ v2.0 RPC, LIBOS log ring
//! streaming, MMU V3 VASpace management, Copy Engine DMA, and Blackwell
//! QMD v5.0 compute execution.

pub mod ce_channel;
pub mod channel;
pub mod exec;
pub mod firmware;
pub mod fsp;
pub mod gpu;
pub mod gr_ctx;
pub mod gsp;
pub mod gsp_abi;
pub mod gsp_session;
pub mod mmu_v3;
pub mod msgq;
pub mod qmd;
pub mod rm_client;
pub mod rpc;
pub mod runtime;
pub mod sequencer;
pub mod telemetry;
pub mod vaspace;
pub mod vram;
