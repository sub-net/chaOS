#![no_std]

//! Clean-room MIT bare-metal NVIDIA Blackwell (GB202) driver for `chaOS`.
//!
//! Enabled via `chaos` feature `gpu-gb202`. Provides `NV_PMC_BOOT_0` /
//! `NV_PMC_BOOT_42` silicon identification, ELF64 firmware parsing, FSP
//! MCTP/NVDM Chain-of-Trust boot, GSP-RM MSGQ v2.0 RPC, and LIBOS log ring
//! streaming.

pub mod channel;
pub mod exec;
pub mod firmware;
pub mod fsp;
pub mod gpu;
pub mod gsp;
pub mod mmu_v3;
pub mod msgq;
pub mod qmd;
pub mod rpc;
pub mod runtime;
pub mod sequencer;
