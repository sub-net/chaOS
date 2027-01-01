#![no_std]

//! Clean-room MITNC-1.1 bare-metal shared NVIDIA GSP-RM transport, RPC codec,
//! CPU sequencer, Copy Engine / Host channel helpers, BAR0 VRAM accessor,
//! RM client lifecycle, GR context setup, and telemetry core for `chaOS`.
//!
//! Used by both `chaos-drv-ga102` (Ampere) and `chaos-drv-gb202` (Blackwell).

pub mod ce_channel;
pub mod channel;
pub mod firmware;
pub mod gpu;
pub mod gr_ctx;
pub mod gsp_abi;
pub mod gsp_diag;
pub mod gsp_session;
pub mod msgq;
pub mod rm_client;
pub mod rpc;
pub mod sequencer;
pub mod telemetry;
pub mod vram;
