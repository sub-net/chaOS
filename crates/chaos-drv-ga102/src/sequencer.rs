//! Ampere (`GA102`) GSP-RM CPU sequencer wrapper over `chaos-drv-nvgsp`.

pub use chaos_drv_nvgsp::sequencer::{
    Bar0SeqBus, GspChipProfile, REG_SAVE_AREA_LEN, SEQUENCER_HEADER_BYTES, SeqBus, SeqCommand,
    SequencerError, SequencerOutcome, core_resume_ga102, opcode, reset_gsp_falcon_ga102,
    reset_into_riscv_ga102,
};

/// Decode and execute one `GSP_RUN_CPU_SEQUENCER` (`0x1002`) payload for Ampere (`GA102`).
#[inline]
pub fn run_cpu_sequencer(
    bus: &mut impl SeqBus,
    payload: &[u8],
    libos_dma: u64,
) -> Result<SequencerOutcome, SequencerError> {
    chaos_drv_nvgsp::sequencer::run_cpu_sequencer(GspChipProfile::Ga102, bus, payload, libos_dma)
}
