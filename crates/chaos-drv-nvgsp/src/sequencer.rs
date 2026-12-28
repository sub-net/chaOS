//! Shared GSP-RM CPU Sequencer (`GSP_RUN_CPU_SEQUENCER`, event `0x1002`) opcode decoder
//! and bare-metal `MmioRegion` executor for Ampere (`GA102`) and Blackwell (`GB202`).
//!
//! Ported from MIT-licensed `nvdriver` (Copyright (c) 2026 QuixiAI / Eric Hartford).

use chaos_pci::MmioRegion;

use crate::gsp_abi::{
    NV_PGC6_BSI_SECURE_SCRATCH_14, NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE,
    NV_PGSP_FALCON_CPUCTL, NV_PGSP_FALCON_CPUCTL_ALIAS, NV_PGSP_FALCON_DMACTL,
    NV_PGSP_FALCON_ENGINE, NV_PGSP_FALCON_HWCFG2, NV_PGSP_FALCON_MAILBOX0, NV_PGSP_FALCON_MAILBOX1,
    NV_PGSP_FALCON_OS, NV_PGSP_FBIF_CTL, NV_PRISCV_RISCV_BCR_CTRL, NV_PRISCV_RISCV_CPUCTL,
    NV_PSEC_FALCON_CPUCTL, NV_PSEC_FALCON_CPUCTL_ALIAS, NV_PSEC_FALCON_MAILBOX0,
    RISCV_BCR_CTRL_RISCV_BRFETCH,
};

/// `rpc_run_cpu_sequencer_v17_00` fixed header size (`0x28` = 40 bytes):
/// `bufferSizeDWord (u32) + cmdIndex (u32) + regSaveArea ([u32; 8])`.
pub const SEQUENCER_HEADER_BYTES: usize = 0x28;
pub const REG_SAVE_AREA_LEN: usize = 8;

const RISCV_CPUCTL_STARTCPU: u32 = 1 << 0;
const RISCV_CPUCTL_ACTIVE: u32 = 1 << 7;
const FALCON_CPUCTL_HALTED: u32 = 1 << 4;
const FALCON_CPUCTL_ALIAS_EN: u32 = 1 << 6;

/// Target GPU silicon profile selecting Falcon reset and `CORE_RESUME` behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspChipProfile {
    Ga102,
    Gb202,
}

/// `GSP_SEQ_BUF_OPCODE` discriminants (`rpc_run_cpu_sequencer_v17_00`).
pub mod opcode {
    pub const REG_WRITE: u32 = 0;
    pub const REG_MODIFY: u32 = 1;
    pub const REG_POLL: u32 = 2;
    pub const DELAY_US: u32 = 3;
    pub const REG_STORE: u32 = 4;
    pub const CORE_RESET: u32 = 5;
    pub const CORE_START: u32 = 6;
    pub const CORE_WAIT_FOR_HALT: u32 = 7;
    pub const CORE_RESUME: u32 = 8;
}

/// Decoded GSP CPU sequencer command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqCommand {
    RegWrite {
        addr: u32,
        val: u32,
    },
    RegModify {
        addr: u32,
        mask: u32,
        val: u32,
    },
    RegPoll {
        addr: u32,
        mask: u32,
        val: u32,
        timeout_us: u32,
        error: u32,
    },
    DelayUs {
        val: u32,
    },
    RegStore {
        addr: u32,
        index: u32,
    },
    CoreReset,
    CoreStart,
    CoreWaitForHalt,
    CoreResume,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequencerError {
    TruncatedHeader,
    EmptyBuffer,
    InvalidCmdIndex,
    TruncatedCommand,
    UnknownOpcode(u32),
    InvalidStoreIndex(u32),
    InvalidAddress(u32),
    PollTimeout { addr: u32, mask: u32, expected: u32, got: u32 },
    CoreResetTimeout,
    CoreResetDiag {
        stage: u32,
        first_hwcfg2: u32,
        last_hwcfg2: u32,
        engine: u32,
    },
    CoreHaltTimeout,
    Sec2ReloadFailed(u32),
    BusLost,
}

impl SeqCommand {
    pub const fn payload_bytes(op: u32) -> Option<usize> {
        match op {
            opcode::REG_WRITE | opcode::REG_STORE => Some(8),
            opcode::REG_MODIFY => Some(12),
            opcode::REG_POLL => Some(20),
            opcode::DELAY_US => Some(4),
            opcode::CORE_RESET
            | opcode::CORE_START
            | opcode::CORE_WAIT_FOR_HALT
            | opcode::CORE_RESUME => Some(0),
            _ => None,
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<(Self, usize), SequencerError> {
        if bytes.len() < 4 {
            return Err(SequencerError::TruncatedCommand);
        }
        let rd = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let op = rd(0);
        let payload = Self::payload_bytes(op).ok_or(SequencerError::UnknownOpcode(op))?;
        let total = 4 + payload;
        if bytes.len() < total {
            return Err(SequencerError::TruncatedCommand);
        }
        let cmd = match op {
            opcode::REG_WRITE => Self::RegWrite {
                addr: rd(4),
                val: rd(8),
            },
            opcode::REG_MODIFY => Self::RegModify {
                addr: rd(4),
                mask: rd(8),
                val: rd(12),
            },
            opcode::REG_POLL => Self::RegPoll {
                addr: rd(4),
                mask: rd(8),
                val: rd(12),
                timeout_us: rd(16),
                error: rd(20),
            },
            opcode::DELAY_US => Self::DelayUs { val: rd(4) },
            opcode::REG_STORE => Self::RegStore {
                addr: rd(4),
                index: rd(8),
            },
            opcode::CORE_RESET => Self::CoreReset,
            opcode::CORE_START => Self::CoreStart,
            opcode::CORE_WAIT_FOR_HALT => Self::CoreWaitForHalt,
            opcode::CORE_RESUME => Self::CoreResume,
            _ => return Err(SequencerError::UnknownOpcode(op)),
        };
        Ok((cmd, total))
    }
}

/// Abstract MMIO + delay sink so sequencer logic can be unit-tested offline and run on BAR0.
pub trait SeqBus {
    fn read32(&self, offset: u32) -> u32;
    fn write32(&mut self, offset: u32, val: u32);
    fn delay_us(&mut self, us: u32);

    #[inline]
    fn is_valid_reg(&self, offset: u32) -> bool {
        (offset & 3) == 0
    }

    #[inline]
    fn is_bus_lost(&self) -> bool {
        false
    }
}

/// Bare-metal BAR0 bus backed by `chaos_pci::MmioRegion`.
pub struct Bar0SeqBus<'a> {
    pub bar0: &'a MmioRegion,
}

impl SeqBus for Bar0SeqBus<'_> {
    #[inline]
    fn is_valid_reg(&self, offset: u32) -> bool {
        let off = offset as usize;
        off.is_multiple_of(4) && off.checked_add(4).is_some_and(|end| end <= self.bar0.len())
    }

    #[inline]
    fn is_bus_lost(&self) -> bool {
        crate::gpu::bar0_bus_lost(self.bar0)
    }

    #[inline]
    fn read32(&self, offset: u32) -> u32 {
        if !self.is_valid_reg(offset) {
            return 0;
        }
        self.bar0.read32(offset as usize)
    }

    #[inline]
    fn write32(&mut self, offset: u32, val: u32) {
        if !self.is_valid_reg(offset) {
            return;
        }
        self.bar0.write32(offset as usize, val);
    }

    #[inline]
    fn delay_us(&mut self, us: u32) {
        let loops = (us as u64).saturating_mul(200);
        for _ in 0..loops {
            core::hint::spin_loop();
        }
    }
}

/// Summary of an executed `GSP_RUN_CPU_SEQUENCER` batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequencerOutcome {
    pub commands_executed: u32,
    pub reg_save_area: [u32; REG_SAVE_AREA_LEN],
}

/// Reset the GA102 GSP Falcon (`NV_PGSP_FALCON_ENGINE` + IMEM/DMEM scrub wait).
pub fn reset_gsp_falcon_ga102(bus: &mut impl SeqBus) -> Result<(), SequencerError> {
    let mut first_hw = 0u32;
    for _ in 0..150 {
        first_hw = bus.read32(NV_PGSP_FALCON_HWCFG2 as u32);
        if first_hw == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if (first_hw & (1 << 31)) != 0 {
            break;
        }
        bus.delay_us(10);
    }

    let eng = bus.read32(NV_PGSP_FALCON_ENGINE as u32);
    if eng == 0xFFFF_FFFF && bus.is_bus_lost() {
        return Err(SequencerError::BusLost);
    }
    bus.write32(NV_PGSP_FALCON_ENGINE as u32, eng | 1);
    bus.delay_us(10);
    bus.write32(NV_PGSP_FALCON_ENGINE as u32, eng & !1);

    let mut last_hw = first_hw;
    for _ in 0..2000 {
        last_hw = bus.read32(NV_PGSP_FALCON_HWCFG2 as u32);
        if last_hw == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if (last_hw & (1 << 12)) == 0 {
            return Ok(());
        }
        bus.delay_us(10);
    }
    Err(SequencerError::CoreResetDiag {
        stage: 2,
        first_hwcfg2: first_hw,
        last_hwcfg2: last_hw,
        engine: eng,
    })
}

/// Reset GA102 GSP Falcon and select RISC-V BRFETCH mode (`NV_PRISCV_RISCV_BCR_CTRL |= 0x111`).
pub fn reset_into_riscv_ga102(bus: &mut impl SeqBus) -> Result<(), SequencerError> {
    reset_gsp_falcon_ga102(bus)?;
    let bcr = bus.read32(NV_PRISCV_RISCV_BCR_CTRL as u32);
    bus.write32(
        NV_PRISCV_RISCV_BCR_CTRL as u32,
        (bcr & !RISCV_BCR_CTRL_RISCV_BRFETCH) | RISCV_BCR_CTRL_RISCV_BRFETCH,
    );
    Ok(())
}

/// Execute GA102 GSP `CORE_RESUME` (`kgspExecuteCoreResume_TU102`): reset GSP into RISC-V
/// BRFETCH, restore `libos_dma` into `MAILBOX0/1`, kick the SEC2 resident reloader, wait for
/// `NV_PGC6_BSI_SECURE_SCRATCH_14` bit 26, confirm `SEC2 MAILBOX0 == 0`, set `FALCON_OS = 0`,
/// and wait for GSP RISC-V ACTIVE.
pub fn core_resume_ga102(bus: &mut impl SeqBus, libos_dma: u64) -> Result<(), SequencerError> {
    reset_into_riscv_ga102(bus)?;
    bus.write32(NV_PGSP_FALCON_MAILBOX0 as u32, libos_dma as u32);
    bus.write32(NV_PGSP_FALCON_MAILBOX1 as u32, (libos_dma >> 32) as u32);

    let sec_ctl = bus.read32(NV_PSEC_FALCON_CPUCTL as u32);
    if sec_ctl == 0xFFFF_FFFF && bus.is_bus_lost() {
        return Err(SequencerError::BusLost);
    }
    if (sec_ctl & FALCON_CPUCTL_ALIAS_EN) != 0 {
        bus.write32(NV_PSEC_FALCON_CPUCTL_ALIAS as u32, 2);
    } else {
        bus.write32(NV_PSEC_FALCON_CPUCTL as u32, 2);
    }

    let mut reloaded = false;
    for _ in 0..400_000u32 {
        let s14 = bus.read32(NV_PGC6_BSI_SECURE_SCRATCH_14 as u32);
        if s14 == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if (s14 & NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE) != 0 {
            reloaded = true;
            break;
        }
        bus.delay_us(10);
    }
    let sec_mb0 = bus.read32(NV_PSEC_FALCON_MAILBOX0 as u32);
    if sec_mb0 == 0xFFFF_FFFF && bus.is_bus_lost() {
        return Err(SequencerError::BusLost);
    }
    if !reloaded || sec_mb0 != 0 {
        return Err(SequencerError::Sec2ReloadFailed(sec_mb0));
    }
    bus.write32(NV_PGSP_FALCON_OS as u32, 0);
    let mut active = false;
    for _ in 0..200_000u32 {
        let ctl = bus.read32(NV_PRISCV_RISCV_CPUCTL as u32);
        if ctl == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if (ctl & RISCV_CPUCTL_ACTIVE) != 0 {
            active = true;
            break;
        }
        bus.delay_us(1);
    }
    if !active {
        return Err(SequencerError::CoreResetTimeout);
    }
    Ok(())
}

/// Reset the GSP Falcon using the Hopper/Blackwell (`GH100`/`GB100`/`GB202`) sequence:
/// poll `HWCFG2.RESET_READY`, assert & deassert `FALCON_ENGINE`, and wait for IMEM/DMEM scrub.
pub fn reset_gsp_falcon_gb202(bus: &mut impl SeqBus) -> Result<(), SequencerError> {
    let mut ready = false;
    for _ in 0..150 {
        let v = bus.read32(NV_PGSP_FALCON_HWCFG2 as u32);
        if v == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if (v & (1 << 31)) != 0 {
            ready = true;
            break;
        }
        bus.delay_us(10);
    }
    if !ready {
        return Err(SequencerError::CoreResetTimeout);
    }

    let eng = bus.read32(NV_PGSP_FALCON_ENGINE as u32);
    if eng == 0xFFFF_FFFF && bus.is_bus_lost() {
        return Err(SequencerError::BusLost);
    }
    bus.write32(NV_PGSP_FALCON_ENGINE as u32, eng | 1);
    let mut asserted = false;
    for _ in 0..1000 {
        let v = bus.read32(NV_PGSP_FALCON_ENGINE as u32);
        if v == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if ((v >> 8) & 0x7) == 0 {
            asserted = true;
            break;
        }
        bus.delay_us(1);
    }
    if !asserted {
        return Err(SequencerError::CoreResetTimeout);
    }

    bus.write32(NV_PGSP_FALCON_ENGINE as u32, eng & !1);
    let mut deasserted = false;
    for _ in 0..1000 {
        let v = bus.read32(NV_PGSP_FALCON_ENGINE as u32);
        if v == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if ((v >> 8) & 0x7) == 2 {
            deasserted = true;
            break;
        }
        bus.delay_us(1);
    }
    if !deasserted {
        return Err(SequencerError::CoreResetTimeout);
    }

    for _ in 0..5000 {
        let v = bus.read32(NV_PGSP_FALCON_DMACTL as u32);
        if v == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if (v & 0x6) == 0 {
            return Ok(());
        }
        bus.delay_us(10);
    }
    Err(SequencerError::CoreResetTimeout)
}

/// Execute Hopper/Blackwell (`GB202`) GSP `CORE_RESUME`.
pub fn core_resume_gb202(bus: &mut impl SeqBus, libos_dma: u64) -> Result<(), SequencerError> {
    reset_gsp_falcon_gb202(bus)?;
    bus.write32(NV_PGSP_FALCON_MAILBOX0 as u32, libos_dma as u32);
    bus.write32(NV_PGSP_FALCON_MAILBOX1 as u32, (libos_dma >> 32) as u32);
    bus.write32(NV_PGSP_FALCON_OS as u32, 0);
    bus.write32(NV_PRISCV_RISCV_CPUCTL as u32, RISCV_CPUCTL_STARTCPU);
    let mut active = false;
    for _ in 0..2_000_000 {
        let ctl = bus.read32(NV_PRISCV_RISCV_CPUCTL as u32);
        if ctl == 0xFFFF_FFFF && bus.is_bus_lost() {
            return Err(SequencerError::BusLost);
        }
        if (ctl & RISCV_CPUCTL_ACTIVE) != 0 {
            active = true;
            break;
        }
        bus.delay_us(1);
    }
    if !active {
        return Err(SequencerError::CoreResetTimeout);
    }
    Ok(())
}

/// Dispatch GSP Falcon reset for the active silicon profile.
#[inline]
pub fn reset_gsp_falcon(chip: GspChipProfile, bus: &mut impl SeqBus) -> Result<(), SequencerError> {
    match chip {
        GspChipProfile::Ga102 => reset_gsp_falcon_ga102(bus),
        GspChipProfile::Gb202 => reset_gsp_falcon_gb202(bus),
    }
}

/// Decode and execute one `GSP_RUN_CPU_SEQUENCER` (`0x1002`) payload against `bus`.
///
/// `libos_dma` is written back into `MAILBOX0/1` if GSP emits `CORE_RESUME`.
pub fn run_cpu_sequencer(
    chip: GspChipProfile,
    bus: &mut impl SeqBus,
    payload: &[u8],
    libos_dma: u64,
) -> Result<SequencerOutcome, SequencerError> {
    if payload.len() < SEQUENCER_HEADER_BYTES {
        return Err(SequencerError::TruncatedHeader);
    }
    let rd = |o: usize| {
        u32::from_le_bytes([
            payload[o],
            payload[o + 1],
            payload[o + 2],
            payload[o + 3],
        ])
    };
    let buf_size_dwords = rd(0);
    let cmd_index = rd(4);
    if buf_size_dwords == 0 {
        return Err(SequencerError::EmptyBuffer);
    }
    if cmd_index > buf_size_dwords {
        return Err(SequencerError::InvalidCmdIndex);
    }

    let mut reg_save = [0u32; REG_SAVE_AREA_LEN];
    for (i, slot) in reg_save.iter_mut().enumerate() {
        *slot = rd(8 + i * 4);
    }

    let cmd_bytes = (cmd_index as usize).saturating_mul(4);
    let stream_end = SEQUENCER_HEADER_BYTES
        .checked_add(cmd_bytes)
        .ok_or(SequencerError::TruncatedCommand)?;
    if payload.len() < stream_end {
        return Err(SequencerError::TruncatedCommand);
    }

    let stream = &payload[SEQUENCER_HEADER_BYTES..stream_end];
    let mut off = 0usize;
    let mut executed = 0u32;

    while off < stream.len() {
        let (cmd, consumed) = SeqCommand::decode(&stream[off..])?;
        match cmd {
            SeqCommand::RegWrite { addr, val } => {
                if !bus.is_valid_reg(addr) {
                    return Err(SequencerError::InvalidAddress(addr));
                }
                bus.write32(addr, val);
            }
            SeqCommand::RegModify { addr, mask, val } => {
                if !bus.is_valid_reg(addr) {
                    return Err(SequencerError::InvalidAddress(addr));
                }
                // Exact OpenRM/nvdriver semantics: `(cur & !mask) | val` (val is unmasked).
                let cur = bus.read32(addr);
                bus.write32(addr, (cur & !mask) | val);
            }
            SeqCommand::RegPoll {
                addr,
                mask,
                val,
                timeout_us,
                error: _,
            } => {
                if !bus.is_valid_reg(addr) {
                    return Err(SequencerError::InvalidAddress(addr));
                }
                let max_iters = if timeout_us == 0 {
                    4_000_000
                } else {
                    timeout_us.min(4_000_000)
                };
                let mut got = 0u32;
                let mut matched = false;
                for _ in 0..max_iters {
                    got = bus.read32(addr);
                    if got == 0xFFFF_FFFF && bus.is_bus_lost() {
                        return Err(SequencerError::BusLost);
                    }
                    if (got & mask) == val {
                        matched = true;
                        break;
                    }
                    bus.delay_us(1);
                }
                if !matched {
                    return Err(SequencerError::PollTimeout {
                        addr,
                        mask,
                        expected: val,
                        got,
                    });
                }
            }
            SeqCommand::DelayUs { val } => bus.delay_us(val),
            SeqCommand::RegStore { addr, index } => {
                if !bus.is_valid_reg(addr) {
                    return Err(SequencerError::InvalidAddress(addr));
                }
                let idx = index as usize;
                if idx >= REG_SAVE_AREA_LEN {
                    return Err(SequencerError::InvalidStoreIndex(index));
                }
                reg_save[idx] = bus.read32(addr);
            }
            SeqCommand::CoreReset => {
                reset_gsp_falcon(chip, bus)?;
                let fbif = bus.read32(NV_PGSP_FBIF_CTL as u32);
                bus.write32(NV_PGSP_FBIF_CTL as u32, fbif | (1 << 7));
                bus.write32(NV_PGSP_FALCON_DMACTL as u32, 0);
            }
            SeqCommand::CoreStart => {
                let cpuctl = bus.read32(NV_PGSP_FALCON_CPUCTL as u32);
                if cpuctl == 0xFFFF_FFFF && bus.is_bus_lost() {
                    return Err(SequencerError::BusLost);
                }
                if (cpuctl & FALCON_CPUCTL_ALIAS_EN) != 0 {
                    bus.write32(NV_PGSP_FALCON_CPUCTL_ALIAS as u32, 2);
                } else {
                    bus.write32(NV_PGSP_FALCON_CPUCTL as u32, 2);
                }
            }
            SeqCommand::CoreWaitForHalt => {
                let mut halted = false;
                for _ in 0..2_000_000 {
                    let cpuctl = bus.read32(NV_PGSP_FALCON_CPUCTL as u32);
                    if cpuctl == 0xFFFF_FFFF && bus.is_bus_lost() {
                        return Err(SequencerError::BusLost);
                    }
                    if (cpuctl & FALCON_CPUCTL_HALTED) != 0 {
                        halted = true;
                        break;
                    }
                    bus.delay_us(1);
                }
                if !halted {
                    return Err(SequencerError::CoreHaltTimeout);
                }
            }
            SeqCommand::CoreResume => match chip {
                GspChipProfile::Ga102 => core_resume_ga102(bus, libos_dma)?,
                GspChipProfile::Gb202 => core_resume_gb202(bus, libos_dma)?,
            },
        }
        off += consumed;
        executed = executed.saturating_add(1);
    }

    Ok(SequencerOutcome {
        commands_executed: executed,
        reg_save_area: reg_save,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate alloc;
    use alloc::vec::Vec;

    struct MockBus {
        regs: [(u32, u32); 16],
        count: usize,
        delays: u32,
        bus_lost: bool,
    }

    impl MockBus {
        fn new() -> Self {
            Self {
                regs: [(0, 0); 16],
                count: 0,
                delays: 0,
                bus_lost: false,
            }
        }
    }

    impl SeqBus for MockBus {
        fn read32(&self, offset: u32) -> u32 {
            if self.bus_lost {
                return 0xFFFF_FFFF;
            }
            for &(a, v) in &self.regs[..self.count] {
                if a == offset {
                    return v;
                }
            }
            0
        }

        fn write32(&mut self, offset: u32, val: u32) {
            for (a, v) in &mut self.regs[..self.count] {
                if *a == offset {
                    *v = val;
                    return;
                }
            }
            if self.count < self.regs.len() {
                self.regs[self.count] = (offset, val);
                self.count += 1;
            }
        }

        fn delay_us(&mut self, us: u32) {
            self.delays += us;
        }

        fn is_bus_lost(&self) -> bool {
            self.bus_lost
        }
    }

    #[test]
    fn decodes_and_executes_sequencer_stream() {
        let mut cmds = Vec::new();
        cmds.extend_from_slice(&opcode::REG_WRITE.to_le_bytes());
        cmds.extend_from_slice(&0x1000u32.to_le_bytes());
        cmds.extend_from_slice(&0xAA00_00F0u32.to_le_bytes());
        cmds.extend_from_slice(&opcode::REG_MODIFY.to_le_bytes());
        cmds.extend_from_slice(&0x1000u32.to_le_bytes());
        cmds.extend_from_slice(&0x0000_00FFu32.to_le_bytes());
        cmds.extend_from_slice(&0x0000_0005u32.to_le_bytes());
        cmds.extend_from_slice(&opcode::REG_POLL.to_le_bytes());
        cmds.extend_from_slice(&0x1000u32.to_le_bytes());
        cmds.extend_from_slice(&0x0000_00FFu32.to_le_bytes());
        cmds.extend_from_slice(&0x0000_0005u32.to_le_bytes());
        cmds.extend_from_slice(&10u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&opcode::DELAY_US.to_le_bytes());
        cmds.extend_from_slice(&25u32.to_le_bytes());
        cmds.extend_from_slice(&opcode::REG_STORE.to_le_bytes());
        cmds.extend_from_slice(&0x1000u32.to_le_bytes());
        cmds.extend_from_slice(&3u32.to_le_bytes());

        let cmd_dwords = (cmds.len() / 4) as u32;
        let mut payload = Vec::new();
        payload.extend_from_slice(&(cmd_dwords + 4).to_le_bytes());
        payload.extend_from_slice(&cmd_dwords.to_le_bytes());
        payload.extend_from_slice(&[0u8; 32]);
        payload.extend_from_slice(&cmds);

        let mut bus = MockBus::new();
        let out = run_cpu_sequencer(GspChipProfile::Gb202, &mut bus, &payload, 0).unwrap();
        assert_eq!(out.commands_executed, 5);
        assert_eq!(out.reg_save_area[3], 0xAA00_0005);
        assert_eq!(bus.delays, 25);
    }

    #[test]
    fn reg_poll_and_halt_detect_bus_loss_instead_of_false_match() {
        // Polling for bit 0 == 1 would falsely succeed on 0xFFFF_FFFF without bus-loss check.
        let mut cmds = Vec::new();
        cmds.extend_from_slice(&opcode::REG_POLL.to_le_bytes());
        cmds.extend_from_slice(&0x1000u32.to_le_bytes());
        cmds.extend_from_slice(&0x0000_0001u32.to_le_bytes());
        cmds.extend_from_slice(&0x0000_0001u32.to_le_bytes());
        cmds.extend_from_slice(&5u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());

        let cmd_dwords = (cmds.len() / 4) as u32;
        let mut payload = Vec::new();
        payload.extend_from_slice(&cmd_dwords.to_le_bytes());
        payload.extend_from_slice(&cmd_dwords.to_le_bytes());
        payload.extend_from_slice(&[0u8; 32]);
        payload.extend_from_slice(&cmds);

        let mut bus = MockBus::new();
        bus.bus_lost = true;
        assert_eq!(
            run_cpu_sequencer(GspChipProfile::Ga102, &mut bus, &payload, 0),
            Err(SequencerError::BusLost)
        );

        let mut halt_payload = Vec::new();
        halt_payload.extend_from_slice(&1u32.to_le_bytes());
        halt_payload.extend_from_slice(&1u32.to_le_bytes());
        halt_payload.extend_from_slice(&[0u8; 32]);
        halt_payload.extend_from_slice(&opcode::CORE_WAIT_FOR_HALT.to_le_bytes());
        assert_eq!(
            run_cpu_sequencer(GspChipProfile::Gb202, &mut bus, &halt_payload, 0),
            Err(SequencerError::BusLost)
        );
    }
}
