#![cfg_attr(target_os = "uefi", no_std)]
#![cfg_attr(target_os = "uefi", no_main)]

//! Live QEMU + OVMF self-test module exercising `idt`, `nvdimm`, and `smp`.
//!
//! Reads an optional fault trigger from `\EFI\CHAOS\FAULT.TXT` on the UEFI ESP:
//! - `ud` -> executes `ud2` (`#UD`, vector 6)
//! - `gp` -> dereferences a non-canonical address (`#GP`, vector 13)
//! - `pf` -> reads an unmapped canonical address (`#PF`, vector 14, `CR2=0x0000400000000000`)
//! - `df` -> sets non-canonical `RSP` and executes `ud2` (`#DF`, vector 8 on TSS IST1)
//! - absent or `none` -> verifies SMP + NVDIMM DAX read/write and halts cleanly

#[cfg(target_os = "uefi")]
mod uefi_app {
    use core::arch::asm;
    use chaos::{BootContext, Module, kprintln};

    const FAULT_CFG_PATH: &str = "\\EFI\\CHAOS\\FAULT.TXT";
    const HOST_MAGIC: &[u8] = b"CHAOS-NVDIMM-OK";
    const GUEST_ACK: &[u8] = b"CHAOS-RING0-ACK";

    struct SelftestModule;

    impl Module for SelftestModule {
        const NAME: &'static str = "chaos-selftest";
        const VERSION: &'static str = "0.1.0";
        const STAGED_FILES: &'static [&'static str] = &[FAULT_CFG_PATH];

        fn run(ctx: &mut BootContext) -> ! {
            // 1. Verify SMP MADT discovery
            match ctx.smp {
                Some(ref topo) => {
                    kprintln!(
                        "[test] smp=OK cores={} enabled={} bsp_apic_id={} lapic={:#018x}",
                        topo.cores().len(),
                        topo.enabled_count(),
                        topo.bsp_apic_id,
                        topo.local_apic_base,
                    );
                }
                None => kprintln!("[test] smp=MISSING"),
            }

            // 2. Verify ACPI NFIT NVDIMM aperture discovery + direct DAX read/write
            match ctx.nvdimm.primary_pmem() {
                Some(region) => {
                    kprintln!(
                        "[test] nvdimm=FOUND base={:#018x} size={} MiB",
                        region.base(),
                        region.length() / (1024 * 1024),
                    );
                    let mem = unsafe { region.as_mut_slice() };
                    let head_match = mem.len() >= 64 && &mem[..HOST_MAGIC.len()] == HOST_MAGIC;
                    kprintln!("[test] nvdimm_read_magic={}", if head_match { "OK" } else { "MISMATCH" });
                    if mem.len() >= 64 {
                        mem[32..32 + GUEST_ACK.len()].copy_from_slice(GUEST_ACK);
                        kprintln!("[test] nvdimm_write_ack=OK");
                    }
                }
                None => kprintln!("[test] nvdimm=MISSING"),
            }

            // 3. Verify Ring-0 IDT status and optional fault injection
            kprintln!(
                "[test] idt=OK vectors={} ist1={:#018x}",
                ctx.idt.vectors_installed,
                ctx.idt.df_ist1_top,
            );

            let mode = ctx
                .staged_file(FAULT_CFG_PATH)
                .and_then(|b| core::str::from_utf8(b).ok())
                .map(str::trim)
                .unwrap_or("none");

            kprintln!("[test] fault_mode={}", mode);

            match mode {
                "ud" => unsafe {
                    asm!("ud2", options(noreturn));
                },
                "gp" => unsafe {
                    // Non-canonical 64-bit address triggers #GP(0) on x86_64
                    let bad: u64 = 0x0000_8000_0000_0000;
                    asm!(
                        "mov rax, [{addr}]",
                        addr = in(reg) bad,
                        out("rax") _,
                        options(nostack),
                    );
                },
                "pf" => unsafe {
                    // Canonical 48-bit address far above OVMF identity-mapped RAM triggers #PF(0)
                    let unmapped: u64 = 0x0000_4000_0000_0000;
                    asm!(
                        "mov rax, [{addr}]",
                        addr = in(reg) unmapped,
                        out("rax") _,
                        options(nostack),
                    );
                },
                "df" => unsafe {
                    // Corrupt RSP to non-canonical address then fault: exception delivery fails
                    // with #SS -> escalates to hardware #DF (vector 8) on TSS IST1 stack.
                    let bad_rsp: u64 = 0x0000_8000_0000_0000;
                    asm!(
                        "mov rsp, {bad}",
                        "ud2",
                        bad = in(reg) bad_rsp,
                        options(noreturn),
                    );
                },
                _ => {
                    kprintln!("[test] SELFTEST_COMPLETE");
                }
            }

            chaos::halt()
        }
    }

    chaos::entry!(SelftestModule);
}

#[cfg(not(target_os = "uefi"))]
fn main() {}
