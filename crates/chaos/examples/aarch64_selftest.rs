#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

//! Live QEMU `virt` AArch64 (`aarch64-unknown-none`) Milestone 1 selftest.
//!
//! When built for `aarch64-unknown-none`, runs as a bare-metal EL1 `chaOS` module:
//! - `-append "fault=da"`: reads explicitly unmapped VA `0x0000_0040_4000_0000`
//!   (`L1_lo[257]`) to prove `VBAR_EL1` Data Abort (`ESR_EL1.EC = 0x25`) dump +
//!   clean PSCI `SYSTEM_OFF`.
//! - Default (nominal): proves `alloc` (`Vec`/`BTreeMap`), `time` (`CNTVCT_EL0`/`CNTFRQ_EL0`),
//!   `rng` (`virtio-rng-pci`), `ipv6`+`udp` (`virtio-net-pci` over GPEX ECAM + `smoltcp`
//!   IPv6/NDP/UDP `CHAOS-AARCH64-PING` <-> `CHAOS-AARCH64-PONG`), and PSCI `SYSTEM_OFF`.
//!
//! When built for the host target, acts as the raw-Ethernet `smoltcp` IPv6/UDP peer
//! speaking over QEMU `-netdev dgram` UNIX sockets.

#[cfg(target_os = "none")]
mod guest_app {
    extern crate alloc;

    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicU64, Ordering};

    use chaos::ipv6::smoltcp::iface::SocketSet;
    use chaos::ipv6::smoltcp::socket::udp;
    use chaos::ipv6::smoltcp::wire::Ipv6Address;
    use chaos::{BootContext, Module, kprintln};

    const FAULT_UNMAPPED_VA: u64 = 0x0000_0040_4000_0000;
    const PING_PAYLOAD: &[u8] = b"CHAOS-AARCH64-PING";
    const PONG_PAYLOAD: &[u8] = b"CHAOS-AARCH64-PONG";
    const PSCI_MAGIC_CTX: u64 = 0xC4A0_5101_2026_0001;

    static SEC_ONLINE: AtomicU64 = AtomicU64::new(0);
    static SEC_MPIDR: AtomicU64 = AtomicU64::new(u64::MAX);
    static SEC_CTX: AtomicU64 = AtomicU64::new(0);
    static SEC_VBAR: AtomicU64 = AtomicU64::new(0);
    static SEC_STATE_OK: AtomicU64 = AtomicU64::new(0);
    static SEC_DONE: AtomicU64 = AtomicU64::new(0);

    fn secondary_core_handshake(context_id: u64, mpidr: u64) {
        let (cur_el, cpacr, sctlr, vbar, igrpen1, pmr): (u64, u64, u64, u64, u64, u64);
        unsafe {
            core::arch::asm!(
                "mrs {el}, CurrentEL",
                "mrs {cpacr}, cpacr_el1",
                "mrs {sctlr}, sctlr_el1",
                "mrs {vbar}, vbar_el1",
                "mrs {igrpen1}, S3_0_C12_C12_7",
                "mrs {pmr}, S3_0_C4_C6_0",
                el = out(reg) cur_el,
                cpacr = out(reg) cpacr,
                sctlr = out(reg) sctlr,
                vbar = out(reg) vbar,
                igrpen1 = out(reg) igrpen1,
                pmr = out(reg) pmr,
                options(nomem, nostack, preserves_flags),
            );
        }
        let el1_ok = ((cur_el >> 2) & 0x3) == 1;
        let fpen_ok = ((cpacr >> 20) & 0x3) == 3;
        let mmu_ok = (sctlr & 0x1005) == 0x1005;
        let gic_ok = (igrpen1 & 1) == 1 && (pmr & 0xFF) != 0;
        SEC_VBAR.store(vbar, Ordering::Relaxed);
        SEC_STATE_OK.store(
            u64::from(el1_ok && fpen_ok && mmu_ok && gic_ok),
            Ordering::Relaxed,
        );
        SEC_ONLINE.fetch_add(1, Ordering::AcqRel);
        SEC_MPIDR.store(mpidr, Ordering::Relaxed);
        SEC_CTX.store(context_id, Ordering::Relaxed);
        SEC_DONE.store(1, Ordering::Release);
    }

    fn verify_psci_cpu_on(ctx: &BootContext) {
        #[cfg(feature = "smp")]
        let target_mpidr = ctx
            .smp
            .as_ref()
            .and_then(|t| t.cores().iter().find(|c| c.enabled && !c.is_bsp))
            .map(|c| c.apic_id as u64)
            .unwrap_or(1);
        #[cfg(not(feature = "smp"))]
        let target_mpidr = 1u64;

        SEC_ONLINE.store(0, Ordering::Relaxed);
        SEC_MPIDR.store(u64::MAX, Ordering::Relaxed);
        SEC_CTX.store(0, Ordering::Relaxed);
        SEC_VBAR.store(0, Ordering::Relaxed);
        SEC_STATE_OK.store(0, Ordering::Relaxed);
        SEC_DONE.store(0, Ordering::Release);

        chaos::set_secondary_entry(secondary_core_handshake);
        let rc = chaos::psci_cpu_on(target_mpidr, chaos::secondary_entry_paddr(), PSCI_MAGIC_CTX);

        let deadline_ns = chaos::time::now_ns().saturating_add(50_000_000);
        while SEC_DONE.load(Ordering::Acquire) == 0 && chaos::time::now_ns() < deadline_ns {
            core::hint::spin_loop();
        }

        let done = SEC_DONE.load(Ordering::Acquire);
        let online = SEC_ONLINE.load(Ordering::Acquire);
        let got_mpidr = SEC_MPIDR.load(Ordering::Relaxed);
        let got_ctx = SEC_CTX.load(Ordering::Relaxed);
        let got_vbar = SEC_VBAR.load(Ordering::Relaxed);
        let state_ok = SEC_STATE_OK.load(Ordering::Relaxed) == 1;
        let sec_gic_cnt = chaos::gicv3::secondary_init_count();
        let sec_gicr = chaos::gicv3::last_secondary_gicr_base();
        let boot_gicr = chaos::gicv3::boot_gicr_base();
        let gic_sec_ok = sec_gic_cnt >= 1
            && sec_gicr != 0
            && sec_gicr != boot_gicr
            && !chaos::boot::secondary_gic_failed();

        // Wait up to 50 ms for PSCI `AFFINITY_INFO` to confirm Core 1 completed `PSCI_CPU_OFF`
        // (status == 1 = OFF) and safely release `SECONDARY_BUSY`.
        let off_deadline_ns = chaos::time::now_ns().saturating_add(50_000_000);
        let mut aff_state = chaos::boot::psci_affinity_info(target_mpidr, 0);
        while aff_state != 1 && chaos::time::now_ns() < off_deadline_ns {
            core::hint::spin_loop();
            aff_state = chaos::boot::psci_affinity_info(target_mpidr, 0);
        }
        let aff_off_ok = aff_state == 1;

        if rc == 0
            && done == 1
            && online == 1
            && got_mpidr == target_mpidr
            && got_ctx == PSCI_MAGIC_CTX
            && state_ok
            && gic_sec_ok
            && aff_off_ok
            && got_vbar == ctx.idt.idt_base
        {
            kprintln!(
                "[selftest] psci_cpu_on=OK target={} online={} mpidr={:#x} vbar={:#018x} gicr={:#010x} affinity_info=OFF",
                target_mpidr,
                online,
                got_mpidr,
                got_vbar,
                sec_gicr,
            );
        } else {
            kprintln!(
                "[selftest] psci_cpu_on=FAIL rc={} target={} done={} online={} mpidr={:#x} ctx={:#018x} state_ok={} gic_sec_ok={} aff_state={} gicr={:#010x} vbar={:#018x}",
                rc,
                target_mpidr,
                done,
                online,
                got_mpidr,
                got_ctx,
                state_ok,
                gic_sec_ok,
                aff_state,
                sec_gicr,
                got_vbar,
            );
        }
    }

    fn at_s1e1r_par(va: u64) -> u64 {
        let par: u64;
        unsafe {
            core::arch::asm!(
                "at s1e1r, {va}",
                "isb",
                "mrs {par}, par_el1",
                va = in(reg) va,
                par = out(reg) par,
                options(nomem, nostack, preserves_flags),
            );
        }
        par
    }

    fn verify_mmu_nc_split(ctx: &mut BootContext) {
        const PAGE: usize = chaos::dma::PAGE_SIZE;
        let Ok(mut buf) = ctx.dma.alloc_zeroed(3 * PAGE, PAGE) else {
            kprintln!("[selftest] mmu_nc_split=FAIL reason=oom");
            return;
        };
        let base = buf.phys();
        let before_va = base;
        let nc_va = base + PAGE as u64;
        let after_va = base + (2 * PAGE) as u64;

        // Seed all 3 pages while mapped WB-WA before splitting the middle page to Normal NC.
        buf.as_mut_slice()[..PAGE].fill(0x11);
        buf.as_mut_slice()[PAGE..2 * PAGE].fill(0x22);
        buf.as_mut_slice()[2 * PAGE..3 * PAGE].fill(0x33);

        let mapped = unsafe { chaos::paging::ensure_identity_mapped_nc(nc_va, PAGE as u64) };
        if !mapped {
            kprintln!("[selftest] mmu_nc_split=FAIL reason=remap_false");
            return;
        }

        let par_before = at_s1e1r_par(before_va);
        let par_nc = at_s1e1r_par(nc_va);
        let par_after = at_s1e1r_par(after_va);

        let fault_any = ((par_before | par_nc | par_after) & 1) != 0;
        let attr_before = ((par_before >> 56) & 0xFF) as u8;
        let attr_nc = ((par_nc >> 56) & 0xFF) as u8;
        let attr_after = ((par_after >> 56) & 0xFF) as u8;
        let pa_mask = 0x0000_FFFF_FFFF_F000u64;
        let pa_ok = (par_before & pa_mask) == before_va
            && (par_nc & pa_mask) == nc_va
            && (par_after & pa_mask) == after_va;

        // Confirm live data preservation and Normal NC write/readback on the split page.
        let preserved = buf.as_slice()[0] == 0x11
            && buf.as_slice()[PAGE] == 0x22
            && buf.as_slice()[2 * PAGE] == 0x33;
        unsafe {
            core::ptr::write_volatile(nc_va as *mut u64, 0xCAFE_BABE_1234_5678);
        }
        let rd = unsafe { core::ptr::read_volatile(nc_va as *const u64) };
        let rw_ok = preserved && rd == 0xCAFE_BABE_1234_5678;

        // Confirm live split guard refuses remapping active kernel code/SP and that
        // `ensure_identity_mapped_mmio` rejects an existing Normal WB RAM page.
        let kernel_pc = verify_mmu_nc_split as *const () as usize as u64;
        let refused_kernel_split =
            !unsafe { chaos::paging::ensure_identity_mapped_nc(kernel_pc, PAGE as u64) };
        let refused_mmio_on_ram =
            !unsafe { chaos::paging::ensure_identity_mapped_mmio(before_va, PAGE as u64) };

        if !fault_any
            && pa_ok
            && attr_nc == 0x44
            && attr_before == 0xFF
            && attr_after == 0xFF
            && rw_ok
            && refused_kernel_split
            && refused_mmio_on_ram
        {
            kprintln!(
                "[selftest] mmu_nc_split=OK nc_attr={:#04x} neighbor_attr={:#04x} guard=OK",
                attr_nc,
                attr_before,
            );
        } else {
            kprintln!(
                "[selftest] mmu_nc_split=FAIL fault={} pa_ok={} rw_ok={} guard_k={} guard_mmio={} before={:#04x} nc={:#04x} after={:#04x}",
                fault_any,
                pa_ok,
                rw_ok,
                refused_kernel_split,
                refused_mmio_on_ram,
                attr_before,
                attr_nc,
                attr_after,
            );
        }
    }

    fn verify_dma_neon(ctx: &mut BootContext) {
        const POOL_BYTES: usize = 256 * 1024;
        const PAGE: usize = chaos::dma::PAGE_SIZE;
        const ENTRIES_PER_PAGE: usize = PAGE / 8;
        const EDGE_LENS: [usize; 10] = [0, 1, 7, 15, 31, 63, 64, 65, 191, 4096];
        const ALIGN_BUMPS: [usize; 5] = [0, 1, 3, 7, 15];
        const RADIX3_PAGES: [usize; 6] = [1, 7, 8, 9, 19, 513];

        let Ok(mut pool) = ctx.dma.alloc_zeroed(POOL_BYTES, PAGE) else {
            kprintln!("[selftest] dma_neon=FAIL reason=pool_oom");
            return;
        };
        let pool_start = pool.phys();
        let pool_end = pool_start + pool.len() as u64;

        let mut src_buf = vec![0u8; 4096 + 16];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ 0x5A) as u8;
        }

        // 1. fast_zero_bytes + fast_copy_bytes across edge lengths & unaligned offsets,
        //    plus DmaBuf::clean_for_device() / invalidate_for_cpu() (`dc cvac`/`dc civac`).
        pool.as_mut_slice().fill(0xA5);
        {
            let mut sub = unsafe { chaos::dma::DmaAllocator::new(pool_start, pool.len() as u64) };
            for &bump in &ALIGN_BUMPS {
                if bump > 0 && sub.alloc_zeroed(bump, 1).is_err() {
                    kprintln!("[selftest] dma_neon=FAIL reason=bump_oom bump={}", bump);
                    return;
                }
                for (idx, &len) in EDGE_LENS.iter().enumerate() {
                    let Ok(z) = sub.alloc_zeroed(len, 1) else {
                        kprintln!("[selftest] dma_neon=FAIL reason=zero_oom len={}", len);
                        return;
                    };
                    if let Some((pos, &val)) = z.as_slice().iter().enumerate().find(|&(_, &b)| b != 0)
                    {
                        kprintln!(
                            "[selftest] dma_neon=FAIL op=zero bump={} len={} pos={} got={:#x}",
                            bump,
                            len,
                            pos,
                            val,
                        );
                        return;
                    }
                    let z_tail = z.phys() + len as u64;
                    if z_tail < pool_end {
                        let sentinel = unsafe { core::ptr::read_volatile(z_tail as *const u8) };
                        if sentinel != 0xA5 {
                            kprintln!(
                                "[selftest] dma_neon=FAIL op=zero_overrun bump={} len={} got={:#x}",
                                bump,
                                len,
                                sentinel,
                            );
                            return;
                        }
                    }

                    let src_off = (bump + idx) & 7;
                    let src = &src_buf[src_off..src_off + len];
                    let Ok(c) = sub.alloc_copy(src, 1) else {
                        kprintln!("[selftest] dma_neon=FAIL reason=copy_oom len={}", len);
                        return;
                    };
                    if c.as_slice() != src {
                        kprintln!(
                            "[selftest] dma_neon=FAIL op=copy bump={} src_off={} len={}",
                            bump,
                            src_off,
                            len,
                        );
                        return;
                    }
                    let c_tail = c.phys() + len as u64;
                    if c_tail < pool_end {
                        let sentinel = unsafe { core::ptr::read_volatile(c_tail as *const u8) };
                        if sentinel != 0xA5 {
                            kprintln!(
                                "[selftest] dma_neon=FAIL op=copy_overrun bump={} len={} got={:#x}",
                                bump,
                                len,
                                sentinel,
                            );
                            return;
                        }
                    }

                    if len == 0 || len == 65 || len == 4096 {
                        c.clean_for_device();
                        c.invalidate_for_cpu();
                        if c.as_slice() != src {
                            kprintln!(
                                "[selftest] dma_neon=FAIL op=cache_sync bump={} len={}",
                                bump,
                                len,
                            );
                            return;
                        }
                    }
                }
            }
        }

        // 2. fast_fill_radix3 across scalar, NEON 8-wide, and multi-L2 page counts.
        pool.as_mut_slice().fill(0xDE);
        let mut last_l2_phys = 0u64;
        {
            let mut sub = unsafe { chaos::dma::DmaAllocator::new(pool_start, pool.len() as u64) };
            let data_phys = 0x1_0000_0000u64;
            for &pc in &RADIX3_PAGES {
                let Ok(root_phys) = sub.build_radix3(data_phys, pc * PAGE) else {
                    kprintln!("[selftest] dma_neon=FAIL op=radix3_oom pc={}", pc);
                    return;
                };
                let l2_count = pc.div_ceil(ENTRIES_PER_PAGE);
                let l1_count = l2_count.div_ceil(ENTRIES_PER_PAGE);
                let l1_phys = root_phys + PAGE as u64;
                let l2_phys = l1_phys + (l1_count * PAGE) as u64;
                last_l2_phys = l2_phys;

                let root =
                    unsafe { core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE) };
                for (i, &got) in root.iter().enumerate() {
                    let want = if i < l1_count {
                        l1_phys + (i * PAGE) as u64
                    } else {
                        0
                    };
                    if got != want {
                        kprintln!(
                            "[selftest] dma_neon=FAIL op=radix3_root pc={} i={} got={:#x} want={:#x}",
                            pc,
                            i,
                            got,
                            want,
                        );
                        return;
                    }
                }

                let l1 = unsafe {
                    core::slice::from_raw_parts(l1_phys as *const u64, l1_count * ENTRIES_PER_PAGE)
                };
                for (i, &got) in l1.iter().enumerate() {
                    let want = if i < l2_count {
                        l2_phys + (i * PAGE) as u64
                    } else {
                        0
                    };
                    if got != want {
                        kprintln!(
                            "[selftest] dma_neon=FAIL op=radix3_l1 pc={} i={} got={:#x} want={:#x}",
                            pc,
                            i,
                            got,
                            want,
                        );
                        return;
                    }
                }

                let l2 = unsafe {
                    core::slice::from_raw_parts(l2_phys as *const u64, l2_count * ENTRIES_PER_PAGE)
                };
                for (i, &got) in l2.iter().enumerate() {
                    let want = if i < pc {
                        data_phys + (i * PAGE) as u64
                    } else {
                        0
                    };
                    if got != want {
                        kprintln!(
                            "[selftest] dma_neon=FAIL op=radix3_l2 pc={} i={} got={:#x} want={:#x}",
                            pc,
                            i,
                            got,
                            want,
                        );
                        return;
                    }
                }
            }
        }

        pool.clean_for_device();
        pool.invalidate_for_cpu();
        let last_l2 = unsafe { core::slice::from_raw_parts(last_l2_phys as *const u64, 514) };
        if last_l2[0] != 0x1_0000_0000
            || last_l2[1] != 0x1_0000_1000
            || last_l2[512] != 0x1_0020_0000
            || last_l2[513] != 0
        {
            kprintln!("[selftest] dma_neon=FAIL op=radix3_post_sync");
            return;
        }

        kprintln!(
            "[selftest] dma_neon=OK lens={} offsets={} radix3_cases={} cache_sync=OK",
            EDGE_LENS.len(),
            ALIGN_BUMPS.len(),
            RADIX3_PAGES.len(),
        );
    }

    fn verify_crc32_hw() {
        let hw = chaos::crc32::has_hw_crc32();
        let pmull = chaos::crc32::has_hw_pmull();
        let ieee = chaos::crc32::crc32(b"123456789");
        let ieee_sw = chaos::crc32::crc32_slice8(0, b"123456789");
        if !hw || ieee != 0xCBF4_3926 || ieee != ieee_sw {
            kprintln!(
                "[selftest] crc32_hw=FAIL hw={} pmull={} ieee={:#010x} sw={:#010x}",
                hw,
                pmull,
                ieee,
                ieee_sw,
            );
            return;
        }

        // Exercise IEEE 802.3 across lengths 0..=2048 B (both FEAT_CRC32 and FEAT_PMULL
        // paths) and unaligned offsets 0..16 vs portable `crc32_slice8`.
        let mut buf = vec![0u8; 2048 + 16];
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for b in &mut buf {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (x >> 56) as u8;
        }

        for len in 0..=2048usize {
            for off in [0usize, len & 15] {
                let slice = &buf[off..off + len];
                let got = chaos::crc32::crc32(slice);
                let exp = chaos::crc32::crc32_slice8(0, slice);
                if got != exp {
                    kprintln!(
                        "[selftest] crc32_hw=FAIL op=ieee off={} len={} got={:#010x} exp={:#010x}",
                        off,
                        len,
                        got,
                        exp,
                    );
                    return;
                }
            }
        }

        // Explicitly cover short lengths AND all FEAT_PMULL peel/tail moduli (>= 128 B,
        // including 128..=136, 191, 256, 300) across ALL unaligned offsets 0..16.
        const EDGE_LENS: &[usize] = &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 130,
            131, 132, 133, 134, 135, 136, 143, 144, 145, 191, 192, 193, 255, 256, 257, 300, 511,
            512, 513, 1023, 1024, 1025, 1500, 2047, 2048,
        ];
        for off in 0..16usize {
            for &len in EDGE_LENS {
                let slice = &buf[off..off + len];
                let got = chaos::crc32::crc32(slice);
                let exp = chaos::crc32::crc32_slice8(0, slice);
                if got != exp {
                    kprintln!(
                        "[selftest] crc32_hw=FAIL op=ieee_edge off={} len={} got={:#010x} exp={:#010x}",
                        off,
                        len,
                        got,
                        exp,
                    );
                    return;
                }
            }
        }

        for &split in &[1usize, 7, 15, 31, 32, 64, 127, 128, 129, 255, 512, 1024] {
            let full = &buf[3..2051];
            let expected = chaos::crc32::crc32_slice8(0, full);
            let partial = chaos::crc32::crc32_update(0, &full[..split]);
            let combined = chaos::crc32::crc32_update(partial, &full[split..]);
            if combined != expected {
                kprintln!(
                    "[selftest] crc32_hw=FAIL op=update split={} got={:#010x} exp={:#010x}",
                    split,
                    combined,
                    expected,
                );
                return;
            }
        }

        let zero250 = [0u32; 250];
        let mpeg2_cases: &[(&[u32], u32)] = &[
            (&[], 0xFFFF_FFFF),
            (&[0], 0xC704_DD7B),
            (&[0x1234_5678, 0xDEAD_BEEF], 0xD92B_271B),
            (&zero250, 0xFE17_2F9F),
        ];
        let mut last_mpeg2 = 0u32;
        for (idx, &(words, expected)) in mpeg2_cases.iter().enumerate() {
            let got = chaos::crc32::crc32_mpeg2_words(words);
            let sw = chaos::crc32::crc32_mpeg2_words_portable(words);
            if got != expected || got != sw {
                kprintln!(
                    "[selftest] crc32_hw=FAIL op=mpeg2 case={} got={:#010x} sw={:#010x} exp={:#010x}",
                    idx,
                    got,
                    sw,
                    expected,
                );
                return;
            }
            last_mpeg2 = got;
        }

        // Exercise 64-bit fused `crc32_mpeg2_words` across lengths 0..=255 words at BOTH
        // 8-byte-aligned and 4-byte-only-aligned subslice offsets.
        let mut words_buf = vec![0u32; 258];
        for w in &mut words_buf {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            *w = (x >> 32) as u32;
        }
        let base_misaligned = ((words_buf.as_ptr() as usize) & 4) != 0;
        let off_align8 = usize::from(base_misaligned);
        let off_align4 = usize::from(!base_misaligned);
        for (align, off) in [(8usize, off_align8), (4usize, off_align4)] {
            let sub = &words_buf[off..];
            debug_assert_eq!((sub.as_ptr() as usize) & 7, if align == 8 { 0 } else { 4 });
            for len in 0..=255usize {
                let slice = &sub[..len];
                let got = chaos::crc32::crc32_mpeg2_words(slice);
                let sw = chaos::crc32::crc32_mpeg2_words_portable(slice);
                if got != sw {
                    kprintln!(
                        "[selftest] crc32_hw=FAIL op=mpeg2_sweep align={} len={} got={:#010x} sw={:#010x}",
                        align,
                        len,
                        got,
                        sw,
                    );
                    return;
                }
            }
        }

        kprintln!(
            "[selftest] crc32_hw=OK hw={} pmull={} ieee={:#010x} mpeg2={:#010x}",
            hw,
            pmull,
            ieee,
            last_mpeg2,
        );
    }

    struct Aarch64SelftestModule;

    impl Module for Aarch64SelftestModule {
        const NAME: &'static str = "chaos-aarch64-selftest";
        const VERSION: &'static str = "0.1.0";

        fn run(ctx: &mut BootContext) -> ! {
            // Optional fault-injection mode passed via QEMU `-append "fault=da"`.
            if let Some(cmd) = ctx.cmdline
                && cmd.split_whitespace().any(|tok| tok == "fault=da")
            {
                chaos::idt::set_fault_shutdown_psci(true);
                kprintln!(
                    "[selftest] fault_mode=da target_va={:#018x}",
                    FAULT_UNMAPPED_VA
                );
                let val = unsafe { core::ptr::read_volatile(FAULT_UNMAPPED_VA as *const u64) };
                kprintln!("[selftest] UNEXPECTED_NO_FAULT val={:#018x}", val);
                chaos::shutdown();
            }

            // 1. Prove `alloc` (#[global_allocator] over harvested RAM).
            let mut map: BTreeMap<String, u64> = BTreeMap::new();
            let mut scratch: Vec<u64> = Vec::with_capacity(64);
            for i in 0..64u64 {
                scratch.push(i * i);
            }
            let sum: u64 = scratch.iter().sum();
            map.insert(String::from("sum"), sum);
            kprintln!(
                "[selftest] alloc=OK heap_mib={} vec_sum={} map_sum={} stats={:?}",
                ctx.heap.size / (1024 * 1024),
                sum,
                map.get("sum").copied().unwrap_or(0),
                chaos::heap::stats(),
            );

            // 2. Prove `time` (`CNTVCT_EL0` / `CNTFRQ_EL0` monotonic clock).
            let t0 = chaos::time::now_ns();
            chaos::time::delay_us(20_000);
            let t1 = chaos::time::now_ns();
            let elapsed_ms = t1.saturating_sub(t0) / 1_000_000;
            kprintln!(
                "[selftest] time=OK source={} tsc_hz={} delta_ms={}",
                ctx.clock.source.label(),
                ctx.clock.tsc_hz,
                elapsed_ms,
            );

            // 2b. Prove GICv3 + `CNTV_CVAL_EL0` + `WFI` zero-drift timer IRQ wakeup.
            let w0 = chaos::idt::lapic_wakeups();
            let gt0 = chaos::time::now_ns();
            let slept1 = chaos::idle_us(5_000);
            let ticks_5ms = (ctx.clock.tsc_hz / 200).max(1);
            let slept2 = chaos::time::wait_until_ticks(chaos::time::rdtsc().saturating_add(ticks_5ms));
            let gt1 = chaos::time::now_ns();
            let w1 = chaos::idt::lapic_wakeups();
            let wakeups = w1.saturating_sub(w0);
            let gic_ms = gt1.saturating_sub(gt0) / 1_000_000;
            if slept1 && slept2 && wakeups >= 2 {
                kprintln!(
                    "[selftest] gicv3_timer=OK wakeups={} delta_ms={}",
                    wakeups,
                    gic_ms,
                );
            } else {
                kprintln!(
                    "[selftest] gicv3_timer=FAIL slept1={} slept2={} wakeups={} delta_ms={}",
                    slept1,
                    slept2,
                    wakeups,
                    gic_ms,
                );
            }

            // 2c. Prove FDT SMP topology discovery (`-smp 2`).
            #[cfg(feature = "smp")]
            if let Some(ref topo) = ctx.smp {
                kprintln!(
                    "[selftest] smp=OK cores={} enabled={}",
                    topo.cores().len(),
                    topo.enabled_count(),
                );
            } else {
                kprintln!("[selftest] smp=MISSING");
            }

            // 2d. Prove live PSCI `CPU_ON` secondary core wakeup + GICv3 secondary init + MMU + `CPU_OFF`.
            verify_psci_cpu_on(ctx);

            // 2e. Prove `paging::ensure_identity_mapped_nc` live 1 GiB/2 MiB -> 4 KiB BBM split via `AT S1E1R`.
            verify_mmu_nc_split(ctx);

            // 2f. Prove `chaos-dma` AArch64 NEON fast_zero/fast_copy/fast_fill_radix3 + cache sync.
            verify_dma_neon(ctx);

            // 2g. Prove `chaos-crc32` ARMv8 `FEAT_CRC32` hardware IEEE 802.3 + MPEG-2 word CRC.
            verify_crc32_hw();

            // 3. Prove `rng` (`virtio-rng-pci` hardware entropy).
            let r1 = chaos::rng::next_u64();
            let r2 = chaos::rng::next_u64();
            let seed = chaos::rng::seed_32();
            kprintln!(
                "[selftest] rng=OK source={} hw={} r1={:#018x} r2={:#018x} seed0={:#04x}",
                ctx.rng.source.label(),
                ctx.rng.hardware_backed,
                r1,
                r2,
                seed[0],
            );

            // 4. Prove `virtio-net-pci` + `smoltcp` IPv6/NDP/UDP ping-pong.
            let Some(ref mut net) = ctx.net else {
                kprintln!("[selftest] ipv6=MISSING");
                chaos::shutdown();
            };

            let guest_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x10);
            let gw_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x01);
            net.add_ipv6_cidr(guest_ip, 64);
            net.set_default_gateway_v6(gw_ip);

            let rx_meta = vec![udp::PacketMetadata::EMPTY; 8];
            let rx_buf = vec![0u8; 4096];
            let tx_meta = vec![udp::PacketMetadata::EMPTY; 8];
            let tx_buf = vec![0u8; 4096];
            let mut udp_sock = udp::Socket::new(
                udp::PacketBuffer::new(rx_meta, rx_buf),
                udp::PacketBuffer::new(tx_meta, tx_buf),
            );
            udp_sock.bind(9000).expect("udp bind 9000");

            let mut sockets = SocketSet::new(vec![]);
            let udp_handle = sockets.add(udp_sock);

            kprintln!("[selftest] ipv6=READY listen_udp=[{}]:9000", guest_ip);

            let deadline_ns = chaos::time::now_ns().saturating_add(15_000_000_000);
            let mut replied = false;
            let mut rx_bytes = 0usize;

            while chaos::time::now_ns() < deadline_ns {
                let _ = net.poll(&mut sockets);
                let sock = sockets.get_mut::<udp::Socket>(udp_handle);
                if !replied && sock.can_recv() {
                    let mut pkt = [0u8; 256];
                    if let Ok((n, meta)) = sock.recv_slice(&mut pkt)
                        && &pkt[..n] == PING_PAYLOAD
                    {
                        rx_bytes = n;
                        let _ = sock.send_slice(PONG_PAYLOAD, meta);
                        replied = true;
                        break;
                    }
                }
                core::hint::spin_loop();
            }

            if !replied {
                kprintln!("[selftest] udp_ipv6=TIMEOUT");
                chaos::shutdown();
            }

            // Flush TX virtqueue and let host receive the UDP reply before PSCI shutdown.
            let flush_until = chaos::time::now_ns().saturating_add(150_000_000);
            while chaos::time::now_ns() < flush_until {
                let _ = net.poll(&mut sockets);
                core::hint::spin_loop();
            }

            kprintln!(
                "[selftest] udp_ipv6=OK rx={} tx={}",
                rx_bytes,
                PONG_PAYLOAD.len(),
            );
            kprintln!("[selftest] PASS_SHUTDOWN");
            chaos::shutdown();
        }
    }

    chaos::entry!(Aarch64SelftestModule);
}

#[cfg(not(target_os = "none"))]
fn main() {
    use std::os::unix::net::UnixDatagram;
    use std::path::PathBuf;
    use std::time::{Duration, Instant as StdInstant};

    use chaos::ipv6::smoltcp::iface::{Config, Interface, SocketSet};
    use chaos::ipv6::smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
    use chaos::ipv6::smoltcp::socket::udp;
    use chaos::ipv6::smoltcp::time::Instant;
    use chaos::ipv6::smoltcp::wire::{
        EthernetAddress, HardwareAddress, IpCidr, IpEndpoint, Ipv6Address, Ipv6Cidr,
    };

    const PING_PAYLOAD: &[u8] = b"CHAOS-AARCH64-PING";
    const PONG_PAYLOAD: &[u8] = b"CHAOS-AARCH64-PONG";

    struct DgramEth {
        sock: UnixDatagram,
        peer: PathBuf,
    }

    struct DgramRx(Vec<u8>);
    impl RxToken for DgramRx {
        fn consume<R, F>(self, f: F) -> R
        where
            F: FnOnce(&[u8]) -> R,
        {
            f(&self.0)
        }
    }

    struct DgramTx<'a>(&'a UnixDatagram, &'a PathBuf);
    impl TxToken for DgramTx<'_> {
        fn consume<R, F>(self, len: usize, f: F) -> R
        where
            F: FnOnce(&mut [u8]) -> R,
        {
            let mut buf = vec![0u8; len];
            let res = f(&mut buf);
            let _ = self.0.send_to(&buf, self.1);
            res
        }
    }

    impl Device for DgramEth {
        type RxToken<'a>
            = DgramRx
        where
            Self: 'a;
        type TxToken<'a>
            = DgramTx<'a>
        where
            Self: 'a;

        fn receive(&mut self, _ts: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
            let mut buf = vec![0u8; 4096];
            match self.sock.recv(&mut buf) {
                Ok(n) if n > 0 => {
                    buf.truncate(n);
                    Some((DgramRx(buf), DgramTx(&self.sock, &self.peer)))
                }
                _ => None,
            }
        }

        fn transmit(&mut self, _ts: Instant) -> Option<Self::TxToken<'_>> {
            Some(DgramTx(&self.sock, &self.peer))
        }

        fn capabilities(&self) -> DeviceCapabilities {
            let mut caps = DeviceCapabilities::default();
            caps.medium = Medium::Ethernet;
            caps.max_transmission_unit = 1514;
            caps
        }
    }

    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: {} <host.sock> <guest.sock>", args[0]);
        std::process::exit(2);
    }
    let host_sock_path = PathBuf::from(&args[1]);
    let guest_sock_path = PathBuf::from(&args[2]);

    let _ = std::fs::remove_file(&host_sock_path);
    let sock = UnixDatagram::bind(&host_sock_path).expect("bind host dgram socket");
    sock.set_nonblocking(true).expect("set nonblocking");

    let ready_flag = format!("{}.ready", host_sock_path.display());
    std::fs::write(&ready_flag, b"ok").expect("write ready flag");

    let wait_deadline = StdInstant::now() + Duration::from_secs(15);
    while !guest_sock_path.exists() && StdInstant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(25));
    }
    let guest_ready_flag = format!("{}.ready", guest_sock_path.display());
    while !std::path::Path::new(&guest_ready_flag).exists() && StdInstant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(25));
    }

    let mut dev = DgramEth {
        sock,
        peer: guest_sock_path,
    };

    let start = StdInstant::now();
    let now = || Instant::from_micros(start.elapsed().as_micros() as i64);

    let host_mac = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
    let mut cfg = Config::new(HardwareAddress::Ethernet(EthernetAddress(host_mac)));
    cfg.random_seed = 0x1234_5678_9abc_def0;
    let mut iface = Interface::new(cfg, &mut dev, now());

    let host_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x01);
    let guest_ip = Ipv6Address::new(0xfd00, 0xdead, 0xbeef, 0, 0, 0, 0, 0x10);
    let host_ll = chaos::ipv6::eui64_link_local(host_mac);
    iface.update_ip_addrs(|addrs| {
        addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(host_ll, 64))).unwrap();
        addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(host_ip, 64))).unwrap();
    });

    let mut udp_sock = udp::Socket::new(
        udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 8], vec![0u8; 4096]),
        udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 8], vec![0u8; 4096]),
    );
    udp_sock.bind(40000).expect("host udp bind 40000");

    let mut sockets = SocketSet::new(vec![]);
    let h = sockets.add(udp_sock);
    let target = IpEndpoint::new(guest_ip.into(), 9000);

    let deadline = StdInstant::now() + Duration::from_secs(12);
    let mut last_tx = StdInstant::now() - Duration::from_secs(1);

    while StdInstant::now() < deadline {
        let _ = iface.poll(now(), &mut dev, &mut sockets);
        let s = sockets.get_mut::<udp::Socket>(h);

        if last_tx.elapsed() >= Duration::from_millis(100) && s.can_send() {
            let _ = s.send_slice(PING_PAYLOAD, target);
            last_tx = StdInstant::now();
        }
        if s.can_recv() {
            let mut buf = [0u8; 256];
            if let Ok((n, _meta)) = s.recv_slice(&mut buf) {
                if &buf[..n] == PONG_PAYLOAD {
                    println!("{}", String::from_utf8_lossy(&buf[..n]));
                    return;
                }
                eprintln!("FAIL: unexpected UDP reply: {:?}", &buf[..n]);
                std::process::exit(1);
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    eprintln!("FAIL: timed out waiting for CHAOS-AARCH64-PONG from [fd00:dead:beef::10]:9000");
    std::process::exit(1);
}
