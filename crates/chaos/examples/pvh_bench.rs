#![cfg_attr(any(target_os = "uefi", target_os = "none"), no_std)]
#![cfg_attr(any(target_os = "uefi", target_os = "none"), no_main)]

//! Direct PVH (`-kernel`) boot proof & latency benchmark exercising all core `chaOS` subsystems:
//! `pvh` (1 GiB huge pages), `idt`, `alloc`, `time`, `rng`, `smp`, `nvdimm`, `virtio-pmem`,
//! `ivshmem`, and `ipv6` (MTU 9000).

#[cfg(any(target_os = "uefi", target_os = "none"))]
mod app {
    extern crate alloc;
    use alloc::vec::Vec;
    use chaos::{BootContext, Module, kprintln};

    struct PvhBenchModule;

    impl Module for PvhBenchModule {
        const NAME: &'static str = "chaos-pvh-bench";
        const VERSION: &'static str = "0.1.0";

        fn run(ctx: &mut BootContext) -> ! {
            let mut v = Vec::with_capacity(16);
            for i in 0..16u64 {
                v.push(i * i);
            }
            let sum: u64 = v.iter().sum();

            let pmem_ok = ctx
                .pmem_dev
                .map(|p| p.aperture().starts_with(b"CHAOS-PVH-PMEM-OK"))
                .unwrap_or(false);
            let nvdimm_ok = ctx
                .nvdimm
                .primary_aperture()
                .map(|b| b.starts_with(b"CHAOS-PVH-NVDIMM-OK"))
                .unwrap_or(false);
            let cores = ctx.smp.as_ref().map(|s| s.enabled_count()).unwrap_or(0);
            let mtu = ctx.net.as_ref().map(|n| n.ip_mtu()).unwrap_or(0);
            let shm_ok = ctx.ivshmem.is_some();
            if let Some(shm) = ctx.ivshmem {
                shm.init_guest();
                shm.set_guest_state(chaos::ipc::GuestState::Ready);
            }

            kprintln!(
                "[pvh-bench] READY boot_us={} heap_mib={} sum={} cores={} mtu={} pmem={} nvdimm={} ivshmem={} rng_hw={} cmdline={:?} initrd_len={}",
                chaos::time::now_us(),
                ctx.heap.size / (1024 * 1024),
                sum,
                cores,
                mtu,
                pmem_ok,
                nvdimm_ok,
                shm_ok,
                ctx.rng.hardware_backed,
                ctx.cmdline.unwrap_or(""),
                ctx.initrd.map(|b| b.len()).unwrap_or(0),
            );
            chaos::halt()
        }
    }

    chaos::entry!(PvhBenchModule);
}

#[cfg(not(any(target_os = "uefi", target_os = "none")))]
fn main() {}
