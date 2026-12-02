//! Hardware entropy subsystem (`feature = "rng"`).
//!
//! Supplies `u64` and byte-slice seeds from the strongest available source:
//! 1. `RDSEED` (x86_64 NIST SP 800-90B/C hardware seed)
//! 2. `RDRAND` (x86_64 hardware DRBG)
//! 3. `virtio-rng-pci` (when `pci` + `dma` are enabled and attached)
//! 4. SplitMix64 seeded from `RDTSC` (non-cryptographic fallback if hardware RNG absent)

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

static HAS_RDSEED: AtomicBool = AtomicBool::new(false);
static HAS_RDRAND: AtomicBool = AtomicBool::new(false);
static SOURCE_TAG: AtomicU8 = AtomicU8::new(0);
static FALLBACK_STATE: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

#[cfg(all(feature = "pci", feature = "dma"))]
mod virtio_rng {
    use core::sync::atomic::{AtomicBool, Ordering};
    use chaos_dma::DmaBuf;
    use chaos_pci::{Ecam, PciDevice};
    use crate::virtio::{SplitVirtqueue, VirtioPciTransport};

    struct State {
        queue: SplitVirtqueue,
        buf: DmaBuf,
    }

    static LOCK: AtomicBool = AtomicBool::new(false);
    static mut DEVICE: Option<State> = None;

    pub fn attach(ecam: &Ecam, dev: PciDevice, dma: &mut chaos_dma::DmaAllocator) -> bool {
        let Some(transport) = VirtioPciTransport::from_pci(ecam, dev.addr) else {
            return false;
        };
        if transport.negotiate_features(0).is_none() {
            return false;
        }
        let Some(queue) = transport.setup_queue(0, 8, dma) else {
            return false;
        };
        let Ok(buf) = dma.alloc_zeroed(64, 64) else {
            return false;
        };
        transport.set_driver_ok();

        while LOCK.swap(true, Ordering::Acquire) {
            core::hint::spin_loop();
        }
        unsafe {
            DEVICE = Some(State { queue, buf });
        }
        LOCK.store(false, Ordering::Release);
        true
    }

    pub fn fill(dest: &mut [u8]) -> bool {
        while LOCK.swap(true, Ordering::Acquire) {
            core::hint::spin_loop();
        }
        let ok = unsafe {
            let ptr = core::ptr::addr_of_mut!(DEVICE);
            if let Some(ref mut st) = *ptr {
                let mut offset = 0usize;
                let mut success = true;
                while offset < dest.len() {
                    let chunk = (dest.len() - offset).min(st.buf.len);
                    st.queue.push_desc(0, st.buf.phys, chunk as u32, true);
                    st.queue.notify();
                    let mut got = None;
                    for _ in 0..10_000_000u32 {
                        if let Some((_id, len)) = st.queue.poll_used() {
                            got = Some(len as usize);
                            break;
                        }
                        core::hint::spin_loop();
                    }
                    let Some(n) = got else {
                        success = false;
                        break;
                    };
                    if n == 0 {
                        success = false;
                        break;
                    }
                    let copy_n = n.min(chunk);
                    dest[offset..offset + copy_n].copy_from_slice(&st.buf.as_slice()[..copy_n]);
                    offset += copy_n;
                }
                success
            } else {
                false
            }
        };
        LOCK.store(false, Ordering::Release);
        ok
    }
}

/// Active entropy source backing [`next_u64`] and [`fill_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RngSource {
    TscFallback = 0,
    Rdseed = 1,
    Rdrand = 2,
    VirtioRng = 3,
}

impl RngSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::TscFallback => "tsc-fallback",
            Self::Rdseed => "rdseed",
            Self::Rdrand => "rdrand",
            Self::VirtioRng => "virtio-rng",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Rdseed,
            2 => Self::Rdrand,
            3 => Self::VirtioRng,
            _ => Self::TscFallback,
        }
    }
}

/// Summary of the initialized RNG subsystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RngInfo {
    pub source: RngSource,
    pub hardware_backed: bool,
}

/// Probe CPU `RDSEED`/`RDRAND` capability bits and seed fallback mixer.
pub fn init_cpu() -> RngInfo {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{__cpuid, __cpuid_count};
        let leaf0 = __cpuid(0);
        let leaf1 = __cpuid(1);
        let has_rdrand = (leaf1.ecx & (1 << 30)) != 0;
        let has_rdseed = if leaf0.eax >= 7 {
            (__cpuid_count(7, 0).ebx & (1 << 18)) != 0
        } else {
            false
        };
        HAS_RDRAND.store(has_rdrand, Ordering::Release);
        HAS_RDSEED.store(has_rdseed, Ordering::Release);

        let src = if has_rdseed {
            RngSource::Rdseed
        } else if has_rdrand {
            RngSource::Rdrand
        } else {
            RngSource::TscFallback
        };
        SOURCE_TAG.store(src as u8, Ordering::Release);

        let tsc = read_tsc();
        FALLBACK_STATE.store(tsc ^ 0xA076_1D64_78BD_642F, Ordering::Release);
    }

    info()
}

/// Attach a discovered `virtio-rng-pci` device as hardware entropy source.
///
/// Upgrades the active source to [`RngSource::VirtioRng`] when CPU `RDSEED`/`RDRAND`
/// is unavailable (and keeps `virtio-rng` available as secondary hardware entropy).
#[cfg(all(feature = "pci", feature = "dma"))]
pub fn attach_virtio_rng(
    ecam: &chaos_pci::Ecam,
    dev: chaos_pci::PciDevice,
    dma: &mut chaos_dma::DmaAllocator,
) -> bool {
    if !virtio_rng::attach(ecam, dev, dma) {
        return false;
    }
    if SOURCE_TAG.load(Ordering::Acquire) == RngSource::TscFallback as u8 {
        SOURCE_TAG.store(RngSource::VirtioRng as u8, Ordering::Release);
    }
    true
}

pub fn info() -> RngInfo {
    let source = RngSource::from_u8(SOURCE_TAG.load(Ordering::Acquire));
    RngInfo {
        source,
        hardware_backed: source != RngSource::TscFallback,
    }
}

pub fn is_hardware_backed() -> bool {
    info().hardware_backed
}

/// Generate a 64-bit random value from the strongest available entropy source.
pub fn next_u64() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if HAS_RDSEED.load(Ordering::Relaxed)
            && let Some(v) = try_rdseed64()
        {
            return v;
        }
        if HAS_RDRAND.load(Ordering::Relaxed)
            && let Some(v) = try_rdrand64()
        {
            return v;
        }
    }

    #[cfg(all(feature = "pci", feature = "dma"))]
    {
        let mut buf = [0u8; 8];
        if virtio_rng::fill(&mut buf) {
            return u64::from_le_bytes(buf);
        }
    }

    splitmix64_next()
}

/// Fill `dest` with random bytes.
pub fn fill_bytes(dest: &mut [u8]) {
    #[cfg(all(feature = "pci", feature = "dma"))]
    if SOURCE_TAG.load(Ordering::Relaxed) == RngSource::VirtioRng as u8 && virtio_rng::fill(dest) {
        return;
    }

    let mut chunks = dest.chunks_exact_mut(8);
    for chunk in &mut chunks {
        chunk.copy_from_slice(&next_u64().to_le_bytes());
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        let bytes = next_u64().to_le_bytes();
        rem.copy_from_slice(&bytes[..rem.len()]);
    }
}

/// Generate a 256-bit seed suitable for keyed hash tables (`HashMap`) or CSPRNG seeding.
pub fn seed_32() -> [u8; 32] {
    let mut out = [0u8; 32];
    fill_bytes(&mut out);
    out
}

#[cfg(target_arch = "x86_64")]
fn try_rdseed64() -> Option<u64> {
    for _ in 0..16 {
        let val: u64;
        let ok: u8;
        unsafe {
            core::arch::asm!(
                "rdseed {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack),
            );
        }
        if ok != 0 {
            return Some(val);
        }
        core::hint::spin_loop();
    }
    None
}

#[cfg(target_arch = "x86_64")]
fn try_rdrand64() -> Option<u64> {
    for _ in 0..10 {
        let val: u64;
        let ok: u8;
        unsafe {
            core::arch::asm!(
                "rdrand {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack),
            );
        }
        if ok != 0 {
            return Some(val);
        }
        core::hint::spin_loop();
    }
    None
}

#[cfg(target_arch = "x86_64")]
fn read_tsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        core::arch::asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
    }
    ((hi as u64) << 32) | (lo as u64)
}

fn splitmix64_next() -> u64 {
    let prev = FALLBACK_STATE.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    let mut z = prev.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_generates_non_constant_entropy() {
        let _ = init_cpu();
        let a = next_u64();
        let b = next_u64();
        assert_ne!(a, b);
        let s1 = seed_32();
        let s2 = seed_32();
        assert_ne!(s1, s2);
    }
}
