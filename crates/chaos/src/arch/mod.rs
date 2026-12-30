//! Architecture-specific Ring-0 / EL1 low-level primitives shared across `chaOS`.

#![allow(dead_code)]

#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "x86_64")]
pub use x86_64::*;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
#[cfg(target_arch = "aarch64")]
pub use aarch64::*;

/// Read the serialized 64-bit hardware cycle/timer counter.
///
/// - `x86_64`: `LFENCE; RDTSC`
/// - `aarch64`: `ISB; MRS CNTVCT_EL0`
#[inline]
pub fn rdtsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        x86_64::rdtsc_impl()
    }
    #[cfg(target_arch = "aarch64")]
    {
        aarch64::rdtsc_impl()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}
