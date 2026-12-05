//! Opt-in Ring-0 heap allocator (`feature = "alloc"`).
//!
//! Provides a `#[global_allocator]` backed by `linked_list_allocator::LockedHeap`
//! over conventional RAM harvested at boot, enabling `alloc` collections
//! (`Vec`, `String`, `BTreeMap`, `HashMap`, and `smoltcp` buffers).

#[cfg(any(target_os = "uefi", target_os = "none"))]
use core::sync::atomic::{AtomicBool, Ordering};

pub use linked_list_allocator::LockedHeap;

/// Minimum safe heap size (one 4 KiB page) accepted by [`init`].
#[cfg(any(target_os = "uefi", target_os = "none"))]
const MIN_HEAP_SIZE: usize = 4096;

#[cfg(any(target_os = "uefi", target_os = "none"))]
#[global_allocator]
static GLOBAL_ALLOC: LockedHeap = LockedHeap::empty();

#[cfg(any(target_os = "uefi", target_os = "none"))]
static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Summary of the initialized Ring-0 heap span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapInfo {
    pub base: u64,
    pub size: usize,
}

/// Initialize the global Ring-0 heap over identity-mapped conventional RAM `[base, base + size)`.
///
/// One-shot guarded: returns `HeapInfo { base: 0, size: 0 }` if already initialized,
/// if `base == 0`, if `size < 4096`, or on non-bare-metal host targets.
///
/// # Safety
/// Must be called once at boot with `[base, base + size)` pointing to valid,
/// writable, non-overlapping identity-mapped RAM.
pub unsafe fn init(base: u64, size: usize) -> HeapInfo {
    #[cfg(any(target_os = "uefi", target_os = "none"))]
    {
        if base == 0 || size < MIN_HEAP_SIZE {
            return HeapInfo { base: 0, size: 0 };
        }
        if INITIALIZED
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return HeapInfo { base: 0, size: 0 };
        }
        unsafe {
            GLOBAL_ALLOC.lock().init(base as *mut u8, size);
        }
        HeapInfo { base, size }
    }
    #[cfg(not(any(target_os = "uefi", target_os = "none")))]
    {
        let _ = (base, size);
        HeapInfo { base: 0, size: 0 }
    }
}

/// Return `(used_bytes, free_bytes)` on bare-metal targets, or `None` on host test targets.
pub fn stats() -> Option<(usize, usize)> {
    #[cfg(any(target_os = "uefi", target_os = "none"))]
    {
        if !INITIALIZED.load(Ordering::Acquire) {
            return Some((0, 0));
        }
        let guard = GLOBAL_ALLOC.lock();
        Some((guard.used(), guard.free()))
    }
    #[cfg(not(any(target_os = "uefi", target_os = "none")))]
    {
        None
    }
}
