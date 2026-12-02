//! Opt-in Ring-0 heap allocator (`feature = "alloc"`).
//!
//! Provides a `#[global_allocator]` backed by `linked_list_allocator::LockedHeap`
//! over conventional UEFI RAM harvested at `ExitBootServices()`, enabling `alloc`
//! collections (`Vec`, `String`, `BTreeMap`, `HashMap`, and `smoltcp` buffers).

pub use linked_list_allocator::LockedHeap;

#[cfg(any(target_os = "uefi", target_os = "none"))]
#[global_allocator]
static GLOBAL_ALLOC: LockedHeap = LockedHeap::empty();

/// Summary of the initialized Ring-0 heap span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapInfo {
    pub base: u64,
    pub size: usize,
}

/// Initialize the global Ring-0 heap over identity-mapped conventional RAM `[base, base + size)`.
///
/// # Safety
/// Must be called once at boot with `[base, base + size)` pointing to valid,
/// writable, non-overlapping identity-mapped RAM.
pub unsafe fn init(base: u64, size: usize) -> HeapInfo {
    #[cfg(any(target_os = "uefi", target_os = "none"))]
    if base != 0 && size > 0 {
        unsafe {
            GLOBAL_ALLOC.lock().init(base as *mut u8, size);
        }
    }
    HeapInfo { base, size }
}

/// Return `(used_bytes, free_bytes)` on bare-metal targets, or `None` on host test targets.
pub fn stats() -> Option<(usize, usize)> {
    #[cfg(any(target_os = "uefi", target_os = "none"))]
    {
        let guard = GLOBAL_ALLOC.lock();
        Some((guard.used(), guard.free()))
    }
    #[cfg(not(any(target_os = "uefi", target_os = "none")))]
    {
        None
    }
}
