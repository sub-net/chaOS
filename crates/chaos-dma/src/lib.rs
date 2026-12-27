#![no_std]

//! Physical DMA bump allocator and Radix-3 page-table builder for `chaOS`.
//!
//! Operates on identity-mapped conventional physical RAM handed off from the
//! UEFI memory map after `ExitBootServices()`.

#[cfg(target_arch = "x86_64")]
use core::arch::{asm, naked_asm};
#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicU8, Ordering};

/// Standard 4 KiB GPU / GSP page size.
pub const PAGE_SIZE: usize = 4096;
/// 128 KiB alignment required for GSP WPR2 regions.
pub const WPR_ALIGN: usize = 128 * 1024;
/// Number of 64-bit physical addresses per 4 KiB Radix-3 table page.
const ENTRIES_PER_PAGE: usize = PAGE_SIZE / 8;
/// Maximum number of 4 KiB pages representable by a 3-level Radix-3 tree.
const MAX_RADIX3_PAGES: usize = ENTRIES_PER_PAGE * ENTRIES_PER_PAGE * ENTRIES_PER_PAGE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaError {
    InvalidAlign,
    OutOfMemory,
    TooLargeForRadix3,
}

/// Contiguous identity-mapped physical DMA allocation.
///
/// Intentionally not `Clone`/`Copy` so safe callers cannot create aliasing
/// `&mut [u8]` references to the same physical allocation.
#[derive(Debug)]
pub struct DmaBuf {
    phys: u64,
    ptr: *mut u8,
    len: usize,
}

impl DmaBuf {
    #[inline]
    pub const fn phys(&self) -> u64 {
        self.phys
    }

    #[inline]
    pub const fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the allocation as a shared byte slice.
    ///
    /// Callers must ensure no DMA device is concurrently mutating this buffer.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Borrow the allocation as a mutable byte slice.
    ///
    /// Callers must ensure no DMA device is concurrently accessing this buffer.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Interpret the start of this DMA buffer as a mutable `&mut T`.
    ///
    /// Returns `None` if `self.len < size_of::<T>()` or the base pointer is not
    /// aligned for `T`.
    ///
    /// # Safety
    /// Caller must ensure the current bytes of this buffer form a valid bit
    /// pattern for `T` and no DMA engine is concurrently accessing the memory.
    #[inline]
    pub unsafe fn as_mut<T>(&mut self) -> Option<&mut T> {
        if self.len < core::mem::size_of::<T>() {
            return None;
        }
        if !(self.ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
            return None;
        }
        Some(unsafe { &mut *(self.ptr as *mut T) })
    }
}

#[cfg(target_arch = "x86_64")]
const SIMD_UNINIT: u8 = 0;
#[cfg(target_arch = "x86_64")]
const SIMD_SCALAR: u8 = 1;
#[cfg(target_arch = "x86_64")]
const SIMD_AVX2: u8 = 2;
#[cfg(target_arch = "x86_64")]
const SIMD_AVX512: u8 = 3;

#[cfg(target_arch = "x86_64")]
static SIMD_LEVEL: AtomicU8 = AtomicU8::new(SIMD_UNINIT);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedRamp([u64; 8]);

#[cfg(target_arch = "x86_64")]
static PAGE_RAMP: AlignedRamp = AlignedRamp([
    0,
    PAGE_SIZE as u64,
    2 * PAGE_SIZE as u64,
    3 * PAGE_SIZE as u64,
    4 * PAGE_SIZE as u64,
    5 * PAGE_SIZE as u64,
    6 * PAGE_SIZE as u64,
    7 * PAGE_SIZE as u64,
]);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn cpuid(leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
    let eax: u32;
    let ebx_64: u64;
    let ecx: u32;
    let edx: u32;
    unsafe {
        asm!(
            "mov rsi, rbx",
            "cpuid",
            "xchg rsi, rbx",
            inout("eax") leaf => eax,
            inout("ecx") subleaf => ecx,
            lateout("edx") edx,
            out("rsi") ebx_64,
            options(nomem, nostack, preserves_flags),
        );
    }
    (eax, ebx_64 as u32, ecx, edx)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn xgetbv0() -> u32 {
    let eax: u32;
    unsafe {
        asm!(
            "xgetbv",
            in("ecx") 0u32,
            lateout("eax") eax,
            lateout("edx") _,
            options(nomem, nostack, preserves_flags),
        );
    }
    eax
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn detect_simd_level() -> u8 {
    let mut level = SIMD_SCALAR;
    let (max_leaf, _, _, _) = unsafe { cpuid(0, 0) };
    if max_leaf >= 7 {
        let (_, _, ecx1, _) = unsafe { cpuid(1, 0) };
        let osxsave_avx = (ecx1 & ((1 << 27) | (1 << 28))) == ((1 << 27) | (1 << 28));
        if osxsave_avx {
            let xcr0 = unsafe { xgetbv0() };
            let os_avx = (xcr0 & 0x6) == 0x6;
            let os_avx512 = (xcr0 & 0xE6) == 0xE6;
            let (_, ebx7, _, _) = unsafe { cpuid(7, 0) };
            let has_avx2 = (ebx7 & (1 << 5)) != 0;
            let has_avx512f = (ebx7 & (1 << 16)) != 0;
            let has_avx512vl = (ebx7 & (1 << 31)) != 0;
            if os_avx512 && has_avx512f && has_avx512vl {
                level = SIMD_AVX512;
            } else if os_avx && has_avx2 {
                level = SIMD_AVX2;
            }
        }
    }
    SIMD_LEVEL.store(level, Ordering::Relaxed);
    level
}

/// EVEX AVX-512F+VL zeroing using only high registers `zmm16` (no legacy SSE alias,
/// so no `vzeroupper` transition penalty) with branchless overlapping 256B tail.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn zero_bytes_avx512(_ptr: *mut u8, _len: usize) {
    naked_asm!(
        "vpxord zmm16, zmm16, zmm16",
        "cmp rsi, 64",
        "jb 2f",
        "cmp rsi, 256",
        "jbe 3f",
        // len > 256: write first 64B, align to 64B, loop 256B, branchless 256B overlapping tail
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "lea rcx, [rdi + rsi]",
        "lea rdx, [rdi + 64]",
        "and rdx, -64",
        "lea rax, [rcx - 256]",
        "cmp rdx, rax",
        "jae 5f",
        ".p2align 4",
        "4:",
        "vmovdqa64 zmmword ptr [rdx], zmm16",
        "vmovdqa64 zmmword ptr [rdx + 64], zmm16",
        "vmovdqa64 zmmword ptr [rdx + 128], zmm16",
        "vmovdqa64 zmmword ptr [rdx + 192], zmm16",
        "add rdx, 256",
        "cmp rdx, rax",
        "jb 4b",
        "5:",
        "vmovdqu64 zmmword ptr [rcx - 256], zmm16",
        "vmovdqu64 zmmword ptr [rcx - 192], zmm16",
        "vmovdqu64 zmmword ptr [rcx - 128], zmm16",
        "vmovdqu64 zmmword ptr [rcx - 64], zmm16",
        "ret",
        // 64 <= len <= 256
        "3:",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rsi - 64], zmm16",
        "cmp rsi, 128",
        "jbe 8f",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rsi - 128], zmm16",
        "8:",
        "ret",
        // 1 <= len < 64
        "2:",
        "cmp rsi, 32",
        "jb 9f",
        "vmovdqu64 ymmword ptr [rdi], ymm16",
        "vmovdqu64 ymmword ptr [rdi + rsi - 32], ymm16",
        "ret",
        "9:",
        "cmp rsi, 16",
        "jb 10f",
        "vmovdqu64 xmmword ptr [rdi], xmm16",
        "vmovdqu64 xmmword ptr [rdi + rsi - 16], xmm16",
        "ret",
        "10:",
        "xor eax, eax",
        "cmp rsi, 8",
        "jb 11f",
        "mov qword ptr [rdi], rax",
        "mov qword ptr [rdi + rsi - 8], rax",
        "ret",
        "11:",
        "cmp rsi, 4",
        "jb 12f",
        "mov dword ptr [rdi], eax",
        "mov dword ptr [rdi + rsi - 4], eax",
        "ret",
        "12:",
        "mov byte ptr [rdi], al",
        "mov rcx, rsi",
        "shr rcx, 1",
        "mov byte ptr [rdi + rcx], al",
        "mov byte ptr [rdi + rsi - 1], al",
        "ret",
    );
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn zero_bytes_avx2(_ptr: *mut u8, _len: usize) {
    naked_asm!(
        "cmp rsi, 16",
        "jb 10f",
        "vpxor xmm0, xmm0, xmm0",
        "cmp rsi, 32",
        "jb 9f",
        "cmp rsi, 128",
        "jbe 3f",
        // len > 128
        "vmovdqu ymmword ptr [rdi], ymm0",
        "lea rcx, [rdi + rsi]",
        "lea rdx, [rdi + 32]",
        "and rdx, -32",
        "lea rax, [rcx - 128]",
        "cmp rdx, rax",
        "jae 5f",
        ".p2align 4",
        "4:",
        "vmovdqa ymmword ptr [rdx], ymm0",
        "vmovdqa ymmword ptr [rdx + 32], ymm0",
        "vmovdqa ymmword ptr [rdx + 64], ymm0",
        "vmovdqa ymmword ptr [rdx + 96], ymm0",
        "add rdx, 128",
        "cmp rdx, rax",
        "jb 4b",
        "5:",
        "vmovdqu ymmword ptr [rcx - 128], ymm0",
        "vmovdqu ymmword ptr [rcx - 96], ymm0",
        "vmovdqu ymmword ptr [rcx - 64], ymm0",
        "vmovdqu ymmword ptr [rcx - 32], ymm0",
        "vzeroupper",
        "ret",
        // 32 <= len <= 128
        "3:",
        "vmovdqu ymmword ptr [rdi], ymm0",
        "vmovdqu ymmword ptr [rdi + rsi - 32], ymm0",
        "cmp rsi, 64",
        "jbe 8f",
        "vmovdqu ymmword ptr [rdi + 32], ymm0",
        "vmovdqu ymmword ptr [rdi + rsi - 64], ymm0",
        "8:",
        "vzeroupper",
        "ret",
        "9:",
        "vmovdqu xmmword ptr [rdi], xmm0",
        "vmovdqu xmmword ptr [rdi + rsi - 16], xmm0",
        "vzeroupper",
        "ret",
        "10:",
        "xor eax, eax",
        "cmp rsi, 8",
        "jb 11f",
        "mov qword ptr [rdi], rax",
        "mov qword ptr [rdi + rsi - 8], rax",
        "ret",
        "11:",
        "cmp rsi, 4",
        "jb 12f",
        "mov dword ptr [rdi], eax",
        "mov dword ptr [rdi + rsi - 4], eax",
        "ret",
        "12:",
        "mov byte ptr [rdi], al",
        "mov rcx, rsi",
        "shr rcx, 1",
        "mov byte ptr [rdi + rcx], al",
        "mov byte ptr [rdi + rsi - 1], al",
        "ret",
    );
}

/// EVEX AVX-512F+VL non-overlapping copy using only high registers `zmm16..zmm19`
/// (no `vzeroupper`) with branchless overlapping 256B tail.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn copy_bytes_avx512(_dst: *mut u8, _src: *const u8, _len: usize) {
    naked_asm!(
        "cmp rdx, 64",
        "jb 2f",
        "cmp rdx, 256",
        "jbe 3f",
        // len > 256: copy first 64B, align dst to 64B, loop 256B, branchless 256B overlapping tail
        "vmovdqu64 zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "lea rcx, [rdi + rdx]",
        "lea r9, [rsi + rdx]",
        "lea r8, [rdi + 64]",
        "and r8, -64",
        "mov r10, r8",
        "sub r10, rdi",
        "lea r11, [rsi + r10]",
        "lea rax, [rcx - 256]",
        "cmp r8, rax",
        "jae 5f",
        ".p2align 4",
        "4:",
        "vmovdqu64 zmm16, zmmword ptr [r11]",
        "vmovdqu64 zmm17, zmmword ptr [r11 + 64]",
        "vmovdqu64 zmm18, zmmword ptr [r11 + 128]",
        "vmovdqu64 zmm19, zmmword ptr [r11 + 192]",
        "vmovdqa64 zmmword ptr [r8], zmm16",
        "vmovdqa64 zmmword ptr [r8 + 64], zmm17",
        "vmovdqa64 zmmword ptr [r8 + 128], zmm18",
        "vmovdqa64 zmmword ptr [r8 + 192], zmm19",
        "add r8, 256",
        "add r11, 256",
        "cmp r8, rax",
        "jb 4b",
        "5:",
        "vmovdqu64 zmm16, zmmword ptr [r9 - 256]",
        "vmovdqu64 zmm17, zmmword ptr [r9 - 192]",
        "vmovdqu64 zmm18, zmmword ptr [r9 - 128]",
        "vmovdqu64 zmm19, zmmword ptr [r9 - 64]",
        "vmovdqu64 zmmword ptr [rcx - 256], zmm16",
        "vmovdqu64 zmmword ptr [rcx - 192], zmm17",
        "vmovdqu64 zmmword ptr [rcx - 128], zmm18",
        "vmovdqu64 zmmword ptr [rcx - 64], zmm19",
        "ret",
        // 64 <= len <= 256
        "3:",
        "vmovdqu64 zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmm17, zmmword ptr [rsi + rdx - 64]",
        "cmp rdx, 128",
        "jbe 8f",
        "vmovdqu64 zmm18, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm19, zmmword ptr [rsi + rdx - 128]",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm18",
        "vmovdqu64 zmmword ptr [rdi + rdx - 128], zmm19",
        "8:",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm17",
        "ret",
        // 1 <= len < 64
        "2:",
        "cmp rdx, 32",
        "jb 9f",
        "vmovdqu64 ymm16, ymmword ptr [rsi]",
        "vmovdqu64 ymm17, ymmword ptr [rsi + rdx - 32]",
        "vmovdqu64 ymmword ptr [rdi], ymm16",
        "vmovdqu64 ymmword ptr [rdi + rdx - 32], ymm17",
        "ret",
        "9:",
        "cmp rdx, 16",
        "jb 10f",
        "vmovdqu64 xmm16, xmmword ptr [rsi]",
        "vmovdqu64 xmm17, xmmword ptr [rsi + rdx - 16]",
        "vmovdqu64 xmmword ptr [rdi], xmm16",
        "vmovdqu64 xmmword ptr [rdi + rdx - 16], xmm17",
        "ret",
        "10:",
        "cmp rdx, 8",
        "jb 11f",
        "mov rax, qword ptr [rsi]",
        "mov rcx, qword ptr [rsi + rdx - 8]",
        "mov qword ptr [rdi], rax",
        "mov qword ptr [rdi + rdx - 8], rcx",
        "ret",
        "11:",
        "cmp rdx, 4",
        "jb 12f",
        "mov eax, dword ptr [rsi]",
        "mov ecx, dword ptr [rsi + rdx - 4]",
        "mov dword ptr [rdi], eax",
        "mov dword ptr [rdi + rdx - 4], ecx",
        "ret",
        "12:",
        "mov rcx, rdx",
        "shr rcx, 1",
        "mov al, byte ptr [rsi]",
        "mov r8b, byte ptr [rsi + rcx]",
        "mov r9b, byte ptr [rsi + rdx - 1]",
        "mov byte ptr [rdi], al",
        "mov byte ptr [rdi + rcx], r8b",
        "mov byte ptr [rdi + rdx - 1], r9b",
        "ret",
    );
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn copy_bytes_avx2(_dst: *mut u8, _src: *const u8, _len: usize) {
    naked_asm!(
        "cmp rdx, 16",
        "jb 10f",
        "cmp rdx, 32",
        "jb 9f",
        "cmp rdx, 128",
        "jbe 3f",
        // len > 128
        "vmovdqu ymm0, ymmword ptr [rsi]",
        "vmovdqu ymmword ptr [rdi], ymm0",
        "lea rcx, [rdi + rdx]",
        "lea r9, [rsi + rdx]",
        "lea r8, [rdi + 32]",
        "and r8, -32",
        "mov r10, r8",
        "sub r10, rdi",
        "lea r11, [rsi + r10]",
        "lea rax, [rcx - 128]",
        "cmp r8, rax",
        "jae 5f",
        ".p2align 4",
        "4:",
        "vmovdqu ymm0, ymmword ptr [r11]",
        "vmovdqu ymm1, ymmword ptr [r11 + 32]",
        "vmovdqu ymm2, ymmword ptr [r11 + 64]",
        "vmovdqu ymm3, ymmword ptr [r11 + 96]",
        "vmovdqa ymmword ptr [r8], ymm0",
        "vmovdqa ymmword ptr [r8 + 32], ymm1",
        "vmovdqa ymmword ptr [r8 + 64], ymm2",
        "vmovdqa ymmword ptr [r8 + 96], ymm3",
        "add r8, 128",
        "add r11, 128",
        "cmp r8, rax",
        "jb 4b",
        "5:",
        "vmovdqu ymm0, ymmword ptr [r9 - 128]",
        "vmovdqu ymm1, ymmword ptr [r9 - 96]",
        "vmovdqu ymm2, ymmword ptr [r9 - 64]",
        "vmovdqu ymm3, ymmword ptr [r9 - 32]",
        "vmovdqu ymmword ptr [rcx - 128], ymm0",
        "vmovdqu ymmword ptr [rcx - 96], ymm1",
        "vmovdqu ymmword ptr [rcx - 64], ymm2",
        "vmovdqu ymmword ptr [rcx - 32], ymm3",
        "vzeroupper",
        "ret",
        // 32 <= len <= 128
        "3:",
        "vmovdqu ymm0, ymmword ptr [rsi]",
        "vmovdqu ymm1, ymmword ptr [rsi + rdx - 32]",
        "cmp rdx, 64",
        "jbe 8f",
        "vmovdqu ymm2, ymmword ptr [rsi + 32]",
        "vmovdqu ymm3, ymmword ptr [rsi + rdx - 64]",
        "vmovdqu ymmword ptr [rdi + 32], ymm2",
        "vmovdqu ymmword ptr [rdi + rdx - 64], ymm3",
        "8:",
        "vmovdqu ymmword ptr [rdi], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 32], ymm1",
        "vzeroupper",
        "ret",
        "9:",
        "vmovdqu xmm0, xmmword ptr [rsi]",
        "vmovdqu xmm1, xmmword ptr [rsi + rdx - 16]",
        "vmovdqu xmmword ptr [rdi], xmm0",
        "vmovdqu xmmword ptr [rdi + rdx - 16], xmm1",
        "vzeroupper",
        "ret",
        "10:",
        "cmp rdx, 8",
        "jb 11f",
        "mov rax, qword ptr [rsi]",
        "mov rcx, qword ptr [rsi + rdx - 8]",
        "mov qword ptr [rdi], rax",
        "mov qword ptr [rdi + rdx - 8], rcx",
        "ret",
        "11:",
        "cmp rdx, 4",
        "jb 12f",
        "mov eax, dword ptr [rsi]",
        "mov ecx, dword ptr [rsi + rdx - 4]",
        "mov dword ptr [rdi], eax",
        "mov dword ptr [rdi + rdx - 4], ecx",
        "ret",
        "12:",
        "mov rcx, rdx",
        "shr rcx, 1",
        "mov al, byte ptr [rsi]",
        "mov r8b, byte ptr [rsi + rcx]",
        "mov r9b, byte ptr [rsi + rdx - 1]",
        "mov byte ptr [rdi], al",
        "mov byte ptr [rdi + rcx], r8b",
        "mov byte ptr [rdi + rdx - 1], r9b",
        "ret",
    );
}

/// EVEX AVX-512F+VL fused Radix-3 builder using high registers `zmm16..zmm27` (no `vzeroupper`).
/// Every byte of root, L1, and L2 is written once with 64-byte aligned `vmovdqa64` stores.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn fill_radix3_avx512(
    _root_ptr: *mut u8,
    _l1_count: usize,
    _l2_count: usize,
    _page_count: usize,
    _data_phys: u64,
    _ramp_ptr: *const u64,
) {
    naked_asm!(
        "vpxord zmm24, zmm24, zmm24",
        // Fast path: l2_count == 1 (implies l1_count == 1, 1 <= page_count <= 512)
        "cmp rdx, 1",
        "jne 20f",
        // Root page [rdi .. rdi + 4096]: root[0] = rdi + 4096, root[1..512] = 0
        "lea rax, [rdi + 4096]",
        "vmovq xmm16, rax",
        "vmovdqa64 zmmword ptr [rdi], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 64], zmm24",
        "vmovdqa64 zmmword ptr [rdi + 128], zmm24",
        "vmovdqa64 zmmword ptr [rdi + 192], zmm24",
        "lea r10, [rdi + 256]",
        "mov r11, rax",
        ".p2align 4",
        "10:",
        "vmovdqa64 zmmword ptr [r10], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 128], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 192], zmm24",
        "add r10, 256",
        "cmp r10, r11",
        "jb 10b",
        // L1 page [rdi + 4096 .. rdi + 8192]: l1[0] = rdi + 8192, l1[1..512] = 0
        "lea rax, [r10 + 4096]",
        "vmovq xmm16, rax",
        "vmovdqa64 zmmword ptr [r10], zmm16",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 128], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 192], zmm24",
        "add r10, 256",
        "mov r11, rax",
        ".p2align 4",
        "11:",
        "vmovdqa64 zmmword ptr [r10], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 128], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 192], zmm24",
        "add r10, 256",
        "cmp r10, r11",
        "jb 11b",
        // L2 page [rdi + 8192 .. rdi + 12288]
        "vpbroadcastq zmm16, r8",
        "vpaddq zmm16, zmm16, zmmword ptr [r9]",
        "cmp rcx, 8",
        "ja 15f",
        // Ultra-fast sparse sub-path: 1 <= page_count <= 8 (single masked cache line + fixed zero loop)
        "mov eax, 1",
        "shl eax, cl",
        "dec eax",
        "kmovw k1, eax",
        "vmovdqa64 zmm16 {{k1}}{{z}}, zmm16",
        "vmovdqa64 zmmword ptr [r10], zmm16",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 128], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 192], zmm24",
        "lea r11, [r10 + 4096]",
        "add r10, 256",
        ".p2align 4",
        "12:",
        "vmovdqa64 zmmword ptr [r10], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 128], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 192], zmm24",
        "add r10, 256",
        "cmp r10, r11",
        "jb 12b",
        "ret",
        // 9 <= page_count <= 512 inside l2_count == 1
        "15:",
        "lea r11, [r10 + 4096]",
        "mov eax, 32768",
        "vpbroadcastq zmm25, rax",
        "mov eax, 131072",
        "vpbroadcastq zmm26, rax",
        "jmp 905f",
        // General path: l2_count > 1
        "20:",
        "vmovdqa64 zmm27, zmmword ptr [r9]",
        "mov eax, 32768",
        "vpbroadcastq zmm25, rax",
        "mov eax, 131072",
        "vpbroadcastq zmm26, rax",
        "mov r9, rcx",
        // Level 0 (root): fast-path l1_count == 1 (all mappings <= 1 GiB)
        "cmp rsi, 1",
        "jne 21f",
        "lea rax, [rdi + 4096]",
        "vmovq xmm16, rax",
        "vmovdqa64 zmmword ptr [rdi], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 64], zmm24",
        "vmovdqa64 zmmword ptr [rdi + 128], zmm24",
        "vmovdqa64 zmmword ptr [rdi + 192], zmm24",
        "lea r10, [rdi + 256]",
        "mov r11, rax",
        ".p2align 4",
        "22:",
        "vmovdqa64 zmmword ptr [r10], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 128], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 192], zmm24",
        "add r10, 256",
        "cmp r10, r11",
        "jb 22b",
        "jmp 23f",
        "21:",
        "mov r10, rdi",
        "lea r11, [rdi + 4096]",
        "mov rax, r11",
        "mov rcx, rsi",
        "call 90f",
        // Level 1 (L1)
        "23:",
        "mov r10, r11",
        "shl rsi, 12",
        "add r11, rsi",
        "mov rax, r11",
        "mov rcx, rdx",
        "call 90f",
        // Level 2 (L2): tail-jump into 90f (returns directly to caller)
        "mov r10, r11",
        "shl rdx, 12",
        "add r11, rdx",
        "mov rax, r8",
        "mov rcx, r9",
        // Internal helper: fill [r10 .. r10 + rcx*8) with rax + i*4096, zero [r10 + rcx*8 .. r11)
        // Preserves: rdi, rsi, rdx, r8, r9, r11, zmm24..zmm27
        // Clobbers: rax, rcx, r10, zmm16..zmm19, k1
        ".p2align 4",
        "90:",
        "vpbroadcastq zmm16, rax",
        "vpaddq zmm16, zmm16, zmm27",
        "905:",
        "cmp rcx, 32",
        "jb 92f",
        "vpaddq zmm17, zmm16, zmm25",
        "vpaddq zmm18, zmm17, zmm25",
        "vpaddq zmm19, zmm18, zmm25",
        ".p2align 4",
        "91:",
        "vmovdqa64 zmmword ptr [r10], zmm16",
        "vpaddq zmm16, zmm16, zmm26",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm17",
        "vpaddq zmm17, zmm17, zmm26",
        "vmovdqa64 zmmword ptr [r10 + 128], zmm18",
        "vpaddq zmm18, zmm18, zmm26",
        "vmovdqa64 zmmword ptr [r10 + 192], zmm19",
        "vpaddq zmm19, zmm19, zmm26",
        "add r10, 256",
        "sub rcx, 32",
        "cmp rcx, 32",
        "jae 91b",
        "92:",
        "cmp rcx, 8",
        "jb 94f",
        ".p2align 4",
        "93:",
        "vmovdqa64 zmmword ptr [r10], zmm16",
        "vpaddq zmm16, zmm16, zmm25",
        "add r10, 64",
        "sub rcx, 8",
        "cmp rcx, 8",
        "jae 93b",
        "94:",
        "test rcx, rcx",
        "jz 95f",
        "mov eax, 1",
        "shl eax, cl",
        "dec eax",
        "kmovw k1, eax",
        "vmovdqa64 zmm16 {{k1}}{{z}}, zmm16",
        "vmovdqa64 zmmword ptr [r10], zmm16",
        "add r10, 64",
        // Tail zero [r10 .. r11) (both 64B aligned, r10 <= r11) with branchless 256B tail
        "95:",
        "mov rax, r11",
        "sub rax, r10",
        "jz 99f",
        "cmp rax, 256",
        "jb 97f",
        "lea rax, [r11 - 256]",
        "cmp r10, rax",
        "jae 965f",
        ".p2align 4",
        "96:",
        "vmovdqa64 zmmword ptr [r10], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 128], zmm24",
        "vmovdqa64 zmmword ptr [r10 + 192], zmm24",
        "add r10, 256",
        "cmp r10, rax",
        "jb 96b",
        "965:",
        "vmovdqa64 zmmword ptr [r11 - 256], zmm24",
        "vmovdqa64 zmmword ptr [r11 - 192], zmm24",
        "vmovdqa64 zmmword ptr [r11 - 128], zmm24",
        "vmovdqa64 zmmword ptr [r11 - 64], zmm24",
        "ret",
        // 64, 128, or 192 bytes remaining (at most 1 branch)
        "97:",
        "vmovdqa64 zmmword ptr [r10], zmm24",
        "vmovdqa64 zmmword ptr [r11 - 64], zmm24",
        "cmp rax, 192",
        "jb 99f",
        "vmovdqa64 zmmword ptr [r10 + 64], zmm24",
        "99:",
        "ret",
    );
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "sysv64" fn fill_radix3_avx2(
    _root_ptr: *mut u8,
    _l1_count: usize,
    _l2_count: usize,
    _page_count: usize,
    _data_phys: u64,
    _ramp_ptr: *const u64,
) {
    naked_asm!(
        "vpxor xmm0, xmm0, xmm0",
        "vmovdqa ymm7, ymmword ptr [r9]",
        "mov eax, 16384",
        "vmovq xmm5, rax",
        "vpbroadcastq ymm5, xmm5",
        "mov eax, 65536",
        "vmovq xmm6, rax",
        "vpbroadcastq ymm6, xmm6",
        "mov r9, rcx",
        // Level 0 (root)
        "mov r10, rdi",
        "lea r11, [rdi + 4096]",
        "mov rax, r11",
        "mov rcx, rsi",
        "call 90f",
        // Level 1 (L1)
        "mov r10, r11",
        "shl rsi, 12",
        "add r11, rsi",
        "mov rax, r11",
        "mov rcx, rdx",
        "call 90f",
        // Level 2 (L2)
        "mov r10, r11",
        "shl rdx, 12",
        "add r11, rdx",
        "mov rax, r8",
        "mov rcx, r9",
        "call 90f",
        "vzeroupper",
        "ret",
        ".p2align 4",
        "90:",
        "vmovq xmm1, rax",
        "vpbroadcastq ymm1, xmm1",
        "vpaddq ymm1, ymm1, ymm7",
        "cmp rcx, 16",
        "jb 92f",
        "vpaddq ymm2, ymm1, ymm5",
        "vpaddq ymm3, ymm2, ymm5",
        "vpaddq ymm4, ymm3, ymm5",
        ".p2align 4",
        "91:",
        "vmovdqa ymmword ptr [r10], ymm1",
        "vmovdqa ymmword ptr [r10 + 32], ymm2",
        "vmovdqa ymmword ptr [r10 + 64], ymm3",
        "vmovdqa ymmword ptr [r10 + 96], ymm4",
        "vpaddq ymm1, ymm1, ymm6",
        "vpaddq ymm2, ymm2, ymm6",
        "vpaddq ymm3, ymm3, ymm6",
        "vpaddq ymm4, ymm4, ymm6",
        "add r10, 128",
        "sub rcx, 16",
        "cmp rcx, 16",
        "jae 91b",
        "92:",
        "cmp rcx, 4",
        "jb 94f",
        ".p2align 4",
        "93:",
        "vmovdqa ymmword ptr [r10], ymm1",
        "vpaddq ymm1, ymm1, ymm5",
        "add r10, 32",
        "sub rcx, 4",
        "cmp rcx, 4",
        "jae 93b",
        "94:",
        "test rcx, rcx",
        "jz 95f",
        "vmovdqa ymmword ptr [r10], ymm0",
        "vmovq rax, xmm1",
        "mov qword ptr [r10], rax",
        "cmp rcx, 1",
        "je 941f",
        "add rax, 4096",
        "mov qword ptr [r10 + 8], rax",
        "cmp rcx, 2",
        "je 941f",
        "add rax, 4096",
        "mov qword ptr [r10 + 16], rax",
        "941:",
        "add r10, 32",
        "95:",
        "mov rax, r11",
        "sub rax, r10",
        "cmp rax, 128",
        "jb 97f",
        "lea rax, [r11 - 128]",
        ".p2align 4",
        "96:",
        "vmovdqa ymmword ptr [r10], ymm0",
        "vmovdqa ymmword ptr [r10 + 32], ymm0",
        "vmovdqa ymmword ptr [r10 + 64], ymm0",
        "vmovdqa ymmword ptr [r10 + 96], ymm0",
        "add r10, 128",
        "cmp r10, rax",
        "jbe 96b",
        "97:",
        "cmp r10, r11",
        "jae 99f",
        ".p2align 4",
        "98:",
        "vmovdqa ymmword ptr [r10], ymm0",
        "add r10, 32",
        "cmp r10, r11",
        "jb 98b",
        "99:",
        "ret",
    );
}

#[inline]
unsafe fn fill_radix3_level_scalar(
    ptr: *mut u64,
    base_phys: u64,
    fill_count: usize,
    total_entries: usize,
) {
    let mut addr = base_phys;
    for i in 0..fill_count {
        unsafe {
            *ptr.add(i) = addr;
        }
        addr += PAGE_SIZE as u64;
    }
    let tail = total_entries - fill_count;
    if tail > 0 {
        unsafe {
            core::ptr::write_bytes(ptr.add(fill_count), 0, tail);
        }
    }
}

#[inline(never)]
unsafe fn fill_radix3_scalar(
    root_ptr: *mut u8,
    l1_count: usize,
    l2_count: usize,
    page_count: usize,
    data_phys: u64,
) {
    let root_phys = root_ptr as u64;
    let l1_phys = root_phys + PAGE_SIZE as u64;
    let l2_phys = l1_phys + (l1_count * PAGE_SIZE) as u64;

    unsafe {
        fill_radix3_level_scalar(root_ptr as *mut u64, l1_phys, l1_count, ENTRIES_PER_PAGE);
        fill_radix3_level_scalar(
            l1_phys as *mut u64,
            l2_phys,
            l2_count,
            l1_count * ENTRIES_PER_PAGE,
        );
        fill_radix3_level_scalar(
            l2_phys as *mut u64,
            data_phys,
            page_count,
            l2_count * ENTRIES_PER_PAGE,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
unsafe fn zero_bytes_fallback(ptr: *mut u8, len: usize) {
    let mut lvl = SIMD_LEVEL.load(Ordering::Relaxed);
    if lvl == SIMD_UNINIT {
        lvl = detect_simd_level();
    }
    match lvl {
        SIMD_AVX512 => unsafe { zero_bytes_avx512(ptr, len) },
        SIMD_AVX2 => unsafe { zero_bytes_avx2(ptr, len) },
        _ => unsafe { core::ptr::write_bytes(ptr, 0, len) },
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
unsafe fn copy_bytes_fallback(dst: *mut u8, src: *const u8, len: usize) {
    let mut lvl = SIMD_LEVEL.load(Ordering::Relaxed);
    if lvl == SIMD_UNINIT {
        lvl = detect_simd_level();
    }
    match lvl {
        SIMD_AVX512 => unsafe { copy_bytes_avx512(dst, src, len) },
        SIMD_AVX2 => unsafe { copy_bytes_avx2(dst, src, len) },
        _ => unsafe { core::ptr::copy_nonoverlapping(src, dst, len) },
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
unsafe fn fill_radix3_fallback(
    root_ptr: *mut u8,
    l1_count: usize,
    l2_count: usize,
    page_count: usize,
    data_phys: u64,
) {
    let mut lvl = SIMD_LEVEL.load(Ordering::Relaxed);
    if lvl == SIMD_UNINIT {
        lvl = detect_simd_level();
    }
    match lvl {
        SIMD_AVX512 => unsafe {
            fill_radix3_avx512(
                root_ptr,
                l1_count,
                l2_count,
                page_count,
                data_phys,
                PAGE_RAMP.0.as_ptr(),
            );
        },
        SIMD_AVX2 => unsafe {
            fill_radix3_avx2(
                root_ptr,
                l1_count,
                l2_count,
                page_count,
                data_phys,
                PAGE_RAMP.0.as_ptr(),
            );
        },
        _ => unsafe {
            fill_radix3_scalar(root_ptr, l1_count, l2_count, page_count, data_phys);
        },
    }
}

#[inline(always)]
unsafe fn fast_zero_bytes(ptr: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if SIMD_LEVEL.load(Ordering::Relaxed) == SIMD_AVX512 {
            unsafe { zero_bytes_avx512(ptr, len) };
        } else {
            unsafe { zero_bytes_fallback(ptr, len) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        core::ptr::write_bytes(ptr, 0, len);
    }
}

#[inline(always)]
unsafe fn fast_copy_bytes(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if SIMD_LEVEL.load(Ordering::Relaxed) == SIMD_AVX512 {
            unsafe { copy_bytes_avx512(dst, src, len) };
        } else {
            unsafe { copy_bytes_fallback(dst, src, len) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, len);
    }
}

/// Simple deterministic physical bump allocator over one contiguous RAM span.
pub struct DmaAllocator {
    base: u64,
    end: u64,
    cursor: u64,
}

impl DmaAllocator {
    /// Create an allocator over identity-mapped physical RAM `[base, base + len)`.
    ///
    /// # Safety
    /// Caller must guarantee `base != 0`, `base + len` does not overflow `u64`,
    /// and `[base, base + len)` is free, writable, identity-mapped RAM owned
    /// exclusively by this allocator.
    #[inline]
    pub const unsafe fn new(base: u64, len: u64) -> Self {
        let end = match base.checked_add(len) {
            Some(end) if base != 0 => end,
            _ => base,
        };
        Self {
            base,
            end,
            cursor: base,
        }
    }

    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.end - self.base
    }

    #[inline]
    pub const fn used_bytes(&self) -> u64 {
        self.cursor - self.base
    }

    #[inline]
    pub const fn remaining_bytes(&self) -> u64 {
        self.end - self.cursor
    }

    #[inline(always)]
    fn alloc_raw(&mut self, len: usize, align: usize) -> Result<DmaBuf, DmaError> {
        if !align.is_power_of_two() {
            return Err(DmaError::InvalidAlign);
        }
        if len > isize::MAX as usize {
            return Err(DmaError::OutOfMemory);
        }
        let mask = (align as u64) - 1;
        let aligned = self.cursor.checked_add(mask).ok_or(DmaError::OutOfMemory)? & !mask;
        if aligned == 0 {
            return Err(DmaError::OutOfMemory);
        }
        let next = aligned
            .checked_add(len as u64)
            .ok_or(DmaError::OutOfMemory)?;
        if next > self.end {
            return Err(DmaError::OutOfMemory);
        }
        self.cursor = next;
        Ok(DmaBuf {
            phys: aligned,
            ptr: aligned as *mut u8,
            len,
        })
    }

    /// Allocate `len` zeroed bytes aligned to `align` (must be power of two).
    #[inline]
    pub fn alloc_zeroed(&mut self, len: usize, align: usize) -> Result<DmaBuf, DmaError> {
        let buf = self.alloc_raw(len, align)?;
        if len > 0 {
            unsafe {
                fast_zero_bytes(buf.ptr, len);
            }
        }
        Ok(buf)
    }

    /// Allocate `src.len()` bytes aligned to `align` and copy `src` into it.
    #[inline]
    pub fn alloc_copy(&mut self, src: &[u8], align: usize) -> Result<DmaBuf, DmaError> {
        let len = src.len();
        let buf = self.alloc_raw(len, align)?;
        if len > 0 {
            unsafe {
                fast_copy_bytes(buf.ptr, src.as_ptr(), len);
            }
        }
        Ok(buf)
    }

    /// Build a 3-level Radix-3 page table describing a contiguous physical range
    /// `[data_phys, data_phys + data_len)` in 4 KiB pages, matching NVIDIA's
    /// `GspFwWprMeta::sysmemAddrOfRadix3Elf` format.
    ///
    /// A `data_len` of `0` maps one 4 KiB page at `data_phys`.
    /// Returns the physical address of the root (level 0) 4 KiB page.
    #[inline]
    pub fn build_radix3(&mut self, data_phys: u64, data_len: usize) -> Result<u64, DmaError> {
        if data_phys == 0 || (data_phys & ((PAGE_SIZE as u64) - 1)) != 0 {
            return Err(DmaError::InvalidAlign);
        }
        const MAX_RADIX3_BYTES: usize = MAX_RADIX3_PAGES * PAGE_SIZE;
        let page_count = if data_len == 0 {
            1
        } else if data_len > MAX_RADIX3_BYTES {
            return Err(DmaError::TooLargeForRadix3);
        } else {
            (data_len + PAGE_SIZE - 1) >> 12
        };
        let span_bytes = (page_count as u64) << 12;
        if data_phys.checked_add(span_bytes).is_none() {
            return Err(DmaError::TooLargeForRadix3);
        }

        let l2_count = (page_count + ENTRIES_PER_PAGE - 1) >> 9;
        let l1_count = (l2_count + ENTRIES_PER_PAGE - 1) >> 9;
        let total_bytes = (1 + l1_count + l2_count) << 12;

        let all_buf = self.alloc_raw(total_bytes, PAGE_SIZE)?;

        #[cfg(target_arch = "x86_64")]
        {
            if SIMD_LEVEL.load(Ordering::Relaxed) == SIMD_AVX512 {
                unsafe {
                    fill_radix3_avx512(
                        all_buf.ptr,
                        l1_count,
                        l2_count,
                        page_count,
                        data_phys,
                        PAGE_RAMP.0.as_ptr(),
                    );
                }
            } else {
                unsafe {
                    fill_radix3_fallback(all_buf.ptr, l1_count, l2_count, page_count, data_phys);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe {
            fill_radix3_scalar(all_buf.ptr, l1_count, l2_count, page_count, data_phys);
        }

        Ok(all_buf.phys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate alloc;
    use alloc::alloc::{Layout, alloc, alloc_zeroed, dealloc};
    use alloc::vec;

    #[test]
    fn allocator_alignment_and_radix3_lookup() {
        let total = 256 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };

        let data = dma.alloc_zeroed(3 * PAGE_SIZE + 17, PAGE_SIZE).unwrap();
        assert_eq!(data.phys % PAGE_SIZE as u64, 0);

        let root_phys = dma.build_radix3(data.phys, data.len).unwrap();
        let root =
            unsafe { core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE) };
        let l1 = unsafe { core::slice::from_raw_parts(root[0] as *const u64, ENTRIES_PER_PAGE) };
        let l2 = unsafe { core::slice::from_raw_parts(l1[0] as *const u64, ENTRIES_PER_PAGE) };

        // 3*4096 + 17 rounds up to 4 pages.
        for i in 0..4u64 {
            assert_eq!(l2[i as usize], data.phys + i * PAGE_SIZE as u64);
        }
        assert_eq!(l2[4], 0);

        // Large alignment overflow must return OutOfMemory instead of wrapping to 0.
        assert_eq!(
            dma.alloc_zeroed(16, 1usize << 63).unwrap_err(),
            DmaError::OutOfMemory
        );

        // Partial OOM in build_radix3 rolls back cursor without leaking prior pages.
        let used_before = dma.used_bytes();
        assert_eq!(
            dma.build_radix3(data.phys, 512 * 1024 * 1024).unwrap_err(),
            DmaError::OutOfMemory
        );
        assert_eq!(dma.used_bytes(), used_before);

        unsafe { dealloc(raw, layout) };
    }

    #[test]
    fn poisoned_zero_copy_and_radix3_edge_sizes() {
        let total = 16 * 1024 * 1024;
        let layout = Layout::from_size_align(total, PAGE_SIZE).unwrap();
        let raw = unsafe { alloc(layout) };
        let arena = unsafe { core::slice::from_raw_parts_mut(raw, total) };

        let sizes = [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255,
            256, 257, 319, 320, 321, 511, 512, 513, 4096, 8192,
        ];
        for &align in &[1usize, 8, 64, 4096] {
            arena.fill(0xA5);
            let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };
            for &sz in &sizes {
                let b = dma.alloc_zeroed(sz, align).unwrap();
                assert_eq!(b.phys() % align as u64, 0);
                assert!(b.as_slice().iter().all(|&x| x == 0), "zero fail sz={sz}");
                let src: alloc::vec::Vec<u8> =
                    (0..sz).map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8).collect();
                let c = dma.alloc_copy(&src, align).unwrap();
                assert_eq!(c.as_slice(), src.as_slice(), "copy fail sz={sz}");
            }
        }

        let page_counts = [
            0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 480, 488, 496, 504,
            511, 512, 513, 1024, 1025, 2049,
        ];
        for &pc in &page_counts {
            arena.fill(0xDE);
            let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };
            let data_phys = 0x1_0000_0000u64;
            let data_len = pc * PAGE_SIZE;
            let exp_pages = pc.max(1);
            let l2_count = exp_pages.div_ceil(ENTRIES_PER_PAGE);
            let l1_count = l2_count.div_ceil(ENTRIES_PER_PAGE);

            let root_phys = dma.build_radix3(data_phys, data_len).unwrap();
            let root =
                unsafe { core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE) };
            let l1_phys = root_phys + PAGE_SIZE as u64;
            let l2_phys = l1_phys + (l1_count * PAGE_SIZE) as u64;

            for (i, &got) in root.iter().enumerate() {
                let want = if i < l1_count {
                    l1_phys + (i * PAGE_SIZE) as u64
                } else {
                    0
                };
                assert_eq!(got, want, "root[{i}] mismatch pc={pc}");
            }
            let l1 = unsafe {
                core::slice::from_raw_parts(l1_phys as *const u64, l1_count * ENTRIES_PER_PAGE)
            };
            for (i, &got) in l1.iter().enumerate() {
                let want = if i < l2_count {
                    l2_phys + (i * PAGE_SIZE) as u64
                } else {
                    0
                };
                assert_eq!(got, want, "l1[{i}] mismatch pc={pc}");
            }
            let l2 = unsafe {
                core::slice::from_raw_parts(l2_phys as *const u64, l2_count * ENTRIES_PER_PAGE)
            };
            for (i, &got) in l2.iter().enumerate() {
                let want = if i < exp_pages {
                    data_phys + (i * PAGE_SIZE) as u64
                } else {
                    0
                };
                assert_eq!(got, want, "l2[{i}] mismatch pc={pc}");
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            let saved = detect_simd_level();
            for &lvl in &[SIMD_SCALAR, SIMD_AVX2] {
                if lvl == SIMD_AVX2 && saved < SIMD_AVX2 {
                    continue;
                }
                SIMD_LEVEL.store(lvl, Ordering::Relaxed);
                arena.fill(0xCC);
                let mut dma = unsafe { DmaAllocator::new(raw as u64, total as u64) };
                for &sz in &[1usize, 3, 7, 15, 16, 31, 32, 63, 64, 129, 257, 4096] {
                    let b = dma.alloc_zeroed(sz, 1).unwrap();
                    assert!(b.as_slice().iter().all(|&x| x == 0));
                    let src = vec![0x77u8; sz];
                    let c = dma.alloc_copy(&src, 1).unwrap();
                    assert_eq!(c.as_slice(), src.as_slice());
                }
                for &pc in &[1usize, 3, 4, 5, 17, 511, 512, 513] {
                    let root_phys = dma.build_radix3(0x2_0000_0000, pc * PAGE_SIZE).unwrap();
                    let root = unsafe {
                        core::slice::from_raw_parts(root_phys as *const u64, ENTRIES_PER_PAGE)
                    };
                    let l2_count = pc.div_ceil(ENTRIES_PER_PAGE);
                    let l1_count = l2_count.div_ceil(ENTRIES_PER_PAGE);
                    let l1_phys = root_phys + PAGE_SIZE as u64;
                    let l2_phys = l1_phys + (l1_count * PAGE_SIZE) as u64;
                    assert_eq!(root[0], l1_phys);
                    assert_eq!(root[l1_count], 0);
                    let l2 = unsafe {
                        core::slice::from_raw_parts(
                            l2_phys as *const u64,
                            l2_count * ENTRIES_PER_PAGE,
                        )
                    };
                    assert_eq!(l2[0], 0x2_0000_0000);
                    assert_eq!(l2[pc - 1], 0x2_0000_0000 + ((pc - 1) * PAGE_SIZE) as u64);
                    if pc < l2_count * ENTRIES_PER_PAGE {
                        assert_eq!(l2[pc], 0);
                    }
                }
            }
            SIMD_LEVEL.store(saved, Ordering::Relaxed);
        }

        unsafe { dealloc(raw, layout) };
    }
}
