//! Direct x86_64 PVH ELF boot protocol (`feature = "pvh"`, target `x86_64-unknown-none`).
//!
//! Skips UEFI/OVMF completely: QEMU / Proxmox VE (`-kernel chaos.elf`) loads the
//! ELF directly at 1 MiB, enters `_pvh_start` in 32-bit protected mode with
//! `EBX = &hvm_start_info`, builds 1 GiB huge-page identity page tables covering
//! 0..512 GiB (with 2 MiB fallback if `pdpe1gb` is absent), transitions to 64-bit
//! Ring 0 with SSE enabled, and invokes `boot::start_pvh`.

/// Xen / QEMU PVH `hvm_start_info` magic (`"xEn3"`).
pub const XEN_HVM_START_MAGIC: u32 = 0x336E_C578;
/// E820 usable RAM memory type.
pub const E820_TYPE_RAM: u32 = 1;
/// Upper bound on E820 memmap entries parsed from `hvm_start_info`.
const MAX_MEMMAP_ENTRIES: usize = 512;

/// PVH `hvm_start_info` structure passed by QEMU/Firecracker/Cloud Hypervisor in `EBX`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HvmStartInfo {
    pub magic: u32,
    pub version: u32,
    pub flags: u32,
    pub nr_modules: u32,
    pub modlist_paddr: u64,
    pub cmdline_paddr: u64,
    pub rsdp_paddr: u64,
    pub memmap_paddr: u64,
    pub memmap_entries: u32,
    pub _reserved: u32,
}

/// PVH E820 memory-map entry (`hvm_memmap_table_entry`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HvmMemmapEntry {
    pub addr: u64,
    pub size: u64,
    pub kind: u32,
    pub _reserved: u32,
}

/// PVH `-initrd` module descriptor (`hvm_modlist_entry`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HvmModlistEntry {
    pub paddr: u64,
    pub size: u64,
    pub cmdline_paddr: u64,
    pub _reserved: u64,
}

/// Parsed hardware discovery handoff from PVH `hvm_start_info`.
#[derive(Debug, Clone, Copy)]
pub struct PvhBootInfo {
    pub rsdp_paddr: u64,
    pub memmap_entries: usize,
    pub ram_base: u64,
    pub ram_len: u64,
    pub cmdline: Option<&'static str>,
    pub initrd: Option<&'static [u8]>,
}

/// Parse `hvm_start_info` and select the largest usable RAM span above `min_ram_base`.
///
/// # Safety
/// `start_info_addr` must point to a valid identity-mapped [`HvmStartInfo`].
pub unsafe fn parse_start_info(start_info_addr: u64, min_ram_base: u64) -> Option<PvhBootInfo> {
    if start_info_addr == 0 {
        return None;
    }
    let info = unsafe { core::ptr::read_unaligned(start_info_addr as *const HvmStartInfo) };
    if info.magic != XEN_HVM_START_MAGIC {
        return None;
    }

    let mut rsdp_paddr = info.rsdp_paddr;
    if rsdp_paddr == 0 {
        rsdp_paddr = unsafe { scan_legacy_rsdp() }.unwrap_or(0);
    }

    let cmdline = if info.cmdline_paddr != 0 {
        unsafe { read_cstr(info.cmdline_paddr as *const u8, 4096) }
    } else {
        None
    };

    let mut initrd: Option<&'static [u8]> = None;
    let mut exclusions = [(0u64, 0u64); 4];
    let mut n_excl = 0usize;
    let mut add_excl = |start: u64, len: u64| {
        if start != 0 && len > 0 && n_excl < exclusions.len() {
            let s = start & !0xFFF;
            if let Some(e_raw) = start.checked_add(len).and_then(|v| v.checked_add(0xFFF)) {
                exclusions[n_excl] = (s, e_raw & !0xFFF);
                n_excl += 1;
            }
        }
    };

    add_excl(start_info_addr, core::mem::size_of::<HvmStartInfo>() as u64);
    if let Some(s) = cmdline {
        add_excl(info.cmdline_paddr, s.len() as u64 + 1);
    }

    if info.nr_modules > 0 && info.modlist_paddr != 0 {
        let m0 = unsafe { core::ptr::read_unaligned(info.modlist_paddr as *const HvmModlistEntry) };
        if m0.paddr != 0
            && m0.size > 0
            && let Ok(mod_len) = usize::try_from(m0.size)
        {
            initrd = Some(unsafe { core::slice::from_raw_parts(m0.paddr as *const u8, mod_len) });
            add_excl(m0.paddr, m0.size);
        }
    }

    let low_floor = min_ram_base.max(16 * 1024 * 1024).checked_add(0xFFF)? & !0xFFF;
    let entries = if info.version >= 1 && info.memmap_paddr != 0 {
        (info.memmap_entries as usize).min(MAX_MEMMAP_ENTRIES)
    } else {
        0
    };

    let (best_base, best_len) = select_largest_ram_window(
        entries,
        |i| {
            let offset = i.saturating_mul(core::mem::size_of::<HvmMemmapEntry>());
            let ptr = (info.memmap_paddr as usize).wrapping_add(offset) as *const HvmMemmapEntry;
            unsafe { core::ptr::read_unaligned(ptr) }
        },
        low_floor,
        &exclusions[..n_excl],
    );

    Some(PvhBootInfo {
        rsdp_paddr,
        memmap_entries: entries,
        ram_base: best_base,
        ram_len: best_len,
        cmdline,
        initrd,
    })
}

/// Select the largest usable E820 RAM window at or above `low_floor` that does
/// not overlap any page-aligned `[start, end)` range in `exclusions` (such as
/// `-initrd`, which QEMU places near the top of low RAM).
fn select_largest_ram_window(
    entries: usize,
    mut read_entry: impl FnMut(usize) -> HvmMemmapEntry,
    low_floor: u64,
    exclusions: &[(u64, u64)],
) -> (u64, u64) {
    let mut best_base = 0u64;
    let mut best_len = 0u64;

    for i in 0..entries {
        let e = read_entry(i);
        if e.kind != E820_TYPE_RAM || e.size == 0 {
            continue;
        }
        let mut segs = [(0u64, 0u64); 8];
        let mut n_segs = 1usize;
        let Some(s0_raw) = e.addr.max(low_floor).checked_add(0xFFF) else {
            continue;
        };
        let s0 = s0_raw & !0xFFF;
        let e0 = e.addr.saturating_add(e.size) & !0xFFF;
        if e0 <= s0 {
            continue;
        }
        segs[0] = (s0, e0);

        for &(ex_s, ex_e) in exclusions {
            let mut next = [(0u64, 0u64); 8];
            let mut n_next = 0usize;
            for &(s, end) in &segs[..n_segs] {
                if ex_e <= s || ex_s >= end {
                    if n_next < next.len() {
                        next[n_next] = (s, end);
                        n_next += 1;
                    }
                } else {
                    if ex_s > s && n_next < next.len() {
                        next[n_next] = (s, ex_s);
                        n_next += 1;
                    }
                    if ex_e < end && n_next < next.len() {
                        next[n_next] = (ex_e, end);
                        n_next += 1;
                    }
                }
            }
            segs = next;
            n_segs = n_next;
        }

        for &(s, end) in &segs[..n_segs] {
            let len = end - s;
            if len > best_len {
                best_base = s;
                best_len = len;
            }
        }
    }

    (best_base, best_len)
}

unsafe fn read_cstr(ptr: *const u8, max_len: usize) -> Option<&'static str> {
    let mut len = 0usize;
    while len < max_len {
        let b = unsafe { core::ptr::read_volatile(ptr.add(len)) };
        if b == 0 {
            break;
        }
        len += 1;
    }
    if len == 0 {
        return None;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    core::str::from_utf8(slice).ok()
}

/// Fallback scan of legacy BIOS area `0xE0000..0x100000` for ACPI RSDP (`"RSD PTR "`).
unsafe fn scan_legacy_rsdp() -> Option<u64> {
    const BIOS_START: usize = 0x000E_0000;
    const BIOS_END: usize = 0x0010_0000;

    let mut addr = BIOS_START;
    while addr + 20 <= BIOS_END {
        let hdr = unsafe { core::slice::from_raw_parts(addr as *const u8, 20) };
        if &hdr[..8] == b"RSD PTR " {
            let sum: u8 = hdr.iter().fold(0u8, |a, &b| a.wrapping_add(b));
            if sum == 0 {
                let revision = hdr[15];
                if revision >= 2 {
                    if addr + 36 <= BIOS_END {
                        let v2 = unsafe { core::slice::from_raw_parts(addr as *const u8, 36) };
                        let ext_len = u32::from_le_bytes(v2[20..24].try_into().unwrap()) as usize;
                        if ext_len >= 36
                            && addr.checked_add(ext_len).is_some_and(|e| e <= BIOS_END)
                        {
                            let ext =
                                unsafe { core::slice::from_raw_parts(addr as *const u8, ext_len) };
                            let ext_sum: u8 = ext.iter().fold(0u8, |a, &b| a.wrapping_add(b));
                            if ext_sum == 0 {
                                return Some(addr as u64);
                            }
                        }
                    }
                } else {
                    return Some(addr as u64);
                }
            }
        }
        addr += 16;
    }
    None
}

/// Return the physical address immediately past the end of the linked PVH kernel image.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn kernel_end_addr() -> u64 {
    unsafe extern "C" {
        static __chaos_kernel_end: u8;
    }
    core::ptr::addr_of!(__chaos_kernel_end) as u64
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
pub fn kernel_end_addr() -> u64 {
    16 * 1024 * 1024
}

// PVH ELF note + 32-to-64-bit 1 GiB huge-page entry trampoline (compiled only on bare-metal ELF).
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
core::arch::global_asm!(
    r#"
.section .note.Xen, "a", @note
.balign 4
.long 4
.long 4
.long 18
.asciz "Xen"
.balign 4
.long _pvh_start

.section .rodata
.balign 16
__chaos_pvh_gdt:
    .quad 0x0000000000000000
    .quad 0x00AF9A000000FFFF
    .quad 0x00CF92000000FFFF
__chaos_pvh_gdtr:
    .word 23
    .long __chaos_pvh_gdt

.section .text.pvh_entry, "ax"
.code32
.globl _pvh_start
_pvh_start:
    cli
    cld
    mov ebp, ebx

    /* Zero 6 x 4 KiB boot page-table pages (PML4 + PDPT + 4x PD) */
    mov edi, offset __chaos_pvh_pml4
    xor eax, eax
    mov ecx, 6144
    rep stosd

    /* PML4[0] -> PDPT (Present | Writable) */
    mov eax, offset __chaos_pvh_pdpt
    or eax, 0x03
    mov dword ptr [__chaos_pvh_pml4], eax

    /* Probe CPUID 0x80000001 EDX bit 26 (1 GiB huge pages) */
    mov eax, 0x80000000
    cpuid
    cmp eax, 0x80000001
    jb 2f
    mov eax, 0x80000001
    cpuid
    test edx, 0x04000000
    jz 2f

    /* Fast path: 512 x 1 GiB huge pages covering 0..512 GiB (1 TLB entry per GiB) */
    mov edi, offset __chaos_pvh_pdpt
    xor eax, eax
    xor edx, edx
    mov ecx, 512
1:
    mov ebx, eax
    or ebx, 0x83
    mov dword ptr [edi], ebx
    mov dword ptr [edi + 4], edx
    add eax, 0x40000000
    adc edx, 0
    add edi, 8
    loop 1b
    jmp 3f

2:
    /* Fallback path: 2048 x 2 MiB huge pages covering 0..4 GiB */
    mov eax, offset __chaos_pvh_pd0
    or eax, 0x03
    mov dword ptr [__chaos_pvh_pdpt + 0], eax
    add eax, 4096
    mov dword ptr [__chaos_pvh_pdpt + 8], eax
    add eax, 4096
    mov dword ptr [__chaos_pvh_pdpt + 16], eax
    add eax, 4096
    mov dword ptr [__chaos_pvh_pdpt + 24], eax

    mov edi, offset __chaos_pvh_pd0
    xor eax, eax
    mov ecx, 2048
21:
    mov ebx, eax
    or ebx, 0x83
    mov dword ptr [edi], ebx
    mov dword ptr [edi + 4], 0
    add eax, 0x00200000
    add edi, 8
    loop 21b

3:
    /* Enable PAE + SSE/FXSR */
    mov eax, cr4
    or eax, 0x620
    mov cr4, eax

    /* Load CR3 = __chaos_pvh_pml4 */
    mov eax, offset __chaos_pvh_pml4
    mov cr3, eax

    /* Enable Long Mode (IA32_EFER.LME = bit 8) */
    mov ecx, 0xC0000080
    rdmsr
    or eax, 0x100
    wrmsr

    /* Enable Paging + Protected Mode + MP, clear EM (bit 2) and TS (bit 3) */
    mov eax, cr0
    and eax, 0xFFFFFFF3
    or eax, 0x80000003
    mov cr0, eax

    /* Load 64-bit GDT and far-jump into 64-bit CS 0x08 (jmp 0x08:_pvh_start64) */
    lgdt [__chaos_pvh_gdtr]
    .byte 0xEA
    .long _pvh_start64
    .word 0x0008

.code64
_pvh_start64:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    xor eax, eax
    mov fs, ax
    mov gs, ax

    lea rsp, [rip + __chaos_pvh_stack_top]

    /* Zero .bss [__chaos_bss_start, __chaos_bss_end) using 8-byte rep stosq + tail bytes */
    lea rdi, [rip + __chaos_bss_start]
    lea rcx, [rip + __chaos_bss_end]
    sub rcx, rdi
    mov rdx, rcx
    shr rcx, 3
    xor eax, eax
    rep stosq
    mov rcx, rdx
    and rcx, 7
    rep stosb

    /* Unlock AVX / AVX2 (and AVX-512 when XCR0 bits 5..7 are supported) via CR4.OSXSAVE + XCR0 */
    mov eax, 1
    cpuid
    and ecx, 0x14000000
    cmp ecx, 0x14000000
    jne 6f
    /* Both XSAVE (bit 26 = 0x0400_0000) and AVX (bit 28 = 0x1000_0000) are set */
    mov rax, cr4
    or rax, 0x00040000
    mov cr4, rax
    xor ecx, ecx
    xgetbv
    or eax, 0x07
    push rax
    push rdx
    xor eax, eax
    cpuid
    cmp eax, 0x0D
    jb 5f
    mov eax, 7
    xor ecx, ecx
    cpuid
    test ebx, 0x00010000
    jz 5f
    mov eax, 0x0D
    xor ecx, ecx
    cpuid
    and eax, 0xE0
    cmp eax, 0xE0
    jne 5f
    pop rdx
    pop rax
    or eax, 0xE0
    jmp 7f
5:
    pop rdx
    pop rax
7:
    xor ecx, ecx
    xsetbv
6:

    /* Pass hvm_start_info physical pointer (zero-extended from EBP) */
    mov edi, ebp
    call __chaos_pvh_main
9:
    cli
    hlt
    jmp 9b
"#
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pvh_structs_match_xen_abi_layout() {
        assert_eq!(core::mem::size_of::<HvmStartInfo>(), 56);
        assert_eq!(core::mem::size_of::<HvmMemmapEntry>(), 24);
        assert_eq!(core::mem::size_of::<HvmModlistEntry>(), 32);
    }

    #[test]
    fn ram_window_splits_around_top_of_ram_initrd() {
        let map = [
            HvmMemmapEntry {
                addr: 0x0,
                size: 0x9_FC00,
                kind: E820_TYPE_RAM,
                _reserved: 0,
            },
            HvmMemmapEntry {
                addr: 0x10_0000,
                size: 0x1FED_E000, // 0x0010_0000 .. 0x1FFD_E000
                kind: E820_TYPE_RAM,
                _reserved: 0,
            },
        ];
        let low_floor = 16 * 1024 * 1024;
        // QEMU places -initrd near the top of low RAM (leaving only 24 KiB above it).
        let exclusions = [(0x1FFD_7000, 0x1FFD_8000)];
        let (base, len) = select_largest_ram_window(map.len(), |i| map[i], low_floor, &exclusions);
        assert_eq!(base, 0x0100_0000);
        assert_eq!(len, 0x1EFD_7000);
    }
}
