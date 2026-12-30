/* Linker script for chaOS bare-metal AArch64 on Rockchip RK3588 (U-Boot `booti`). */
ENTRY(_start)

PROVIDE(__chaos_ram_base = 0x00000000);
PROVIDE(__chaos_text_offset = 0x00400000);

PHDRS
{
    text   PT_LOAD FLAGS(5); /* R+X */
    rodata PT_LOAD FLAGS(4); /* R   */
    data   PT_LOAD FLAGS(6); /* R+W */
}

SECTIONS
{
    /* RK3588 DRAM starts at 0x0000_0000 with TF-A BL31 reserved in low DRAM
       (0x0004_0000..0x0020_0000). Linking statically at 0x0040_0000 (+4 MiB)
       sits cleanly above BL31 and matches U-Boot `booti` with `flags = 0x02`. */
    . = 0x00400000;

    .text : ALIGN(4096) {
        KEEP(*(.text.boot))
        . = ALIGN(2048);
        KEEP(*(.text.vectors))
        *(.text .text.*)
    } :text

    .rodata : ALIGN(4096) {
        *(.rodata .rodata.*)
    } :rodata

    .data : ALIGN(4096) {
        *(.data .data.*)
    } :data

    /* 256 KiB boot stack sits BELOW boot page tables (L0 + L1_lo + L2_hi for
       splitting 0xC000_0000..0xEFFF_FFFF DRAM from the 0xF000_0000..0xFFFF_FFFF
       RK3588 peripheral MMIO hole). */
    .aarch64_boot (NOLOAD) : ALIGN(4096) {
        __chaos_boot_stack_bottom = .;
        . += 262144;
        . = ALIGN(16);
        __chaos_boot_stack_top = .;
        . = ALIGN(4096);
        __chaos_boot_l0 = .;
        . += 4096;
        __chaos_boot_l1_lo = .;
        . += 4096;
        __chaos_boot_l2_hi = .;
        . += 4096;
    } :data

    .bss (NOLOAD) : ALIGN(4096) {
        __chaos_bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4096);
        __chaos_bss_end = .;
    } :data

    __chaos_kernel_end = ALIGN(4096);

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment*)
        *(.note.gnu*)
    }
}
