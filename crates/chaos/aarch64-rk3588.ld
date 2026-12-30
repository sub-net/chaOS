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

    /* 256 KiB primary boot stack + 8 per-CPU secondary stacks (64 KiB + 4 KiB guard each)
       sit BELOW boot page tables (L0 + L1_lo + 4x L2 shattering all <4 GiB RAM into 2 MiB
       blocks and isolating RK3588's 0xF000_0000..0xFFFF_FFFF Device MMIO hole before MMU on). */
    .aarch64_boot (NOLOAD) : ALIGN(4096) {
        __chaos_boot_stack_bottom = .;
        . += 262144;
        . = ALIGN(16);
        __chaos_boot_stack_top = .;
        . = ALIGN(4096);
        __chaos_secondary_stacks_base = .;
        . += 8 * 0x11000;
        __chaos_secondary_stacks_end = .;
        . = ALIGN(4096);
        __chaos_boot_l0 = .;
        . += 4096;
        __chaos_boot_l1_lo = .;
        . += 4096;
        __chaos_boot_l2_ram0 = .;
        . += 4096;
        __chaos_boot_l2_ram1 = .;
        . += 4096;
        __chaos_boot_l2_ram2 = .;
        . += 4096;
        __chaos_boot_l2_hi = .;
        . += 4096;
        __chaos_boot_pt_end = .;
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
