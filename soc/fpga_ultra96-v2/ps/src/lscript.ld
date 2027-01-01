/* Ultra96-V2 A53 bring-up linker script. SPDX-License-Identifier: Apache-2.0 */
ENTRY(_start)

MEMORY
{
    DDR (rwx) : ORIGIN = 0x00080000, LENGTH = 0x1FF80000
}

SECTIONS
{
    .text : {
        KEEP(*(.boot))
        *(.text*)
        *(.rodata*)
    } > DDR

    .data : {
        *(.data*)
    } > DDR AT> DDR

    .bss (NOLOAD) : {
        . = ALIGN(8);
        _bss_start = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(8);
        _bss_end = .;
    } > DDR

    . = ALIGN(16);
    . += 0x4000;
    _stack_top = .;
}
