/*
 * Firmware that runs from DDR after the LiteX BIOS has trained it.
 * The blob lives at 0x40010000, so this image must stay inside the
 * first 60 KiB. The doorbell word is at 0x4000F000.
 */

OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
    rom  (rx)  : ORIGIN = 0x40000000, LENGTH = 60K
    sram (rwx) : ORIGIN = 0x10000000, LENGTH = 8K
}

SECTIONS
{
    .text : {
        . = ALIGN(4);
        *(.text.start)
        *(.text .text.*)
    } > rom

    .rodata : {
        . = ALIGN(4);
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
    } > rom

    .data : {
        . = ALIGN(4);
        _sidata = LOADADDR(.data);
        _sdata = .;
        *(.data .data.*)
        *(.sdata .sdata.*)
        _edata = .;
    } > sram AT > rom

    .bss : {
        . = ALIGN(4);
        _fbss = .;
        _sbss = .;
        *(.bss .bss.*)
        *(.sbss .sbss.*)
        *(COMMON)
        _ebss = .;
    } > sram

    _stack_top = ORIGIN(sram) + LENGTH(sram);
}
