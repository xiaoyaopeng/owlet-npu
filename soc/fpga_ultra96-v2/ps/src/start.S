/* Ultra96-V2 A53 reset stub. SPDX-License-Identifier: Apache-2.0
 *
 * FSBL jumps here in AArch64. The stub sets a stack, turns the MMU and
 * caches off so HPM0 CSR space is accessed as device memory, clears BSS,
 * then calls main.
 */

    .section .boot, "ax"
    .global _start
    .type _start, %function
_start:
    msr     DAIFSet, #0xf

    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    cmp     x0, #3
    b.eq    el3_setup
    cmp     x0, #2
    b.eq    el2_setup
    b       el1_setup

el3_setup:
    mrs     x1, sctlr_el3
    bic     x1, x1, #(1 << 0)
    bic     x1, x1, #(1 << 2)
    bic     x1, x1, #(1 << 12)
    msr     sctlr_el3, x1
    isb
    b       common_setup

el2_setup:
    mrs     x1, sctlr_el2
    bic     x1, x1, #(1 << 0)
    bic     x1, x1, #(1 << 2)
    bic     x1, x1, #(1 << 12)
    msr     sctlr_el2, x1
    isb
    b       common_setup

el1_setup:
    mrs     x1, sctlr_el1
    bic     x1, x1, #(1 << 0)
    bic     x1, x1, #(1 << 2)
    bic     x1, x1, #(1 << 12)
    msr     sctlr_el1, x1
    isb

common_setup:
    ldr     x0, =_stack_top
    mov     sp, x0

    ldr     x0, =_bss_start
    ldr     x1, =_bss_end
1:
    cmp     x0, x1
    b.hs    2f
    str     xzr, [x0], #8
    b       1b
2:
    bl      main
3:
    wfe
    b       3b
