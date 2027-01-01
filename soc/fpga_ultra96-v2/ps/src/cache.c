/* Cortex-A53 cache maintenance for HP0 DMA buffers.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A53 D-cache line size is 64 bytes. HP0 is not coherent with the A53 caches,
 * so the CPU must clean buffers before the NPU reads them and invalidate
 * buffers after the NPU writes them.
 */

#include "cache.h"

#define CACHE_LINE 64u

static inline uintptr_t align_down(uintptr_t v)
{
    return v & ~(uintptr_t)(CACHE_LINE - 1u);
}

static inline void dsb_sy(void)
{
    __asm__ volatile("dsb sy" ::: "memory");
}

void cache_flush(const void *addr, size_t len)
{
    uintptr_t start = align_down((uintptr_t)addr);
    uintptr_t end = (uintptr_t)addr + len;
    for (uintptr_t p = start; p < end; p += CACHE_LINE)
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    dsb_sy();
}

void cache_invalidate(void *addr, size_t len)
{
    uintptr_t start = align_down((uintptr_t)addr);
    uintptr_t end = (uintptr_t)addr + len;
    for (uintptr_t p = start; p < end; p += CACHE_LINE)
        __asm__ volatile("dc ivac, %0" :: "r"(p) : "memory");
    dsb_sy();
}

void cache_flush_invalidate(void *addr, size_t len)
{
    uintptr_t start = align_down((uintptr_t)addr);
    uintptr_t end = (uintptr_t)addr + len;
    for (uintptr_t p = start; p < end; p += CACHE_LINE)
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    dsb_sy();
}
