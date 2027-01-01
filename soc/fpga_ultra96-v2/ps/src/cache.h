/* Cortex-A53 cache maintenance for HP0 DMA buffers.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef ULTRA96_CACHE_H
#define ULTRA96_CACHE_H

#include <stdint.h>
#include <stddef.h>

void cache_flush(const void *addr, size_t len);
void cache_invalidate(void *addr, size_t len);
void cache_flush_invalidate(void *addr, size_t len);

#endif
