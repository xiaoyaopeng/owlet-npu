/* Ultra96-V2 A53 bring-up: UART1 console, NPU CSR probe, cache helpers.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Address map:
 *   PS LPDDR4     0x0000_0000
 *   LiteX CSRs    0xA000_0000
 *   NPU CSRs      0xA010_0000
 *   UART1         0xFF01_0000
 */

#include <stdint.h>
#include "uart.h"
#include "cache.h"

#ifndef NPU_BASE_ADDR
#define NPU_BASE_ADDR 0xA0100000UL
#endif

#define NPU_REG_STATUS     0x004
#define NPU_REG_VERSION    0x014
#define NPU_REG_HW_CONFIG  0x018
#define NPU_REG_SERIAL_LO  0x024
#define NPU_REG_VENDOR_ID  0x02C

#define EXPECT_VERSION     0x00010000u

static inline uint32_t npu_read(uint32_t off)
{
    return *(volatile uint32_t *)(NPU_BASE_ADDR + off);
}

static void print_hw_config(uint32_t cfg)
{
    uart_puts("HW_CONFIG     ");
    uart_puthex32(cfg);
    uart_puts("\n");
    uart_puts("  array_size  ");
    uart_putdec(cfg & 0xffu);
    uart_puts("\n  spad_kb     ");
    uart_putdec((cfg >> 16) & 0xffu);
    uart_puts("\n  has_int16   ");
    uart_putdec((cfg >> 24) & 1u);
    uart_puts("\n  dma_axi4    ");
    uart_putdec((cfg >> 29) & 1u);
    uart_puts("\n  dma_bw_enc  ");
    uart_putdec((cfg >> 27) & 3u);
    uart_puts("\n");
}

int main(void)
{
    uint32_t version;
    uint32_t hw_config;
    uint32_t status;
    uint32_t vendor;
    static uint8_t dma_scratch[256] __attribute__((aligned(64)));

    uart_init();
    uart_puts("\nOwlet NPU Ultra96-V2 A53 bring-up\n");
    uart_puts("NPU CSR base  ");
    uart_puthex32((uint32_t)NPU_BASE_ADDR);
    uart_puts("\n");

    version   = npu_read(NPU_REG_VERSION);
    hw_config = npu_read(NPU_REG_HW_CONFIG);
    status    = npu_read(NPU_REG_STATUS);
    vendor    = npu_read(NPU_REG_VENDOR_ID);

    uart_puts("VERSION       ");
    uart_puthex32(version);
    uart_puts("\nSTATUS        ");
    uart_puthex32(status);
    uart_puts("\nVENDOR        ");
    uart_puthex32(vendor);
    uart_puts("\n");
    print_hw_config(hw_config);

    /* Demonstrate the HP0 coherency sequence on a PS DDR buffer. */
    for (uint32_t i = 0; i < sizeof(dma_scratch); i++)
        dma_scratch[i] = (uint8_t)i;
    cache_flush(dma_scratch, sizeof(dma_scratch));
    cache_invalidate(dma_scratch, sizeof(dma_scratch));
    uart_puts("cache flush/invalidate on 256 B DDR scratch: done\n");

    if (version == EXPECT_VERSION) {
        uart_puts("CSR probe PASS\n");
        return 0;
    }

    uart_puts("CSR probe FAIL\n");
    return 1;
}
