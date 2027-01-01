/* Ultra96-V2 PS UART1 (MIO 0..1) polled console.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Register map matches the Cadence UART used by ZynqMP UART1 at 0xFF010000.
 * FSBL / psu_init already programs baud and pinmux; this driver only enables
 * the transmitter and receiver and then polls the FIFO.
 */

#include "uart.h"

#define UART1_BASE      0xFF010000UL
#define UART_CR         0x00
#define UART_MR         0x04
#define UART_SR         0x2C
#define UART_FIFO       0x30

#define UART_CR_RXRES   (1u << 0)
#define UART_CR_TXRES   (1u << 1)
#define UART_CR_RXEN    (1u << 2)
#define UART_CR_TXEN    (1u << 4)
#define UART_SR_RXEMPTY (1u << 1)
#define UART_SR_TXFULL  (1u << 4)

static inline void uart_write(uint32_t off, uint32_t val)
{
    *(volatile uint32_t *)(UART1_BASE + off) = val;
}

static inline uint32_t uart_read(uint32_t off)
{
    return *(volatile uint32_t *)(UART1_BASE + off);
}

void uart_init(void)
{
    uart_write(UART_CR, UART_CR_RXRES | UART_CR_TXRES);
    uart_write(UART_CR, UART_CR_RXEN | UART_CR_TXEN);
}

void uart_putc(char c)
{
    if (c == '\n')
        uart_putc('\r');
    while (uart_read(UART_SR) & UART_SR_TXFULL)
        ;
    uart_write(UART_FIFO, (uint32_t)(uint8_t)c);
}

void uart_puts(const char *s)
{
    while (*s)
        uart_putc(*s++);
}

void uart_puthex32(uint32_t v)
{
    static const char hex[] = "0123456789abcdef";
    uart_puts("0x");
    for (int i = 28; i >= 0; i -= 4)
        uart_putc(hex[(v >> i) & 0xfu]);
}

void uart_putdec(uint32_t v)
{
    char buf[10];
    int n = 0;
    if (v == 0) {
        uart_putc('0');
        return;
    }
    while (v && n < 10) {
        buf[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    while (n--)
        uart_putc(buf[n]);
}
