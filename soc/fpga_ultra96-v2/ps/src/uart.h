/* Ultra96-V2 PS UART1 polled console. SPDX-License-Identifier: Apache-2.0 */
#ifndef ULTRA96_UART_H
#define ULTRA96_UART_H

#include <stdint.h>

void uart_init(void);
void uart_putc(char c);
void uart_puts(const char *s);
void uart_puthex32(uint32_t v);
void uart_putdec(uint32_t v);

#endif
