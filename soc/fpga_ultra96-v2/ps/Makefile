# Ultra96-V2 A53 bring-up firmware
# SPDX-License-Identifier: Apache-2.0

CROSS   ?= aarch64-none-elf-
CC      := $(CROSS)gcc
OBJCOPY := $(CROSS)objcopy
BUILD   ?= ../build/ps
CFLAGS  := -mcpu=cortex-a53 -ffreestanding -fno-builtin -Wall -Wextra -O2 -g \
           -DNPU_BASE_ADDR=0xA0100000UL -I src
LDFLAGS := -nostdlib -Wl,-T,src/lscript.ld -Wl,-Map,$(BUILD)/ultra96_a53.map -Wl,-z,max-page-size=4096

SRCS_C  := src/main.c src/uart.c src/cache.c
OBJS    := $(BUILD)/start.o $(BUILD)/main.o $(BUILD)/uart.o $(BUILD)/cache.o

.PHONY: all clean

all: $(BUILD)/ultra96_a53.elf

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/start.o: src/start.S | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/ultra96_a53.elf: $(OBJS) src/lscript.ld
	$(CC) $(CFLAGS) $(OBJS) $(LDFLAGS) -o $@
	$(CROSS)size $@

clean:
	rm -rf $(BUILD)
