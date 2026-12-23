# Owlet NPU — ASIC Reference Configuration
# SPDX-License-Identifier: Apache-2.0
#
# Full-throughput 64-MAC + 16-PPU + 128-bit AXI4 vendor-neutral ASIC build
# (preserves full CSR readback and single-copy storage without FPGA pragmas).

HW_TARGET     ?= TARGET_ASIC
PPU_LANES     ?= 16
DMA_BUS_WIDTH ?= 128
DMA_BUS_PROTO ?= 1

include $(dir $(lastword $(MAKEFILE_LIST)))default.mk
