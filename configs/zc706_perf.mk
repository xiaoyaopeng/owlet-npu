# Owlet NPU — Xilinx ZC706 High-Performance Configuration
# SPDX-License-Identifier: Apache-2.0
#
# 64-MAC + 16-PPU + 128-bit AXI4 @ 80 MHz NPU / 100 MHz CPU+DDR3.
# Peak throughput across all CNN / MobileNet / Eltwise workloads.

HW_TARGET           ?= TARGET_FPGA_XILINX
PPU_LANES           ?= 16
DMA_BUS_WIDTH       ?= 128
DMA_BUS_PROTO       ?= 1
ZC706_DMA_BUS_WIDTH ?= 128
ZC706_DMA_PROTO     ?= axi4
SYS_CLK_FREQ        ?= 100e6
NPU_CLK_FREQ        ?= 80e6

include $(dir $(lastword $(MAKEFILE_LIST)))default.mk
