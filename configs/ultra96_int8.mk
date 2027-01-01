# Owlet NPU — Avnet Ultra96-V2 compact INT8 configuration
# SPDX-License-Identifier: Apache-2.0
#
# Pure INT8, 8 PPU lanes, 128-bit AXI4 DMA. The ZU3EG PL has 70,560 LUTs, so
# this board target defaults to the compact datapath. PL0 is 100 MHz.

HW_TARGET             ?= TARGET_FPGA_XILINX
HAS_INT16             ?= 0
PPU_LANES             ?= 8
DMA_BUS_WIDTH         ?= 128
DMA_BUS_PROTO         ?= 1
ULTRA96_DMA_BUS_WIDTH ?= 128
ULTRA96_DMA_PROTO     ?= axi4
SYS_CLK_FREQ          ?= 100e6
NPU_CLK_FREQ          ?= 100e6

include $(dir $(lastword $(MAKEFILE_LIST)))default.mk
