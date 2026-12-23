# Owlet NPU — Xilinx ZC706 Compact LUT/DSP Configuration
# SPDX-License-Identifier: Apache-2.0
#
# 64-MAC + 8-PPU + 128-bit AXI4 @ 80 MHz NPU / 100 MHz CPU+DDR3.
# Saves ~7K LUTs, 544 LUTRAM, 3.1K FFs, and 32 DSP48E1 vs zc706_perf
# with ~0.2%-0.3% cycle delta on dense CNNs (YOLO-Tiny, ResNet-18) and
# ~1.6% on MobileNetV2.

HW_TARGET           ?= TARGET_FPGA_XILINX
PPU_LANES           ?= 8
DMA_BUS_WIDTH       ?= 128
DMA_BUS_PROTO       ?= 1
ZC706_DMA_BUS_WIDTH ?= 128
ZC706_DMA_PROTO     ?= axi4
SYS_CLK_FREQ        ?= 100e6
NPU_CLK_FREQ        ?= 80e6

include $(dir $(lastword $(MAKEFILE_LIST)))default.mk
