# Owlet NPU — Default Hardware, SoC, FPGA & Firmware Configuration
# SPDX-License-Identifier: Apache-2.0
#
# Single source of truth for all compile-time configuration knobs.
# Select a preset via:   make <target> CONFIG=<preset>
#   Presets in configs/: default | asic_default | zc706_perf | zc706_compact | ultra96_int8
# Or pass a custom file: make <target> CONFIG=/path/to/custom.mk
# Command-line arguments (e.g. PPU_LANES=8) always override preset values.

# ─── 1. Target Platform & Microarchitecture (RTL) ───
# HW_TARGET: (empty -> TARGET_ASIC default in npu_defines.vh)
#            | TARGET_ASIC | TARGET_FPGA_XILINX | TARGET_FPGA_ALTERA
HW_TARGET      ?=
# Precision mode: 1 = INT8+INT16 (default, backward compatible), 0 = pure INT8 (compact)
HAS_INT16           ?= 1
# Optional operator switches: 1 = full ISA (default), 0 = trim unused op datapaths
HAS_BILINEAR_RESIZE ?= 1
HAS_DECONV          ?= 1
HAS_MUL             ?= 1
# Control-plane hardware scheduler switches:
#   HAS_SUPER_BLOCK: 1 = hardware 3/4-slot super-block (default), 0 = offline CMDQ
#   HAS_HW_TILING:   1 = hardware 2D tiling / DB_EN / group-major (default), 0 = offline CMDQ tile unroll
HAS_SUPER_BLOCK     ?= 1
HAS_HW_TILING       ?= 1
# Compute FSM cycle-histogram debug counters (0x1A0-0x1D0):
# empty -> npu_defines.vh default (0 under TARGET_FPGA_XILINX, 1 otherwise)
HAS_PERF_HIST       ?=
# PPU & Eltwise vector width: 16 (default, peak throughput) or 8 (compact: -7K LUT / -32 DSP)
PPU_LANES      ?= 16
# Legacy DW fallback lane width alias (dense MAC array is always 64 lanes)
ARRAY_SIZE     ?= 8
# Accumulator width in bits (44 default for INT16+INT8; 32 default for pure INT8)
ifeq ($(HAS_INT16),0)
ACC_WIDTH      ?= 32
else
ACC_WIDTH      ?= 44
endif

# ─── 1b. Software/Hardware Alignment Contracts (Architecture Spec) ───
# WGT_ALIGN_64B: 1 = S1 (64B-aligned weight groups, pow2 K-step slot 8/16/32/64B)
WGT_ALIGN_64B  ?= 1
# CH_ALIGN_4B:   1 = S2 (4-byte aligned tensor channels: INT8 C%4==0, INT16 C%2==0)
CH_ALIGN_4B    ?= 1
# CH_ALIGN_16B:  0 = standard 4B alignment (default), 1 = 16B aligned channels (INT8 C%16==0, INT16 C%8==0)
CH_ALIGN_16B   ?= 0
# DMA_ALIGN_16B: 1 = S4 (16-byte aligned DMA transfers when DMA_BUS_WIDTH==128)
DMA_ALIGN_16B  ?= 1

# ─── 2. On-Chip Scratchpad Memory (KiB) ───
# IFM + OFM + WGT share the 160 KiB unified 5x32 KiB elastic pool; PARAM is dedicated.
IFM_KB         ?= 32
OFM_KB         ?= 64
WGT_KB         ?= 64
POOL_BANK_KB   ?= 32
PARAM_KB       ?= 12
SPAD_KB        ?= 172

# ─── 3. External DMA Master Bus ───
# DMA_BUS_WIDTH: 32, 64, or 128 bits
DMA_BUS_WIDTH  ?= 32
# DMA_BUS_PROTO: 0 (Wishbone-B4) or 1 / axi4 (AXI4 Burst Master)
DMA_BUS_PROTO  ?= 0

# ─── 4. ZC706 FPGA SoC Target (soc/fpga_zc706) ───
ZC706_DMA_BUS_WIDTH ?= 128
ZC706_DMA_PROTO     ?= axi4
SYS_CLK_FREQ        ?= 100e6
NPU_CLK_FREQ        ?= 80e6
VIVADO_MAX_THREADS  ?= 4

# ─── 4b. Ultra96-V2 FPGA SoC Target (soc/fpga_ultra96-v2) ───
ULTRA96_DMA_BUS_WIDTH ?= 128
ULTRA96_DMA_PROTO     ?= axi4

# ─── 5. SoC Simulation & Firmware Scheduling (soc/sim, soc/firmware) ───
# DDR_TIMING: 1 (realistic DDR4 timing model) or 0 (ideal zero-wait SRAM)
DDR_TIMING     ?= 1
# SUPER_BLOCK: 1 (enable fused super-block schedule) or 0
SUPER_BLOCK    ?= 1
# PERF_ONLY: 1 (pure autonomous CMDQ wall-clock measurement, skip per-layer memcmp) or 0
PERF_ONLY      ?= 0
PERF_HIST      ?= 0
# PROFILE: 1 (enable Owlet Visual Profiler hardware timeline capture) or 0
PROFILE        ?= 0
