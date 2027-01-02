# Open-NPU RTL — cocotb Testbench Makefile
# SPDX-License-Identifier: Apache-2.0
#
# Usage:
#   make                          — run unit test on npu_ppu (default)
#   make DUT=npu_ppu              — explicit DUT selection (auto-finds module)
#   make DUT=npu_top MODULE=e2e.test_npu_dma_e2e  — explicit module path
#   make SIM=icarus               — use Icarus Verilog (default)
#   make SIM=verilator            — use Verilator
#
# Module auto-resolution:
#   If MODULE is not set, the Makefile searches unit/, integration/, e2e/,
#   robustness/ for test_$(DUT).py and sets MODULE accordingly.

# ─── Configuration ───
DUT        ?= npu_ppu
SIM        ?= icarus
TOPLEVEL_LANG ?= verilog

# ─── Hardware parameters (defaults loaded from configs/$(CONFIG).mk) ───
include ../../configs/load.mk

TARGET ?= $(HW_TARGET)
# Tests that size flattened operand buses read these back from the environment.
export HAS_INT16
export HAS_BILINEAR_RESIZE
export HAS_DECONV
export HAS_MUL
export HAS_SUPER_BLOCK
export HAS_HW_TILING
export CH_ALIGN_16B
export ARRAY_SIZE
export SPAD_KB
export DMA_BUS_WIDTH
export DMA_BUS_PROTO
export PPU_LANES
export WGT_ALIGN_64B
export CH_ALIGN_4B
export DMA_ALIGN_16B
TARGET_FLAG    = $(if $(TARGET),-D$(TARGET),)
DMA_PROTO_FLAG = $(if $(filter 1 axi4,$(DMA_BUS_PROTO)),-DDMA_AXI4 -DDMA_BUS_PROTO=1,-DDMA_BUS_PROTO=0)
OP_FLAGS       = -DHAS_BILINEAR_RESIZE=$(HAS_BILINEAR_RESIZE) -DHAS_DECONV=$(HAS_DECONV) -DHAS_MUL=$(HAS_MUL) \
                 -DHAS_SUPER_BLOCK=$(HAS_SUPER_BLOCK) -DHAS_HW_TILING=$(HAS_HW_TILING) $(if $(HAS_PERF_HIST),-DHAS_PERF_HIST=$(HAS_PERF_HIST),)
ALIGN_FLAGS    = -DWGT_ALIGN_64B=$(WGT_ALIGN_64B) -DCH_ALIGN_4B=$(CH_ALIGN_4B) -DCH_ALIGN_16B=$(CH_ALIGN_16B) -DDMA_ALIGN_16B=$(DMA_ALIGN_16B)

# ─── Paths ───
RTL_DIR    = $(shell pwd)/../src
INC_DIR    = $(shell pwd)/../include

# ─── Python path ───
# Add tb/ (for utils.*), tb/golden/ (for gen_* imports), and all test dirs
export PYTHONPATH := $(shell pwd):$(shell pwd)/golden:$(shell pwd)/unit:$(shell pwd)/integration:$(shell pwd)/e2e:$(shell pwd)/robustness

# ─── Module auto-resolution ───
# Search for test_$(DUT).py in subdirectories; fall back to bare name
ifneq ($(MODULE),)
  # Explicit MODULE override — use as-is
else
  _FOUND := $(firstword $(wildcard unit/test_$(DUT).py integration/test_$(DUT).py e2e/test_$(DUT).py robustness/test_$(DUT).py))
  ifneq ($(_FOUND),)
    # Convert path like e2e/test_npu_dma_e2e.py → e2e.test_npu_dma_e2e
    MODULE = $(subst /,.,$(basename $(_FOUND)))
  else
    MODULE = test_$(DUT)
  endif
endif

# ─── Verilog sources ───
# Hierarchical modules need their dependencies included.
ifeq ($(DUT),npu_top)
VERILOG_SOURCES = $(RTL_DIR)/npu_ppu.v \
                  $(RTL_DIR)/npu_ppu_bank.v \
                  $(RTL_DIR)/npu_csr.v \
                  $(RTL_DIR)/npu_cmdq.v \
                  $(RTL_DIR)/npu_sram_dp_bank.v \
                  $(RTL_DIR)/npu_sram.v \
                  $(RTL_DIR)/npu_sram_wide.v \
                  $(RTL_DIR)/npu_act_pool.v \
                  $(RTL_DIR)/npu_dma.v \
                  $(RTL_DIR)/npu_wb_to_axi4.v \
                  $(RTL_DIR)/npu_ctrl.v \
                  $(RTL_DIR)/npu_param_cache.v \
                  $(RTL_DIR)/npu_vec_alu.v \
                  $(RTL_DIR)/npu_compute.v \
                  $(RTL_DIR)/npu_top.v
else ifeq ($(DUT),npu_act_pool)
VERILOG_SOURCES = $(RTL_DIR)/npu_sram_dp_bank.v \
                  $(RTL_DIR)/npu_sram_wide.v \
                  $(RTL_DIR)/npu_act_pool.v
else ifeq ($(DUT),npu_sram_wide)
VERILOG_SOURCES = $(RTL_DIR)/npu_sram_dp_bank.v \
                  $(RTL_DIR)/npu_sram_wide.v
else ifeq ($(DUT),npu_sram)
VERILOG_SOURCES = $(RTL_DIR)/npu_sram_dp_bank.v \
                  $(RTL_DIR)/npu_sram.v
else ifeq ($(DUT),npu_compute_tb)
VERILOG_SOURCES = $(RTL_DIR)/npu_ppu.v \
                  $(RTL_DIR)/npu_ppu_bank.v \
                  $(RTL_DIR)/npu_sram_dp_bank.v \
                  $(RTL_DIR)/npu_sram.v \
                  $(RTL_DIR)/npu_sram_wide.v \
                  $(RTL_DIR)/npu_param_cache.v \
                  $(RTL_DIR)/npu_vec_alu.v \
                  $(RTL_DIR)/npu_compute.v \
                  $(shell pwd)/npu_compute_tb.v
else ifeq ($(DUT),npu_compute)
VERILOG_SOURCES = $(RTL_DIR)/npu_ppu.v \
                  $(RTL_DIR)/npu_ppu_bank.v \
                  $(RTL_DIR)/npu_sram_dp_bank.v \
                  $(RTL_DIR)/npu_sram.v \
                  $(RTL_DIR)/npu_sram_wide.v \
                  $(RTL_DIR)/npu_param_cache.v \
                  $(RTL_DIR)/npu_vec_alu.v \
                  $(RTL_DIR)/npu_compute.v
else
VERILOG_SOURCES = $(RTL_DIR)/$(DUT).v
endif

# ─── Compile flags ───
ifeq ($(SIM),verilator)
COMPILE_ARGS = +incdir+$(INC_DIR) -DHAS_INT16=$(HAS_INT16) $(OP_FLAGS) -DARRAY_SIZE=$(ARRAY_SIZE) -DSPAD_KB=$(SPAD_KB) -DACC_WIDTH=$(ACC_WIDTH) \
               -DPPU_LANES=$(PPU_LANES) -DDMA_BUS_WIDTH=$(DMA_BUS_WIDTH) $(DMA_PROTO_FLAG) $(TARGET_FLAG) $(ALIGN_FLAGS) \
               -Wno-fatal -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-WIDTHCONCAT
ifdef DEBUG
COMPILE_ARGS += +define+DBG_ROW
endif
ifdef VCD_TRACE
COMPILE_ARGS += +define+VCD_TRACE
endif
ifdef FAST_SIM
COMPILE_ARGS += +define+SYNTHESIS
endif
else
COMPILE_ARGS = -g2012 -I$(INC_DIR) -DHAS_INT16=$(HAS_INT16) $(OP_FLAGS) -DARRAY_SIZE=$(ARRAY_SIZE) -DSPAD_KB=$(SPAD_KB) -DACC_WIDTH=$(ACC_WIDTH) \
               -DPPU_LANES=$(PPU_LANES) -DDMA_BUS_WIDTH=$(DMA_BUS_WIDTH) $(DMA_PROTO_FLAG) $(TARGET_FLAG) $(ALIGN_FLAGS)
ifdef DBG_ROW
COMPILE_ARGS += -DDBG_ROW
endif
endif

# ─── cocotb config ───
TOPLEVEL   = $(DUT)

# ─── Include cocotb Makefile ───
include $(shell cocotb-config --makefiles)/Makefile.sim
