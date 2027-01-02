# Verilator simulation Makefile for Open-NPU SoC
include ../../configs/load.mk

VERILOG_TOP = sim
ifeq ($(DMA_BUS_WIDTH),32)
BUILD_DIR   = ../litex/build/npu_soc
OBJ_DIR     = obj_dir
else
BUILD_DIR   = ../litex/build/npu_soc_w$(DMA_BUS_WIDTH)
OBJ_DIR     = obj_dir_w$(DMA_BUS_WIDTH)
endif
GATEWARE    = $(BUILD_DIR)/gateware/$(VERILOG_TOP).v
NPU_RTL_DIR = ../../rtl/src
NPU_INC_DIR = ../../rtl/include
VEXRISCV    = $(shell python3 -c "import pythondata_cpu_vexriscv; import os; print(os.path.join(os.path.dirname(pythondata_cpu_vexriscv.__file__), 'verilog', 'VexRiscv.v'))")

# NPU RTL sources
NPU_SRCS = $(NPU_RTL_DIR)/npu_ppu.v \
           $(NPU_RTL_DIR)/npu_ppu_bank.v \
           $(NPU_RTL_DIR)/npu_csr.v \
           $(NPU_RTL_DIR)/npu_cmdq.v \
           $(NPU_RTL_DIR)/npu_sram_dp_bank.v \
           $(NPU_RTL_DIR)/npu_sram.v \
           $(NPU_RTL_DIR)/npu_sram_wide.v \
           $(NPU_RTL_DIR)/npu_act_pool.v \
           $(NPU_RTL_DIR)/npu_dma.v \
           $(NPU_RTL_DIR)/npu_wb_to_axi4.v \
           $(NPU_RTL_DIR)/npu_ctrl.v \
           $(NPU_RTL_DIR)/npu_param_cache.v \
           $(NPU_RTL_DIR)/npu_vec_alu.v \
           $(NPU_RTL_DIR)/npu_compute.v \
           $(NPU_RTL_DIR)/npu_top.v \
           wb_ddr_timing_bridge.v

# Verilator flags
VERILATOR_FLAGS = --cc --exe -O3 \
    -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-UNUSEDSIGNAL \
    -Wno-UNOPTFLAT -Wno-COMBDLY -Wno-LATCH -Wno-CASEINCOMPLETE \
    --top-module $(VERILOG_TOP) \
    --Mdir $(OBJ_DIR) \
    -I$(NPU_INC_DIR) \
    +define+HAS_INT16=$(HAS_INT16) \
    +define+ACC_WIDTH=$(ACC_WIDTH) \
    +define+SYNTHESIS

SIM_PLUSARGS ?=
ifeq ($(DDR_TIMING),0)
SIM_PLUSARGS += +ddr_ideal=1
endif

VERILATOR_FLAGS += +define+IFM_KB=$(IFM_KB)
VERILATOR_FLAGS += +define+OFM_KB=$(OFM_KB)
VERILATOR_FLAGS += +define+WGT_KB=$(WGT_KB)
VERILATOR_FLAGS += +define+POOL_BANK_KB=$(POOL_BANK_KB)
VERILATOR_FLAGS += +define+PARAM_KB=$(PARAM_KB)
VERILATOR_FLAGS += +define+DMA_BUS_WIDTH=$(DMA_BUS_WIDTH)
VERILATOR_FLAGS += +define+DDR_TIMING_DEFAULT=1
ifneq ($(HAS_INT16),1)
OBJ_DIR := $(OBJ_DIR)_i8
endif
ifneq ($(PPU_LANES),16)
OBJ_DIR := $(OBJ_DIR)_p$(PPU_LANES)
endif
VERILATOR_FLAGS += +define+PPU_LANES=$(PPU_LANES)
VERILATOR_FLAGS += +define+WGT_ALIGN_64B=$(WGT_ALIGN_64B)
VERILATOR_FLAGS += +define+CH_ALIGN_4B=$(CH_ALIGN_4B)
VERILATOR_FLAGS += +define+CH_ALIGN_16B=$(CH_ALIGN_16B)
VERILATOR_FLAGS += +define+DMA_ALIGN_16B=$(DMA_ALIGN_16B)
VERILATOR_FLAGS += +define+HAS_BILINEAR_RESIZE=$(HAS_BILINEAR_RESIZE)
VERILATOR_FLAGS += +define+HAS_DECONV=$(HAS_DECONV)
VERILATOR_FLAGS += +define+HAS_MUL=$(HAS_MUL)
VERILATOR_FLAGS += +define+HAS_SUPER_BLOCK=$(HAS_SUPER_BLOCK)
VERILATOR_FLAGS += +define+HAS_HW_TILING=$(HAS_HW_TILING)
ifneq ($(HAS_PERF_HIST),)
VERILATOR_FLAGS += +define+HAS_PERF_HIST=$(HAS_PERF_HIST)
endif
TARGET ?= $(HW_TARGET)
ifneq ($(TARGET),)
VERILATOR_FLAGS += +define+$(TARGET)
endif

# Debug defines (enabled when DEBUG=1)
ifeq ($(DEBUG),1)
VERILATOR_FLAGS += +define+DBG_ROW
endif

# VCD tracing (enabled when VCD=1)
ifeq ($(VCD),1)
VERILATOR_FLAGS += --trace --trace-depth 5 -CFLAGS -DVCD_TRACE
endif

# Owlet Visual Profiler hardware timeline tracing (enabled when PROFILE=1)
PROFILE_DIR = ../../profiler/capture
ifeq ($(PROFILE),1)
OBJ_DIR := $(OBJ_DIR)_prof
VERILATOR_FLAGS += $(PROFILE_DIR)/owlet_trace.vlt \
    -CFLAGS -DPROFILE_TRACE \
    -CFLAGS -DPROFILE_DMA_BUS_WIDTH=$(DMA_BUS_WIDTH) \
    -CFLAGS -I$(abspath $(PROFILE_DIR))
endif

.PHONY: all build run clean generate

all: run

# Step 1: Generate SoC Verilog (regenerates when npu_soc.py / npu_core.py changes)
generate: $(GATEWARE)

$(GATEWARE): ../litex/npu_soc.py ../litex/npu_core.py
	@echo "Generating SoC Verilog (DMA_BUS_WIDTH=$(DMA_BUS_WIDTH))..."
	cd ../litex && python3 npu_soc.py --build --dma-bus-width $(DMA_BUS_WIDTH) --output-dir $(abspath $(BUILD_DIR))

# Step 2: Verilate and compile
build: $(GATEWARE)
	@echo "Verilating SoC..."
	verilator $(VERILATOR_FLAGS) \
		$(GATEWARE) $(VEXRISCV) $(NPU_SRCS) \
		sim_main.cpp
	@echo "Compiling Verilator model..."
	$(MAKE) -C $(OBJ_DIR) -f V$(VERILOG_TOP).mk V$(VERILOG_TOP)

# Step 3: Run simulation (DDR_TIMING=1 realistic DDR4 by default; DDR_TIMING=0 for ideal SRAM)
run: build
	@echo "Running SoC simulation..."
	./$(OBJ_DIR)/V$(VERILOG_TOP) $(SIM_PLUSARGS)

clean:
	rm -rf $(OBJ_DIR)
