# Owlet NPU — FPGA Synthesis & ZC706 Target Makefile
# SPDX-License-Identifier: Apache-2.0
#
# Usage:
#   make synth-xc7                         # Yosys xc7 FPGA synthesis (32-bit Wishbone)
#   make synth-xc7 DMA_BUS_WIDTH=128 DMA_BUS_PROTO=1  # 128-bit AXI4 synthesis
#   make zc706-gen                         # Generate ZC706 LiteX/Vivado project (no Vivado needed)
#   make zc706-gen DMA_BUS_WIDTH=128       # Generate ZC706 dual-tier 128-bit BRAM SoC
#   make zc706-build                       # Full Vivado bitstream build (requires Vivado)
#   make clean                             # Remove generated logs & build outputs

ARRAY_SIZE    ?= 8
SPAD_KB       ?= 172
ACC_WIDTH     ?= 44
DMA_BUS_WIDTH ?= 32
DMA_BUS_PROTO ?= 0
SYS_CLK_FREQ  ?= 100e6

DMA_PROTO_FLAG = $(if $(filter 1 axi4,$(DMA_BUS_PROTO)),-DDMA_AXI4 -DDMA_BUS_PROTO=1,-DDMA_BUS_PROTO=0)
HW_DEFINES     = -DARRAY_SIZE=$(ARRAY_SIZE) -DSPAD_KB=$(SPAD_KB) -DACC_WIDTH=$(ACC_WIDTH) \
                 -DDMA_BUS_WIDTH=$(DMA_BUS_WIDTH) $(DMA_PROTO_FLAG)

SYNTH_LOG     ?= synth_xc7_w$(DMA_BUS_WIDTH)_p$(DMA_BUS_PROTO).log

.PHONY: synth-xc7 zc706-gen zc706-build clean

synth-xc7:
	@echo "Running Yosys Xilinx 7-Series (xc7) synthesis (BUS_W=$(DMA_BUS_WIDTH), PROTO=$(DMA_BUS_PROTO))..."
	yosys $(HW_DEFINES) -s synth_fpga.ys > $(SYNTH_LOG) 2>&1 || { tail -n 40 $(SYNTH_LOG); exit 1; }
	@echo "=== Xilinx 7-Series Resource Summary (design hierarchy) ==="
	@awk '/=== design hierarchy ===/{flag=1} /Executing CHECK/{flag=0} flag' $(SYNTH_LOG)
	@grep -E "Found and reported|Estimated number of LCs" $(SYNTH_LOG) | tail -n 5
	@echo "Full log saved to $(SYNTH_LOG)"

zc706-gen:
	python3 zc706_npu.py --build --no-compile-gateware --no-compile-software \
		--sys-clk-freq $(SYS_CLK_FREQ) --dma-bus-width $(DMA_BUS_WIDTH)

zc706-build:
	python3 zc706_npu.py --build --sys-clk-freq $(SYS_CLK_FREQ) --dma-bus-width $(DMA_BUS_WIDTH)

clean:
	rm -rf build synth_xc7_*.log
