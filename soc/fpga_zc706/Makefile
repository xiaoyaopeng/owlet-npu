# Owlet NPU — FPGA Synthesis & ZC706 Target Makefile
# SPDX-License-Identifier: Apache-2.0
#
# Usage:
#   make synth-xc7                         # Yosys xc7 FPGA synthesis (32-bit Wishbone)
#   make synth-xc7 DMA_BUS_WIDTH=128 DMA_BUS_PROTO=1  # 128-bit AXI4 synthesis
#   make zc706-gen                         # Generate ZC706 LiteX/Vivado project (no Vivado needed)
#   make zc706-gen DMA_BUS_WIDTH=128       # Generate ZC706 dual-tier 128-bit BRAM SoC
#   make zc706-sim                         # Verilator SoC simulation (outputs stay under soc/)
#   make zc706-synth                       # Vivado synthesis only (2020.1 through 2025.2)
#   make zc706-build                       # Full Vivado bitstream build (later; same Vivado)
#   make clean                             # Remove generated logs & build outputs

# Configuration loaded from configs/$(CONFIG).mk (override on CLI)
include ../../configs/load.mk

GATEWARE      := build/xilinx_zc706/gateware

DMA_PROTO_FLAG = $(if $(filter 1 axi4,$(DMA_BUS_PROTO)),-DDMA_AXI4 -DDMA_BUS_PROTO=1,-DDMA_BUS_PROTO=0)
PERF_HIST_FLAG = $(if $(HAS_PERF_HIST),-DHAS_PERF_HIST=$(HAS_PERF_HIST),)
OP_ARGS        = --has-bilinear-resize $(HAS_BILINEAR_RESIZE) --has-deconv $(HAS_DECONV) --has-mul $(HAS_MUL) \
                 --has-super-block $(HAS_SUPER_BLOCK) --has-hw-tiling $(HAS_HW_TILING) --ch-align-16b $(CH_ALIGN_16B) \
                 $(if $(HAS_PERF_HIST),--has-perf-hist $(HAS_PERF_HIST),)
HW_DEFINES     = -DHAS_INT16=$(HAS_INT16) -DARRAY_SIZE=$(ARRAY_SIZE) -DSPAD_KB=$(SPAD_KB) -DACC_WIDTH=$(ACC_WIDTH) \
                 -DPPU_LANES=$(PPU_LANES) -DDMA_BUS_WIDTH=$(DMA_BUS_WIDTH) $(DMA_PROTO_FLAG) \
                 -DWGT_ALIGN_64B=$(WGT_ALIGN_64B) -DCH_ALIGN_4B=$(CH_ALIGN_4B) -DCH_ALIGN_16B=$(CH_ALIGN_16B) -DDMA_ALIGN_16B=$(DMA_ALIGN_16B) \
                 -DHAS_BILINEAR_RESIZE=$(HAS_BILINEAR_RESIZE) -DHAS_DECONV=$(HAS_DECONV) -DHAS_MUL=$(HAS_MUL) \
                 -DHAS_SUPER_BLOCK=$(HAS_SUPER_BLOCK) -DHAS_HW_TILING=$(HAS_HW_TILING) $(PERF_HIST_FLAG)

SYNTH_LOG     ?= synth_xc7_w$(DMA_BUS_WIDTH)_p$(DMA_BUS_PROTO).log

.PHONY: synth-xc7 zc706-gen zc706-sim zc706-synth zc706-build clean

synth-xc7:
	@echo "Running Yosys Xilinx 7-Series (xc7) synthesis (BUS_W=$(DMA_BUS_WIDTH), PROTO=$(DMA_BUS_PROTO))..."
	yosys $(HW_DEFINES) -s synth_fpga.ys > $(SYNTH_LOG) 2>&1 || { tail -n 40 $(SYNTH_LOG); exit 1; }
	@echo "=== Xilinx 7-Series Resource Summary (design hierarchy) ==="
	@awk '/=== design hierarchy ===/{flag=1} /Executing CHECK/{flag=0} flag' $(SYNTH_LOG)
	@grep -E "Found and reported|Estimated number of LCs" $(SYNTH_LOG) | tail -n 5
	@echo "Full log saved to $(SYNTH_LOG)"

zc706-gen:
	python3 zc706_npu.py --build --no-compile-gateware --no-compile-software \
		--sys-clk-freq $(SYS_CLK_FREQ) --npu-clk-freq $(NPU_CLK_FREQ) \
		--dma-bus-width $(ZC706_DMA_BUS_WIDTH) --dma-bus-proto $(ZC706_DMA_PROTO) \
		--ppu-lanes $(PPU_LANES) --has-int16 $(HAS_INT16) $(OP_ARGS) \
		--wgt-align-64b $(WGT_ALIGN_64B) --ch-align-4b $(CH_ALIGN_4B) --dma-align-16b $(DMA_ALIGN_16B) \
		--vivado-max-threads $(VIVADO_MAX_THREADS)

zc706-sim:
	OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
		$(MAKE) -C ../sim run CONFIG=$(CONFIG) HAS_INT16=$(HAS_INT16) DMA_BUS_WIDTH=$(DMA_BUS_WIDTH) PPU_LANES=$(PPU_LANES) \
			HAS_BILINEAR_RESIZE=$(HAS_BILINEAR_RESIZE) HAS_DECONV=$(HAS_DECONV) HAS_MUL=$(HAS_MUL) \
			HAS_SUPER_BLOCK=$(HAS_SUPER_BLOCK) HAS_HW_TILING=$(HAS_HW_TILING) CH_ALIGN_16B=$(CH_ALIGN_16B) $(if $(HAS_PERF_HIST),HAS_PERF_HIST=$(HAS_PERF_HIST),)

zc706-synth: zc706-gen
	python3 vivado_synth_only.py $(GATEWARE)/xilinx_zc706.tcl
	@command -v vivado >/dev/null 2>&1 || { \
		echo "Vivado is not on PATH."; \
		echo "Install Vivado 2020.1 through 2025.2 with the 30-day Enterprise license, then re-run make zc706-synth."; \
		echo "Synthesis-only script is ready: $(GATEWARE)/xilinx_zc706_synth_only.tcl"; \
		exit 1; }
	@version=$$(vivado -version | head -n 1); \
	echo "$$version"; \
	case "$$version" in \
		*v2026*|*v2027*|*v2028*|*v2029*) \
			echo "zc706-synth expects Vivado 2025.2 or earlier."; \
			exit 1 ;; \
	esac
	cd $(GATEWARE) && vivado -mode batch -source xilinx_zc706_synth_only.tcl

zc706-build:
	python3 zc706_npu.py --build --sys-clk-freq $(SYS_CLK_FREQ) --npu-clk-freq $(NPU_CLK_FREQ) \
		--dma-bus-width $(ZC706_DMA_BUS_WIDTH) --dma-bus-proto $(ZC706_DMA_PROTO) \
		--ppu-lanes $(PPU_LANES) --has-int16 $(HAS_INT16) $(OP_ARGS) \
		--wgt-align-64b $(WGT_ALIGN_64B) --ch-align-4b $(CH_ALIGN_4B) --dma-align-16b $(DMA_ALIGN_16B) \
		--vivado-max-threads $(VIVADO_MAX_THREADS)

clean:
	rm -rf build synth_xc7_*.log
