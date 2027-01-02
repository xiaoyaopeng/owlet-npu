# Owlet NPU — Ultra96-V2 Target Makefile
# SPDX-License-Identifier: Apache-2.0
#
# Usage:
#   make ultra96-gen     # Generate Ultra96-V2 LiteX/Vivado project (no Vivado needed)
#   make ultra96-synth   # Vivado synthesis only (2020.1 through 2025.2)
#   make ultra96-build   # Full Vivado bitstream build (later; same Vivado)
#   make ultra96-xsa     # Export PS hardware handoff (XSA) for Vitis / FSBL
#   make ultra96-ps      # Build the A53 bring-up ELF
#   make ultra96-boot    # Build FSBL/PMUFW and pack BOOT.BIN
#   make clean           # Remove generated build outputs

# Board default is the compact INT8 preset. Override with CONFIG=default if needed.
CONFIG ?= ultra96_int8
include ../../configs/load.mk

GATEWARE := build/xilinx_ultra96_v2/gateware
PS_BUILD := build/ps
XSA      := $(GATEWARE)/ultra96_npu.xsa
BIT      := $(GATEWARE)/xilinx_ultra96_v2.bit
OP_ARGS  := --has-bilinear-resize $(HAS_BILINEAR_RESIZE) --has-deconv $(HAS_DECONV) --has-mul $(HAS_MUL) \
            --has-super-block $(HAS_SUPER_BLOCK) --has-hw-tiling $(HAS_HW_TILING) --ch-align-16b $(CH_ALIGN_16B) \
            $(if $(HAS_PERF_HIST),--has-perf-hist $(HAS_PERF_HIST),)
# settings64.sh may leave XILINX_VITIS unexported, so fall back to the vitis binary.
ifeq ($(XILINX_VITIS),)
XILINX_VITIS := $(abspath $(dir $(shell command -v vitis 2>/dev/null))/..)
endif
ESW_REPO ?= $(XILINX_VITIS)/data/embeddedsw

.PHONY: ultra96-gen ultra96-synth ultra96-build ultra96-xsa ultra96-ps ultra96-boot clean

ultra96-gen:
	python3 ultra96_npu.py --build --no-compile-gateware --no-compile-software \
		--cpu-type zynqmp --no-uart \
		--sys-clk-freq $(SYS_CLK_FREQ) \
		--dma-bus-width $(ULTRA96_DMA_BUS_WIDTH) --dma-bus-proto $(ULTRA96_DMA_PROTO) \
		--ppu-lanes $(PPU_LANES) --has-int16 $(HAS_INT16) $(OP_ARGS) \
		--wgt-align-64b $(WGT_ALIGN_64B) --ch-align-4b $(CH_ALIGN_4B) --dma-align-16b $(DMA_ALIGN_16B) \
		--vivado-max-threads $(VIVADO_MAX_THREADS)

ultra96-synth: ultra96-gen
	python3 vivado_synth_only.py $(GATEWARE)/xilinx_ultra96_v2.tcl
	@command -v vivado >/dev/null 2>&1 || { \
		echo "Vivado is not on PATH."; \
		echo "Install Vivado 2020.1 through 2025.2, then re-run make ultra96-synth."; \
		echo "Synthesis-only script is ready: $(GATEWARE)/xilinx_ultra96_v2_synth_only.tcl"; \
		exit 1; }
	@version=$$(vivado -version | head -n 1); \
	echo "$$version"; \
	case "$$version" in \
		*v2026*|*v2027*|*v2028*|*v2029*) \
			echo "ultra96-synth expects Vivado 2025.2 or earlier."; \
			exit 1 ;; \
	esac
	cd $(GATEWARE) && vivado -mode batch -source xilinx_ultra96_v2_synth_only.tcl

ultra96-build:
	python3 ultra96_npu.py --build --no-compile-software \
		--cpu-type zynqmp --no-uart \
		--sys-clk-freq $(SYS_CLK_FREQ) \
		--dma-bus-width $(ULTRA96_DMA_BUS_WIDTH) --dma-bus-proto $(ULTRA96_DMA_PROTO) \
		--ppu-lanes $(PPU_LANES) --has-int16 $(HAS_INT16) $(OP_ARGS) \
		--wgt-align-64b $(WGT_ALIGN_64B) --ch-align-4b $(CH_ALIGN_4B) --dma-align-16b $(DMA_ALIGN_16B) \
		--vivado-max-threads $(VIVADO_MAX_THREADS)

ultra96-xsa:
	@command -v vivado >/dev/null 2>&1 || { \
		echo "Vivado is not on PATH."; \
		exit 1; }
	@test -f $(BIT) || { \
		echo "Missing $(BIT). Run make ultra96-build first."; \
		exit 1; }
	vivado -mode batch -source vivado_export_xsa.tcl -tclargs $(abspath build/ps_handoff) $(abspath $(XSA))
	@python3 -c "import zipfile,sys; z=zipfile.ZipFile('$(XSA)'); names=set(z.namelist()); \
		need=('psu_init.c','psu_init.tcl'); \
		missing=[n for n in need if n not in names]; \
		hwh=[n for n in names if n.endswith('.hwh')]; \
		sys.exit('XSA missing hardware handoff' if (missing or not hwh) else 0)"

ultra96-ps:
	@command -v aarch64-none-elf-gcc >/dev/null 2>&1 || { \
		echo "aarch64-none-elf-gcc is not on PATH."; \
		echo "Install the AArch64 bare-metal GNU toolchain, then re-run make ultra96-ps."; \
		exit 1; }
	$(MAKE) -C ps BUILD=$(abspath $(PS_BUILD))

ultra96-boot: ultra96-xsa ultra96-ps
	@command -v empyro >/dev/null 2>&1 || { \
		echo "empyro is not on PATH. Source Vitis settings64.sh first."; \
		exit 1; }
	@command -v sdtgen >/dev/null 2>&1 || { \
		echo "sdtgen is not on PATH. Source Vitis/Vivado settings64.sh first."; \
		exit 1; }
	@command -v bootgen >/dev/null 2>&1 || { \
		echo "bootgen is not on PATH."; \
		exit 1; }
	@if ! command -v mb-gcc >/dev/null 2>&1 && \
	   ! { [ -n "$$XILINX_VITIS" ] && [ -x "$$XILINX_VITIS/../gnu/microblaze/lin/bin/mb-gcc" ]; }; then \
		echo "mb-gcc is not on PATH. Source Vitis settings64.sh first."; \
		exit 1; \
	fi
	@test -n "$(ESW_REPO)" || { \
		echo "Set ESW_REPO to the Vitis embeddedsw directory."; \
		echo "Example: make ultra96-boot ESW_REPO=\$$XILINX_VITIS/data/embeddedsw"; \
		exit 1; }
	mkdir -p $(PS_BUILD)
	@if ! command -v mb-gcc >/dev/null 2>&1; then \
		export PATH="$$XILINX_VITIS/../gnu/microblaze/lin/bin:$$PATH"; \
	fi; \
	python3 ps/build_boot.py --xsa $(abspath $(XSA)) \
		--sdt-dir $(abspath build/sdt) --esw-dir $(abspath build/esw) \
		--out-dir $(abspath $(PS_BUILD)) --repo $(abspath $(ESW_REPO))
	cp $(BIT) $(PS_BUILD)/ultra96_npu.bit
	cp ps/boot.bif $(PS_BUILD)/boot.bif
	cd $(PS_BUILD) && bootgen -arch zynqmp -image boot.bif -o BOOT.BIN -w
	@ls -l $(PS_BUILD)/fsbl.elf $(PS_BUILD)/pmufw.elf $(PS_BUILD)/ultra96_a53.elf $(PS_BUILD)/BOOT.BIN

clean:
	rm -rf build
