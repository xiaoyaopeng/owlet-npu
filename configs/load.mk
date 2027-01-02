# Owlet NPU — Shared Config Loader (included by rtl/, soc/ Makefiles)
# SPDX-License-Identifier: Apache-2.0

CONFIG ?= default
_CFG_DIR := $(dir $(lastword $(MAKEFILE_LIST)))

ifneq ($(wildcard $(CONFIG)),)
  _CFG_FILE := $(CONFIG)
else ifneq ($(wildcard $(_CFG_DIR)$(CONFIG).mk),)
  _CFG_FILE := $(_CFG_DIR)$(CONFIG).mk
else
  $(error Unknown CONFIG='$(CONFIG)'. Available presets in configs/: $(basename $(filter-out load.mk,$(notdir $(wildcard $(_CFG_DIR)*.mk)))))
endif

include $(_CFG_FILE)

ifeq ($(filter show-config,$(MAKECMDGOALS)),show-config)
.PHONY: show-config
show-config:
	@echo "CONFIG=$(CONFIG) ($(_CFG_FILE))"
	@echo "  HW_TARGET=$(HW_TARGET)  HAS_INT16=$(HAS_INT16)  PPU_LANES=$(PPU_LANES)  ARRAY_SIZE=$(ARRAY_SIZE)  ACC_WIDTH=$(ACC_WIDTH)"
	@echo "  OPS: BILINEAR=$(HAS_BILINEAR_RESIZE)  DECONV=$(HAS_DECONV)  MUL=$(HAS_MUL)  PERF_HIST=$(or $(HAS_PERF_HIST),auto)"
	@echo "  CTRL: SUPER_BLOCK=$(HAS_SUPER_BLOCK)  HW_TILING=$(HAS_HW_TILING)"
	@echo "  ALIGN: WGT_64B=$(WGT_ALIGN_64B)  CH_4B=$(CH_ALIGN_4B)  CH_16B=$(CH_ALIGN_16B)  DMA_16B=$(DMA_ALIGN_16B)"
	@echo "  SPAD_KB=$(SPAD_KB) (IFM=$(IFM_KB) OFM=$(OFM_KB) WGT=$(WGT_KB) PARAM=$(PARAM_KB))"
	@echo "  DMA_BUS_WIDTH=$(DMA_BUS_WIDTH)  DMA_BUS_PROTO=$(DMA_BUS_PROTO)"
	@echo "  ZC706: BUS_W=$(ZC706_DMA_BUS_WIDTH) PROTO=$(ZC706_DMA_PROTO) SYS_CLK=$(SYS_CLK_FREQ) NPU_CLK=$(NPU_CLK_FREQ)"
	@echo "  SIM/FW: DDR_TIMING=$(DDR_TIMING) SUPER_BLOCK=$(SUPER_BLOCK) PERF_ONLY=$(PERF_ONLY) PROFILE=$(PROFILE)"
endif
