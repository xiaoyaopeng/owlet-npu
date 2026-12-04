# Owlet NPU — FPGA Synthesis & ZC706 Bring-up Guide

This directory contains the reproducible **Xilinx 7-Series (`xc7`) Yosys FPGA synthesis flow** (`synth_fpga.ys`, `Makefile`) and the **LiteX + VexRiscv ZC706 (`XC7Z045-2FFG900`)** target scaffolding (`zc706_npu.py`, `xilinx_zc706.py`).

---

## 1. Quick Commands

```bash
cd soc/fpga

# 1. Full-chip zero-black-box Xilinx 7-Series synthesis (Yosys, 32-bit Wishbone DMA)
make synth-xc7

#    Or 128-bit AXI4 DMA configuration
make synth-xc7 DMA_BUS_WIDTH=128 DMA_BUS_PROTO=1

# 2. Generate LiteX / Vivado project files for ZC706 (no Vivado installation required)
make zc706-gen                     # 32-bit shared Wishbone + 512 KiB BRAM
make zc706-gen DMA_BUS_WIDTH=128   # Dual-tier 32-bit CPU + 128-bit wide BRAM

# 3. Run full Vivado synthesis / P&R / bitstream generation (requires Vivado >= 2020.1)
make zc706-build
```

> `NPUCore(..., sim_ddr_bridge=False)` in `soc/litex/npu_core.py` bypasses the simulation-only `wb_ddr_timing_bridge.v` and connects `npu_top`'s Wishbone Master directly to the synthesizable LiteX interconnect (CSR slave at `0x8000_0000`, DMA master, and IRQ).

---

## 2. Xilinx 7-Series (`xc7`) Synthesis Results (Yosys 0.65, Zero Black Boxes)

Configuration: `ARRAY_SIZE=8`, `MAC_LANES=64`, `PPU_LANES=16`, `SPAD_KB=172` (`160 KiB` unified `10x16 KiB` elastic pool + `12 KiB PARAM`), `ACC_WIDTH=44`, `DMA_BUS_WIDTH=32`, `DMA_BUS_PROTO=0`, `-DSYNTHESIS`.

- **Design check (`check -noinit`)**: **`0 problems`** (`0` latches, `0` black boxes, `0` hardware dividers)
- **Memory inference**:
  - **100% of 172 KiB Scratchpad SRAM** (`10 x 16` subbanks in `npu_sram_wide` + `16` subbanks in `npu_sram`) mapped natively to **`176 RAMB36E1`** hard Block RAMs;
  - **100% of 192 row-engine 1D bank buffers** (`64 wrow_mem` + `64 avec_mem` + `64 abuf_mem` inside `npu_compute.g_row_lanes`) mapped natively to distributed LUTRAM (**`1,728 RAM32M + 576 RAM64M`**), zero FF fallback.
- **DSP inference**: **`159 DSP48E1`** (`111` in `npu_compute` + `48` across `16 x npu_ppu`).

### Per-Module Resource Breakdown (`npu_top`, `xc7`)

| Module | Instances | Logic LUTs (`LUT1-6`) | LUTRAM (`RAM32M/64M`) | Flip-Flops (`FF`) | `CARRY4` | `DSP48E1` | `RAMB36E1` |
|--------|----------:|----------------------:|----------------------:|------------------:|---------:|----------:|-----------:|
| `npu_compute` | 1 | `216,165` | `2,304` (`1,728+576`) | `19,724` | `5,383` | `111` | `0` |
| `npu_sram_wide` | 10 | `60,990` | `0` | `230` | `1,260` | `0` | `160` |
| `npu_act_pool` | 1 | `48,937` | `0` | `57` | `59` | `0` | `0` |
| `npu_ctrl` | 1 | `12,049` | `0` | `2,246` | `698` | `0` | `0` |
| `npu_ppu` | 16 | `11,968` | `0` | `4,512` | `704` | `48` | `0` |
| `npu_csr` | 1 | `7,587` | `0` | `8,555` | `60` | `0` | `0` |
| `npu_dma` | 2 | `4,588` | `0` | `2,988` | `534` | `0` | `0` |
| `npu_sram` | 1 | `2,980` | `0` | `24` | `114` | `0` | `16` |
| `npu_top` (glue) | 1 | `2,345` | `0` | `591` | `153` | `0` | `0` |
| `npu_cmdq` | 1 | `839` | `0` | `810` | `59` | `0` | `0` |
| `npu_ppu_bank` | 1 | `126` | `0` | `0` | `0` | `0` | `0` |
| **Total (`npu_top`)** | — | **`368,574`** (`313,080` Yosys Est. LCs) | **`2,304`** (`= 9,216` LUT6) | **`39,737`** | **`9,024`** | **`159`** | **`176`** |

*(Additional primitives: `35,140 MUXF7`, `5,789 MUXF8`. Generic RTL synthesis baseline `make -C rtl syn`: `47,632` cells for `32b WB`, `48,945` cells for `128b AXI4`, `$mul = 124`, `$div = 0`, `$mod = 0`, `$dlatch = 0`.)*

---

## 3. Target FPGA Device Fit & LUT Optimization Roadmap

| Target Device / Board | Available LUT | Available FF | Available BRAM36 | Available DSP | Owlet NPU Utilization (Yosys `xc7` Baseline) |
|-----------------------|--------------:|-------------:|-----------------:|--------------:|----------------------------------------------|
| **Xilinx VCU118 (`XCVU9P`)** | `1,182,240` | `2,364,480` | `2,160` | `6,840` | Est. LCs `26.5%`, FF `1.7%`, BRAM `8.1%`, DSP `2.3%` — **fits as-is** |
| **Xilinx KCU116 / KU115 (`XCKU115`)** | `663,360` | `1,326,720` | `2,160` | `5,520` | Est. LCs `47.2%`, FF `3.0%`, BRAM `8.1%`, DSP `2.9%` — **fits as-is** |
| **Xilinx ZCU106 (`XCZU7EV`)** | `230,400` | `460,800` | `312` (+`96` URAM) | `1,728` | FF `8.6%`, BRAM `56.4%`, DSP `9.2%`; LUTs require Vivado synthesis + LUT optimization below |
| **Xilinx ZC706 (`XC7Z045-2FFG900`)** | `218,600` | `437,200` | `545` | `900` | FF `9.1%`, BRAM `32.3%`, DSP `17.7%`; LUTs require Vivado synthesis + LUT optimization below |

### Actionable LUT Bottlenecks for Mid-Range Devices (`XC7Z045` / `XCZU7EV`)

The per-module breakdown shows that **`88.5%` of total LUTs** come from just three wide-bus multiplexer structures (while `npu_ctrl + npu_csr + npu_dma x2 + npu_ppu x16 + npu_cmdq + npu_sram + npu_top` combined total only `42,482` LUTs):

1. **`npu_compute` (`216,165` LUTs)**: per-lane dynamic 512-bit byte-alignment shifters replicated `64 x 3` times inside `g_row_lanes` for `wrow_mem / avec_mem / abuf_mem` writes, plus the `64:1` `abuf_rd_w` read crossbar. Sharing a single 512-bit byte-barrel rotator before `g_row_lanes` removes ~100k LUTs without changing cycle behavior.
2. **`npu_sram_wide` (`6,099 x 10 = 60,990` LUTs)** + **`npu_act_pool` (`48,937` LUTs)**: each `16 KiB` bank currently replicates its own 512-bit subbank word-rotation network, stacked behind a 10-bank 512-bit crossbar. Hoisting word rotation into `npu_act_pool` (3 shared rotators for IFM/OFM/WGT instead of 10 per-bank copies) cuts SRAM wrapper LUTs by >60%.
3. **Vivado vs Yosys LUT packing**: Yosys `synth_xilinx` without `LUT6_2` dual-output packing is typically `1.3x–1.5x` larger in LUT count than Vivado `synth_design` on wide mux networks.

---

## 4. ZC706 Staged Bring-up Plan

### M0: BRAM-only Minimal Bring-up
- **Configuration**: VexRiscv + Owlet NPU (`sim_ddr_bridge=False`) + UART + `512 KiB` BRAM main RAM @ `100 MHz` (`zc706_npu.py`).
- **Pins required**: `clk200_p/n`, `serial_tx/rx`, `cpu_reset`, `user_led` (fill in `TODO-VERIFY` pins in `xilinx_zc706.py` from the official Xilinx ZC706 Master XDC / UG954 before running `make zc706-build`).
- **Pass criteria**: Upload single-layer Conv2D test over UART -> NPU completes via CSR/IRQ -> output matches `csim` bit-exact and `PERF_CNT` matches Verilator simulation cycle-for-cycle.

### M1: LiteDRAM DDR3 Full-Network Execution
- Populate ZC706 SODIMM DDR3 pins (`MT8JTF12864`, 1 GiB, banks 33–35) and instantiate LiteDRAM 7-Series PHY in `zc706_npu.py`.
- Run public benchmark models (**MobileNetV2**, **YOLO-Tiny**, **ResNet-18** in INT8/INT16) end-to-end with hardware `CMDQ_START` and verify bit-exact outputs against `csim`.

### M2: Timing Closure & RTOS Driver Validation
- Close STA timing at target frequency (record Vivado `Fmax` and power report) and validate interrupt-driven bare-metal / FreeRTOS driver flows in `driver/`.
