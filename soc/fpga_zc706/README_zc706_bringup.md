# Owlet NPU — FPGA Synthesis & ZC706 Bring-up Guide

This directory contains the reproducible **Xilinx 7-Series (`xc7`) Yosys FPGA synthesis flow** (`synth_fpga.ys`, `Makefile`) and the **LiteX + VexRiscv ZC706 (`XC7Z045-2FFG900`)** target scaffolding (`zc706_npu.py`, `xilinx_zc706.py`).

---

## 1. Quick Commands

```bash
cd soc/fpga_zc706

# 1. Full-chip zero-black-box Xilinx 7-Series synthesis (Yosys, 32-bit Wishbone DMA)
make synth-xc7

#    Or 128-bit AXI4 DMA configuration
make synth-xc7 DMA_BUS_WIDTH=128 DMA_BUS_PROTO=1

# 2. Functional SoC simulation (Verilator). Logs and objects stay under soc/.
make zc706-sim

# 3. Generate the LiteX / Vivado project (no Vivado required)
make zc706-gen                     # 32-bit shared Wishbone + 512 KiB BRAM
make zc706-gen DMA_BUS_WIDTH=128   # Dual-tier 32-bit CPU + 128-bit wide BRAM

# 4. Vivado synthesis only. Stops after the post-synthesis checkpoint.
#    Vivado 2020.1 through 2025.2, 30-day Enterprise license (XC7Z045).
#    Does not place, route, or write a bitstream.
make zc706-synth

# 5. Later: full place, route and bitstream on that same Vivado
make zc706-build
```

> `NPUCore(..., sim_ddr_bridge=False)` in `soc/litex/npu_core.py` bypasses the simulation-only `wb_ddr_timing_bridge.v` and connects `npu_top`'s Wishbone Master directly to the synthesizable LiteX interconnect (CSR slave at `0x8000_0000`, DMA master, and IRQ).

---

## 2. Xilinx 7-Series (`xc7`) Synthesis Results (Yosys, Zero Black Boxes)

Current full-chip result after the v0.0.2 storage wrappers and constant-slice muxes (`ARRAY_SIZE=8`, `SPAD_KB=172`, 32-bit Wishbone, `-DTARGET_FPGA_XILINX`): **159,181 Yosys Est. LCs** (72.8% of the XC7Z045 218,600 LUT budget), **176 RAMB36E1**, **159 DSP48E1**, `check` reports 0 problems. The design fits ZC706 on the Yosys estimate. Vivado `LUT6_2` packing is still expected to come in lower.

The table below is the **pre-optimization baseline** kept for comparison. Do not use it as the current fit.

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

## 3. Target FPGA Device Fit

| Target Device / Board | Available LUT | Available FF | Available BRAM36 | Available DSP | Owlet NPU Utilization (Yosys `xc7`, v0.0.2) |
|-----------------------|--------------:|-------------:|-----------------:|--------------:|----------------------------------------------|
| **Xilinx VCU118 (`XCVU9P`)** | `1,182,240` | `2,364,480` | `2,160` | `6,840` | Est. LCs `13.5%`, BRAM `8.1%`, DSP `2.3%` — **fits** |
| **Xilinx KCU116 / KU115 (`XCKU115`)** | `663,360` | `1,326,720` | `2,160` | `5,520` | Est. LCs `24.0%`, BRAM `8.1%`, DSP `2.9%` — **fits** |
| **Xilinx ZCU106 (`XCZU7EV`)** | `230,400` | `460,800` | `312` (+`96` URAM) | `1,728` | Est. LCs `69.1%`, BRAM `56.4%`, DSP `9.2%` — **fits on the Yosys estimate** |
| **Xilinx ZC706 (`XC7Z045-2FFG900`)** | `218,600` | `437,200` | `545` | `900` | Est. LCs `72.8%` (`159,181`), BRAM `32.3%` (`176`), DSP `17.7%` (`159`) — **fits; M0 pinout is filled** |

The shared byte rotators, target-platform memories, and constant-slice muxes that used to be listed here as future work landed in v0.0.2. The per-module table in section 2 is the baseline from before that work. Yosys still does not pack `LUT6_2`, so a Vivado run on the same netlist should report fewer LUTs than 159,181.

---

## 4. ZC706 Staged Bring-up Plan

### Board demo: DDR3, JTAG in, JTAG console
- **Clocks**: the board oscillator is 200 MHz. The CPU, UART, JTAGBone and DDR controller run at 100 MHz, which produces a 400 MHz CK (DDR3-800). The NPU is in its own 50 MHz domain. NPU RTL is not modified for this step. LED0 lights while the PLL is locked.
- **Memory**: PL DDR3 SODIMM (`MT8JTF12864`, 1 GiB) replaces the BRAM main RAM. The CPU is VexRiscv (`standard`, RV32IM). Main RAM stays at `0x40000000`, which is the address the firmware already uses. There is no L2 cache, so a JTAG write is visible to the NPU DMA port after the CPU flushes its data cache.
- **Console**: LiteX UART crossover on the PROG JTAG port. Start `litex_server --jtag --jtag-config openocd_zc706.cfg --jtag-chain 1`, then `litex_term crossover --csr-csv build/xilinx_zc706/csr.csv`. The on-board USB-UART and the JA Pmod are unused.
- **Load path**: BIOS in ROM trains DDR and stops at the `litex>` prompt. `load_ddr.py` writes three things over the PROG-port JTAGBone: firmware at `0x40000000`, the model blob at `0x40010000`, and a doorbell `1` at `0x4000F000`. On the JTAG console, `boot 0x40000000` starts the firmware. It runs the blob and prints `RESULT`. Writing `1` to the doorbell reruns chained verification; writing `N >= 2` runs `1` warmup + `N` timed autonomous `CMDQ` frames measured on-chip with 100 MHz `timer0` without retraining DDR.
- **Build**: `make zc706-build` (128-bit DMA, `--sys-clk-freq 100e6`, `--npu-clk-freq 50e6`).

### On-Board Verification Results (ZC706 Silicon, 50 MHz NPU / 100 MHz SoC)

![ZC706 board running the NPU SoC over the on-board JTAG port](zc706_bringup.jpg)

- **Implementation**: Vivado place-and-route closed all timing constraints (`WNS +1.380 ns` on 100 MHz `sys_clk`, `+1.461 ns` on 50 MHz `npu_clk`, `WHS +0.059 ns`, 0 routing errors).
- **DDR3-800 Bring-up**: 1 GiB 64-bit SODIMM passed write leveling, write latency calibration, DQ-DQS training, and read leveling across all 8 byte lanes (`m0`–`m7`), followed by `Memtest OK` (2.0 MiB).
- **End-to-End INT8 Inference (Autonomous `CMDQ`, 1 warmup + 5 timed frames on 100 MHz `timer0`)**:

| Public Model | Input | Layers | Golden Check | Latency (`pure_cmdq`) | Throughput (50 MHz NPU) |
|--------------|-------|-------:|--------------|----------------------:|------------------------:|
| **YOLO-Tiny** (`model_c_int8`) | `416x416` | 17 | **PASS** (17/17 bit-exact) | `397.16 ms` | **2.52 FPS** |
| **MobileNetV2** (`model_s_int8`) | `224x224` | 64 (9 super-blocks) | **PASS** (1,000 logits bit-exact) | `297.21 ms` | **3.36 FPS** |
| **ResNet-18** (`model_e_int8`) | `224x224` | 31 | **PASS** (1,000 logits bit-exact) | `1407.40 ms` | **0.71 FPS** |

### M0 notes (superseded by the DDR demo)
- **Configuration**: VexRiscv + Owlet NPU (`sim_ddr_bridge=False`) + UART. `CPU_RESET` (active-high) resets the PLL. LED0 lights while the PLL is locked.
- **Pins** in `xilinx_zc706.py` (M0 set; DDR3 stays out until M1):

| Signal | Pin | IOSTANDARD | Board net |
|--------|-----|------------|-----------|
| `clk200_p` / `clk200_n` | H9 / G9 | DIFF_SSTL15 | Fixed 200 MHz SYSCLK, bank 33 (1.5 V) |
| `serial_tx` / `serial_rx` | AB21 / AK21 | LVCMOS25 | JA Pmod pin 3 / pin 2 |
| `cpu_reset` | A8 | LVCMOS15 | PL CPU_RESET, active-high |
| `user_led0` | Y21 | LVCMOS25 | GPIO LED 0, on when MMCM locked |

- **Console**: the on-board USB-UART bridge is connected to PS MIO and does not reach the PL. Use a USB-UART Pmod on JA (pin 2 = FPGA RX, pin 3 = FPGA TX, GND on pin 5). LiteX `--uart-name=crossover` plus JTAG is the other console path and does not use these pins.
- **This step**: `make zc706-sim`, then `make zc706-synth` on Vivado 2020.1 through 2025.2 with the 30-day Enterprise license. Synthesis writes a checkpoint and utilization report under `soc/fpga_zc706/build/` and stops. Place-and-route is `make zc706-build`, later.
- **Pass criteria**: Upload single-layer Conv2D test over UART -> NPU completes via CSR/IRQ -> output matches `csim` bit-exact and `PERF_CNT` matches Verilator simulation cycle-for-cycle.

### M1: LiteDRAM DDR3 Full-Network Execution
- Populate ZC706 SODIMM DDR3 pins (`MT8JTF12864`, 1 GiB, banks 33–35) and instantiate LiteDRAM 7-Series PHY in `zc706_npu.py`.
- Run public benchmark models (**MobileNetV2**, **YOLO-Tiny**, **ResNet-18** in INT8/INT16) end-to-end with hardware `CMDQ_START` and verify bit-exact outputs against `csim`.

### M2: Timing Closure & RTOS Driver Validation
- Close STA timing at target frequency (record Vivado `Fmax` and power report) and validate interrupt-driven bare-metal / FreeRTOS driver flows in `driver/`.
