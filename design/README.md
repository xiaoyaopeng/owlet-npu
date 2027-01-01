# Owlet NPU Design Specifications

[中文版](README_CN.md)

Hardware architecture, microarchitecture datapath, offline `NPU1` binary format, CSR register map, and quick-start guides for the **Owlet NPU** neural network accelerator.

## Documents

| Document | Description |
|----------|-------------|
| [open_npu_overview.md](open_npu_overview.md) | Full-stack system map — ONNX -> CSIM -> VexRiscv SoC RTL, `npu_cmdq`, tiling, super-block fusion, and public benchmark matrix |
| [rtl_design_overview.md](rtl_design_overview.md) | Signal-level RTL implementation guide (`npu_top`, `npu_cmdq`, 64-lane Row, 16-lane PPU + shadow accumulators, `4 x 128-bit` 512-bit SRAM, synthesis & FPGA metrics) |
| [mac_array_and_datapath.md](mac_array_and_datapath.md) | 64-lane K-major Row Engine, 192 independent 1D LUTRAM banks (`wrow/abuf/avec`), 64-lane DW sliding-window reuse, and activation feed datapath |
| [interface-spec.md](interface-spec.md) | Authoritative offline `NPU1` binary format and descriptor layout specification (V1.4) |
| [npu-register-spec.md](npu-register-spec.md) | Complete CSR register map (`0x000-0x4AF`), `CMDQ` & Super-Block registers, performance counters, and programming examples (V1.4) |
| [hardware_contract.md](hardware_contract.md) | Authoritative hardware-software contract: max supported tensor/kernel/tiling dimensions, CSR bitwidth masks, S1/S2/S4 alignment, and SRAM limits |
| [QUICK_START.md](QUICK_START.md) | End-to-end quick-start guide covering runnable `examples/`, ONNX PTQ, CSIM, RTL cocotb, SoC Verilator + Visual Profiler, and FPGA synthesis |

## Key Hardware Specifications

- **Compute Core**: Unified 64-lane K-major MAC Row Engine (`64 MACs/cycle`, `12.8 GMAC/s` / `25.6 GOPS` @ `200 MHz`), executing Conv2D, FC, 64-lane Depthwise Conv2D (multi-pixel packing + 3x3 column-sliding window reuse), and native K-major Transposed Conv2D (`OP_DECONV`)
- **Post-Processing**: 16-lane time-multiplexed PPU (`PPU_LANES=16`, 4-stage pipeline, INT64 bias + per-channel multiply-shift-clamp) with `racc_sh[0:63]` background zero-bubble shadow drain + 512-bit vectorized Add / Mul / Concat / Nearest-Resize
- **Autonomous Execution (`npu_cmdq`)**: Hardware command queue engine prefetching differential CSR packets from main memory (`CMDQ_START`, `0x1E4-0x1EC`, `IRQ_CMDQ_DONE`) for zero-CPU whole-network execution plus `CMDQ_STEP_EN` layer stepping
- **Precision**: Signed INT8 and INT16 activations/weights with 44-bit signed accumulators
- **Scratchpad SRAM**: `172 KiB` on-chip physical `4 x 128-bit` scratchpad (`24` macros total: `160 KiB` unified `5 x 32 KiB` `IFM/OFM/WGT` elastic pool dynamically configurable per layer, default `32:64:64 KiB`, `WGT` `32..96 KiB`, Port-A DMA write-only with top WGT bank as pure 1W1R SDP + `12 KiB PARAM` pure 1W1R SDP with `>768ch` parameter half-bank ping-pong prefetch; 512-bit compute ports with automatic 2-cycle non-16B-aligned split + `compute_stall` preserving 4B alignment, parameterized `32/64/128-bit` DMA ports)
- **Bus Interface**: Wishbone-B4 32-bit CSR slave + compile-time configurable `32 / 64 / 128-bit` 4-Outstanding decoupled dual-channel DMA master (`Wishbone-B4` or `AXI4 INCR` burst)

## Supported Operators (RTL Bit-Exact Verified)

| `op_type` | Operator | Hardware Path | RTL Status |
|-----------|----------|---------------|------------|
| `0` | Conv2D | 64-lane K-major Row Engine (arbitrary kernel, stride, dilation, padding) | Verified |
| `1` | DWConv | 64-lane multi-pixel packed DWConv + 3x3 column-sliding window reuse + `>768ch` param prefetch + global-DW streaming | Verified |
| `2` | FC | 64-lane K-major Row Engine (1x1 spatial reuse) | Verified |
| `3` | Pooling | Streaming Pooling FSM (Max / Avg / SumPool with offline reciprocal folding, zero dividers) | Verified |
| `4` | Eltwise Add | 16-lane 512-bit pipelined dual-rescale Add + PPU clamp | Verified |
| `5` | Resize | 512-bit vectorized Nearest-Neighbor / streaming Bilinear Resize FSM | Verified |
| `6` | Deconv2D | Native K-major Transposed Conv2D (`DECONV_CFG` zero-insertion on 64-lane Row Engine) | Verified |
| `7` | Concat | 512-bit channel-offset SRAM / DMA concatenation + optional rescale | Verified |
| `8` | Eltwise Mul | 16-lane vectorized / `1x1xC` channel-broadcast Multiply (`MUL_BCAST_C`) + PPU requantize | Verified |

## Verification & Synthesis Baseline

| Suite / Metric | Scope | Result |
|----------------|-------|--------|
| RTL cocotb & Bus Matrix | Unit + Integration + Robustness + E2E + `32/64/128-bit` x `WB/AXI4` (`make -C rtl test-bus-cfg`) | All PASS (`6/6` bus matrix PASS) |
| SoC Verilator Full-Network E2E (`128-bit` DDR4, `CMDQ_START`, `+define+SYNTHESIS`) | **MobileNetV2** (`model_s`, 64L), **YOLO-Tiny** (`model_c`, 17L), **ResNet-18** (`model_e`, 31L) in INT8 & INT16 | **6/6 100% Bit-Exact PASS** — INT8 latency @ 200 MHz: MobileNetV2 `33.5 ms` (`6.71M` cyc), YOLO-Tiny `75.4 ms` (`15.08M` cyc), ResNet-18 `150.0 ms` (`30.00M` cyc) |
| Generic Yosys Synthesis (`make -C rtl syn`) | 12 Verilog modules (`$mul = 124`, `$div = 0`, `$mod = 0`, `$dlatch = 0`, `192 $mem_v2`) | **`47,632` cells** (`32b WB`) / **`48,945` cells** (`128b AXI4`, `+2.76%`) |
| Xilinx 7-Series FPGA Synthesis (`make -C soc/fpga_zc706 synth-xc7`, 0 black boxes) | Full `npu_top` mapped to `xc7` (`check -noinit`: `0 problems`) | **`176 RAMB36E1`** (100% SRAM), **`159 DSP48E1`**, **`39,737 FF`**, **`2,304 RAM32M/64M`** (100% row banks), `313,080` Yosys Est. LCs (see [`soc/fpga_zc706/README_zc706_bringup.md`](../soc/fpga_zc706/README_zc706_bringup.md)) |

## Related Modules

- [`rtl/`](../rtl/) — Synthesizable Verilog-2005 RTL (12 modules) & cocotb verification suite
- [`soc/`](../soc/) — LiteX + VexRiscv SoC integration, Verilator simulation & Xilinx FPGA synthesis / ZC706 target
- [`csim/`](../csim/) — Bit-exact C reference simulator
- [`tools/`](../tools/) — ONNX converter, INT8/INT16 PTQ, K-major packer, tiler, fuser & `bin2golden.py`
- [`examples/`](../examples/) — Runnable end-to-end demos (offline Tiny CNN + pretrained ImageNet-1K MobileNetV2 / ResNet-18)
- [`profiler/`](../profiler/) — Owlet Visual Profiler (NVVP-style interactive timeline & Perfetto export)
- [`driver/`](../driver/) — Bare-metal & FreeRTOS C driver SDK (with `CMDQ` support)

## License

Apache-2.0
