# Owlet NPU

[中文版](README_CN.md)

**Owlet** is an open-source, synthesizable edge AI neural processing unit (NPU) — spanning Verilog-2005 RTL, a bit-exact C reference simulator, an ONNX INT8/INT16 quantization and tiling toolchain, a bare-metal/FreeRTOS driver SDK, a LiteX + VexRiscv SoC simulation platform, and hardware architecture specifications.

---

## Highlights

- **64-Lane Broadcast-K-Vector Row Engine** — unified INT8/INT16 MAC datapath (`64 MACs/cycle`, `12.8 GMAC/s` / `25.6 GOPS` @ `200 MHz`) executing Conv2D, FC, Depthwise Conv2D (multi-pixel packing, 3x3 sliding window reuse, and 64-lane K-major ring-streamed global DWConv), and native K-major Transposed Conv2D (`OP_DECONV`).
- **Compile-Time Area & Control-Plane Switches (`configs/default.mk`)** — configurable operator gates (`HAS_BILINEAR_RESIZE`, `HAS_DECONV`, `HAS_MUL`), offline control-plane toggles (`HAS_SUPER_BLOCK`, `HAS_HW_TILING` with `OFFLINE_TILE=1` CMDQ unrolling), debug counter gate (`HAS_PERF_HIST`), and optional area-saving `CH_ALIGN_16B` (default `0` preserves standard 4B channel alignment). On Ultra96-V2 (`xczu3eg`, INT8+INT16, 16-lane PPU, 128-bit AXI4), Vivado OOC scales from `51,607` LUT (full 4B) down to `44,021` LUT (4B offline control) and `39,621` LUT (optional `CH_ALIGN_16B=1`).
- **16-Lane Time-Multiplexed PPU + Shadow Accumulators** — `racc_sh[0:63]` background zero-bubble drain with INT64 bias accumulation, per-channel multiply-shift-clamp requantization, and vectorized Elementwise Add / Mul / Concat / Resize.
- **Autonomous Hardware Command Queue (`npu_cmdq`)** — single-shot `CMDQ_START` whole-network execution with zero per-layer CPU intervention (`0x1E4-0x1EC`, `IRQ_CMDQ_DONE`), plus optional `CMDQ_STEP_EN` layer-by-layer verification mode.
- **4-Outstanding Decoupled DMA (`32 / 64 / 128-bit`, Wishbone-B4 or AXI4)** — compile-time selectable bus width and protocol (`npu_dma` + `npu_wb_to_axi4`) with 1D/2D strided transfers, 4-outstanding burst pipelining, and DDR4 multi-bank timing simulation.
- **172 KB Physical `4 x 128-bit` Scratchpad SRAM (24 Macros Total)** — `160 KB` elastic `5 x 32 KB` unified `IFM / OFM / WGT` pool (dynamically re-partitionable per layer, default `32 / 64 / 64 KB`, Port-A DMA write-only, top WGT bank pure 1W1R SDP) + `12 KB PARAM` (pure 1W1R SDP with `>768ch` parameter-only ping-pong prefetch), decomposing cleanly into `4 x 128-bit` standard SRAM sub-banks per bank under `SYNTHESIS` (`24` physical macros total vs `96` with `16 x 32-bit`), while preserving 4B channel alignment via automatic 2-cycle non-16B-aligned Port-B split + lockstep `compute_stall`.
- **Full-Chip Zero-Black-Box Yosys & FPGA Synthesis** — 15 synthesizable Verilog modules, `0` problems, `$div = 0`, `$mod = 0`, `$dlatch = 0`:
  - Generic (`make -C rtl syn`): `47,632` cells (`32-bit Wishbone`) / `48,945` cells (`128-bit AXI4`), `$mul = 124`, `192 $mem_v2`
  - Xilinx 7-Series (`make -C soc/fpga_zc706 synth-xc7`): `176 RAMB36E1` (100% SRAM), `159 DSP48E1`, `39,737 FF`, `2,304 RAM32M/64M` (100% row-engine LUTRAM)

---

## Repository Layout

| Directory | Description |
|-----------|-------------|
| [`rtl/`](rtl/) | Synthesizable Verilog-2005 RTL (15 modules), cocotb unit/integration/E2E suites, bus-config matrix, and Yosys synthesis scripts |
| [`soc/`](soc/) | LiteX + VexRiscv RISC-V SoC integration, DDR4 timing bridge, Verilator full-network simulation, ZC706 bring-up (`soc/fpga_zc706`), and Ultra96-V2 board project (`soc/fpga_ultra96-v2`) |
| [`csim/`](csim/) | Bit-exact C reference simulator (`npu_sim`) and operator unit tests |
| [`driver/`](driver/) | Bare-metal and FreeRTOS C driver SDK (including autonomous CMDQ API) |
| [`tools/`](tools/) | ONNX converter, INT8/INT16 PTQ (MSE/ADMM), K-major weight packer, spatial/channel tiler, super-block fuser, NPU1-to-SoC golden bridge, and profiler |
| [`examples/`](examples/) | Runnable end-to-end demos: offline Quickstart Tiny CNN and pretrained ImageNet-1K classification (**MobileNetV2** / **ResNet-18**) with optional SoC Verilator & Visual Profiler |
| [`profiler/`](profiler/) | **Owlet Visual Profiler** — NVVP-style interactive multi-track hardware timeline (Compute / DMA / 4-Bank SRAM / Stalls), cycle-accurate Verilator tracer, and Perfetto exporter |
| [`design/`](design/) | Architecture overview, datapath, binary format (`NPU1`), CSR register map, and quick-start guides |

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                              npu_top                                 │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────────┐  │
│  │  npu_cmdq  │─▶│  npu_ctrl  │  │  npu_csr   │  │   npu_dma      │  │
│  │ (Auton. Q) │  │  (Top FSM) │  │ (WB Slave) │  │ 4-Outstanding  │  │
│  └────────────┘  └─────┬──────┘  └────────────┘  │ 32/64/128b     │  │
│                        │                         │ WB-B4 / AXI4   │  │
│  ┌─────────────────────▼──────────────────────┐  └────────────────┘  │
│  │           npu_compute Micro-Sequencer      │                      │
│  │  ┌────────────────────┐ ┌───────────────┐  │                      │
│  │  │ 64-Lane Row Engine │ │ 16-Lane PPU   │  │                      │
│  │  │ Conv / FC / DW /   │ │ + Shadow Acc  │  │                      │
│  │  │ Deconv (INT8/16)   │ │ + Add/Mul/Ops │  │                      │
│  │  └────────────────────┘ └───────────────┘  │                      │
│  └────────────────────────────────────────────┘                      │
│                                                                      │
│  ┌──────────────────────────────────────────┐  ┌──────────────────┐  │
│  │  160 KB Elastic Scratchpad (5 x 32 KB)   │  │  12 KB PARAM     │  │
│  │  IFM / OFM / WGT (4 x 128-bit Sub-banks) │  │  4 x 128b SRAM   │  │
│  └──────────────────────────────────────────┘  └──────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Supported Operators

| `op_type` | Operator | Hardware Path |
|-----------|----------|---------------|
| `0` | Conv2D | 64-lane K-major Row Engine (arbitrary kernel, stride, dilation, padding, spatial/channel tiling) |
| `1` | Depthwise Conv2D | 64-lane multi-pixel packed DWConv with 3x3 column-sliding window reuse & wide-channel SRAM chain fusion |
| `2` | Fully Connected | 64-lane K-major Row Engine (GEMV / GEMM) |
| `3` | Pooling | Streaming MaxPool / AvgPool / SumPool with offline reciprocal folding (zero hardware dividers) |
| `4` | Elementwise Add | Vectorized dual-branch rescaled Add + PPU clamp |
| `5` | Resize | Streaming Nearest-Neighbor / Bilinear Resize |
| `6` | Deconv2D | Native K-major Transposed Conv2D |
| `7` | Concat | Channel-offset SRAM / DMA concatenation with optional rescale |
| `8` | Elementwise Mul | Vectorized / channel-broadcast Elementwise Multiply + requantization |

Post-processing: INT64 bias accumulation, per-channel multiply-shift-round, zero-point offset, and ReLU / ReLU6 / LeakyReLU clamp.

---

## Public Benchmark Verification (128-bit DDR4 Verilator SoC)

All public benchmark models (**YOLO-Tiny**, **ResNet-18**, and **MobileNetV2** in both INT8 and INT16) pass layer-by-layer **100% bit-exact** verification between `csim` and full-system VexRiscv SoC Verilator simulation (`+define+SYNTHESIS`, `4 x 128-bit` physical SRAM, autonomous `CMDQ_START`, 4-outstanding 128-bit DDR4):

| Model (Suite ID) | Input Shape | Layers | Precision | Wall Cycles (`CMDQ_START`, 128-bit DDR4) | Est. Latency @ 200 MHz | Bit-Exact |
|------------------|-------------|-------:|:---------:|-----------------------------------------:|-----------------------:|:---------:|
| **MobileNetV2** (`model_s`) | `3x224x224` | 64 | INT8 | `6,705,375` | `33.5 ms` (`29.8 FPS`) | PASS |
| **MobileNetV2** (`model_s`) | `3x224x224` | 64 | INT16 | `8,369,863` | `41.8 ms` (`23.9 FPS`) | PASS |
| **YOLO-Tiny** (`model_c`) | `3x416x416` | 17 | INT8 | `15,082,275` | `75.4 ms` (`13.3 FPS`) | PASS |
| **YOLO-Tiny** (`model_c`) | `3x416x416` | 17 | INT16 | `37,521,111` | `187.6 ms` (`5.3 FPS`) | PASS |
| **ResNet-18** (`model_e`) | `3x224x224` | 31 | INT8 | `29,997,777` | `150.0 ms` (`6.7 FPS`) | PASS |
| **ResNet-18** (`model_e`) | `3x224x224` | 31 | INT16 | `42,343,565` | `211.7 ms` (`4.7 FPS`) | PASS |

---

## Quick Start

```bash
# 1. Build and test the bit-exact C reference simulator
make -C csim test

# 2. Run RTL 6-combination DMA bus matrix (32/64/128-bit x Wishbone-B4/AXI4)
make -C rtl test-bus-cfg

# 3. Run RTL cocotb unit / integration / E2E tests
cd rtl/tb && make DUT=npu_compute_tb MODULE=integration.test_npu_compute_tb SIM=icarus

# 4. Run full-chip zero-black-box Yosys synthesis
make -C rtl syn

# 5. Run end-to-end demos (offline tiny CNN or pretrained ImageNet-1K MobileNetV2 / ResNet-18)
python3 examples/quickstart_tiny_cnn/run_demo.py
python3 examples/imagenet_classification/run_demo.py --model mobilenetv2 --bits 8

# 6. Convert a custom ONNX model to NPU1 binary
cd tools && python3 onnx_converter.py \
    --model model.onnx --calib-dir calib/ --input sample.png \
    --output model.npu1.bin --bits 8
```

See [`design/QUICK_START.md`](design/QUICK_START.md) for the complete end-to-end workflow including VexRiscv SoC Verilator simulation.

---

## License

[Apache-2.0](LICENSE)
