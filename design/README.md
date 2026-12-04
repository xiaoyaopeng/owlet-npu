# Open-NPU Design Specifications

[中文版](README_CN.md)

Hardware architecture, datapath, binary format, and CSR specifications for the Open-NPU neural network accelerator.

## Documents

| Document | Description |
|----------|-------------|
| [open_npu_overview.md](open_npu_overview.md) | Whole-chip map — ONNX -> CSIM -> SoC RTL, tiling, fusion, and public model matrix (`model_c`, `model_e`, `model_s`) |
| [rtl_design_overview.md](rtl_design_overview.md) | Signal-level RTL implementation guide (`npu_top`, 64-lane Row, 16-lane PPU + shadow accumulators, 512-bit SRAM) |
| [mac_array_and_datapath.md](mac_array_and_datapath.md) | 64-lane K-major Row Engine, `wrow/abuf/avec` banking, DW folding, and activation feed datapath |
| [interface-spec.md](interface-spec.md) | Offline `NPU1` binary format and descriptor layout specification |
| [npu-register-spec.md](npu-register-spec.md) | Complete CSR register map (`0x000-0x4FF`), bit fields, performance counters, and programming examples |
| [QUICK_START.md](QUICK_START.md) | End-to-end quick-start guide from ONNX quantization to CSIM, RTL cocotb, and SoC simulation |

## Key Hardware Specifications

- **Compute Core**: Unified 64-lane K-major MAC Row Engine (`64 MACs/cycle`), executing Conv2D, FC, and 64-lane Depthwise Conv2D (multi-pixel packing + 3x3 column-sliding window reuse)
- **Post-Processing**: 16-lane time-multiplexed PPU (`PPU_LANES=16`, 4-stage pipeline, INT64 bias + per-channel multiply-shift-clamp) with `racc_sh[0:63]` background shadow drain + 512-bit vectorized Add / Concat / Nearest-Resize
- **Precision**: Signed INT8 and INT16 activations/weights with 44-bit signed accumulators
- **Scratchpad SRAM**: 172 KB on-chip scratchpad (`160 KB` unified `10x16 KB` `IFM/OFM/WGT` 3-partition elastic pool dynamically configurable per layer (`WGT` `16..128 KB`, default `32:48:80 KB`) + `12 KB PARAM`, 512-bit compute ports, parameterized `32/64/128-bit` DMA ports)
- **Bus Interface**: Wishbone-B4 32-bit CSR slave + compile-time configurable `32 / 64 / 128-bit` decoupled dual-channel DMA master (`Wishbone-B4` or `AXI4 INCR` burst)
- **Peak Throughput**: `12.8 GMAC/s` (`25.6 GOPS`) @ `200 MHz`

## Supported Operators (RTL Bit-Exact Verified)

| `op_type` | Operator | Hardware Path | RTL Status |
|-----------|----------|---------------|------------|
| 0 | Conv2D | 64-lane K-major Row Engine (arbitrary kernel, stride, dilation, padding) | Verified |
| 1 | DWConv | Folded onto `wrow_b[0..31]` + `racc[0..7]` (8 channels/group, global-DW streaming) | Verified |
| 2 | FC | 64-lane K-major Row Engine (1x1 spatial reuse) | Verified |
| 3 | Pooling | Streaming Pooling FSM (Max / Avg / SumPool with offline reciprocal folding, zero dividers) | Verified |
| 4 | Eltwise Add | 8-lane pipelined dual-rescale Add + PPU clamp | Verified |
| 5 | Resize | Streaming Resize FSM (nearest / bilinear) | Verified |
| 6 | Reserved | Retired (`OP_DECONV` disabled; rejected by hardware guard) | — |
| 7 | Concat | Channel-offset DMA / SRAM concatenation + optional rescale | Verified |

## RTL Verification & Synthesis Baseline

| Suite / Metric | Scope | Result |
|----------------|-------|--------|
| Unit cocotb tests | CSR, SRAM, PPU, DMA, Ctrl, Compute | `50/50 PASS` |
| Integration cocotb tests | Top, Super-block CSR, Param prefetch, Tiling, Util | `61/61 PASS` |
| Robustness & E2E cocotb + bus matrix | WB/AXI4 `32/64/128-bit` matrix (`make test-bus-cfg`), Abort/Reset, DMA E2E (`model_c/e/s`) | `45/45 + 6/6 PASS` |
| SoC Verilator full-network E2E | Public coded models (`model_c`, `model_e`, `model_s` across `32/64/128-bit` DMA) | Layer-by-layer bit-exact PASS (`87.5%` peak MAC util on `model_e`, `50.2%` on 64-layer `model_s` @ `128-bit`) |
| Full-chip Yosys synthesis (`synth -top npu_top`, 0 black boxes) | All synthesizable RTL modules (`$div = 0`, `$mod = 0`) | **`44,626` cells** (`32b WB`) / **`45,441` cells** (`128b AXI4`, `+1.83%`) |

## Related Repositories

- [open-npu/rtl](https://github.com/open-npu/rtl) — Synthesizable Verilog-2005 RTL & cocotb verification suite
- [open-npu/soc](https://github.com/open-npu/soc) — LiteX + VexRiscv SoC integration & Verilator simulation
- [open-npu/csim](https://github.com/open-npu/csim) — Bit-exact C reference simulator
- [open-npu/tools](https://github.com/open-npu/tools) — ONNX converter, INT8/INT16 PTQ, K-major packer & tiler
- [open-npu/driver](https://github.com/open-npu/driver) — Bare-metal & FreeRTOS C driver SDK

## License

Apache-2.0
