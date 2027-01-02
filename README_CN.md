# Owlet NPU

[English](README.md)

**Owlet** 是一款完全开源、可综合的边缘 AI 神经网络处理器（NPU），涵盖 Verilog-2005 硬件 RTL、逐比特一致 C 参考仿真器、ONNX INT8/INT16 量化与自动切块工具链、裸机 / FreeRTOS 驱动 SDK、LiteX + VexRiscv SoC 整机仿真平台与完整硬件架构规格文档。

---

## 核心特性

- **64-Lane 广播 K 向量行引擎（Row Engine）** — 统一 INT8/INT16 MAC 数据通路（`64 MACs/cycle`，`200 MHz` 下 `12.8 GMAC/s` / `25.6 GOPS`），统一承载 Conv2D、FC、Depthwise Conv2D（多像素打包、3x3 列滑动窗口复用及 64-lane 环形流式全局 DWConv）以及原生 K-major 反卷积（`OP_DECONV`）。
- **编译期算子与离线控制面开关（`configs/default.mk`）** — 支持按需裁剪未用算子（`HAS_BILINEAR_RESIZE`、`HAS_DECONV`、`HAS_MUL`）、离线控制面开关（`HAS_SUPER_BLOCK`、`HAS_HW_TILING` 配合固件 `OFFLINE_TILE=1` 展开至 `npu_cmdq`）、调试直方图门控（`HAS_PERF_HIST`）与可选省面积 `CH_ALIGN_16B`（默认 `0` 保持标准 4B 通道对齐主线）。在 Ultra96-V2（`xczu3eg`，INT8+INT16，16-lane PPU，128-bit AXI4）上，Vivado OOC 实测可从默认全功能 4B 的 `51,607` LUT 降至 4B 离线控制面的 `44,021` LUT，以及可选 `CH_ALIGN_16B=1` 下的 `39,621` LUT。
- **16-Lane 分时复用 PPU + 影子累加器** — `racc_sh[0:63]` 后台零气泡排空，支持 INT64 偏置累加、逐通道乘移舍入重量化，以及向量化 Elementwise Add / Mul / Concat / Resize。
- **硬件自治命令队列引擎（`npu_cmdq`）** — 支持单次 `CMDQ_START` 零 CPU 干预整网连续执行（CSR `0x1E4-0x1EC`，`IRQ_CMDQ_DONE`），并支持 `CMDQ_STEP_EN` 逻辑层单步调试校验。
- **4-Outstanding 双通道解耦 DMA（`32 / 64 / 128-bit`，Wishbone-B4 / AXI4）** — 编译期可选总线位宽与协议（`npu_dma` + `npu_wb_to_axi4`），支持 1D/2D 跨步搬运、4-Outstanding 前瞻突发流水以及多 Bank DDR4 时序仿真。
- **172 KB `4 x 128-bit` 物理双端口 Scratchpad SRAM（全片仅 24 个宏）** — `160 KB` 弹性 `5 x 32 KB` 统一 `IFM / OFM / WGT` 内存池（逐层动态分区，默认 `32 / 64 / 64 KB`，A 口 DMA 只写、顶层常驻 WGT Bank 为纯 1W1R SDP）+ `12 KB PARAM`（纯 1W1R SDP，支持 `>768ch` 常驻权重层参数半区双缓冲预取）；`SYNTHESIS` 模式下无黑盒拆分为每 Bank `4 x 128-bit` 标准物理 SRAM 子库（总宏数 `24` 个，较 `16 x 32-bit` 缩减 4 倍），同时通过非 16B 对齐 Port-B 自动 2 拍拆分 + `compute_stall` 完整保留 4B 通道对齐。
- **全芯片零黑盒 Yosys 与 FPGA 真综合** — 15 个可综合 Verilog 模块，`0 problems`，`$div = 0`、`$mod = 0`、`$dlatch = 0`：
  - 通用综合（`make -C rtl syn`）：`47,632` cells（`32-bit Wishbone`）/ `48,945` cells（`128-bit AXI4`），`$mul = 124`，`192 $mem_v2`
  - Xilinx 7-Series（`make -C soc/fpga_zc706 synth-xc7`）：`176 RAMB36E1`（100% SRAM 映射）、`159 DSP48E1`、`39,737 FF`、`2,304 RAM32M/64M`（行缓冲 100% LUTRAM 映射）

---

## 目录结构

| 目录 | 说明 |
|------|------|
| [`rtl/`](rtl/) | 可综合 Verilog-2005 RTL（15 个模块）、cocotb 单元/集成/E2E 测试套件、6 组合总线矩阵与 Yosys 综合脚本 |
| [`soc/`](soc/) | LiteX + VexRiscv SoC 集成、DDR4 时序桥、Verilator 整网仿真、ZC706 Bring-up（`soc/fpga_zc706`）与 Ultra96-V2 板级工程（`soc/fpga_ultra96-v2`） |
| [`csim/`](csim/) | 逐比特一致 C 参考仿真器（`npu_sim`）与算子单元测试 |
| [`driver/`](driver/) | 裸机与 FreeRTOS C 驱动库（含硬件命令队列 `CMDQ` 接口） |
| [`tools/`](tools/) | ONNX 转换器、INT8/INT16 PTQ（MSE/ADMM）、K-major 权重重排、空间/通道切块、跨层融合、NPU1-to-SoC Golden 桥接与静态分析工具 |
| [`examples/`](examples/) | 开箱即跑的端到端 Demo：纯离线 Quickstart Tiny CNN 与预训练 ImageNet-1K 图像分类（**MobileNetV2** / **ResNet-18**），支持一键 SoC Verilator 与 Visual Profiler |
| [`profiler/`](profiler/) | **Owlet Visual Profiler** — 类 NVIDIA Visual Profiler 交互式多轨硬件时间线（计算 / DMA / 四库 SRAM / Stall）、Verilator 逐周期采集器与 Perfetto 导出 |
| [`design/`](design/) | 整机架构、微架构数据通路、`NPU1` 二进制格式、CSR 寄存器手册与快速上手指南 |

---

## 架构概览

```
┌──────────────────────────────────────────────────────────────────────┐
│                              npu_top                                 │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────────┐  │
│  │  npu_cmdq  │─▶│  npu_ctrl  │  │  npu_csr   │  │   npu_dma      │  │
│  │ (自治队列)  │  │ (主控 FSM) │  │ (WB 从口)  │  │ 4-Outstanding  │  │
│  └────────────┘  └─────┬──────┘  └────────────┘  │ 32/64/128b     │  │
│                        │                         │ WB-B4 / AXI4   │  │
│  ┌─────────────────────▼──────────────────────┐  └────────────────┘  │
│  │           npu_compute 计算微定序器          │                      │
│  │  ┌────────────────────┐ ┌───────────────┐  │                      │
│  │  │ 64-Lane Row 引擎   │ │ 16-Lane PPU   │  │                      │
│  │  │ Conv / FC / DW /   │ │ + 影子累加器   │  │                      │
│  │  │ Deconv (INT8/16)   │ │ + Add/Mul 等  │  │                      │
│  │  └────────────────────┘ └───────────────┘  │                      │
│  └────────────────────────────────────────────┘                      │
│                                                                      │
│  ┌──────────────────────────────────────────┐  ┌──────────────────┐  │
│  │   160 KB 弹性片上缓冲池 (5 x 32 KB)       │  │  12 KB PARAM     │  │
│  │  IFM / OFM / WGT (每库 4 x 128-bit)      │  │  4 x 128b SRAM   │  │
│  └──────────────────────────────────────────┘  └──────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 支持的算子

| `op_type` | 算子 | 硬件执行路径 |
|-----------|------|--------------|
| `0` | Conv2D | 64-Lane K-major 行引擎（任意卷积核/步长/空洞率/填充，空间与通道自动切块） |
| `1` | Depthwise Conv2D | 64-Lane 多像素打包 + 3x3 列滑窗复用 + 宽通道 SRAM 直连长链融合 |
| `2` | Fully Connected | 64-Lane K-major 行引擎（GEMV / GEMM） |
| `3` | Pooling | 流式 MaxPool / AvgPool / SumPool（离线倒数折叠，零硬件除法器） |
| `4` | Elementwise Add | 向量化双分支独立缩放残差相加 + PPU 截断 |
| `5` | Resize | 流式最近邻 / 双线性插值 |
| `6` | Deconv2D | 原生 K-major 反卷积 |
| `7` | Concat | 通道偏移 SRAM / DMA 拼接（可选重量化） |
| `8` | Elementwise Mul | 向量化 / 逐通道广播乘法 + 重量化 |

后处理支持：INT64 偏置累加、逐通道乘移舍入、零点偏移以及 ReLU / ReLU6 / LeakyReLU 激活截断。

---

## 公开基准整网实测（128-bit DDR4 Verilator SoC）

全部公开基准模型（**YOLO-Tiny**、**ResNet-18**、**MobileNetV2** 的 INT8 与 INT16）在 `csim` 与 VexRiscv SoC Verilator 整机仿真（开启 `+define+SYNTHESIS` `4 x 128-bit` 物理 SRAM、`CMDQ_START` 零 CPU 自治执行、4-Outstanding 128-bit DDR4）之间达到逐层 **100% Bit-Exact 一致**：

| 模型（测试集代号） | 输入尺寸 | 层数 | 精度 | 整网纯墙钟周期 (`CMDQ_START`, 128-bit DDR4) | @ 200 MHz 估算耗时 | Bit-Exact |
|--------------------|----------|-----:|:----:|--------------------------------------------:|-------------------:|:---------:|
| **MobileNetV2** (`model_s`) | `3x224x224` | 64 | INT8 | `6,705,375` | `33.5 ms` (`29.8 FPS`) | PASS |
| **MobileNetV2** (`model_s`) | `3x224x224` | 64 | INT16 | `8,369,863` | `41.8 ms` (`23.9 FPS`) | PASS |
| **YOLO-Tiny** (`model_c`) | `3x416x416` | 17 | INT8 | `15,082,275` | `75.4 ms` (`13.3 FPS`) | PASS |
| **YOLO-Tiny** (`model_c`) | `3x416x416` | 17 | INT16 | `37,521,111` | `187.6 ms` (`5.3 FPS`) | PASS |
| **ResNet-18** (`model_e`) | `3x224x224` | 31 | INT8 | `29,997,777` | `150.0 ms` (`6.7 FPS`) | PASS |
| **ResNet-18** (`model_e`) | `3x224x224` | 31 | INT16 | `42,343,565` | `211.7 ms` (`4.7 FPS`) | PASS |

---

## 快速开始

```bash
# 1. 编译并运行逐比特一致 C 参考仿真器自测
make -C csim test

# 2. 运行 RTL 6 组合总线矩阵测试（32/64/128-bit x Wishbone-B4/AXI4）
make -C rtl test-bus-cfg

# 3. 运行 RTL cocotb 单元 / 集成 / E2E 测试
cd rtl/tb && make DUT=npu_compute_tb MODULE=integration.test_npu_compute_tb SIM=icarus

# 4. 运行全芯片零黑盒 Yosys 综合
make -C rtl syn

# 5. 运行端到端 Demo（纯离线 Tiny CNN 或预训练 ImageNet-1K MobileNetV2 / ResNet-18）
python3 examples/quickstart_tiny_cnn/run_demo.py
python3 examples/imagenet_classification/run_demo.py --model mobilenetv2 --bits 8

# 6. 将自定义 ONNX 模型转换为 NPU1 二进制
cd tools && python3 onnx_converter.py \
    --model model.onnx --calib-dir calib/ --input sample.png \
    --output model.npu1.bin --bits 8
```

完整端到端流程（含 VexRiscv SoC Verilator 仿真）请参阅 [`design/QUICK_START.md`](design/QUICK_START.md)。

---

## 许可证

[Apache-2.0](LICENSE)
