# Owlet NPU 设计规格

[English](README.md)

**Owlet NPU** 神经网络加速器的硬件架构、微架构数据通路、离线 `NPU1` 二进制格式、CSR 寄存器手册与快速上手指南。

## 文档列表

| 文档 | 说明 |
|------|------|
| [open_npu_overview.md](open_npu_overview.md) | 整机全栈地图 — ONNX -> CSIM -> VexRiscv SoC RTL、`npu_cmdq`、切块、Super-Block 融合与公开基准模型实测 |
| [rtl_design_overview.md](rtl_design_overview.md) | 信号级 RTL 实现总览（`npu_top`、`npu_cmdq`、64-lane Row、16-lane PPU + 影子累加器、16-Subbank 512-bit SRAM 与综合/FPGA 指标） |
| [mac_array_and_datapath.md](mac_array_and_datapath.md) | 64-lane K-major 行引擎、192 个独立 1D LUTRAM 分库（`wrow/abuf/avec`）、64-lane DW 滑窗复用与激活喂入数据通路 |
| [interface-spec.md](interface-spec.md) | 离线 `NPU1` 模型二进制与层描述符权威定义（V1.4） |
| [npu-register-spec.md](npu-register-spec.md) | 完整 CSR 寄存器手册（`0x000-0x4AF`）、`CMDQ` 与 Super-Block 寄存器、性能直方图与编程示例（V1.4） |
| [hardware_contract.md](hardware_contract.md) | 软硬件契约与最大支持尺寸规格：H/W/C/K/Tile 上限、CSR 位宽掩码、S1/S2/S4 对齐契约与片上 SRAM 容量限制 |
| [QUICK_START.md](QUICK_START.md) | 端到端快速上手指南：一键 `examples/` Demo、ONNX PTQ、CSIM、RTL cocotb、SoC Verilator + Visual Profiler 与 FPGA 综合 |

## 核心硬件指标

- **计算核心**：统一 64-lane K-major MAC 行引擎（`64 MACs/cycle`，`200 MHz` 峰值 `12.8 GMAC/s` / `25.6 GOPS`），统一承载 Conv2D、FC、64-lane Depthwise Conv2D（多像素打包 + 3x3 横向列滑窗复用）与原生 K-major 反卷积（`OP_DECONV`）
- **后处理通路**：16-lane 分时复用 PPU（`PPU_LANES=16`，4 级流水，INT64 bias + 逐通道乘移截断）配合 `racc_sh[0:63]` 影子累加器后台零气泡排空 + 512-bit 宽向量化 Add / Mul / Concat / Nearest-Resize
- **硬件自治执行（`npu_cmdq`）**：片上命令队列引擎自动突发预取主存差分 CSR 命令包（`CMDQ_START`，`0x1E4-0x1EC`，`IRQ_CMDQ_DONE`），实现零 CPU 干预整网连续执行与 `CMDQ_STEP_EN` 逻辑层单步调试
- **数据精度**：有符号 INT8 / INT16 激活与权重，44-bit 有符号累加器
- **片上存储**：`172 KiB` 16-Subbank 物理双端口 Scratchpad（`160 KiB` 统一 `5x32 KiB` `IFM/OFM/WGT` 三分区弹性共享池，按层动态重配，默认 `32:64:64 KiB`，`WGT` `32..96 KiB`，A 口 DMA 只写且顶层 WGT Bank 为纯 1W1R SDP + `12 KiB PARAM` 纯 1W1R SDP 含 `>768ch` 参数半区双缓冲预取；计算侧 512-bit 宽口，DMA 侧参数化 `32/64/128-bit` 端口）
- **总线接口**：Wishbone-B4 32-bit CSR 从接口 + 编译期可配置 `32 / 64 / 128-bit` 4-Outstanding 读写解耦双通道 DMA 主接口（支持 `Wishbone-B4` 与 `AXI4 INCR` 突发）

## 支持的算子（RTL 逐比特验证通过）

| `op_type` | 算子 | 硬件路径 | RTL 状态 |
|-----------|------|----------|----------|
| `0` | Conv2D | 64-lane K-major 行引擎（任意卷积核、步长、空洞率与填充） | 已验证 |
| `1` | DWConv | 64-lane 多像素打包 + 3x3 列滑窗复用 + `>768ch` 参数半区双缓冲 + 全局 DW 流式切片 | 已验证 |
| `2` | FC | 64-lane K-major 行引擎（复用 1x1 卷积路径） | 已验证 |
| `3` | Pooling | 流式池化状态机（Max / Avg / SumPool 离线倒数折叠，零硬件除法器） | 已验证 |
| `4` | Eltwise Add | 16-lane 512-bit 流水双路重缩放加法 + PPU 钳位 | 已验证 |
| `5` | Resize | 512-bit 向量最近邻 / 流式双线性缩放状态机 | 已验证 |
| `6` | Deconv2D | 原生 K-major 反卷积（`DECONV_CFG` 插零展开，复用 64-lane 行引擎） | 已验证 |
| `7` | Concat | 512-bit 宽向量通道偏移拼接 + 可选重缩放 | 已验证 |
| `8` | Eltwise Mul | 16-lane 向量 / `1x1xC` 通道广播乘法（`MUL_BCAST_C`）+ PPU 重量化 | 已验证 |

## 验证与综合基线

| 测试集 / 指标 | 范围 | 结果 |
|---------------|------|------|
| RTL cocotb 与总线矩阵 | 单元 + 集成 + 鲁棒性 + E2E + `32/64/128-bit` x `WB/AXI4`（`make -C rtl test-bus-cfg`） | 全部通过（`6/6` 总线矩阵通过） |
| SoC Verilator 整网链式 E2E（`128-bit` DDR4、`CMDQ_START`、`+define+SYNTHESIS`） | **MobileNetV2**（`model_s`，64 层）、**YOLO-Tiny**（`model_c`，17 层）、**ResNet-18**（`model_e`，31 层）的 INT8 与 INT16 | **6/6 逐层 100% Bit-Exact PASS** — INT8 @ 200 MHz：MobileNetV2 `33.5 ms`（`6.71M` cyc）、YOLO-Tiny `75.4 ms`（`15.08M` cyc）、ResNet-18 `150.0 ms`（`30.00M` cyc） |
| Yosys 通用综合（`make -C rtl syn`） | 12 个可综合 Verilog 模块（`$mul = 124`，`$div = 0`，`$mod = 0`，`$dlatch = 0`，`192 $mem_v2`） | **`47,632` cells**（`32b WB`）/ **`48,945` cells**（`128b AXI4`，仅 `+2.76%`） |
| Xilinx 7-Series FPGA 零黑盒综合（`make -C soc/fpga_zc706 synth-xc7`） | 全芯片 `npu_top` 真实器件映射（`check -noinit`：`0 problems`） | **`176 RAMB36E1`**（SRAM 100% 映射）、**`159 DSP48E1`**、**`39,737 FF`**、**`2,304 RAM32M/64M`**（行缓冲 100% LUTRAM）、`313,080` Yosys Est. LCs（详见 [`soc/fpga_zc706/README_zc706_bringup.md`](../soc/fpga_zc706/README_zc706_bringup.md)） |

## 相关模块

- [`rtl/`](../rtl/) — 可综合 Verilog-2005 实现（12 个模块）与 cocotb 验证套件
- [`soc/`](../soc/) — LiteX + VexRiscv SoC 集成、Verilator 整机仿真与 Xilinx FPGA 综合 / ZC706 目标工程
- [`csim/`](../csim/) — 逐比特一致 C 参考仿真器
- [`tools/`](../tools/) — ONNX 转换、INT8/INT16 量化、K-major 打包、切块、融合与 `bin2golden.py`
- [`examples/`](../examples/) — 开箱即跑的端到端 Demo（纯离线 Tiny CNN + 预训练 ImageNet-1K MobileNetV2 / ResNet-18）
- [`profiler/`](../profiler/) — Owlet Visual Profiler（NVVP 风格交互式多轨硬件时间线与 Perfetto 导出）
- [`driver/`](../driver/) — Bare-metal 与 FreeRTOS C 驱动 SDK（含 `CMDQ` 自治队列接口）

## 许可证

Apache-2.0
