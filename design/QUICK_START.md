# Owlet NPU 快速上手

本文档提供从一键端到端 Demo、ONNX 模型量化打包、CSIM 参考仿真到 RTL cocotb、RISC-V SoC Verilator 仿真、Visual Profiler 性能分析及 FPGA 综合的完整流程。

---

## 1. 环境准备

### 系统依赖

| 依赖 | 用途 | 安装命令 |
|------|------|----------|
| Python 3.8+ | 工具链与测试脚本 | `apt install python3` |
| numpy, onnx, onnxruntime, Pillow | 模型转换与校准量化 | `pip install numpy onnx onnxruntime pillow` |
| gcc (C99) + make | CSIM 编译 | `apt install gcc make` |
| Icarus Verilog / Verilator | RTL 与 SoC 仿真 | `apt install iverilog verilator` |
| cocotb | RTL 验证平台 | `pip install cocotb` |
| Yosys (可选) | 通用综合与 Xilinx FPGA 综合 | `apt install yosys`（推荐 >= 0.40） |

### 编译 C 参考仿真器（CSIM）与自检

```bash
# 编译并运行 CSIM 算子单元测试（64-lane MAC Row, 44-bit 累加器, INT8+INT16）
make -C csim clean all test

# 无需外部数据文件，验证 NPU1 打包器与 CSIM 逐比特一致性
python3 tools/model_packer.py test
```

---

## 2. 一键运行端到端 Demo（推荐入门）

`examples/` 提供两个开箱即用的完整示例，覆盖 `ONNX -> PTQ 量化 -> NPU1 -> CSIM -> VexRiscv SoC Verilator (100% Bit-Exact) -> Visual Profiler HTML` 全链路：

### 2.1 纯离线 Quickstart Tiny CNN（无需联网与 PyTorch）

```bash
# 仅跑 ONNX -> PTQ -> CSIM（约 1 秒）
python3 examples/quickstart_tiny_cnn/run_demo.py

# 启用 128-bit DDR4 RISC-V SoC Verilator 逐层 Bit-Exact 仿真 + Visual Profiler 报告
python3 examples/quickstart_tiny_cnn/run_demo.py --soc --profile
```

### 2.2 预训练 ImageNet-1K 图像分类（MobileNetV2 / ResNet-18）

```bash
# 导出预训练 MobileNetV2、INT8 量化并在 CSIM 中对比 Top-5 分类结果
python3 examples/imagenet_classification/run_demo.py --model mobilenetv2 --bits 8

# 跑 ResNet-18（或加 --soc --profile 生成 64 层 / 31 层逐周期硬件时间线 HTML）
python3 examples/imagenet_classification/run_demo.py --model resnet18 --bits 8
python3 examples/imagenet_classification/run_demo.py --model mobilenetv2 --bits 8 --soc --profile
```

更多选项请参阅 [`examples/README_CN.md`](../examples/README_CN.md) 与 [`profiler/README.md`](../profiler/README.md)。

---

## 3. 自定义 ONNX 模型转换：ONNX -> NPU1 -> CSIM -> SoC Golden

### 3.1 模型转换与训练后量化（PTQ）

```bash
cd tools

# INT8 量化
python3 onnx_converter.py \
    --model ./my_model.onnx \
    --calib ./calib_images/ \
    --input ./sample_input.bin \
    --output my_model_int8.npu1.bin \
    --bits 8 \
    --num-calib 50

# INT16 量化
python3 onnx_converter.py \
    --model ./my_model.onnx \
    --calib ./calib_images/ \
    --input ./sample_input.bin \
    --output my_model_int16.npu1.bin \
    --bits 16 \
    --num-calib 50
```

**常用参数说明：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | 必填 | ONNX float32 模型路径 |
| `--calib` | 必填 | 校准图像目录（`.jpg`/`.png`） |
| `--input` | 必填 | 测试输入（uint8 NCHW 二进制或图像） |
| `--output` | `model.npu1.bin` | 输出 `NPU1` 二进制路径 |
| `--bits` | `8` | 量化位宽（`8` 或 `16`） |
| `--num-calib` | `50` | 校准样本数量 |
| `--mean` | 无 | 可选逐通道归一化均值（3 个浮点数，如 `0.485 0.456 0.406`） |
| `--std` | 无 | 可选逐通道归一化标准差（3 个浮点数，如 `0.229 0.224 0.225`） |

### 3.2 CSIM 仿真与一键导出 SoC 逐层 Golden

```bash
# 运行 CSIM 推理
./csim/npu_sim my_model_int8.npu1.bin my_model_int8.npu1_input.bin output.bin

# 通过 bin2golden.py 桥接为 SoC 验证目录（metadata.json + layer_XX_*.npy）
python3 tools/bin2golden.py \
    --bin my_model_int8.npu1.bin \
    --input my_model_int8.npu1_input.bin \
    --csim csim/npu_sim \
    --out-dir rtl/tb/golden/golden_dma_e2e/my_model_int8
```

---

## 4. RTL、SoC 仿真与 FPGA 综合验证

### 4.1 公开基准模型一键 SoC 端到端验证

公开基准覆盖 **MobileNetV2** (`model_s`)、**YOLO-Tiny** (`model_c`)、**ResNet-18** (`model_e`) 三个模型的 INT8 / INT16 精度（默认使用硬件自治命令队列 `CMDQ_START`）：

```bash
# 打包固件并运行 Verilator SoC 整网链式比对（支持 DMA_BUS_WIDTH=32|64|128 与 OWLET_TRACE=1）
DMA_BUS_WIDTH=128 ./soc/run_model_e2e.sh model_s_int8
DMA_BUS_WIDTH=128 ./soc/run_model_e2e.sh model_c_int8
DMA_BUS_WIDTH=128 ./soc/run_model_e2e.sh model_e_int8
```

### 4.2 RTL Lint、6 组合总线矩阵与 cocotb 回归

```bash
# Verilator Lint + 6 种外部总线配置矩阵自检 (32/64/128-bit x Wishbone-B4/AXI4)
make -C rtl lint
make -C rtl test-bus-cfg

# 单模块与集成 cocotb 测试
make -C rtl/tb DUT=npu_ppu
make -C rtl/tb DUT=npu_csr
make -C rtl/tb DUT=npu_dma
make -C rtl/tb DUT=npu_compute
make -C rtl/tb DUT=npu_top MODULE=integration.test_npu_top
```

### 4.3 通用综合与 Xilinx 7-Series FPGA 综合 / ZC706 工程生成

```bash
# 1. 全芯片通用 Yosys 综合（默认 32b WB，可传 DMA_BUS_WIDTH=128 DMA_BUS_PROTO=1）
make -C rtl syn
make -C rtl syn DMA_BUS_WIDTH=128 DMA_BUS_PROTO=1

# 2. Xilinx 7-Series (xc7) 零黑盒真实器件映射综合（RAMB18E1/RAMB36E1 + LUTRAM + DSP48E1 + LUT6）
make -C soc/fpga_zc706 synth-xc7

# 3. 生成 Xilinx ZC706 LiteX / Vivado 工程（无需本机安装 Vivado）
make -C soc/fpga_zc706 zc706-gen
```

---

## 5. 驱动 SDK（Bare-metal / FreeRTOS）

驱动位于 `driver/`，支持直接解析 `NPU1` 模型结构、逐层执行以及 `npu_cmdq` 硬件自治整网执行：

```bash
riscv32-unknown-elf-gcc -Wall -std=c11 -ffreestanding \
    -DNPU_BASE_ADDR=0x80000000 \
    -c driver/baremetal/npu_driver.c -o npu_driver.o
```

```c
npu_init();
npu_status_t st = npu_run_model(model_bin, ext_mem_base, io_buf_base);
```

---

## 6. 支持的算子与硬件规格速查

| `op_type` | 算子 | 硬件路径 |
|-----------|------|----------|
| `0` | Conv2D | 64-lane K-major 行引擎（任意卷积核/步长/空洞率/padding） |
| `1` | DWConv | 64-lane 多像素打包 + 3x3 列滑窗复用（含全局 DW 流式切片与宽通道融合） |
| `2` | FC | 64-lane K-major 行引擎（复用 1x1 卷积路径） |
| `3` | Pooling | Pooling FSM（Max / Avg / SumPool 离线倒数折叠，零硬件除法器） |
| `4` | Eltwise Add | 16-lane 流水双分支缩放加法 + PPU |
| `5` | Resize | 512-bit 向量最近邻 / 双线性 Resize FSM |
| `6` | Deconv2D | 原生 K-major 反卷积（64-lane 行引擎插零展开） |
| `7` | Concat | 512-bit 宽向量通道偏移拼接 + 可选重缩放 |
| `8` | Eltwise Mul | 16-lane 向量 / `1x1xC` 通道广播乘法 + PPU 重量化 |

| 参数 | 指标 |
|------|------|
| 峰值算力 | `12.8 GMAC/s` (`25.6 GOPS`) @ `200 MHz` |
| 数据类型 / 累加器 | 有符号 INT8 / INT16，44-bit 有符号累加器 + INT64 逐通道偏置 |
| 计算与后处理 | 64-lane K-major MAC Row + `racc_sh[0:63]` 影子累加器 + 16-lane 分时复用 PPU |
| 自主执行引擎 | `npu_cmdq` 硬件命令队列（单次 `CMDQ_START` 零 CPU 整网自治执行） |
| 片上 Scratchpad | `172 KiB`（`160 KiB` 统一 `5x32 KiB` 弹性共享池 + `12 KiB PARAM`，`SYNTHESIS` 下为 16-Subbank 标准物理 SRAM，A 口只写且 `bank[4]` 与 `PARAM` 为纯 1W1R SDP） |
| 外部总线规格 | `32-bit` Wishbone-B4 CSR 从口 + 参数化 `32/64/128-bit` 4-Outstanding `Wishbone-B4` 或 `AXI4` 突发 DMA 主口 |
| 全芯片综合规模 | Yosys 通用综合：`47,632` cells（`32b WB`）/ `48,945` cells（`128b AXI4`），`$mul = 124`，`$div = 0`，`$mod = 0`，`$dlatch = 0`；Xilinx 7-Series 实测见 `soc/fpga_zc706/README_zc706_bringup.md` |
