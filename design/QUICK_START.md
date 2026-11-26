# Open-NPU 快速上手

本文档提供从 ONNX 模型量化打包、CSIM 参考仿真到 RTL cocotb 与 RISC-V SoC 端到端验证的完整流程。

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

### 编译 C 参考仿真器（CSIM）

```bash
cd <workspace>/csim
make clean all test    # 默认配置: 64-lane MAC Row, 44-bit 累加器, INT8+INT16
```

---

## 2. 快速自检（内置合成网络与门禁）

无需外部数据文件，直接验证打包器、转换器守卫与 CSIM 逐比特一致性：

```bash
cd <workspace>/tools
python3 model_packer.py test
python3 internal/tests/test_phase1_guards.py
python3 internal/tests/synth_dw_e2e.py
```

预期输出：
```
BIT-EXACT match! (10 elements)
SUCCESS: Synthetic 12-layer DW+PW inference verified!
```

`tools/internal/tests/` 下的回归测试脚本：
- `synth_dw_e2e.py` — 12 层合成深度可分离卷积链（Conv + DW + PW + GAP + FC）
- `synth_res_e2e.py` — 31 层合成残差卷积链（含双分支 Add）
- `synth_ms_e2e.py` — 多尺度分支拼接合成网络（MaxPool + Resize + Concat）
- `int16_e2e.py` — INT16 端到端转换与仿真验证

---

## 3. 完整工作流：ONNX -> NPU1 -> CSIM 推理与精度评估

### 3.1 模型转换与训练后量化（PTQ）

```bash
cd <workspace>/tools

# INT8 量化
python3 onnx_converter.py \
    --model ./model_e.onnx \
    --calib ./calib_images/ \
    --input ./sample_input.bin \
    --output model_e_int8.npu1.bin \
    --bits 8 \
    --num-calib 50

# INT16 量化
python3 onnx_converter.py \
    --model ./model_e.onnx \
    --calib ./calib_images/ \
    --input ./sample_input.bin \
    --output model_e_int16.npu1.bin \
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

**转换产物：**
- `model_e_int8.npu1.bin` — 编译后的 `NPU1` 模型（文件头 + 逐层描述符 + 权重 blob）
- `model_e_int8.npu1_input.bin` — 量化后的输入张量
- `model_e_int8.npu1_meta.npz` — 量化元数据（输入/输出 scale、形状等）

### 3.2 CSIM 仿真推理與余弦相似度对比

```bash
# 运行 CSIM
<workspace>/csim/npu_sim \
    model_e_int8.npu1.bin \
    model_e_int8.npu1_input.bin \
    output.bin

# 与 ONNX Runtime FP32 结果比对余弦相似度
python3 internal/compare.py \
    --model ./model_e.onnx \
    --input ./sample_input.bin \
    --npu-output output.bin \
    --meta model_e_int8.npu1_meta.npz
```

---

## 4. 生成逐层 Golden 并运行 RTL / SoC 验证

### 4.1 公开基准模型一键 SoC 端到端验证

公开回归矩阵包含 `model_c`、`model_e`、`model_s` 三个代号模型（各含 INT8 与 INT16 两种精度）：

```bash
# 一键完成：当场生成 CSIM 逐层 golden -> 打包固件 -> Verilator SoC 整网链式比对
<workspace>/soc/run_model_e2e.sh model_c_int8
<workspace>/soc/run_model_e2e.sh model_e_int8
<workspace>/soc/run_model_e2e.sh model_s_int8

# 批量跑公开模型矩阵（余弦门 + SoC RTL 逐 word bit-exact 门）
python3 <workspace>/tools/internal/phase1_model_matrix.py --rtl
```

### 4.2 RTL cocotb 模块与集成回归

```bash
cd <workspace>/rtl/tb

# 单模块测试
make unit_csr
make unit_ppu
make unit_dma
make unit_ctrl
make unit_compute

# 顶层与 DMA 端到端测试
make integration
make e2e
```

---

## 5. 驱动 SDK（Bare-metal / FreeRTOS）

驱动位于 `<workspace>/driver/`，直接解析 `NPU1` 模型结构并驱动 Wishbone CSR：

```bash
riscv32-unknown-elf-gcc -Wall -std=c11 -ffreestanding \
    -DNPU_BASE_ADDR=0x80000000 \
    -c baremetal/npu_driver.c -o npu_driver.o
```

```c
npu_init();
npu_status_t st = npu_run_model(model_bin, ext_mem_base, io_buf_base);
```

---

## 6. 支持的算子与硬件规格速查

| `op_type` | 算子 | 硬件路径 |
|-----------|------|----------|
| 0 | Conv2D | 64-lane K-major 行引擎（任意卷积核/步长/空洞率/padding） |
| 1 | DWConv | 复用 `wrow_b[0..31]` + `racc[0..7]`（含全局 DW 流式切片） |
| 2 | FC | 64-lane K-major 行引擎（复用 1x1 卷积路径） |
| 3 | Pooling | Pooling FSM（Max / Avg / Global + 40 拍串行倒数器） |
| 4 | Eltwise Add | 8-lane 流水双分支缩放加法 + PPU |
| 5 | Resize | Resize FSM（最近邻 / 双线性） |
| 7 | Concat | 通道偏移寻址拼接 |

| 参数 | 指标 |
|------|------|
| 峰值算力 | `12.8 GMAC/s` (`25.6 GOPS`) @ `200 MHz` |
| 数据类型 / 累加器 | 有符号 INT8 / INT16，44-bit 有符号累加器 |
| 计算与后处理 | 64-lane K-major MAC Row + 8-lane 分时复用 PPU |
| 片上 Scratchpad | `172 KB`（`32 KB IFM + 48 KB OFM + 80 KB WGT + 12 KB PARAM`，512-bit 宽读口） |
| 全芯片综合规模 | Yosys 零黑盒 `npu_top`：`40,923` cells（`$div = 0`，`$mod = 0`） |
