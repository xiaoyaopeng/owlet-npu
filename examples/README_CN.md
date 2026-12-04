# Owlet NPU 端到端开源示例（Examples）

[English](README.md)

本目录提供开箱即跑的端到端示例，完整串起 Owlet NPU 的软硬件全栈流程：

```
PyTorch / ONNX  ─▶  tools/onnx_converter.py（INT8/INT16 量化 + 算子融合 + 自动切块）
                ─▶  csim/npu_sim（逐比特一致 C 模拟器 vs FP32 精度对比）
                ─▶  tools/bin2golden.py + soc/（128-bit DDR4 VexRiscv SoC Verilator 真机仿真）
                ─▶  profiler/owlet_profiler.py（交互式多轨硬件时间线 HTML 报告）
```

---

## 1. Quickstart Tiny CNN（纯离线零下载，约 2 秒 CSIM / 约 25 秒全套 SoC + Profiler）

[`quickstart_tiny_cnn/run_demo.py`](quickstart_tiny_cnn/run_demo.py) 自动导出一个 7 层紧凑 MobileNet 风格网络（`Conv2D -> Expand 1x1 -> DWConv 3x3 -> Project 1x1 -> Residual Add -> GlobalAvgPool -> FC`）并使用确定性合成数据，无需任何网络下载。

```bash
# 快速运行逐比特一致 C 模拟器（约 2 秒）
python3 examples/quickstart_tiny_cnn/run_demo.py

# 切换 INT16 量化模式
python3 examples/quickstart_tiny_cnn/run_demo.py --bits 16

# 跑完整 128-bit DDR4 VexRiscv SoC 100% Bit-Exact 校验 + 生成 Visual Profiler 报告
python3 examples/quickstart_tiny_cnn/run_demo.py --soc --profile
```

---

## 2. ImageNet-1K 图像分类（MobileNetV2 / ResNet-18）

[`imagenet_classification/run_demo.py`](imagenet_classification/run_demo.py) 自动导出 `torchvision` 官方预训练 **MobileNetV2**（64 层）或 **ResNet-18**（31 层），将 ImageNet RGB 归一化折叠进首层 Conv+BN 后完成 INT8/INT16 量化打包，并输出与 ONNX Runtime FP32 逐项对比的 Top-5 分类结果与余弦相似度。

```bash
# 使用默认示例图跑 MobileNetV2 INT8（CSIM vs FP32 Top-5 对照）
python3 examples/imagenet_classification/run_demo.py

# 换用 ResNet-18 或对任意本地图片推理
python3 examples/imagenet_classification/run_demo.py --model resnet18 --bits 8 --image path/to/photo.jpg
python3 examples/imagenet_classification/run_demo.py --model mobilenetv2 --bits 16

# 跑完整 128-bit DDR4 VexRiscv SoC 100% Bit-Exact 校验 + 自动生成 Visual Profiler HTML
python3 examples/imagenet_classification/run_demo.py --model mobilenetv2 --bits 8 --soc --profile
```

### MobileNetV2 INT8 实测输出示例

```
==============================================================================
  Owlet NPU ImageNet-1K Demo — MOBILENETV2 (INT8)
  Cosine Similarity (NPU vs FP32): 0.980419   |   CSIM Elapsed: 25.74 s
==============================================================================
  Rank  | ONNX Runtime FP32                 | Owlet NPU (INT8)
------------------------------------------------------------------------------
  #1    | Samoyed ( 82.7%)                  | Samoyed ( 60.3%)
  #2    | Pomeranian (  7.2%)               | Pomeranian ( 15.9%)
  #3    | keeshond (  1.3%)                 | keeshond (  6.3%)
  #4    | collie (  1.1%)                   | Shetland sheepdog (  2.5%)
  #5    | Great Pyrenees (  1.0%)           | collie (  2.3%)
==============================================================================
```

---

## 运行依赖

- **CSIM 模式（默认）**：Python 3.9+、`gcc`、`numpy`、`pillow`、`onnx`、`onnxruntime`、`torch`、`torchvision`
- **`--soc` / `--profile` 模式**：额外需要 `verilator`、`riscv64-unknown-elf-gcc` 以及 `litex` / `pythondata-cpu-vexriscv`
