# Owlet NPU End-to-End Examples

[中文版](README_CN.md)

This directory contains runnable end-to-end demos that walk through the entire Owlet NPU flow:

```
PyTorch / ONNX  ─▶  tools/onnx_converter.py (INT8/INT16 PTQ + Fusion + Tiling)
                ─▶  csim/npu_sim (Bit-Exact C Reference Simulator vs FP32)
                ─▶  tools/bin2golden.py + soc/ (128-bit DDR4 VexRiscv SoC Verilator)
                ─▶  profiler/owlet_profiler.py (Interactive Visual Profiler HTML)
```

---

## 1. Quickstart Tiny CNN (100% Offline, ~2s CSIM / ~25s Full SoC + Profiler)

[`quickstart_tiny_cnn/run_demo.py`](quickstart_tiny_cnn/run_demo.py) exports a compact 7-layer MobileNet-style CNN (`Conv2D -> Expand 1x1 -> DWConv 3x3 -> Project 1x1 -> Residual Add -> GlobalAvgPool -> FC`) with deterministic synthetic data — zero downloads required.

```bash
# Fast C simulator check (~2 seconds)
python3 examples/quickstart_tiny_cnn/run_demo.py

# INT16 quantization mode
python3 examples/quickstart_tiny_cnn/run_demo.py --bits 16

# Full 128-bit DDR4 VexRiscv SoC bit-exact verification + Visual Profiler HTML
python3 examples/quickstart_tiny_cnn/run_demo.py --soc --profile
```

---

## 2. ImageNet-1K Classification (MobileNetV2 / ResNet-18)

[`imagenet_classification/run_demo.py`](imagenet_classification/run_demo.py) exports official pretrained `torchvision` **MobileNetV2** (64 layers) or **ResNet-18** (31 layers) with ImageNet RGB normalization folded into the stem Conv+BN, quantizes it to INT8/INT16, and prints a side-by-side Top-5 prediction & cosine similarity table against ONNX Runtime FP32.

```bash
# MobileNetV2 INT8 on default sample image (CSIM vs FP32 Top-5)
python3 examples/imagenet_classification/run_demo.py

# ResNet-18 INT8 or INT16 on your own photo
python3 examples/imagenet_classification/run_demo.py --model resnet18 --bits 8 --image path/to/photo.jpg
python3 examples/imagenet_classification/run_demo.py --model mobilenetv2 --bits 16

# Full 128-bit DDR4 VexRiscv SoC 100% bit-exact check + Owlet Visual Profiler HTML
python3 examples/imagenet_classification/run_demo.py --model mobilenetv2 --bits 8 --soc --profile
```

### Typical MobileNetV2 INT8 Output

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

## Prerequisites

- **CSIM mode (default)**: Python 3.9+, `gcc`, `numpy`, `pillow`, `onnx`, `onnxruntime`, `torch`, `torchvision`
- **`--soc` / `--profile` mode**: additionally requires `verilator`, `riscv64-unknown-elf-gcc`, and `litex` / `pythondata-cpu-vexriscv`
