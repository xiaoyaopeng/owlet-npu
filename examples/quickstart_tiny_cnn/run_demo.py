#!/usr/bin/env python3
"""
Owlet NPU Quickstart Demo — Zero-Download Offline End-to-End Flow.

Demonstrates the complete Owlet NPU software & hardware stack on a compact
6-layer MobileNet-style CNN (Conv2D -> DWConv -> PWConv -> Residual Add ->
GlobalAvgPool -> FC) with zero internet downloads required:

  1. Export a deterministic tiny CNN to ONNX (3x32x32 -> 10 classes)
  2. Quantize (INT8 / INT16), fuse, tile, and pack into NPU1 binary
  3. Run bit-exact C reference simulator (csim/npu_sim) & verify FP32 cosine
  4. (--soc)     Run 128-bit DDR4 VexRiscv SoC Verilator bit-exact check
  5. (--profile) Capture cycle-exact hardware timeline & build Visual Profiler HTML

Usage:
  python3 examples/quickstart_tiny_cnn/run_demo.py
  python3 examples/quickstart_tiny_cnn/run_demo.py --bits 16
  python3 examples/quickstart_tiny_cnn/run_demo.py --soc --profile

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
CSIM_DIR = REPO_ROOT / "csim"
SOC_FW_DIR = REPO_ROOT / "soc" / "firmware"
SOC_SIM_DIR = REPO_ROOT / "soc" / "sim"
PROFILER_CLI = REPO_ROOT / "profiler" / "owlet_profiler.py"

sys.path.insert(0, str(TOOLS_DIR))
from onnx_converter import convert_model  # noqa: E402
from bin2golden import populate_with_csim  # noqa: E402


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def export_tiny_cnn_onnx(onnx_path: Path) -> None:
    """Export a deterministic 6-layer Conv+DWConv+Residual+GAP+FC CNN to ONNX."""
    import torch
    import torch.nn as nn

    class TinyMobileNetBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem_conv = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False)
            self.stem_bn = nn.BatchNorm2d(16)
            self.stem_act = nn.ReLU6(inplace=True)

            # Inverted residual block with skip connection (16 -> 32 -> 16)
            self.exp_conv = nn.Conv2d(16, 32, kernel_size=1, stride=1, padding=0, bias=False)
            self.exp_bn = nn.BatchNorm2d(32)
            self.exp_act = nn.ReLU6(inplace=True)

            self.dw_conv = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False)
            self.dw_bn = nn.BatchNorm2d(32)
            self.dw_act = nn.ReLU6(inplace=True)

            self.proj_conv = nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0, bias=False)
            self.proj_bn = nn.BatchNorm2d(16)

            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(16, 10)

        def forward(self, x):
            stem = self.stem_act(self.stem_bn(self.stem_conv(x)))
            h = self.exp_act(self.exp_bn(self.exp_conv(stem)))
            h = self.dw_act(self.dw_bn(self.dw_conv(h)))
            h = self.proj_bn(self.proj_conv(h))
            out = stem + h
            out = self.pool(out)
            out = torch.flatten(out, 1)
            return self.fc(out)

    torch.manual_seed(2026)
    model = TinyMobileNetBlock().eval()
    # Give BN layers realistic non-trivial running stats so BN folding is exercised
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.uniform_(-0.2, 0.2)
                m.running_var.uniform_(0.5, 1.5)
                m.weight.uniform_(0.7, 1.3)
                m.bias.uniform_(-0.1, 0.1)
        model.fc.bias.copy_(torch.linspace(-0.4, 0.6, 10))

    dummy = torch.randn(1, 3, 32, 32)
    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        opset_version=13,
        do_constant_folding=True,
    )
    # PyTorch 2.x: prefer legacy TorchScript exporter for clean static ONNX graphs
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)


def generate_synthetic_images(calib_dir: Path, num_images: int = 16) -> Path:
    """Create deterministic smooth geometric RGB test images (32x32)."""
    calib_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:32, 0:32].astype(np.float32) / 31.0
    sample_path = calib_dir / "sample_00.png"
    for idx in range(num_images):
        fx = float(rng.uniform(1.0, 4.0))
        fy = float(rng.uniform(1.0, 4.0))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=3)
        r = 0.5 + 0.45 * np.sin(2 * np.pi * fx * xx + ph[0])
        g = 0.5 + 0.45 * np.cos(2 * np.pi * fy * yy + ph[1])
        b = 0.5 + 0.45 * np.sin(2 * np.pi * (xx + yy) + ph[2])
        img = np.stack([r, g, b], axis=-1)
        img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(img_u8, mode="RGB").save(calib_dir / f"sample_{idx:02d}.png")
    return sample_path


def ensure_csim() -> Path:
    csim_bin = CSIM_DIR / "npu_sim"
    if not csim_bin.exists():
        print("[1/5] Building bit-exact C simulator (csim/npu_sim)...")
        subprocess.run(["make", "-C", str(CSIM_DIR)], check=True)
    return csim_bin


def run_soc_and_profile(
    model_bin: Path,
    input_bin: Path,
    work_dir: Path,
    csim_bin: Path,
    bits: int,
    dma_bus_width: int,
    do_profile: bool,
) -> None:
    model_tag = f"tiny_cnn_int{bits}"
    golden_root = work_dir / "golden"
    golden_dir = golden_root / model_tag
    if golden_dir.exists():
        shutil.rmtree(golden_dir)
    golden_dir.mkdir(parents=True)

    print(f"\n[4/5] Generating CSIM bit-exact golden -> {golden_dir}")
    populate_with_csim(str(model_bin), str(input_bin), str(golden_dir), str(csim_bin))

    env = os.environ.copy()
    env["NPU_GOLDEN_DIR"] = str(golden_root)

    # 1) Full bit-exact verification on VexRiscv SoC Verilator
    print(f"\n[4/5] Building VexRiscv firmware & running {dma_bus_width}-bit DDR4 SoC bit-exact check...")
    subprocess.run(["make", "-C", str(SOC_FW_DIR), "clean"], check=True, env=env)
    subprocess.run(
        [
            "make", "-C", str(SOC_FW_DIR), "all",
            f"MODEL={model_tag}",
            f"DMA_BUS_WIDTH={dma_bus_width}",
            "PERF_ONLY=0",
        ],
        check=True,
        env=env,
    )
    sim_args = [
        "make", "-C", str(SOC_SIM_DIR), "run",
        f"DMA_BUS_WIDTH={dma_bus_width}",
    ]
    proc = subprocess.run(sim_args, capture_output=True, text=True, check=True)
    sim_log = work_dir / "soc_bitexact.log"
    sim_log.write_text(proc.stdout + proc.stderr)
    if "RESULT: PASS" not in proc.stdout:
        raise RuntimeError(f"SoC bit-exact check did not print RESULT: PASS. See {sim_log}")
    print(f"      SoC RTL vs CSIM: 100% BIT-EXACT PASS! (log: {sim_log})")

    if not do_profile:
        return

    # 2) Pure CMDQ_START wall-clock trace + Visual Profiler HTML
    print("\n[5/5] Capturing cycle-exact hardware timeline (PROFILE=1, CMDQ_START)...")
    subprocess.run(["make", "-C", str(SOC_FW_DIR), "clean"], check=True, env=env)
    subprocess.run(
        [
            "make", "-C", str(SOC_FW_DIR), "all",
            f"MODEL={model_tag}",
            f"DMA_BUS_WIDTH={dma_bus_width}",
            "PERF_ONLY=1",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            "make", "-C", str(SOC_SIM_DIR), "run",
            f"DMA_BUS_WIDTH={dma_bus_width}",
            "PROFILE=1",
        ],
        check=True,
    )

    owtr_src = SOC_SIM_DIR / "owlet_trace.owtr"
    owtr_dst = work_dir / f"{model_tag}.owtr"
    shutil.move(str(owtr_src), str(owtr_dst))

    html_out = work_dir / f"{model_tag}_profile.html"
    subprocess.run(
        [
            sys.executable, str(PROFILER_CLI), "build",
            "--trace", str(owtr_dst),
            "--meta", str(golden_dir / "metadata.json"),
            "--title", f"Owlet Quickstart Tiny CNN (INT{bits}, {dma_bus_width}-bit DDR4 SoC)",
            "--max-events", "100000",
            "--html", str(html_out),
        ],
        check=True,
    )
    print(f"\n[DONE] Open interactive hardware timeline in any browser:\n       {html_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Owlet NPU Offline Quickstart CNN Demo")
    parser.add_argument("--bits", type=int, choices=[8, 16], default=8,
                        help="Quantization bit-width: 8 (INT8) or 16 (INT16)")
    parser.add_argument("--soc", action="store_true",
                        help="Also run full VexRiscv SoC Verilator bit-exact verification")
    parser.add_argument("--profile", action="store_true",
                        help="Capture hardware trace & build Owlet Visual Profiler HTML (implies --soc)")
    parser.add_argument("--dma-bus-width", type=int, choices=[32, 64, 128], default=128,
                        help="SoC DMA bus width in bits (default: 128)")
    parser.add_argument("--work-dir", type=Path, default=DEMO_DIR / "work",
                        help="Output directory for demo artifacts")
    args = parser.parse_args()
    if args.profile:
        args.soc = True

    t_start = time.time()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    csim_bin = ensure_csim()

    onnx_path = work_dir / "tiny_cnn.onnx"
    calib_dir = work_dir / "calib"
    print(f"[1/5] Exporting compact 6-layer CNN (Conv+DWConv+Add+GAP+FC) -> {onnx_path}")
    export_tiny_cnn_onnx(onnx_path)
    sample_img = generate_synthetic_images(calib_dir, num_images=16)

    # Prepare raw RGB NCHW input binary for onnx_converter
    arr_u8 = np.array(Image.open(sample_img).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
    raw_in = work_dir / "input_raw.bin"
    arr_u8.tofile(raw_in)

    model_bin = work_dir / f"tiny_cnn_int{args.bits}.npu1.bin"
    print(f"\n[2/5] Quantizing (INT{args.bits}), fusing, tiling & packing -> {model_bin}")
    convert_model(
        str(onnx_path),
        str(calib_dir),
        str(raw_in),
        str(model_bin),
        input_format="int8-nchw",
        num_calib=16,
        bits=args.bits,
    )

    input_bin = work_dir / f"tiny_cnn_int{args.bits}.npu1_input.bin"
    meta_npz = work_dir / f"tiny_cnn_int{args.bits}.npu1_meta.npz"
    out_bin = work_dir / f"tiny_cnn_int{args.bits}_csim_out.bin"

    print(f"\n[3/5] Running bit-exact CSIM ({csim_bin.name}) vs ONNX Runtime FP32...")
    env = os.environ.copy()
    env["ACC_WIDTH"] = "44"
    subprocess.run([str(csim_bin), str(model_bin), str(input_bin), str(out_bin)], check=True, env=env)

    # Compare FP32 ONNXRuntime vs dequantized NPU CSIM output
    meta = np.load(meta_npz)
    out_scale = float(meta["output_scale"])
    out_zp = int(meta["output_zp"]) if "output_zp" in meta else 0
    raw_out = np.fromfile(out_bin, dtype=np.int16 if args.bits == 16 else np.int8)
    npu_fp32 = (raw_out.astype(np.float32) - out_zp) * out_scale

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    fp32_in = ((arr_u8.astype(np.float32) - 127.5) / 255.0)[None]
    ort_out = sess.run(None, {sess.get_inputs()[0].name: fp32_in})[0].ravel()

    cos = cosine_sim(ort_out, npu_fp32)
    top1_fp32 = int(np.argmax(ort_out))
    top1_npu = int(np.argmax(npu_fp32))

    print("\n" + "=" * 62)
    print(f"  Owlet Quickstart Tiny CNN (INT{args.bits}) — Accuracy Summary")
    print("=" * 62)
    print(f"  FP32 Top-1 Class : {top1_fp32} (logit={ort_out[top1_fp32]:+.4f})")
    print(f"  NPU  Top-1 Class : {top1_npu} (logit={npu_fp32[top1_npu]:+.4f})")
    print(f"  Cosine Similarity: {cos:.6f}")
    print(f"  Elapsed (CSIM)   : {time.time() - t_start:.2f} s")
    print("=" * 62)
    if cos < 0.95:
        raise RuntimeError(f"Unexpectedly low cosine similarity: {cos:.6f}")

    if args.soc:
        run_soc_and_profile(
            model_bin=model_bin,
            input_bin=input_bin,
            work_dir=work_dir,
            csim_bin=csim_bin,
            bits=args.bits,
            dma_bus_width=args.dma_bus_width,
            do_profile=args.profile,
        )


if __name__ == "__main__":
    main()
