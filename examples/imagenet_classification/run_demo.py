#!/usr/bin/env python3
"""
Owlet NPU End-to-End ImageNet-1K Classification Demo (MobileNetV2 / ResNet-18).

Runs a real pretrained ImageNet-1K CNN end-to-end on the Owlet NPU toolchain:

  1. Export pretrained torchvision MobileNetV2 (64 layers) or ResNet-18 (31 layers)
     to static ONNX with ImageNet RGB normalization folded into Conv0/BN0
  2. Prepare test image & lightweight PTQ calibration set (or use --image / --calib-dir)
  3. Quantize (INT8 or INT16), fuse, tile, and pack -> NPU1 binary
  4. Run bit-exact C simulator (csim/npu_sim) & compare Top-5 predictions + Cosine
     against ONNX Runtime FP32
  5. (--soc)     Verify 100% bit-exact execution on 128-bit DDR4 VexRiscv SoC Verilator
  6. (--profile) Capture cycle-exact hardware timeline & build Visual Profiler HTML

Usage:
  python3 examples/imagenet_classification/run_demo.py
  python3 examples/imagenet_classification/run_demo.py --model resnet18 --bits 16
  python3 examples/imagenet_classification/run_demo.py --image photo.jpg --soc --profile

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance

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

PYTORCH_HUB_SAMPLE_URL = "https://github.com/pytorch/hub/raw/master/images/dog.jpg"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def center_crop_resize(img: Image.Image, size: int = 224) -> Image.Image:
    """Standard ImageNet validation resize(256) + center_crop(224)."""
    img = img.convert("RGB")
    w, h = img.size
    short = min(w, h)
    scale = 256.0 / float(short)
    nw, nh = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
    img = img.resize((nw, nh), Image.BILINEAR)
    left = (nw - size) // 2
    top = (nh - size) // 2
    return img.crop((left, top, left + size, top + size))


def export_imagenet_onnx(model_name: str, onnx_path: Path) -> List[str]:
    """Export pretrained torchvision model with ImageNet mean/std folded into Conv0+BN0."""
    import torch
    from torchvision import models

    if model_name == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
        net = models.mobilenet_v2(weights=weights).eval()
        conv0 = net.features[0][0]
        bn0 = net.features[0][1]
    elif model_name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        net = models.resnet18(weights=weights).eval()
        conv0 = net.conv1
        bn0 = net.bn1
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    categories = list(weights.meta["categories"])
    if onnx_path.exists():
        print(f"[1/5] Using cached ONNX model: {onnx_path}")
        return categories

    print(f"[1/5] Exporting pretrained torchvision {model_name} (ImageNet-1K) -> {onnx_path}")
    # Fold ImageNet normalization into Conv0 + BN0 so the exported ONNX accepts
    # Owlet's native int8-nchw input x_in = (pixel - 127.5) / 255 in [-0.5, 0.5]:
    #   x_norm[c] = (x_in[c] + 0.5 - mean[c]) / std[c]
    #             = x_in[c] / std[c] + (0.5 - mean[c]) / std[c]
    with torch.no_grad():
        mean_t = torch.tensor(IMAGENET_MEAN, dtype=conv0.weight.dtype)
        std_t = torch.tensor(IMAGENET_STD, dtype=conv0.weight.dtype)
        offset_t = (0.5 - mean_t) / std_t  # [3]
        # Contribution of constant channel offset across Conv0 spatial kernel
        conv_offset = (conv0.weight * offset_t.view(1, 3, 1, 1)).sum(dim=(1, 2, 3))
        conv0.weight.div_(std_t.view(1, 3, 1, 1))
        bn0.running_mean.sub_(conv_offset)

    dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        opset_version=13,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(net, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(net, dummy, str(onnx_path), **export_kwargs)
    return categories


def prepare_sample_image(user_image: Optional[Path], work_dir: Path) -> Path:
    if user_image is not None:
        if not user_image.exists():
            raise FileNotFoundError(f"Input image not found: {user_image}")
        return user_image

    cached = work_dir / "sample_dog.jpg"
    if cached.exists():
        return cached

    print(f"[2/5] Downloading PyTorch Hub public sample image -> {cached}")
    try:
        urllib.request.urlretrieve(PYTORCH_HUB_SAMPLE_URL, str(cached))
        return cached
    except Exception as exc:
        print(f"      Warning: could not download sample image ({exc}); generating synthetic fallback.")
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32) / 255.0
        rgb = np.stack([
            0.5 + 0.4 * np.sin(6 * np.pi * xx),
            0.5 + 0.4 * np.cos(6 * np.pi * yy),
            0.5 + 0.4 * np.sin(4 * np.pi * (xx + yy)),
        ], axis=-1)
        Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(cached)
        return cached


def prepare_calib_dir(
    user_calib: Optional[Path], sample_img: Path, work_dir: Path, num_calib: int
) -> Tuple[Path, int]:
    if user_calib is not None:
        imgs = sorted(
            glob.glob(str(user_calib / "**" / "*.jpg"), recursive=True)
            + glob.glob(str(user_calib / "**" / "*.jpeg"), recursive=True)
            + glob.glob(str(user_calib / "**" / "*.png"), recursive=True)
        )
        if not imgs:
            raise FileNotFoundError(f"No jpg/png images found in --calib-dir {user_calib}")
        return user_calib, min(num_calib, len(imgs))

    # Build a diverse 16-image calibration set via crops, flips & tonal jitter
    calib_dir = work_dir / "auto_calib"
    calib_dir.mkdir(parents=True, exist_ok=True)
    base = Image.open(sample_img).convert("RGB")
    w, h = base.size
    specs = [
        (0.00, 0.00, 1.00, 1.00, False, 1.00, 1.00),
        (0.05, 0.05, 0.95, 0.95, False, 1.00, 1.00),
        (0.00, 0.00, 0.85, 0.85, False, 1.10, 1.05),
        (0.15, 0.15, 1.00, 1.00, False, 0.90, 0.95),
        (0.10, 0.00, 0.90, 0.90, True,  1.05, 1.10),
        (0.00, 0.10, 0.90, 1.00, True,  0.95, 0.90),
        (0.08, 0.08, 0.92, 0.92, False, 1.20, 1.00),
        (0.08, 0.08, 0.92, 0.92, True,  0.80, 1.05),
        (0.00, 0.00, 0.75, 0.75, False, 1.00, 1.20),
        (0.25, 0.25, 1.00, 1.00, False, 1.00, 0.80),
        (0.20, 0.00, 1.00, 0.80, True,  1.15, 0.90),
        (0.00, 0.20, 0.80, 1.00, False, 0.85, 1.15),
        (0.12, 0.12, 0.88, 0.88, False, 1.00, 1.00),
        (0.04, 0.04, 0.96, 0.96, True,  1.00, 1.00),
        (0.10, 0.10, 0.90, 0.90, False, 1.10, 1.10),
        (0.10, 0.10, 0.90, 0.90, True,  0.90, 0.90),
    ]
    n_gen = min(num_calib, len(specs))
    for i in range(n_gen):
        x0, y0, x1, y1, flip, br, ct = specs[i]
        crop = base.crop((int(w * x0), int(h * y0), max(1, int(w * x1)), max(1, int(h * y1))))
        if flip:
            crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
        crop = ImageEnhance.Brightness(crop).enhance(br)
        crop = ImageEnhance.Contrast(crop).enhance(ct)
        crop = crop.resize((224, 224), Image.BILINEAR)
        crop.save(calib_dir / f"calib_{i:02d}.jpg", quality=95)
    return calib_dir, n_gen


def ensure_csim() -> Path:
    csim_bin = CSIM_DIR / "npu_sim"
    if not csim_bin.exists():
        print("Building bit-exact C simulator (csim/npu_sim)...")
        subprocess.run(["make", "-C", str(CSIM_DIR)], check=True)
    return csim_bin


def print_top5_table(
    model_name: str,
    bits: int,
    fp32_logits: np.ndarray,
    npu_logits: np.ndarray,
    categories: List[str],
    elapsed_s: float,
) -> float:
    cos = cosine_sim(fp32_logits, npu_logits)
    p_fp32 = softmax(fp32_logits)
    p_npu = softmax(npu_logits)
    top5_fp32 = np.argsort(fp32_logits)[-5:][::-1]
    top5_npu = np.argsort(npu_logits)[-5:][::-1]

    print("\n" + "=" * 78)
    print(f"  Owlet NPU ImageNet-1K Demo — {model_name.upper()} (INT{bits})")
    print(f"  Cosine Similarity (NPU vs FP32): {cos:.6f}   |   CSIM Elapsed: {elapsed_s:.2f} s")
    print("=" * 78)
    print(f"  {'Rank':<5} | {'ONNX Runtime FP32':<33} | {'Owlet NPU (INT' + str(bits) + ')':<33}")
    print("-" * 78)
    for r in range(5):
        i_f, i_n = int(top5_fp32[r]), int(top5_npu[r])
        lbl_f = f"{categories[i_f][:22]} ({p_fp32[i_f]*100:5.1f}%)"
        lbl_n = f"{categories[i_n][:22]} ({p_npu[i_n]*100:5.1f}%)"
        print(f"  #{r + 1:<4} | {lbl_f:<33} | {lbl_n:<33}")
    print("=" * 78)
    return cos


def run_soc_and_profile(
    model_name: str,
    bits: int,
    model_bin: Path,
    input_bin: Path,
    work_dir: Path,
    csim_bin: Path,
    dma_bus_width: int,
    do_profile: bool,
) -> None:
    model_tag = f"{model_name}_int{bits}"
    golden_root = work_dir / "golden"
    golden_dir = golden_root / model_tag
    if golden_dir.exists():
        shutil.rmtree(golden_dir)
    golden_dir.mkdir(parents=True)

    print(f"\n[4/5] Generating CSIM bit-exact golden -> {golden_dir}")
    populate_with_csim(str(model_bin), str(input_bin), str(golden_dir), str(csim_bin))

    env = os.environ.copy()
    env["NPU_GOLDEN_DIR"] = str(golden_root)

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
    proc = subprocess.run(
        ["make", "-C", str(SOC_SIM_DIR), "run", f"DMA_BUS_WIDTH={dma_bus_width}"],
        capture_output=True, text=True, check=True,
    )
    sim_log = work_dir / f"{model_tag}_soc_bitexact.log"
    sim_log.write_text(proc.stdout + proc.stderr)
    if "RESULT: PASS" not in proc.stdout:
        raise RuntimeError(f"SoC bit-exact check failed. See {sim_log}")
    print(f"      SoC RTL vs CSIM: 100% BIT-EXACT PASS! (log: {sim_log})")

    if not do_profile:
        return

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
        ["make", "-C", str(SOC_SIM_DIR), "run", f"DMA_BUS_WIDTH={dma_bus_width}", "PROFILE=1"],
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
            "--title", f"Owlet NPU — {model_name.upper()} INT{bits} ({dma_bus_width}-bit DDR4 SoC)",
            "--html", str(html_out),
        ],
        check=True,
    )
    print(f"\n[DONE] Open interactive hardware timeline in any browser:\n       {html_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Owlet NPU ImageNet-1K Classification Demo")
    parser.add_argument("--model", choices=["mobilenetv2", "resnet18"], default="mobilenetv2",
                        help="Pretrained torchvision backbone (default: mobilenetv2)")
    parser.add_argument("--bits", type=int, choices=[8, 16], default=8,
                        help="Quantization bit-width: 8 (INT8) or 16 (INT16)")
    parser.add_argument("--onnx", type=Path, default=None,
                        help="Optional custom ONNX model path (skips torchvision export)")
    parser.add_argument("--image", type=Path, default=None,
                        help="Input RGB image to classify (default: PyTorch Hub sample dog.jpg)")
    parser.add_argument("--calib-dir", type=Path, default=None,
                        help="Optional calibration image directory (default: auto-generated crops)")
    parser.add_argument("--num-calib", type=int, default=16,
                        help="Number of calibration images (default: 16)")
    parser.add_argument("--soc", action="store_true",
                        help="Run full VexRiscv SoC Verilator bit-exact verification")
    parser.add_argument("--profile", action="store_true",
                        help="Capture hardware trace & build Visual Profiler HTML (implies --soc)")
    parser.add_argument("--dma-bus-width", type=int, choices=[32, 64, 128], default=128,
                        help="SoC DMA bus width in bits (default: 128)")
    parser.add_argument("--work-dir", type=Path, default=DEMO_DIR / "work",
                        help="Output directory for demo artifacts")
    args = parser.parse_args()
    if args.profile:
        args.soc = True

    t0 = time.time()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    csim_bin = ensure_csim()

    if args.onnx is not None:
        onnx_path = args.onnx.resolve()
        try:
            from torchvision import models
            categories = list(models.MobileNet_V2_Weights.IMAGENET1K_V1.meta["categories"])
        except Exception:
            categories = [f"class_{i}" for i in range(1000)]
    else:
        onnx_path = work_dir / f"{args.model}_imagenet_folded.onnx"
        categories = export_imagenet_onnx(args.model, onnx_path)

    sample_img = prepare_sample_image(args.image, work_dir)
    calib_dir, actual_calib = prepare_calib_dir(args.calib_dir, sample_img, work_dir, args.num_calib)

    # Preprocess test image: standard ImageNet resize(256) + center_crop(224)
    img_224 = center_crop_resize(Image.open(sample_img), size=224)
    arr_u8 = np.array(img_224, dtype=np.uint8).transpose(2, 0, 1)  # CHW
    raw_in = work_dir / "input_224.bin"
    arr_u8.tofile(raw_in)

    tag = f"{args.model}_int{args.bits}"
    model_bin = work_dir / f"{tag}.npu1.bin"
    print(f"\n[2/5] Quantizing {args.model} (INT{args.bits}, {actual_calib} calib imgs), fusing & packing...")
    convert_model(
        str(onnx_path),
        str(calib_dir),
        str(raw_in),
        str(model_bin),
        input_format="int8-nchw",
        num_calib=actual_calib,
        bits=args.bits,
    )

    input_bin = work_dir / f"{tag}.npu1_input.bin"
    meta_npz = work_dir / f"{tag}.npu1_meta.npz"
    out_bin = work_dir / f"{tag}_csim_out.bin"

    print(f"\n[3/5] Running Owlet bit-exact CSIM ({csim_bin.name}) vs ONNX Runtime FP32...")
    env = os.environ.copy()
    env["ACC_WIDTH"] = "44"
    subprocess.run([str(csim_bin), str(model_bin), str(input_bin), str(out_bin)], check=True, env=env)

    meta = np.load(meta_npz)
    out_scale = float(meta["output_scale"])
    out_zp = int(meta["output_zp"]) if "output_zp" in meta else 0
    raw_out = np.fromfile(out_bin, dtype=np.int16 if args.bits == 16 else np.int8)
    npu_logits = (raw_out.astype(np.float32) - out_zp) * out_scale

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    fp32_in = ((arr_u8.astype(np.float32) - 127.5) / 255.0)[None]
    fp32_logits = sess.run(None, {sess.get_inputs()[0].name: fp32_in})[0].ravel()

    print_top5_table(args.model, args.bits, fp32_logits, npu_logits, categories, time.time() - t0)

    if args.soc:
        run_soc_and_profile(
            model_name=args.model,
            bits=args.bits,
            model_bin=model_bin,
            input_bin=input_bin,
            work_dir=work_dir,
            csim_bin=csim_bin,
            dma_bus_width=args.dma_bus_width,
            do_profile=args.profile,
        )


if __name__ == "__main__":
    main()
