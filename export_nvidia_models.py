"""Exports the NVIDIA GPU model set: the portable IC-Light models (export_portable_models.py) in fp16, for ONNX
Runtime's CUDA execution provider (onnxruntime-gpu). Any working size, like the portable set; half the size
(UNet 1.7 GB), so it fits GPUs with 4 GB of memory.

  models/nvidia/unet.onnx (+ .data)      fp16 weights and maths, fp32 inputs/outputs (same interface as portable)
  models/nvidia/vae_enc.onnx (+ .data)   fp16, fp32 inputs/outputs
  models/nvidia/vae_dec.onnx (+ .data)   fp16, fp32 inputs/outputs

The text encoder stays the shared portable one (it runs once per prompt).

Usage:  .venv\\Scripts\\python.exe export_nvidia_models.py [--check-only]
Needs onnxruntime-gpu (pip install "onnxruntime-gpu[cuda,cudnn]": CUDA and cuDNN come as pip packages, only the
NVIDIA display driver is needed on the PC) and onnx. If models/portable is missing, it is exported first
(needs torch + diffusers + the IC-Light weights, see export_portable_models.py).
"""
import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.fusion_options import FusionOptions
from onnxruntime.transformers.optimizer import optimize_model

import glow_engine as ge

SRC = ge.PORTABLE_DIR
OUT = ge.MODELS_DIR / "gpu"
PARTS = ("unet", "vae_enc", "vae_dec")
# ONNX Runtime's default fp32 list (Resize, Range, ...). Normalisation layers stay fp16: ORT accumulates them in
# fp32 internally, and blocking them breaks the graph (fp16 scale/bias inputs on an fp32 node).
KEEP_FP32 = None


def convert(name: str):
    dst = OUT / f"{name}.onnx"
    if dst.exists():
        print(f"Already converted: {dst.name}")
        return
    t = time.time()
    print(f"Converting {name} to fp16 ...", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if name == "unet":
        # fused attention (MultiHeadAttention: flash / memory-efficient kernels) + fused LayerNorms. Without it,
        # Detail 768 overflows a 4 GB GPU into shared memory: 13.7 s per step instead of ~0.9 s.
        # GroupNorm / NhwcConv / BiasSplitGelu fusions are left out: they need channels-last and gain little.
        opts = FusionOptions("unet")
        opts.enable_nhwc_conv = opts.enable_group_norm = opts.enable_skip_group_norm = False
        opts.enable_bias_splitgelu = False
        m = optimize_model(str(SRC / "unet.onnx"), model_type="unet", opt_level=0, optimization_options=opts,
                           use_gpu=True)
        print(f"  fused: {', '.join(f'{k} {v}' for k, v in m.get_fused_operator_statistics().items() if v)}")
        m.convert_float_to_float16(keep_io_types=True)
        m.save_model_to_file(str(dst), use_external_data_format=True, all_tensors_to_one_file=True)
        print(f"  done in {time.time() - t:.0f}s, {sum(p.stat().st_size for p in OUT.glob('unet.onnx*')) / 1e9:.2f} GB")
        return
    # the converter needs every tensor's type (to put Casts around the ops kept in fp32); in-memory shape inference
    # fails on models over 2 GB, so infer on the files first
    # works on plain copies: make_packages.ps1 hard-links the portable files into dist/ and phone_cpu/, and onnx
    # 1.23 refuses external data with several hard links ("potential hardlink attack")
    with tempfile.TemporaryDirectory(dir=SRC) as tmp:
        for f in SRC.glob(f"{name}.onnx*"):
            shutil.copyfile(f, Path(tmp) / f.name)
        inferred = Path(tmp) / f"{name}.inferred.onnx"
        onnx.shape_inference.infer_shapes_path(str(Path(tmp) / f"{name}.onnx"), str(inferred))
        m = onnx.load(str(inferred), load_external_data=False)
        onnx.load_external_data_for_model(m, tmp)
    m = convert_float_to_float16(m, keep_io_types=True, op_block_list=KEEP_FP32, disable_shape_infer=True)
    onnx.save(m, str(dst), save_as_external_data=True, all_tensors_to_one_file=True,
              location=dst.name + ".data", size_threshold=1024)
    print(f"  done in {time.time() - t:.0f}s, {sum(p.stat().st_size for p in OUT.glob(name + '.onnx*')) / 1e9:.2f} GB",
          flush=True)


def check():
    """fp16 on the GPU vs fp32 portable on the CPU, at two sizes, plus timing."""
    if not ge.gpu_available():
        raise SystemExit("No CUDA GPU for ONNX Runtime (onnxruntime-gpu + NVIDIA driver needed)")
    rng = np.random.default_rng(0)
    feeds = {
        "unet": lambda h, w: {"sample": rng.standard_normal((2, 8, h // 8, w // 8), np.float32),
                              "timestep": np.array([421.0], np.float32),
                              "encoder_hidden_states": rng.standard_normal((2, 77, 768), np.float32)},
        "vae_enc": lambda h, w: {"image": rng.uniform(-1, 1, (1, 3, h, w)).astype(np.float32)},
        "vae_dec": lambda h, w: {"latent": rng.standard_normal((1, 4, h // 8, w // 8), np.float32)},
    }
    for name in PARTS:
        g = ge.gpu_session(OUT / f"{name}.onnx")
        c = ge.cpu_session(SRC / f"{name}.onnx")
        for h, w in ((512, 384), (768, 576)):
            feed = feeds[name](h, w)
            ge.run(g, feed)   # warm-up (cuDNN picks its algorithms per shape)
            t = time.time()
            o = ge.run(g, feed)
            dt = time.time() - t
            r = ge.run(c, feed)
            err = np.abs(o - r)
            print(f"{name} {w}x{h}: GPU {dt * 1000:.0f} ms, max |fp16 - fp32| = {err.max():.2e}, "
                  f"mean {err.mean():.2e} (output range {np.abs(r).max():.2f}), finite: {np.isfinite(o).all()}",
                  flush=True)
        del g, c


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check-only", action="store_true")
    args = a.parse_args()
    if not args.check_only:
        if not all((SRC / f"{p}.onnx").exists() for p in PARTS):
            import export_portable_models
            export_portable_models.export_all()
        for p in PARTS:
            convert(p)
    check()
