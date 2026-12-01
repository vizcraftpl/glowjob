"""Checks the NPU cut-out model against the CPU one: same masks? how much faster?

  python test_cutout_npu.py photo1.jpg photo2.jpg ...            QNN NPU (compiles + caches the program first)
  python test_cutout_npu.py --ep cuda photo.jpg                  NVIDIA, CUDA
  python test_cutout_npu.py --ep trt photo.jpg                   NVIDIA, TensorRT: builds the engine into models/trt_cache
                                                                 (~13 min once); the app then uses it instead of CUDA
  python test_cutout_npu.py --ctx models/pc_npu/X1E/birefnet-general-lite-npu.npu_ctx.onnx photo.jpg

Reference: birefnet-general-lite-dc.onnx on the CPU. Prints per photo: time, mean |diff|, IoU of the >0.5 masks.
Writes <photo>.mask_cpu.png / .mask_<ep>.png next to the script's out/ folder for a look.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

BASE = Path(__file__).resolve().parent
CPU_MODEL = BASE / "models" / "birefnet-general-lite-dc.onnx"
NPU_MODEL = BASE / "models" / "birefnet-general-lite-npu.onnx"
OUT = BASE / "out" / "cutout_test"


def prep(img: Image.Image, dtype=np.float32):
    a = np.asarray(img.convert("RGB").resize((1024, 1024), Image.LANCZOS), dtype=np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return np.transpose(a, (2, 0, 1))[None].astype(dtype)


def post(pred):
    p = np.squeeze(pred).astype(np.float32)
    if p.min() < 0 or p.max() > 1:
        p = 1 / (1 + np.exp(-np.clip(p, -20, 20)))
    return (p - p.min()) / (p.max() - p.min() + 1e-8)


def session(ep: str, ctx: Path | None, strict: bool):
    so = ort.SessionOptions()
    so.log_severity_level = 1   # QNN EP prints how many nodes it took
    if ep == "npu":
        import onnxruntime_qnn as qnn
        ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
        dev = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"
               and d.device.type == ort.OrtHardwareDeviceType.NPU]
        if strict:
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        model = ctx or NPU_MODEL.with_name(NPU_MODEL.stem + ".npu_ctx.onnx")
        if not model.exists():   # compile natively for this PC's NPU and cache the program
            so.add_session_config_entry("ep.context_enable", "1")
            so.add_session_config_entry("ep.context_file_path", str(model))
            so.add_session_config_entry("ep.context_embed_mode", "0")
            src = NPU_MODEL
        else:
            src = model
        so.add_provider_for_devices(dev, {"htp_performance_mode": "burst", "enable_htp_fp16_precision": "1"})
        return ort.InferenceSession(str(src), so)
    if ep in ("cuda", "trt"):   # load the CUDA / cuDNN (and TensorRT) DLLs, or ORT silently runs on the CPU
        import edit_photo
        import glow_engine
        if not glow_engine.gpu_available():
            raise SystemExit("no usable NVIDIA GPU (onnxruntime-gpu + CUDA 12 / cuDNN 9 needed)")
        if ep == "trt" and not edit_photo._trt_dlls():
            raise SystemExit("TensorRT 10 libraries not found (pip install tensorrt-cu12-libs)")
    if ep == "cuda":
        return glow_engine.gpu_session(NPU_MODEL)
    if ep == "trt":
        cache = BASE / "models" / "trt_cache"
        cache.mkdir(parents=True, exist_ok=True)
        trt = {"trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache),
               "trt_timing_cache_enable": True, "trt_timing_cache_path": str(cache)}
        return ort.InferenceSession(str(NPU_MODEL), so, providers=[("TensorrtExecutionProvider", trt),
                                                                   "CUDAExecutionProvider", "CPUExecutionProvider"])
    return ort.InferenceSession(str(NPU_MODEL), so, providers=["CPUExecutionProvider"])


def run(s, img):
    inp = s.get_inputs()[0]
    x = prep(img, np.float16 if "float16" in inp.type else np.float32)
    t = time.time()
    out = s.run(None, {inp.name: x})[-1]
    return post(out), time.time() - t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("photos", nargs="+", type=Path)
    a.add_argument("--ep", choices=("npu", "cuda", "trt", "cpu"), default="npu")
    a.add_argument("--ctx", type=Path, help="use this compiled NPU program")
    a.add_argument("--model", type=Path, help="NPU/GPU model to test (default models/birefnet-general-lite-npu.onnx),"
                                              " e.g. the int8 one from quantize_birefnet_npu.py")
    a.add_argument("--strict", action="store_true", help="fail if any node would fall back to the CPU")
    a.add_argument("--no-ref", action="store_true", help="skip the CPU reference")
    args = a.parse_args()
    if args.model:
        NPU_MODEL = args.model.resolve()
    OUT.mkdir(parents=True, exist_ok=True)

    t = time.time()
    s = session(args.ep, args.ctx, args.strict)
    print(f"RESULT {args.ep} session ready in {time.time() - t:.0f}s, providers {s.get_providers()}", flush=True)
    if args.ep in ("cuda", "trt") and s.get_providers()[0] not in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
        raise SystemExit("ran on the CPU, not the GPU")
    ref = None if args.no_ref else ort.InferenceSession(str(CPU_MODEL), providers=["CPUExecutionProvider"])
    for p in args.photos:
        img = Image.open(p)
        run(s, img)   # warm-up
        m, dt = run(s, img)
        Image.fromarray((m * 255).astype(np.uint8)).save(OUT / f"{p.stem}.mask_{args.ep}.png")
        line = f"RESULT {p.name}: {args.ep} {dt:.2f}s"
        if ref is not None:
            r, rt = run(ref, img)
            Image.fromarray((r * 255).astype(np.uint8)).save(OUT / f"{p.stem}.mask_cpu.png")
            iou = ((m > .5) & (r > .5)).sum() / max(((m > .5) | (r > .5)).sum(), 1)
            line += f" | cpu {rt:.2f}s | mean|diff| {np.abs(m - r).mean():.4f} | IoU {iou:.4f}"
        print(line, flush=True)
