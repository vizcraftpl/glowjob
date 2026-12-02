"""Compiles the eraser model (export_eraser.py) for every supported accelerator.

  python compile_eraser.py                   # all Snapdragon NPUs: x1e (PC), motorola (8 Gen 5), flip6 (8 Gen 3),
                                             #   sd7gen4 (7 Gen 4, int8: models/int8/eraser/ from quantize_midrange.py)
  python compile_eraser.py --target flip6    # one chip
  python compile_eraser.py --target nvidia   # NVIDIA GPU: TensorRT engine (cache) + speed test, on the NVIDIA PC

Snapdragon: QNN cross-device prepare on this PC (as compile_for_phone.py), fp16 (int8 on chips without fp16), as
  models/pc_npu/X1E/eraser/migan_512.npu_ctx.onnx (+ _qnn.bin)          -> PC download npu/X1E/eraser/
  models/phone_npu/<SoC>/eraser/migan_512.npu_ctx.onnx (+ _qnn.bin)     -> phone package npu/<SoC>/eraser/
NVIDIA needs:  pip install onnxruntime-gpu "tensorrt-cu12-libs==10.*"   (ORT 1.32 wants TensorRT 10, nvinfer_10;
the plain tensorrt-cu12 package now brings 11, which ORT can't load, and the app then runs on CUDA instead).
On an RTX 3050 Ti: TensorRT fp16 23 ms, CUDA 77 ms, CPU (i7-12700H) ~385 ms per 512 fill.
NVIDIA: TensorRT engines are tied to one GPU model and driver, so the app builds and caches its own on first use
(models/eraser/trt_cache). This target builds that cache here and reports the speed, to check the GPU path.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
SRC = BASE / "models" / "eraser" / "migan_512.onnx"
REL = "eraser/migan_512.onnx"
NPU_TARGETS = ("x1e", "motorola", "flip6", "sd7gen4")


def bench(sess, label: str):
    x = np.random.default_rng(0).standard_normal((1, 4, 512, 512)).astype(np.float32)
    want = sess.get_inputs()[0]
    if want.type == "tensor(float16)":
        x = x.astype(np.float16)
    sess.run(None, {want.name: x})
    t = time.time()
    for _ in range(10):
        sess.run(None, {want.name: x})
    print(f"{label}: {(time.time() - t) * 100:.0f} ms per 512x512 fill", flush=True)


def compile_npu(target: str):
    import onnxruntime as ort
    import compile_for_phone as cfp
    cfp.use_target(target)
    print(f"target {target}: {cfp.SOC_NAME}, Hexagon v{cfp.HTP_ARCH}, {cfp.PRECISION} -> {cfp.OUT}", flush=True)
    dev = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"
           and d.device.type == ort.OrtHardwareDeviceType.NPU]
    if not dev:
        raise SystemExit("No Snapdragon NPU (QNN) on this PC: compile on the Snapdragon X PC")
    cfp.compile_one(REL, SRC, dev)
    if target == "x1e":   # runs only on a Snapdragon X Elite NPU: speed check where this PC is one
        try:
            so = ort.SessionOptions()
            so.add_provider_for_devices(dev, {"htp_performance_mode": "burst", "enable_htp_fp16_precision": "1"})
            bench(ort.InferenceSession(str(cfp.OUT / "eraser" / "migan_512.npu_ctx.onnx"), so), "Hexagon NPU (X1E)")
        except Exception as e:
            print(f"(no speed check on this PC: {str(e).splitlines()[0][:120]})", flush=True)


def compile_nvidia():
    os.environ["GLOWJOB_MODELS"] = str(BASE / "models")
    import onnxruntime as ort
    print("providers:", ort.get_available_providers(), flush=True)
    try:   # onnxruntime-gpu finds CUDA / cuDNN / TensorRT from the pip packages when asked to
        ort.preload_dlls()
    except Exception:
        pass
    import eraser
    s = eraser._gpu_session(SRC)
    if s is None:
        raise SystemExit('No NVIDIA GPU session: pip install onnxruntime-gpu (and "tensorrt-cu12-libs==10.*" for TensorRT)')
    bench(s[0], s[1])
    import glow_engine as ge
    bench(ge.cpu_session(SRC), "CPU")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--target", choices=NPU_TARGETS + ("nvidia", "all"), default="all")
    args = a.parse_args()
    if not SRC.exists():
        raise SystemExit(f"{SRC} missing: run export_eraser.py first")
    sys.path.insert(0, str(BASE))
    if args.target == "nvidia":
        compile_nvidia()
        raise SystemExit
    import onnxruntime as ort
    import onnxruntime_qnn as qnn
    ort.set_default_logger_severity(3)
    ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
    for t in (NPU_TARGETS if args.target == "all" else (args.target,)):
        compile_npu(t)
    print("All done", flush=True)
