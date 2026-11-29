"""Models for phones without a usable NPU (e.g. Galaxy A70 / Snapdragon 675): AI backgrounds on the CPU.

The portable fp32 UNet (3.4 GB) does not fit a 6 GB phone, so its weights are quantized to 8 bit (dynamic
quantization: int8 weights, activations quantized on the fly; ConvInteger / MatMulInteger run on the CPU's
int8 dot-product units). ~0.9 GB.

  models/phone_cpu/unet_cpu.onnx      from models/portable/unet.onnx (export_portable_models.py)
  models/phone_cpu/vae_enc.onnx/.data, vae_dec.onnx/.data   portable fp32 VAE (any size), hard links

Usage:  .venv\\Scripts\\python.exe export_phone_cpu_models.py
"""
import shutil
import time
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

import glow_engine as ge

OUT = ge.MODELS_DIR / "phone_cpu"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = ge.PORTABLE_DIR / "unet.onnx"
    dst = OUT / "unet_cpu.onnx"
    if not dst.exists():
        t = time.time()
        pre = OUT / "unet_pre.onnx"
        print("Pre-processing (shape inference + graph cleanup)...", flush=True)
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True, save_as_external_data=True,
                          all_tensors_to_one_file=True, external_data_location="unet_pre.onnx.data")
        print("Quantizing Conv / MatMul / Gemm weights to int8...", flush=True)
        quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                         per_channel=False, use_external_data_format=False)
        for f in (pre, OUT / "unet_pre.onnx.data"):
            f.unlink(missing_ok=True)
        print(f"  {dst.name}: {dst.stat().st_size / 1e9:.2f} GB in {time.time() - t:.0f}s", flush=True)
    for f in ("vae_enc.onnx", "vae_enc.onnx.data", "vae_dec.onnx", "vae_dec.onnx.data"):
        d = OUT / f
        if not d.exists():
            try:
                d.hardlink_to(ge.PORTABLE_DIR / f)
            except OSError:
                shutil.copy2(ge.PORTABLE_DIR / f, d)
    onnx.checker.check_model(str(dst))
    print("ok", flush=True)


if __name__ == "__main__":
    main()
