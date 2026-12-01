"""Compiles the NPU programs for a phone on this laptop.

Targets: motorola (Motorola Signature, Snapdragon 8 Gen 5, SM8845, Hexagon v81)
         flip6    (Samsung Galaxy Z Flip 6, Snapdragon 8 Gen 3 for Galaxy, SM8650, Hexagon v75)
         x1e      (Snapdragon X Elite PCs, X1E-xx-xxx, SC8380XP, Hexagon v73 -> models/pc_npu/X1E)

The phone runs out of memory compiling the 1.7 GB UNet itself, so the programs are prepared here with QNN's
cross-device prepare and copied over. Output: models/phone_npu/<soc>/<same layout as on the phone>.
Usage:  python compile_for_phone.py --target motorola            (Detail 512 set + upscaler)
        python compile_for_phone.py --target flip6 --with768     (also Detail 768)
        python compile_for_phone.py --only realesrgan_x4_256.onnx
        python compile_for_phone.py --target motorola --shared   (all sizes, one set of weights per model: recommended)
        python compile_for_phone.py --target x1e --only birefnet-general-lite-npu.onnx   (just the NPU cut-out)
"""
import argparse
import os
import shutil
import time
from pathlib import Path

import onnxruntime as ort
import onnxruntime_qnn as qnn
import psutil

BASE = Path(__file__).resolve().parent
# QNN soc_model ids found by probing (57 = SM8650, 69 = SM8750, 87 = SM8850, 97 = SM8845)
TARGETS = {"motorola": ("SM8845", "97", "81"), "flip6": ("SM8650", "57", "75"),
           # Snapdragon X Elite PCs (X1E-xx-xxx = SC8380XP, Hexagon v73), for the PC app. Cross-compiled like the
           # phones: compiling on the NPU itself runs out of NPU memory on the 2nd weight-shared UNet.
           "x1e": ("X1E", "60", "73")}
LABEL = {"X1E": "SC8380XP"}   # soc_type in a compiled program's label, where it differs from the folder name
OUT = BASE / "models" / "phone_npu" / "SM8845"
SOC_NAME, SOC_MODEL, HTP_ARCH = TARGETS["motorola"]

# phone-relative name -> source model on this PC
SRC = {"realesrgan_x4_256.onnx": BASE / "models" / "phone" / "realesrgan_x4_256.onnx",
       # cut-out with GridSample instead of DeformConv (patch_birefnet_npu.py): runs fully on the NPU
       "birefnet-general-lite-npu.onnx": BASE / "models" / "birefnet-general-lite-npu.onnx"}
for s in ("384x512", "512x384"):
    SRC[f"unet_npu/unet_{s}.onnx"] = BASE / "models" / "unet_npu" / f"unet_{s}.onnx"
    SRC[f"vae_npu/vae_enc_{s}.onnx"] = BASE / "models" / "vae_npu" / f"vae_enc_{s}.onnx"
    SRC[f"vae_npu/vae_dec_{s}.onnx"] = BASE / "models" / "vae_npu" / f"vae_dec_{s}.onnx"
OPTIONAL = {}
for s in ("576x768", "768x576"):
    OPTIONAL[f"unet_npu/unet_{s}_b1.onnx"] = BASE / "models" / "unet_npu" / f"unet_{s}_b1.onnx"
    OPTIONAL[f"vae_npu/vae_enc_{s}.onnx"] = BASE / "models" / "vae_npu" / f"vae_enc_{s}.onnx"
    OPTIONAL[f"vae_npu/vae_dec_{s}.onnx"] = BASE / "models" / "vae_npu" / f"vae_dec_{s}.onnx"


def target_opts() -> dict:
    """Cross-compile for a phone's chip, or (SOC_MODEL None) compile natively for the NPU of this PC."""
    if SOC_MODEL is None:
        return {}
    return {"htp_arch": HTP_ARCH, "soc_model": SOC_MODEL, "enable_htp_cross_device_prepare": "1"}


def compile_group(rels: list, dev):
    """Compiles several models that have the same weights (one model at different sizes) into ONE QNN context
    with HTP weight sharing: the weights are stored once, in the first model's _qnn.bin, which every
    model's .npu_ctx.onnx references (4 UNets: 1.8 GB instead of 7.1 GB)."""
    outs = [(OUT / (r.removesuffix(".onnx") + ".npu_ctx.onnx")) for r in rels]
    first_bin = OUT / (rels[0].removesuffix(".onnx") + ".npu_ctx_qnn.bin")
    if all(o.exists() for o in outs) and first_bin.exists():
        print(f"already compiled: {', '.join(rels)}", flush=True)
        return
    for r in rels:
        for f in (OUT / (r.removesuffix(".onnx") + ".npu_ctx.onnx"), OUT / (r.removesuffix(".onnx") + ".npu_ctx_qnn.bin")):
            f.unlink(missing_ok=True)
    for i, rel in enumerate(rels):
        ctx = outs[i]
        ctx.parent.mkdir(parents=True, exist_ok=True)
        so = ort.SessionOptions()
        so.add_session_config_entry("ep.context_enable", "1")
        so.add_session_config_entry("ep.context_file_path", str(ctx))
        so.add_session_config_entry("ep.context_embed_mode", "0")
        so.add_session_config_entry("ep.share_ep_contexts", "1")
        if i == len(rels) - 1:
            so.add_session_config_entry("ep.stop_share_ep_contexts", "1")   # writes the shared _qnn.bin
        so.add_provider_for_devices(dev, {**target_opts(), "enable_htp_fp16_precision": "1",
                                          "htp_performance_mode": "burst", "enable_htp_weight_sharing": "1"})
        t = time.time()
        print(f"compiling {rel} (shared group {i + 1}/{len(rels)}) ...", flush=True)
        ort.InferenceSession(str({**SRC, **OPTIONAL}[rel]), so)
        print(f"done {rel} in {time.time() - t:.0f}s", flush=True)
    head = open(first_bin, "rb").read(4_000_000)
    import re as _re
    lab = _re.search(rb"soc_type=[A-Za-z0-9]+;arch=[0-9]+", head)
    print(f"label: {lab.group().decode() if lab else '?'}", flush=True)
    ok = f";arch={HTP_ARCH}".encode() in head   # the full label is printed above
    print(f"group -> {first_bin.name}: {first_bin.stat().st_size / 2**20:.0f} MB, target ok={ok}", flush=True)


def compile_one(rel: str, src: Path, dev):
    ctx = OUT / (rel.removesuffix(".onnx") + ".npu_ctx.onnx")
    binf = OUT / (rel.removesuffix(".onnx") + ".npu_ctx_qnn.bin")
    if ctx.exists() and binf.exists():
        print(f"already compiled: {rel}", flush=True)
        return
    ctx.parent.mkdir(parents=True, exist_ok=True)
    for f in (ctx, binf):
        f.unlink(missing_ok=True)
    so = ort.SessionOptions()
    so.add_session_config_entry("ep.context_enable", "1")
    so.add_session_config_entry("ep.context_file_path", str(ctx))
    so.add_session_config_entry("ep.context_embed_mode", "0")
    so.add_provider_for_devices(dev, {**target_opts(), "enable_htp_fp16_precision": "1", "htp_performance_mode": "burst"})
    t = time.time()
    print(f"compiling {rel} ...", flush=True)
    ort.InferenceSession(str(src), so)
    head = binf.read_bytes()[:4_000_000]
    # the label names the chip by its part number (X1E programs say SC8380XP)
    ok = f"soc_type={LABEL.get(SOC_NAME, SOC_NAME)};arch={HTP_ARCH}".encode() in head
    print(f"done {rel} in {time.time() - t:.0f}s, {binf.stat().st_size / 2**20:.0f} MB, target ok={ok}", flush=True)


if __name__ == "__main__":
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    a = argparse.ArgumentParser()
    a.add_argument("--with768", action="store_true")
    a.add_argument("--shared", action="store_true", help="all sizes, weights shared per model (recommended)")
    a.add_argument("--only")
    a.add_argument("--target", choices=sorted(TARGETS), default="motorola")
    a.add_argument("--cutout-src", type=Path, help="compile the cut-out from this model instead (e.g. the int8 one "
                                                   "from quantize_birefnet_npu.py); the program keeps its usual name")
    args = a.parse_args()
    if args.cutout_src:
        SRC["birefnet-general-lite-npu.onnx"] = args.cutout_src.resolve()
    SOC_NAME, SOC_MODEL, HTP_ARCH = TARGETS[args.target]
    OUT = BASE / "models" / ("pc_npu" if args.target == "x1e" else "phone_npu") / SOC_NAME
    print(f"target {args.target}: {SOC_NAME}, Hexagon v{HTP_ARCH} -> {OUT}", flush=True)
    ort.set_default_logger_severity(3)
    ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
    dev = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"
           and d.device.type == ort.OrtHardwareDeviceType.NPU]
    if args.shared:   # every size, weights shared per model family
        if args.target != "x1e":   # the PC app upscales with Real-ESRGAN ncnn on the GPU
            compile_one("realesrgan_x4_256.onnx", SRC["realesrgan_x4_256.onnx"], dev)
        compile_one("birefnet-general-lite-npu.onnx", SRC["birefnet-general-lite-npu.onnx"], dev)
        allm = sorted({**SRC, **OPTIONAL})
        for prefix in ("vae_npu/vae_enc_", "vae_npu/vae_dec_", "unet_npu/unet_"):
            compile_group([r for r in allm if r.startswith(prefix)], dev)
        print("All done", flush=True)
        raise SystemExit
    todo = dict(SRC, **(OPTIONAL if args.with768 else {}))
    if args.only:
        todo = {k: v for k, v in {**SRC, **OPTIONAL}.items() if k == args.only}
    # small ones first so the phone can be tested early
    for rel, src in sorted(todo.items(), key=lambda kv: (kv[0].startswith("unet"), kv[0])):
        compile_one(rel, src, dev)
    print("All done", flush=True)
