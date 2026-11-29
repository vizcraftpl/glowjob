"""Exports the portable IC-Light model set: runs on any machine with plain ONNX Runtime (CPU now; GPU backends
later), at any working size. Unlike models/unet_npu (fixed-shape programs for the Snapdragon NPU), these have
dynamic batch / height / width.

  models/portable/unet.onnx (+ unet.onnx.data)   fp32, sample (B,8,H/8,W/8), timestep (1), ehs (B,77,768)
  models/portable/vae_enc.onnx (+ .data)         image (1,3,H,W) in [-1,1]  -> moments (1,8,H/8,W/8)
  models/portable/vae_dec.onnx (+ .data)         latent/0.18215 (1,4,H/8,W/8) -> image (1,3,H,W) in [-1,1]
  models/portable/text_encoder.onnx, tokenizer/  copied from models/phone (export_phone_models.py)

Usage:  .venv\\Scripts\\python.exe export_portable_models.py [--check-only]
Tooling only (needs torch + diffusers); the app itself does not.
"""
import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
from diffusers.models.attention_processor import AttnProcessor

import glow_engine as ge
from export_unet_onnx import UNetWrapper
from export_vae_onnx import Decoder, Encoder
from sd_torch import load_ic_light_pipe

OUT = ge.PORTABLE_DIR


def _export(module, args, path: Path, inputs, outputs, dynamic_axes):
    """Legacy (TorchScript) exporter: handles dynamic spatial sizes for SD UNets reliably. Writes to a temp dir,
    then re-saves as one .onnx + one .onnx.data file."""
    if path.exists():
        print(f"Already exported: {path.name}")
        return
    t = time.time()
    print(f"Exporting {path.name} ...", flush=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        tmp_path = Path(tmp) / path.name
        with torch.no_grad():
            torch.onnx.export(module, args, str(tmp_path), input_names=inputs, output_names=outputs,
                              dynamic_axes=dynamic_axes, opset_version=17, dynamo=False, do_constant_folding=True)
        m = onnx.load(str(tmp_path), load_external_data=True)
        onnx.save(m, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                  location=path.name + ".data", size_threshold=1024)
    print(f"  done in {time.time() - t:.0f}s", flush=True)


def export_all():
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = load_ic_light_pipe()
    unet = pipe.unet.eval().float()
    unet.set_attn_processor(AttnProcessor())
    _export(UNetWrapper(unet).eval(),
            (torch.randn(2, 8, 64, 48), torch.tensor([500.0]), torch.randn(2, 77, 768)),
            OUT / "unet.onnx", ["sample", "timestep", "encoder_hidden_states"], ["noise_pred"],
            {"sample": {0: "batch", 2: "lh", 3: "lw"}, "encoder_hidden_states": {0: "batch"},
             "noise_pred": {0: "batch", 2: "lh", 3: "lw"}})
    vae = pipe.vae.eval().float()
    _export(Encoder(vae).eval(), (torch.randn(1, 3, 512, 384),), OUT / "vae_enc.onnx", ["image"], ["moments"],
            {"image": {2: "h", 3: "w"}, "moments": {2: "lh", 3: "lw"}})
    _export(Decoder(vae).eval(), (torch.randn(1, 4, 64, 48),), OUT / "vae_dec.onnx", ["latent"], ["image"],
            {"latent": {2: "lh", 3: "lw"}, "image": {2: "h", 3: "w"}})
    # text encoder + tokenizer: same files as the phone build (hard links, no extra disk space)
    phone = ge.MODELS_DIR / "phone"
    for rel in ("text_encoder.onnx", "tokenizer/vocab.json", "tokenizer/merges.txt"):
        dst = OUT / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                dst.hardlink_to(phone / rel)
            except OSError:
                shutil.copy2(phone / rel, dst)


def check():
    """ONNX (CPU) vs torch at two different sizes, so the dynamic shapes are exercised."""
    pipe = load_ic_light_pipe()
    unet, vae = pipe.unet.eval().float(), pipe.vae.eval().float()
    so = ort.SessionOptions()
    for name, mod, mk in [
        ("unet", UNetWrapper(unet), lambda h, w: {"sample": np.random.randn(2, 8, h // 8, w // 8).astype(np.float32),
                                                   "timestep": np.array([421.0], np.float32),
                                                   "encoder_hidden_states": np.random.randn(2, 77, 768).astype(np.float32)}),
        ("vae_enc", Encoder(vae), lambda h, w: {"image": np.random.uniform(-1, 1, (1, 3, h, w)).astype(np.float32)}),
        ("vae_dec", Decoder(vae), lambda h, w: {"latent": np.random.randn(1, 4, h // 8, w // 8).astype(np.float32)}),
    ]:
        s = ort.InferenceSession(str(OUT / f"{name}.onnx"), so, providers=["CPUExecutionProvider"])
        for h, w in ((512, 384), (448, 640)):
            feed = mk(h, w)
            o = s.run(None, feed)[0]
            with torch.no_grad():
                r = mod(*[torch.from_numpy(v) for v in feed.values()]).numpy()
            print(f"{name} {w}x{h}: out {o.shape}, max |onnx - torch| = {np.abs(o - r).max():.2e} "
                  f"(output range {np.abs(r).max():.2f})", flush=True)


if __name__ == "__main__":
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    a = argparse.ArgumentParser()
    a.add_argument("--check-only", action="store_true")
    args = a.parse_args()
    if not args.check_only:
        export_all()
    check()
