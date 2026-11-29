"""Exports the Stable Diffusion VAE encoder and decoder to static-shape ONNX models for the Hexagon NPU.

Usage:  python export_vae_onnx.py --width 576 --height 768
Writes models/vae_npu/vae_enc_<W>x<H>.onnx and vae_dec_<W>x<H>.onnx. Compile each with test_unet_npu.py.
"""
import argparse
import time
from pathlib import Path

import psutil
import torch

import glow_engine as ge
from sd_torch import load_ic_light_pipe

OUT_DIR = ge.BASE_DIR / "models" / "vae_npu"


class Encoder(torch.nn.Module):
    """image (1,3,H,W) in [-1,1] -> latent moments (1,8,H/8,W/8)  (mean + logvar)."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, x):
        h = self.vae.encoder(x)
        return self.vae.quant_conv(h) if self.vae.quant_conv is not None else h


class Decoder(torch.nn.Module):
    """latent (1,4,H/8,W/8), already divided by the scaling factor -> image (1,3,H,W) in [-1,1]."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, z):
        if self.vae.post_quant_conv is not None:
            z = self.vae.post_quant_conv(z)
        return self.vae.decoder(z)


def paths(width: int, height: int) -> tuple[Path, Path]:
    return OUT_DIR / f"vae_enc_{width}x{height}.onnx", OUT_DIR / f"vae_dec_{width}x{height}.onnx"


def export(width: int, height: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vae = load_ic_light_pipe().vae.eval().float()
    enc_path, dec_path = paths(width, height)
    jobs = [
        (enc_path, Encoder(vae).eval(), torch.randn(1, 3, height, width), "image", "moments"),
        (dec_path, Decoder(vae).eval(), torch.randn(1, 4, height // 8, width // 8), "latent", "image"),
    ]
    for path, module, dummy, iname, oname in jobs:
        if path.exists():
            print(f"Already exported: {path}")
            continue
        t = time.time()
        print(f"Exporting {path.name} {tuple(dummy.shape)}", flush=True)
        with torch.no_grad():
            torch.onnx.export(module, (dummy,), str(path), input_names=[iname], output_names=[oname],
                              opset_version=18, dynamo=True, external_data=True, optimize=True)
        print(f"Done {path.name} in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    a = argparse.ArgumentParser()
    a.add_argument("--width", type=int, default=576)
    a.add_argument("--height", type=int, default=768)
    args = a.parse_args()
    export(args.width, args.height)
