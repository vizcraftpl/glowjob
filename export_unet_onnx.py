"""Exports the IC-Light UNet (8-channel input) to a static-shape fp16 ONNX model for the Hexagon NPU.

Usage:
  python export_unet_onnx.py --width 384 --height 512                 # batch 2 (cond + uncond together)
  python export_unet_onnx.py --width 576 --height 768 --batch 1 --sliced
      batch 1 + attention computed one head at a time: keeps the NPU's peak memory low enough for 768 px.

Writes models/unet_npu/unet_<W>x<H>[_b1].onnx (+ .onnx.data). Compile it with test_unet_npu.py.
"""
import argparse
import time
from pathlib import Path

import psutil
import torch
from diffusers.models.attention_processor import AttnProcessor, SlicedAttnProcessor

import glow_engine as ge
from sd_torch import load_ic_light_pipe

OUT_DIR = ge.BASE_DIR / "models" / "unet_npu"


class UNetWrapper(torch.nn.Module):
    """Plain (unhooked) UNet forward with tensor-only inputs/outputs."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, sample, timestep, encoder_hidden_states):
        return type(self.unet).forward(self.unet, sample, timestep, encoder_hidden_states, return_dict=False)[0]


def onnx_path(width: int, height: int, batch: int = 2) -> Path:
    return OUT_DIR / f"unet_{width}x{height}{'_b1' if batch == 1 else ''}.onnx"


def export(width: int, height: int, batch: int = 2, sliced: bool = False) -> Path:
    out = onnx_path(width, height, batch)
    if out.exists():
        print(f"Already exported: {out}")
        return out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pipe = load_ic_light_pipe()
    unet = pipe.unet.eval().half()  # fp16: what the NPU runs, and fits the 2 GB protobuf limit
    unet.set_attn_processor(SlicedAttnProcessor(slice_size=1) if sliced else AttnProcessor())
    wrapper = UNetWrapper(unet).eval()

    sample = torch.randn(batch, 8, height // 8, width // 8).half()
    timestep = torch.tensor([500.0])  # stays fp32
    ehs = torch.randn(batch, 77, 768).half()

    print(f"Exporting UNet {tuple(sample.shape)} sliced={sliced} -> {out}", flush=True)
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (sample, timestep, ehs), str(out),
            input_names=["sample", "timestep", "encoder_hidden_states"], output_names=["noise_pred"],
            opset_version=18, dynamo=True, external_data=True, optimize=True,
        )
    print(f"Done in {time.time() - t:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    a = argparse.ArgumentParser()
    a.add_argument("--width", type=int, default=384)
    a.add_argument("--height", type=int, default=512)
    a.add_argument("--batch", type=int, choices=[1, 2], default=2)
    a.add_argument("--sliced", action="store_true")
    args = a.parse_args()
    export(args.width, args.height, args.batch, args.sliced)
