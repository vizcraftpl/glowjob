"""Exports the photo-restore models (Denoise and Low-light fix) into models/restore/:

  nafnet_denoise.onnx        NAFNet-SIDD-width32 (MIT, real camera noise), any size that is a multiple of 16
                             (CPU, NVIDIA GPU)
  nafnet_denoise_1024.onnx   the same, fixed 1024x1024 tile (source for the Snapdragon NPU programs; smaller tiles
                             give colour blotches on dark fine texture: the channel attention sees too little)
  lowlight_curves_256.onnx   Semantic-Guided Zero-shot low-light net (SGZ, MIT): a 256x256 copy of the photo ->
                             per-pixel brightening curves; the app applies them to the full-size photo itself
                             (glowjob restore.py / Android Restore.kt)

All plain convolutions (NAFNet: 1x1/3x3/depthwise convs, a channel layer norm, pixel shuffle; SGZ: 7 depthwise
separable convs), so the Hexagon NPU runs them whole. Compile with compile_restore.py.

NAFNet's weights are on Google Drive only: downloaded with gdown (pip install gdown), or put the file at
models/restore/NAFNet-SIDD-width32.pth yourself.
Usage:  python export_restore_models.py
"""
import hashlib
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent
OUT = BASE / "models" / "restore"
TILE = 256          # low-light curve net input
DENOISE_TILE = 1024
NAFNET_GDRIVE = "1lsByk21Xw-6aW7epCwOQxvm6HYCQZPHZ"   # NAFNet-SIDD-width32.pth (github.com/megvii-research/NAFNet)
SGZ_URL = ("https://raw.githubusercontent.com/ShenZheng2000/Semantic-Guided-Low-Light-Image-Enhancement/main/"
           "weight/Epoch99.pth")
SGZ_SHA256 = "54d87f6f3a2b5ee495abec7e714afcdf60eaa8d15370dd500792cd4f45f442f1"


# --------------------------------------------------------------------------- NAFNet (MIT, megvii-research/NAFNet)
class LayerNorm2d(nn.Module):
    """Layer norm over channels; plain ops (ReduceMean, Sub, Mul, Sqrt, Div) that every backend runs."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        dw = c * 2
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.conv4 = nn.Conv2d(c, c * 2, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    @staticmethod
    def gate(x):
        a, b = x.chunk(2, dim=1)
        return a * b

    def forward(self, inp):
        x = self.gate(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        x = self.conv5(self.gate(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class NAFNet(nn.Module):
    """Input/output 0..1 RGB; height and width must be multiples of 16 (the caller pads)."""

    def __init__(self, width=32, enc=(2, 2, 4, 8), middle=12, dec=(2, 2, 2, 2)):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.encoders, self.decoders, self.ups, self.downs = (nn.ModuleList() for _ in range(4))
        c = width
        for n in enc:
            self.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(c) for _ in range(middle)])
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, c * 2, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))

    def forward(self, inp):
        x = self.intro(inp)
        skips = []
        for e, d in zip(self.encoders, self.downs):
            x = e(x)
            skips.append(x)
            x = d(x)
        x = self.middle_blks(x)
        for dcd, up, s in zip(self.decoders, self.ups, skips[::-1]):
            x = dcd(up(x) + s)
        return self.ending(x) + inp


# --------------------------------------------------------------------------- SGZ curve net (MIT)
class DSC(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.depth_conv = nn.Conv2d(i, i, 3, padding=1, groups=i)
        self.point_conv = nn.Conv2d(i, o, 1)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class SgzCurves(nn.Module):
    """SGZ's enhancement-factor network without its resize steps: 0..1 RGB -> curve strength (-1..1) per pixel and
    channel. The app resizes the photo to the net's size, upsamples the curves and applies them 8 times:
    x = x + r * (x^2 - x)."""

    def __init__(self, f=32):
        super().__init__()
        self.e_conv1 = DSC(3, f)
        self.e_conv2, self.e_conv3, self.e_conv4 = DSC(f, f), DSC(f, f), DSC(f, f)
        self.e_conv5, self.e_conv6, self.e_conv7 = DSC(2 * f, f), DSC(2 * f, f), DSC(2 * f, 3)

    def forward(self, x):
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        return torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))


# --------------------------------------------------------------------------- export
def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _export(net, dst: Path, shape, in_name, out_name, dynamic=False):
    if dst.exists():
        print("Already exported:", dst.name)
        return
    t = time.time()
    kw = {}
    if dynamic:
        hh, ww = torch.export.Dim("h16", min=1, max=512) * 16, torch.export.Dim("w16", min=1, max=512) * 16
        kw["dynamic_shapes"] = ({2: hh, 3: ww},)
    with torch.no_grad():
        torch.onnx.export(net, (torch.rand(*shape),), str(dst), input_names=[in_name], output_names=[out_name],
                          opset_version=18, dynamo=True, external_data=False, **kw)
    print(f"Exported {dst.name} in {time.time() - t:.0f}s")


def nafnet_weights() -> Path:
    pth = OUT / "NAFNet-SIDD-width32.pth"
    if not pth.exists():
        import gdown   # pip install gdown
        gdown.download(id=NAFNET_GDRIVE, output=str(pth), quiet=False)
    return pth


def export_nafnet():
    if (OUT / "nafnet_denoise.onnx").exists() and (OUT / f"nafnet_denoise_{DENOISE_TILE}.onnx").exists():
        print("Already exported: NAFNet")
        return
    sd = torch.load(nafnet_weights(), map_location="cpu", weights_only=True)
    sd = sd.get("params", sd.get("params_ema", sd))
    net = NAFNet().eval()
    net.load_state_dict(sd, strict=True)
    _export(net, OUT / f"nafnet_denoise_{DENOISE_TILE}.onnx", (1, 3, DENOISE_TILE, DENOISE_TILE), "image", "denoised")
    _export(net, OUT / "nafnet_denoise.onnx", (1, 3, 256, 384), "image", "denoised", dynamic=True)


def export_sgz():
    pth = OUT / "SGZ-Epoch99.pth"
    if not pth.exists():
        print("Downloading", SGZ_URL)
        urllib.request.urlretrieve(SGZ_URL, pth)
    if _sha256(pth) != SGZ_SHA256:
        pth.unlink()
        raise SystemExit("SGZ weights: unexpected checksum (download again)")
    net = SgzCurves().eval()
    net.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True), strict=True)
    _export(net, OUT / f"lowlight_curves_{TILE}.onnx", (1, 3, TILE, TILE), "image", "curves")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    export_sgz()
    export_nafnet()
    print("All done")
