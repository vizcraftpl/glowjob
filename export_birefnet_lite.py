"""Exports BiRefNet-lite (ZhengPeng7/BiRefNet_lite) to ONNX with the deformable convolutions as the native
ONNX DeformConv op (opset 19).

The public ONNX (rembg) expands each deformable conv into huge gather/bilinear tensors (64 x 49 x 256 x 256 floats,
~784 MB each, several alive at once): ~5.7 GB peak RAM, which gets the Android app killed. With DeformConv,
ONNX Runtime computes it directly (~1 GB).

torchvision is not available for Windows ARM64, and BiRefNet only needs it for deform_conv2d (plus backbones
it doesn't use), so small stand-ins are injected before the model code is imported.
Usage:  python export_birefnet_lite.py   ->  models/birefnet-general-lite-dc.onnx
"""
import sys
import time
import types
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent
OUT = BASE / "models" / "birefnet-general-lite-dc.onnx"


class _DeformConv(torch.autograd.Function):
    """Exports as ONNX DeformConv; forward only needs the right shape for tracing."""

    @staticmethod
    def forward(ctx, x, offset, weight, bias, mask, sh, sw, ph, pw, kh, kw, og):
        n, _, h, w = x.shape
        return x.new_zeros(n, weight.shape[0], (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1)

    @staticmethod
    def symbolic(g, x, offset, weight, bias, mask, sh, sw, ph, pw, kh, kw, og):
        return g.op("DeformConv", x, weight, offset, bias, mask, dilations_i=[1, 1], group_i=1,
                    kernel_shape_i=[kh, kw], offset_group_i=og, pads_i=[ph, pw, ph, pw], strides_i=[sh, sw])


def deform_conv2d(input, offset, weight, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), mask=None):
    two = lambda v: (v, v) if isinstance(v, int) else tuple(v)
    (sh, sw), (ph, pw) = two(stride), two(padding)
    assert two(dilation) == (1, 1)
    kh, kw = weight.shape[2], weight.shape[3]
    og = offset.shape[1] // (2 * kh * kw)
    if bias is None:
        bias = weight.new_zeros(weight.shape[0])
    if mask is None:
        mask = offset.new_ones(offset.shape[0], og * kh * kw, offset.shape[2], offset.shape[3])
    return _DeformConv.apply(input, offset, weight, bias, mask, sh, sw, ph, pw, kh, kw, og)


def _install_stubs():
    def unused(*a, **k):
        raise RuntimeError("torchvision backbones are not used by BiRefNet-lite")

    tv = types.ModuleType("torchvision"); tv.__path__ = []
    ops = types.ModuleType("torchvision.ops"); ops.deform_conv2d = deform_conv2d
    models = types.ModuleType("torchvision.models")
    for name in ("vgg16", "vgg16_bn", "resnet50"):
        setattr(models, name, unused)
    for name in ("VGG16_Weights", "VGG16_BN_Weights", "ResNet50_Weights"):
        setattr(models, name, types.SimpleNamespace(DEFAULT=None))
    tv.ops, tv.models = ops, models
    kornia = types.ModuleType("kornia"); kornia.__path__ = []
    kf = types.ModuleType("kornia.filters"); kf.laplacian = unused; kornia.filters = kf
    sys.modules.update({"torchvision": tv, "torchvision.ops": ops, "torchvision.models": models,
                        "kornia": kornia, "kornia.filters": kf})


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[-1]  # final prediction (logits)


if __name__ == "__main__":
    _install_stubs()
    from transformers import AutoModelForImageSegmentation

    model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_lite", trust_remote_code=True)
    model = Wrapper(model.float().eval())
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(model, (torch.rand(1, 3, 1024, 1024),), str(OUT), input_names=["input_image"],
                          output_names=["output_image"], opset_version=19, dynamo=False, do_constant_folding=True)
    print(f"Exported {OUT.name} in {time.time() - t:.0f}s, {OUT.stat().st_size / 2**20:.0f} MB")
