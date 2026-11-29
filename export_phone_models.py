"""Exports the extra models the Android app needs into models/phone/:

  text_encoder.onnx      CLIP text encoder of Realistic Vision 5.1 (fp32, input_ids int64 [1,77])
  tokenizer/vocab.json, merges.txt
  realesrgan_x4_256.onnx Real-ESRGAN x4plus, fixed 256x256 tile -> 1024x1024 (for the NPU)

The UNet / VAE / BiRefNet / depth models are reused from models/ as they are.
Usage:  python export_phone_models.py
"""
import shutil
import time
import urllib.request
from pathlib import Path

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent
OUT = BASE / "models" / "phone"
RV = "SG161222/Realistic_Vision_V5.1_noVAE"
ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
TILE = 256


# --------------------------------------------------------------------------- Real-ESRGAN (RRDBNet) architecture
class RDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, nf=64, nb=23, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def export_esrgan():
    dst = OUT / f"realesrgan_x4_{TILE}.onnx"
    if dst.exists():
        print("Already exported:", dst.name)
        return
    pth = BASE / "models" / "RealESRGAN_x4plus.pth"
    if not pth.exists():
        print("Downloading", ESRGAN_URL)
        urllib.request.urlretrieve(ESRGAN_URL, pth)
    sd = torch.load(pth, map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    net = RRDBNet().eval()
    net.load_state_dict(sd, strict=True)
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(net, (torch.rand(1, 3, TILE, TILE),), str(dst), input_names=["image"],
                          output_names=["upscaled"], opset_version=18, dynamo=True, external_data=False)
    print(f"Exported {dst.name} in {time.time() - t:.0f}s")


def export_text_encoder():
    from transformers import CLIPTextModel, CLIPTokenizer

    dst = OUT / "text_encoder.onnx"
    tok_dir = OUT / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok = CLIPTokenizer.from_pretrained(RV, subfolder="tokenizer")
    src = Path(tok.vocab_file).parent
    for f in ("vocab.json", "merges.txt"):
        shutil.copy(src / f, tok_dir / f)
    # reference tokenisation so the app's tokenizer can be checked against it
    (tok_dir / "reference.txt").write_text(
        "\n".join(f"{p}\t{' '.join(map(str, tok(p, padding='max_length', max_length=77).input_ids))}"
                  for p in ("rooftop terrace, golden hour sunlight, warm backlight, glowing rim light, detailed "
                            "background, high quality photo",
                            "lowres, bad anatomy, plastic skin, oversaturated, blurry, watermark")), encoding="utf-8")
    if dst.exists():
        print("Already exported:", dst.name)
        return

    class Enc(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids):
            return self.m(ids)[0]

    te = CLIPTextModel.from_pretrained(RV, subfolder="text_encoder", torch_dtype=torch.float32).eval()
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(Enc(te), (torch.zeros(1, 77, dtype=torch.int64),), str(dst), input_names=["input_ids"],
                          output_names=["last_hidden_state"], opset_version=18, dynamo=True, external_data=False)
    print(f"Exported {dst.name} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    torch.set_num_threads(psutil.cpu_count())
    OUT.mkdir(parents=True, exist_ok=True)
    export_text_encoder()
    export_esrgan()
    print("All done")
