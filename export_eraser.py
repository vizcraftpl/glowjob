"""Exports the object eraser model: MI-GAN 512 (Places2) -> models/eraser/migan_512.onnx (and models/phone/eraser/).

MI-GAN (Picsart AI Research, MIT) is a 7 M-parameter mobile inpainting GAN. The traced weights are the ones IOPaint
uses (github.com/Sanster/models release "migan", MD5-checked). The export is a fixed 1x4x512x512 graph,
simplified to Conv / ConvTranspose / LeakyRelu / Mul / Clip / Add only, so QNN compiles all of it for the Hexagon NPU
(compile_eraser.py). Input: [0.5 - hole, image * (1 - hole)] with image in -1..1, hole 1 = erase. Output: RGB -1..1.

Needs: pip install torch onnx onnxslim onnxruntime
"""
import hashlib
import shutil
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
URL = "https://github.com/Sanster/models/releases/download/migan/migan_traced.pt"
MD5 = "76eb3b1a71c400ee3290524f7a11b89c"
SRC = BASE / "models" / "src" / "migan_traced.pt"
OUT = BASE / "models" / "eraser" / "migan_512.onnx"
PHONE = BASE / "models" / "phone" / "eraser" / "migan_512.onnx"   # same file, in the phone package's layout


def fetch():
    if SRC.exists() and hashlib.md5(SRC.read_bytes()).hexdigest() == MD5:
        return
    SRC.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, SRC)
    if hashlib.md5(SRC.read_bytes()).hexdigest() != MD5:
        raise SystemExit("MI-GAN download has the wrong checksum")


def main():
    import numpy as np
    import onnx
    import onnxruntime as ort
    import onnxslim
    import torch

    fetch()
    m = torch.jit.load(str(SRC), map_location="cpu").eval()
    x = torch.randn(1, 4, 512, 512)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = OUT.with_suffix(".raw.onnx")
    torch.onnx.export(m, (x,), str(raw), input_names=["input"], output_names=["output"], opset_version=17,
                      dynamo=False)
    g = onnxslim.slim(str(raw))   # folds the padding arithmetic: only plain conv ops are left
    onnx.save(g, str(OUT))
    raw.unlink()
    ops = sorted({n.op_type for n in g.graph.node})
    with torch.no_grad():
        ref = m(x).numpy()
    got = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    print(f"{OUT}: {OUT.stat().st_size / 1e6:.1f} MB, ops {ops}, max diff vs torch {np.abs(ref - got).max():.1e}")
    PHONE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT, PHONE)
    print(f"copied to {PHONE}")


if __name__ == "__main__":
    main()
