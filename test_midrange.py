"""Quality of the QDQ (int8) models from quantize_midrange.py against the fp32/fp16 originals, on the CPU, on the
held-out photos (every 4th photo; calibration used the others).

  python test_midrange.py                          # every model
  python test_midrange.py --only realesrgan birefnet
  python test_midrange.py --only iclight --out C:/ajaja/sm7750-compare

Aims: upscaler / restore PSNR > 35 dB, cut-out mask IoU > 0.97; the eraser and IC-Light are reported (PSNR, SSIM)
with side-by-side PNGs for IC-Light (left fp32, right int8).
The CPU runs the QDQ graph with the same integer scales as the NPU program, so this is close to what the phone gets.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import glow_engine as ge                       # noqa: E402
import quantize_midrange as qm                 # noqa: E402
from restore import apply_curves               # noqa: E402

M, Q = qm.M, qm.OUT


def psnr(a, b, peak=1.0) -> float:
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(peak * peak / mse)


def ssim(a, b) -> float:
    """Mean SSIM over the luma, 8x8 box windows (images HxWx3, 0..1)."""
    def luma(x):
        return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114

    def box(x, k=8):
        c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), 0), 1)
        return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

    x, y = luma(np.asarray(a, np.float64)), luma(np.asarray(b, np.float64))
    mx, my = box(x), box(y)
    vx, vy, cxy = box(x * x) - mx * mx, box(y * y) - my * my, box(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(np.mean(((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))))


def sessions(rel_fp: Path, rel_q: str):
    return ge.cpu_session(rel_fp), ge.cpu_session(Q / rel_q)


def run1(s, x):
    return s.run(None, {s.get_inputs()[0].name: x})[0]


def stats(name, vals, unit, aim=None, higher=True):
    v = np.asarray(vals)
    ok = "" if aim is None else ("  PASS" if (v.mean() > aim if higher else v.mean() < aim) else f"  MISS (aim {aim})")
    print(f"{name}: mean {v.mean():.3f} {unit}, min {v.min():.3f}, max {v.max():.3f} over {len(v)}{ok}", flush=True)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n": len(v)}


def t_realesrgan(files):
    fp, q = sessions(M / "phone" / "realesrgan_x4_256.onnx", "realesrgan_x4_256.onnx")
    xs = list(qm.image_inputs("realesrgan", files, seed=7))
    return stats("upscaler PSNR", [psnr(np.clip(run1(fp, x), 0, 1), np.clip(run1(q, x), 0, 1)) for x in xs], "dB", 35)


def t_birefnet(files):
    fp, q = sessions(M / "birefnet-general-lite-npu.onnx", "birefnet-general-lite-npu.onnx")
    ious = []
    for f in files:
        x = qm.birefnet_input(qm.load_rgb(f))
        a, b = run1(fp, x)[0, 0] > 0.5, run1(q, x)[0, 0] > 0.5
        ious.append((a & b).sum() / max((a | b).sum(), 1))
    return stats("cut-out mask IoU", ious, "", 0.97)


def t_migan(files):
    fp, q = sessions(M / "eraser" / "migan_512.onnx", "eraser/migan_512.onnx")
    full, hole_only = [], []
    for x in qm.image_inputs("migan", files, seed=7):
        hole = (x[0, 0] < 0)[..., None]            # channel 0 is 0.5 - hole
        a, b = (np.clip(run1(fp, x)[0], -1, 1).transpose(1, 2, 0) + 1) / 2, \
            (np.clip(run1(q, x)[0], -1, 1).transpose(1, 2, 0) + 1) / 2
        img = (x[0, 1:].transpose(1, 2, 0) + 1) / 2
        ca, cb = np.where(hole, a, img), np.where(hole, b, img)   # composited like the app
        full.append(psnr(ca, cb))
        hole_only.append(psnr(a[hole[..., 0]], b[hole[..., 0]]))
    return {"composited": stats("eraser PSNR (composited tile)", full, "dB"),
            "hole": stats("eraser PSNR (hole pixels only)", hole_only, "dB")}


def t_lowlight(files):
    fp, q = sessions(M / "restore" / "lowlight_curves_256.onnx", "restore_npu/lowlight_curves_256.onnx")
    rng = np.random.default_rng(7)
    out = []
    for f in files:
        rgb = qm.darken(np.asarray(qm.load_rgb(f, 1024), np.float32) / 255, rng)
        small = np.asarray(Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).resize((256, 256), Image.BILINEAR),
                           np.float32) / 255
        x = small.transpose(2, 0, 1)[None].copy()
        h, w = rgb.shape[:2]
        up = lambda r: np.stack([np.asarray(Image.fromarray(r[0, c], "F").resize((w, h), Image.BILINEAR))
                                 for c in range(3)], -1)
        out.append(psnr(apply_curves(rgb, up(run1(fp, x))), apply_curves(rgb, up(run1(q, x)))))
    return stats("low-light fix PSNR (brightened photo)", out, "dB", 35)


def t_nafnet(files):
    fp, q = sessions(M / "restore" / "nafnet_denoise_1024.onnx", "restore_npu/nafnet_denoise_1024.onnx")
    xs = list(qm.image_inputs("nafnet", files, seed=7))
    return stats("denoise PSNR", [psnr(np.clip(run1(fp, x), 0, 1), np.clip(run1(q, x), 0, 1)) for x in xs], "dB", 35)


def t_iclight(files, out_dir: Path, steps: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = qm.cutout_masks(files)
    res = []
    for k, f in enumerate(files):
        im = qm.load_rgb(f, 1400)
        size = "384x512" if im.height >= im.width else "512x384"
        imgs, times = [], []
        for label, unet, vae in (("fp32", qm.unet_fp32(size), M / "vae_npu"),
                                 ("int8", Q / "unet_npu" / qm.unet_src(size).name, Q / "vae_npu")):
            e, side = qm.iclight_engine(size, unet, vae)
            t = time.time()
            imgs.append(np.asarray(e.run(im, masks[f], qm.PROMPTS[k], "lowres, bad anatomy, worst quality",
                                         qm.DIRS[k], steps, 2.5, side, seed=42 + k), np.float32) / 255)
            times.append(time.time() - t)
            del e
        p, s = psnr(*imgs), ssim(*imgs)
        side_by_side = np.concatenate([imgs[0], np.full((imgs[0].shape[0], 8, 3), 1.0), imgs[1]], 1)
        png = out_dir / f"{k + 1}_{f.stem}_{size}_fp32-left_int8-right.png"
        Image.fromarray((side_by_side * 255 + 0.5).astype(np.uint8)).save(png)
        print(f"IC-Light {f.name} ({size}, {steps} steps): PSNR {p:.2f} dB, SSIM {s:.4f} "
              f"(CPU fp32 {times[0]:.0f}s, QDQ {times[1]:.0f}s) -> {png}", flush=True)
        res.append((p, s))
    return {"psnr": stats("IC-Light PSNR", [r[0] for r in res], "dB"),
            "ssim": stats("IC-Light SSIM", [r[1] for r in res], "")}


TESTS = {"realesrgan": (t_realesrgan, 24), "birefnet": (t_birefnet, 12), "migan": (t_migan, 24),
         "lowlight": (t_lowlight, 16), "nafnet": (t_nafnet, 8)}

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--only", nargs="*", choices=list(TESTS) + ["iclight"])
    a.add_argument("--photos", type=Path)
    a.add_argument("--out", type=Path, default=BASE.parent / "sm7750-compare")
    a.add_argument("--steps", type=int, default=16)
    args = a.parse_args()
    test = qm.photos("test", args.photos)
    print(f"{len(test)} held-out photos", flush=True)
    for name in args.only or (list(TESTS) + ["iclight"]):
        t = time.time()
        if name == "iclight":
            t_iclight(test[:3], args.out, args.steps)
        else:
            fn, n = TESTS[name]
            fn(test[:n])
        print(f"  ({name}: {time.time() - t:.0f}s)", flush=True)
