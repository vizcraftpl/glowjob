"""Photo restore modes: Denoise (NAFNet-SIDD) and Low-light fix (SGZ curves, then Denoise).

Where each model runs, best first:
  * Snapdragon NPU: compiled programs in models/restore_npu/ (compile_restore.py; fixed 1024x1024 tiles)
  * NVIDIA GPU: ONNX Runtime's CUDA provider (onnxruntime-gpu), portable model in 1024 px tiles
  * DirectML GPU (Windows, onnxruntime-directml), then CPU
Models: models/restore/ (export_restore_models.py). Same maths as the phone app's Restore.kt.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

import glow_engine as ge
from glowpaths import MODELS_DIR

RESTORE_DIR = MODELS_DIR / "restore"
RESTORE_NPU_DIR = MODELS_DIR / "restore_npu"   # this PC's chip programs (npu/<chip>/restore_npu/ on the server)
DENOISE = "nafnet_denoise.onnx"                # any size (multiples of 16)
DENOISE_TILE = "nafnet_denoise_1024.onnx"      # NPU source, 1024x1024
LOWLIGHT = "lowlight_curves_256.onnx"          # 256x256 -> curves
# 1024 px tiles: smaller ones give colour blotches on dark fine texture (the channel attention averages
# over each tile); bigger overlap does not help, bigger tiles do
NPU_TILE, GPU_TILE, PAD = 1024, 1024, 96
CURVE_SIZE, CURVE_STEPS = 256, 8

_sessions: dict[str, tuple[ort.InferenceSession, str, int | None]] = {}


def ready(name: str = DENOISE) -> bool:
    return (RESTORE_DIR / name).exists() or _npu_program(name) is not None


def _npu_program(name: str) -> Path | None:
    stem = name.removesuffix(".onnx")
    ctx = RESTORE_NPU_DIR / f"{stem}.npu_ctx.onnx"
    return ctx if ctx.exists() and (RESTORE_NPU_DIR / f"{stem}.npu_ctx_qnn.bin").exists() else None


def _gpu_providers() -> list[tuple[str, dict, str]]:
    have = ort.get_available_providers()
    out = []
    if "DmlExecutionProvider" in have and not os.environ.get("GLOWJOB_NO_GPU"):
        out.append(("DmlExecutionProvider", {}, "GPU (DirectML)"))
    return out


def session(kind: str) -> tuple[ort.InferenceSession, str, int | None]:
    """(session, device label, fixed tile or None) for 'denoise' or 'lowlight', cached."""
    if kind not in _sessions:
        _sessions[kind] = _open(kind)
        print(f"[Restore] {kind} on {_sessions[kind][1]}")
    return _sessions[kind]


def _open(kind: str) -> tuple[ort.InferenceSession, str, int | None]:
    npu_name, port_name = (DENOISE_TILE, DENOISE) if kind == "denoise" else (LOWLIGHT, LOWLIGHT)
    prog = _npu_program(npu_name)
    if prog is not None and "npu" in ge.qnn_devices():
        try:
            return ge.npu_session(prog), "Hexagon NPU", NPU_TILE if kind == "denoise" else None
        except Exception as e:
            print(f"[Restore] NPU program {prog.name} could not load ({str(e).splitlines()[0][:120]})")
    path = RESTORE_DIR / port_name
    if not path.exists():
        raise FileNotFoundError(f"Restore model missing: {path} (run export_restore_models.py)")
    tile = GPU_TILE if kind == "denoise" else None
    if ge.gpu_available():   # NVIDIA: loads the CUDA / cuDNN libraries, grows GPU memory only as needed
        try:
            s = ge.gpu_session(path)
            if kind == "denoise" and (ge.gpu_device() or {}).get("ep") != "dml":   # a small first run keeps the CUDA arena compact: on a 4 GB card a 1024 px
                # first run leaves it near full and every later tile takes ~4x longer (2.8 s instead of 0.7 s)
                s.run(None, {"image": np.zeros((1, 3, 256, 256), np.float32)})
            return s, f"GPU ({ge.gpu_name()})", tile
        except Exception as e:
            print(f"[Restore] NVIDIA GPU failed for {path.name}: {str(e).splitlines()[0][:160]}")
    for prov, opts, label in _gpu_providers():
        try:
            so = ort.SessionOptions()
            if prov == "DmlExecutionProvider":   # DirectML wants these off
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            s = ort.InferenceSession(str(path), so, providers=[(prov, opts), "CPUExecutionProvider"])
            if prov in s.get_providers():
                return s, label, tile
        except Exception as e:
            print(f"[Restore] {label} failed for {path.name}: {str(e).splitlines()[0][:160]}")
    return ge.cpu_session(path), f"CPU ({os.cpu_count()} threads)", tile


def release():
    _sessions.clear()


# --------------------------------------------------------------------------- denoise
def _tile_weights(t: int, pad: int) -> np.ndarray:
    """Feathered blend weight for a tile: 1 inside, linear ramp over `pad` px at the edges."""
    r = np.minimum(np.arange(t) + 1, t - np.arange(t)).astype(np.float32)
    r = np.clip(r / pad, 0.02, 1.0)
    return np.minimum(r[:, None], r[None, :])


def denoise_array(rgb: np.ndarray, strength: float = 1.0, report=lambda *a, **k: None) -> np.ndarray:
    """rgb float32 HxWx3 in 0..1 -> denoised, blended with the input by `strength` (0..1)."""
    sess, device, tile = session("denoise")
    h, w, _ = rgb.shape
    t = tile or GPU_TILE
    step = t - 2 * PAD
    # pad to cover whole tiles (reflect keeps the edges natural)
    ph, pw = max(t, -(-(h - 2 * PAD) // step) * step + 2 * PAD), max(t, -(-(w - 2 * PAD) // step) * step + 2 * PAD)
    src = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="reflect" if h > 1 and w > 1 else "edge")
    if src.shape[0] < ph or src.shape[1] < pw:   # reflect can't pad more than the image size
        src = np.pad(src, ((0, ph - src.shape[0]), (0, pw - src.shape[1]), (0, 0)), mode="edge")
    acc = np.zeros((ph, pw, 3), np.float32)
    wsum = np.zeros((ph, pw, 1), np.float32)
    wt = _tile_weights(t, PAD)[..., None]
    ys, xs = range(0, ph - t + 1, step), range(0, pw - t + 1, step)
    total, n, t0 = len(ys) * len(xs), 0, time.time()
    report("Denoising", 0, total, device)
    for y in ys:
        for x in xs:
            chw = src[y:y + t, x:x + t].transpose(2, 0, 1)[None]
            out = ge.run(sess, {"image": np.ascontiguousarray(chw)})[0].transpose(1, 2, 0)
            acc[y:y + t, x:x + t] += out * wt
            wsum[y:y + t, x:x + t] += wt
            n += 1
            per = (time.time() - t0) / n
            report("Denoising", n, total, f"{device} · tile {n}/{total} · ~{per * (total - n):.0f}s left")
    den = np.clip(acc[:h, :w] / np.maximum(wsum[:h, :w], 1e-6), 0, 1)
    s = float(np.clip(strength, 0, 1))
    return den if s >= 1 else rgb * (1 - s) + den * s


def denoise(image: Image.Image, strength: float = 1.0, report=lambda *a, **k: None) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    out = denoise_array(rgb, strength, report)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGB")


# --------------------------------------------------------------------------- low light
def curves_for(rgb: np.ndarray, report=lambda *a, **k: None) -> np.ndarray:
    """Per-pixel curve strength (-1..1), HxWx3, from the SGZ net run on a 256x256 copy."""
    sess, device, _ = session("lowlight")
    report("Brightening", detail=device)
    h, w, _ = rgb.shape
    small = np.asarray(Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).resize((CURVE_SIZE, CURVE_SIZE),
                                                                                    Image.BILINEAR), np.float32) / 255
    r = ge.run(sess, {"image": np.ascontiguousarray(small.transpose(2, 0, 1)[None])})[0]
    # smooth map: upsample each channel bilinearly to the photo's size
    return np.stack([np.asarray(Image.fromarray(r[c], "F").resize((w, h), Image.BILINEAR)) for c in range(3)], -1)


def apply_curves(rgb: np.ndarray, r: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """SGZ / Zero-DCE light-enhancement curve, 8 times: x = x + r * (x^2 - x). strength scales r (0 = unchanged)."""
    r = r * float(np.clip(strength, 0, 1.5))
    x = rgb.copy()
    for _ in range(CURVE_STEPS):
        x += r * (x * x - x)
    return np.clip(x, 0, 1)


def lowlight(image: Image.Image, strength: float = 1.0, denoise_strength: float = 0.7,
             report=lambda *a, **k: None) -> Image.Image:
    """Brightens a dark photo, then removes the noise brightening brings out (denoise_strength 0 = off)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    out = apply_curves(rgb, curves_for(rgb, report), strength)
    if denoise_strength > 0 and ready(DENOISE_TILE if _npu_program(DENOISE_TILE) else DENOISE):
        out = denoise_array(out, denoise_strength, report)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGB")
