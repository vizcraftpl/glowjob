"""Object eraser: paint over something, MI-GAN fills the gap (Picsart MI-GAN, MIT; export_eraser.py).

MI-GAN is a small plain conv net (Conv, ConvTranspose, LeakyReLU only, 512x512 fixed), so it compiles whole for the
Hexagon NPU. Devices, best first:
  * Snapdragon NPU program  models/eraser/migan_512.npu_ctx.onnx   (compile_eraser.py; PC: npu/X1E in the download)
  * NVIDIA GPU               TensorRT (engine cached next to the model) or CUDA, when onnxruntime-gpu is installed
  * DirectML GPU             onnxruntime-directml
  * CPU                      models/eraser/migan_512.onnx   (~0.3 s per 512 tile on 8 cores)
GLOWJOB_ERASER_DEVICE=npu|gpu|cpu forces one (testing).

Big photos: every painted area is cut out with context around it (at least 512 px, about 2x the area), filled at
512 and pasted back inside a feathered mask, so the rest of the photo keeps every original pixel.
Same algorithm as the phone (glowjob-android Eraser.kt).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from glowpaths import MODELS_DIR

ERASER_DIR = MODELS_DIR / "eraser"
MODEL = ERASER_DIR / "migan_512.onnx"
NPU_MODEL = ERASER_DIR / "migan_512.npu_ctx.onnx"
TILE = 512

_sess = None   # (session, label)


# --------------------------------------------------------------------------- sessions
def available() -> bool:
    return MODEL.exists() or NPU_MODEL.exists()


def _tensorrt_dlls() -> bool:
    """Puts pip's TensorRT libraries (tensorrt-cu12-libs==10.*, which ONNX Runtime 1.32 needs: nvinfer_10) on the DLL
    search path; ort.preload_dlls() only covers CUDA / cuDNN. False if they are not installed."""
    import importlib.util
    spec = importlib.util.find_spec("tensorrt_libs")
    if not spec or not spec.submodule_search_locations:
        return False
    d = list(spec.submodule_search_locations)[0]
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(d)
        except OSError:
            pass
    if d not in os.environ.get("PATH", ""):
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    return True


def _gpu_session(path: Path):
    import onnxruntime as ort
    import glow_engine as ge
    if os.environ.get("GLOWJOB_NO_GPU"):
        return None
    nv = (ge.gpu_device() or {}).get("ep") == "cuda"   # loads the CUDA / cuDNN DLLs (onnxruntime-gpu) first
    have = ort.get_available_providers()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    tries = []
    if nv and "TensorrtExecutionProvider" in have:   # NVIDIA: TensorRT engine built once per GPU, cached
        _tensorrt_dlls()
        cache = ERASER_DIR / "trt_cache"
        cache.mkdir(parents=True, exist_ok=True)
        tries.append(([("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                                       "trt_engine_cache_path": str(cache)}),
                       "CUDAExecutionProvider", "CPUExecutionProvider"], f"{ge.gpu_name()} (TensorRT)"))
    if nv:
        tries.append((["CUDAExecutionProvider", "CPUExecutionProvider"], f"{ge.gpu_name()} (CUDA)"))
    if "DmlExecutionProvider" in have:
        tries.append((["DmlExecutionProvider", "CPUExecutionProvider"], "GPU (DirectML)"))
    for providers, label in tries:
        try:
            s = ort.InferenceSession(str(path), so, providers=providers)
            got = s.get_providers()[0]   # ORT falls back silently when a provider fails: label what really runs
            if got == "CPUExecutionProvider":
                continue
            if got == "CUDAExecutionProvider" and "TensorRT" in label:
                print("[Eraser] TensorRT could not start (needs tensorrt-cu12-libs==10.*); using CUDA")
                label = f"{ge.gpu_name()} (CUDA)"
            return s, label
        except Exception as e:
            print(f"[Eraser] {label} failed: {str(e).splitlines()[0][:160]}")
    return None


def session():
    """(session, device label): NPU program, else GPU, else CPU. Kept for the whole run of the app."""
    global _sess
    if _sess is not None:
        return _sess
    import glow_engine as ge
    force = os.environ.get("GLOWJOB_ERASER_DEVICE", "").lower()
    if force in ("", "npu") and "npu" in ge.qnn_devices():
        for f in (NPU_MODEL, MODEL):   # the compiled program; else QNN compiles the small model itself (seconds)
            if f.exists():
                try:
                    _sess = ge.npu_session(f), "Hexagon NPU"
                    return _sess
                except Exception as e:
                    print(f"[Eraser] NPU could not load {f.name} ({str(e).splitlines()[0][:160]})")
    if not MODEL.exists():
        raise FileNotFoundError(f"Eraser model missing: {MODEL} (run export_eraser.py)")
    if force in ("", "gpu"):
        g = _gpu_session(MODEL)
        if g:
            _sess = g
            return _sess
    _sess = ge.cpu_session(MODEL), f"CPU ({os.cpu_count()} threads)"
    return _sess


def device() -> str | None:
    return _sess[1] if _sess else None


def release():
    global _sess
    _sess = None


def fill_tile(rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """One 512x512 MI-GAN pass. rgb: HxWx3 float 0..255, hole: HxW 0/1 (1 = erase). Returns HxWx3 0..255."""
    import glow_engine as ge
    s, _ = session()
    img = rgb.transpose(2, 0, 1) / 127.5 - 1.0
    x = np.concatenate([(0.5 - hole)[None], img * (1.0 - hole)[None]], 0)[None].astype(np.float32)
    name = s.get_inputs()[0].name
    out = ge.run(s, {name: x})[0]
    return np.clip((out.transpose(1, 2, 0) + 1.0) * 127.5, 0, 255)


# --------------------------------------------------------------------------- regions
def regions(mask: np.ndarray, grow: int) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x0, y0, x1, y1) of the separate painted areas, each grown by `grow` px; boxes that touch
    are merged, so two strokes far apart are filled one by one (each at full detail)."""
    h, w = mask.shape
    cell = max(4, max(w, h) // 128)
    gh, gw = -(-h // cell), -(-w // cell)
    pad = np.zeros((gh * cell, gw * cell), bool)
    pad[:h, :w] = mask
    grid = pad.reshape(gh, cell, gw, cell).any(axis=(1, 3))
    seen = np.zeros_like(grid)
    boxes = []
    for sy, sx in zip(*np.nonzero(grid)):
        if seen[sy, sx]:
            continue
        stack, y0, y1, x0, x1 = [(sy, sx)], sy, sy, sx, sx
        seen[sy, sx] = True
        while stack:
            y, x = stack.pop()
            y0, y1, x0, x1 = min(y0, y), max(y1, y), min(x0, x), max(x1, x)
            for ny in range(max(0, y - 1), min(gh, y + 2)):
                for nx in range(max(0, x - 1), min(gw, x + 2)):
                    if grid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        boxes.append([max(0, x0 * cell - grow), max(0, y0 * cell - grow),
                      min(w, (x1 + 1) * cell + grow), min(h, (y1 + 1) * cell + grow)])
    merged = True
    while merged:   # merge boxes whose context squares would overlap a lot anyway
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(int(v) for v in b) for b in boxes]


def context_square(box, w: int, h: int) -> tuple[int, int, int]:
    """(x, y, side) of the square crop around a box: ~2x the box, at least 512 px (full detail for small areas),
    at most the photo's long side; shifted inside the photo where it fits."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    s = min(max(TILE, int(side * 2)), max(w, h))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    x = min(max(0, cx - s // 2), max(0, w - s)) if s <= w else (w - s) // 2
    y = min(max(0, cy - s // 2), max(0, h - s)) if s <= h else (h - s) // 2
    return x, y, s


def _crop(arr: np.ndarray, x: int, y: int, s: int) -> np.ndarray:
    """Square crop; parts outside the photo are mirrored in (context for the model, never pasted back)."""
    h, w = arr.shape[:2]
    cx0, cy0, cx1, cy1 = max(0, x), max(0, y), min(w, x + s), min(h, y + s)
    c = arr[cy0:cy1, cx0:cx1]
    pads = ((cy0 - y, y + s - cy1), (cx0 - x, x + s - cx1)) + ((0, 0),) * (arr.ndim - 2)
    return np.pad(c, pads, mode="symmetric") if any(p for pp in pads for p in pp) else c


# --------------------------------------------------------------------------- erase
def erase(image: Image.Image, mask: Image.Image, report=lambda *a, **k: None) -> Image.Image:
    """Removes what `mask` covers (white / >127 = erase) and fills it in. Returns an RGB image the size of `image`."""
    img = image.convert("RGB")
    w, h = img.size
    m = np.asarray(mask.convert("L").resize((w, h), Image.BILINEAR)) > 127
    if not m.any():
        return img
    out = np.asarray(img, dtype=np.float32).copy()
    grow = max(3, round(max(w, h) * 0.004))   # strokes rarely cover the object's last edge pixels
    hole_full = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))
                           .filter(ImageFilter.GaussianBlur(grow / 2)), dtype=np.float32) > 20
    boxes = regions(hole_full, grow * 4)
    _, label = session()
    for i, box in enumerate(boxes):
        report("Erasing", i, len(boxes), label)
        x, y, s = context_square(box, w, h)
        crop = _crop(out, x, y, s)
        hole = _crop(hole_full.astype(np.float32), x, y, s)
        # keep the rest of the photo out of this pass: only this region's hole is filled
        keep = np.zeros_like(hole)
        bx0, by0, bx1, by1 = box
        keep[max(0, by0 - y):by1 - y, max(0, bx0 - x):bx1 - x] = 1
        hole *= keep
        small = np.asarray(Image.fromarray(crop.round().astype(np.uint8)).resize((TILE, TILE), Image.LANCZOS),
                           dtype=np.float32)
        hs = (np.asarray(Image.fromarray((hole * 255).astype(np.uint8)).resize((TILE, TILE), Image.BILINEAR)) > 20)
        fill = fill_tile(small, hs.astype(np.float32))
        fill = np.asarray(Image.fromarray(fill.round().astype(np.uint8)).resize((s, s), Image.LANCZOS),
                          dtype=np.float32)
        # feathered paste: fully replaced inside the hole, soft for a few px outside it
        a = np.asarray(Image.fromarray((hole * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(grow / 2)),
                       dtype=np.float32) / 255
        a = np.maximum(a, hole)[..., None]
        cx0, cy0, cx1, cy1 = max(0, x), max(0, y), min(w, x + s), min(h, y + s)
        sl = (slice(cy0 - y, cy1 - y), slice(cx0 - x, cx1 - x))
        out[cy0:cy1, cx0:cx1] = out[cy0:cy1, cx0:cx1] * (1 - a[sl]) + fill[sl] * a[sl]
    report("Erasing", len(boxes), len(boxes), label)
    return Image.fromarray(out.round().clip(0, 255).astype(np.uint8), "RGB")
