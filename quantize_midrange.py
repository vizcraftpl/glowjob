"""QDQ (integer) versions of every Hexagon NPU model, for Snapdragon chips whose NPU has no fp16
(Snapdragon 7 Gen 4 / SM7750, also SM7550, SM7675, SM8635: QNN rejects every fp16 op on them, error 3110).

compile_for_phone.py / compile_eraser.py / compile_restore.py compile these instead of the fp16 sources for the
targets in compile_for_phone.INT8_TARGETS. Output, same relative paths as the phone layout:

  models/int8/realesrgan_x4_256.onnx                 models/int8/birefnet-general-lite-npu.onnx
  models/int8/unet_npu/unet_<size>.onnx (+ .data)     models/int8/vae_npu/vae_{enc,dec}_<size>.onnx
  models/int8/eraser/migan_512.onnx                   models/int8/restore_npu/{lowlight_curves_256,nafnet_denoise_1024}.onnx

Quantization: 16-bit activations, 8-bit symmetric per-channel weights (A16W8), MinMax calibration on real photos
(every 4th photo is left out for test_midrange.py). QNN HTP specifics: LayerNorm gamma uint8 (int8 is rejected),
BiRefNet's GridSample grids 16-bit. UNet / VAE are calibrated on inputs captured from the IC-Light pipeline run on
the CPU with the fp32 models (--capture); ranges are merged over the 4 canvas sizes of each family, so all sizes get
the same weights and biases and the compiler's weight sharing still stores them once. The UNet keeps fp16 inputs /
outputs (fp16 Quantize/Dequantize at the edges) like the fp16 programs, so the app feeds it the same way.

  python quantize_midrange.py --capture              # IC-Light calibration inputs -> models/int8/calib/*.npz
  python quantize_midrange.py                        # every model (skips what exists)
  python quantize_midrange.py --only unet --force    # one family again
"""
import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from PIL import Image, ImageDraw, ImageOps

BASE = Path(__file__).resolve().parent
M = BASE / "models"
OUT = M / "int8"
FP32 = OUT / "fp32"        # fp32 copies of the fp16 UNets (calibration and the quality reference)
CALIB = OUT / "calib"
CANVASES = ("384x512", "512x384", "576x768", "768x576")
PHOTO_DIRS = [BASE / "Photos", BASE.parent / "glowjob" / "Photos"]


# --------------------------------------------------------------------------- photos
def photos(split: str = "calib", folder: Path | None = None) -> list[Path]:
    """Calibration photos (3 of every 4) or the held-out test photos (every 4th)."""
    for d in ([folder] if folder else PHOTO_DIRS):
        if d and d.is_dir():
            fs = sorted(p for p in d.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            if fs:
                return [f for i, f in enumerate(fs) if (i % 4 == 0) == (split == "test")]
    raise SystemExit(f"no photos: put some in {PHOTO_DIRS[0]} or pass --photos")


def load_rgb(p: Path, long_side: int | None = None) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    if long_side:
        k = long_side / max(im.size)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    return im


def crop(im: Image.Image, s: int, rng) -> np.ndarray:
    """Random s x s crop (the image is enlarged first if smaller), float32 HxWx3 0..1."""
    if min(im.size) < s:
        k = s / min(im.size)
        im = im.resize((round(im.width * k) + 1, round(im.height * k) + 1), Image.LANCZOS)
    x, y = rng.integers(0, im.width - s + 1), rng.integers(0, im.height - s + 1)
    return np.asarray(im.crop((x, y, x + s, y + s)), np.float32) / 255


def hole_mask(s: int, rng) -> np.ndarray:
    """Eraser-like hole: a few brush strokes / blobs covering ~5-35 %."""
    m = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(m)
    for _ in range(rng.integers(1, 5)):
        if rng.random() < 0.5:
            cx, cy, rx, ry = *rng.integers(0, s, 2), *rng.integers(s // 16, s // 4, 2)
            d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
        else:
            pts = [tuple(rng.integers(0, s, 2)) for _ in range(rng.integers(2, 6))]
            d.line(pts, fill=255, width=int(rng.integers(s // 24, s // 8)), joint="curve")
    return (np.asarray(m, np.float32) > 127).astype(np.float32)


def migan_input(rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Same as eraser.fill_tile."""
    img = rgb.transpose(2, 0, 1) * 2.0 - 1.0
    return np.concatenate([(0.5 - hole)[None], img * (1.0 - hole)[None]], 0)[None].astype(np.float32)


def birefnet_input(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.resize((1024, 1024), Image.LANCZOS), np.float32) / 255
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def darken(rgb: np.ndarray, rng) -> np.ndarray:
    """A plausible low-light shot: lower exposure, a bit of gamma and sensor noise."""
    x = rgb * rng.uniform(0.04, 0.45)
    x = x ** rng.uniform(1.0, 1.4)
    return np.clip(x + rng.normal(0, rng.uniform(0, 0.02), x.shape), 0, 1).astype(np.float32)


def noisy(rgb: np.ndarray, rng) -> np.ndarray:
    s = rng.uniform(0.0, 0.08)
    return np.clip(rgb + rng.normal(0, s, rgb.shape) * np.sqrt(np.clip(rgb, 0.02, 1)), 0, 1).astype(np.float32)


def image_inputs(kind: str, files: list[Path], seed: int = 0):
    """Yields model inputs (NCHW float32) for the photo models, as the apps prepare them."""
    rng = np.random.default_rng(seed)
    for f in files:
        if kind == "realesrgan":
            yield crop(load_rgb(f, int(rng.integers(512, 1100))), 256, rng).transpose(2, 0, 1)[None]
        elif kind == "birefnet":
            yield birefnet_input(load_rgb(f))
        elif kind == "migan":
            yield migan_input(crop(load_rgb(f, int(rng.integers(600, 1200))), 512, rng), hole_mask(512, rng))
        elif kind == "lowlight":
            a = np.asarray(load_rgb(f).resize((256, 256), Image.BILINEAR), np.float32) / 255
            yield (darken(a, rng) if rng.random() < 0.75 else a).transpose(2, 0, 1)[None]
        elif kind == "nafnet":
            a = crop(load_rgb(f, int(rng.integers(1100, 2000))), 1024, rng)
            a = noisy(darken(a, rng) * rng.uniform(2, 6) if rng.random() < 0.3 else a, rng)
            yield np.clip(a, 0, 1).transpose(2, 0, 1)[None].astype(np.float32)


# --------------------------------------------------------------------------- model helpers
def to_fp32(src: Path, dst: Path):
    """fp16 model -> the same model in fp32 (the quantizer calibrates and quantizes fp32 graphs)."""
    if dst.exists():
        return
    print(f"fp32 copy of {src.name} ...", flush=True)
    m = onnx.load(str(src))
    F16, F32 = TensorProto.FLOAT16, TensorProto.FLOAT

    def fix_tensor(t):
        if t.data_type == F16:
            a = numpy_helper.to_array(t).astype(np.float32)
            t.CopyFrom(numpy_helper.from_array(a, t.name))

    for t in m.graph.initializer:
        fix_tensor(t)
    for n in m.graph.node:
        for at in n.attribute:
            if at.name == "to" and at.i == F16:
                at.i = F32
            if at.type == onnx.AttributeProto.TENSOR:
                fix_tensor(at.t)
    for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        if v.type.tensor_type.elem_type == F16:
            v.type.tensor_type.elem_type = F32
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst), save_as_external_data=True, all_tensors_to_one_file=True, location=dst.name + ".data")
    del m
    gc.collect()


def fp16_io(path: Path, names: list[str]):
    """Gives a quantized model fp16 graph inputs/outputs: the edge QuantizeLinear / DequantizeLinear take fp16
    (an fp16 scale), which QNN maps onto the NPU even on chips without fp16 compute. Same I/O as the fp16 programs."""
    m = onnx.load(str(path), load_external_data=False)
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    made = {}

    def scale16(name):
        if name not in made:
            a = numpy_helper.to_array(inits[name]).astype(np.float16)
            g.initializer.append(numpy_helper.from_array(a, name + "_f16"))
            made[name] = name + "_f16"
        return made[name]

    for v in list(g.input) + list(g.output):
        if v.name not in names:
            continue
        v.type.tensor_type.elem_type = TensorProto.FLOAT16
        if v in g.input:
            users = [n for n in g.node if v.name in n.input]
            if not users or any(n.op_type != "QuantizeLinear" for n in users):
                raise RuntimeError(f"{path.name}: input {v.name} feeds {[n.op_type for n in users]}, not only Q nodes")
            for n in users:
                n.input[1] = scale16(n.input[1])
        else:
            prod = [n for n in g.node if v.name in n.output]
            if len(prod) != 1 or prod[0].op_type != "DequantizeLinear":
                raise RuntimeError(f"{path.name}: output {v.name} not made by one DequantizeLinear")
            prod[0].input[1] = scale16(prod[0].input[1])
    onnx.save(m, str(path))   # external data file untouched (new small scales are stored inline)


def merge_caches(paths: list[Path], dst: Path):
    """Union of calibration ranges (min of lows, max of highs) per tensor name."""
    merged = None
    for p in paths:
        d = json.loads(p.read_text())
        if merged is None:
            merged = d
            continue
        for name, r in d["data"].items():
            have = merged["data"].get(name)
            if have is None:
                merged["data"][name] = r
                continue
            for key, op in (("lowest", min), ("highest", max)):
                a, b = np.asarray(have[key]["data"] if isinstance(have[key], dict) else have[key], np.float64), \
                    np.asarray(r[key]["data"] if isinstance(r[key], dict) else r[key], np.float64)
                v = (np.minimum if op is min else np.maximum)(a, b)
                if isinstance(have[key], dict):
                    have[key]["data"] = v.tolist()
                else:
                    have[key] = v.tolist()
    dst.write_text(json.dumps(merged))


class Reader:
    """CalibrationDataReader over a list of feed dicts (or a generator function giving them)."""

    def __init__(self, make, label=""):
        self.make, self.label, self.it, self.n = make, label, None, 0
        self.rewind()

    def get_next(self):
        try:
            x = next(self.it)
        except StopIteration:
            return None
        self.n += 1
        print(f"  calibrating {self.label} {self.n}", end="\r", flush=True)
        return x

    def rewind(self):
        self.it, self.n = iter(self.make()), 0


def unique_names(src: Path) -> Path:
    """Copy of `src` (next to it, sharing its external data file) with every internal tensor renamed t_<name>_e (no name is then a prefix of another).
    The torch exports name tensors val_<n>; the quantizer's opset 21 upgrade makes new val_<n> constants, and a clash
    turned a Sigmoid output of the VAE into a 32-value constant (QDQ model: Mul 'Incompatible dimensions')."""
    dst = src.with_name(src.stem + ".u.onnx")
    if dst.exists():
        return dst
    m = onnx.load(str(src), load_external_data=False)
    g = m.graph
    keep = {v.name for v in g.input} | {v.name for v in g.output} | {""}
    ren = {o: f"t_{o}_e" for n in g.node for o in n.output if o not in keep}
    ren.update({t.name: f"t_{t.name}_e" for t in g.initializer if t.name not in keep})
    for t in g.initializer:
        t.name = ren.get(t.name, t.name)
    for n in g.node:
        n.input[:] = [ren.get(i, i) for i in n.input]
        n.output[:] = [ren.get(o, o) for o in n.output]
    for v in g.value_info:
        v.name = ren.get(v.name, v.name)
    # 16-bit QDQ needs opset 21. The quantizer would convert the whole model, which fails over 2 GB (fp32 UNet);
    # converted here without the weights (they stay in the external file)
    if next(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) < 21:
        from onnx import version_converter
        m = version_converter.convert_version(m, 21)
    onnx.save(m, str(dst))   # external_data entries keep pointing at src's .data file (same folder)
    return dst


def lean_sessions():
    """Sessions for the calibrator (every tensor feeds a ReduceMin/Max): no CPU arena / memory patterns and
    priority-based execution order. Defaults peaked at 15-24 GB for the 1024 px models and the UNet."""
    import onnxruntime as ort
    if getattr(ort.InferenceSession, "_lean", False):
        return
    orig = ort.InferenceSession

    class Lean(orig):
        _lean = True

        def __init__(self, path, sess_options=None, *a, **k):
            so = sess_options or ort.SessionOptions()
            so.enable_cpu_mem_arena = False
            so.enable_mem_pattern = False
            # the calibrator adds a ReduceMin/Max per tensor; in the default order they run late and keep every
            # activation alive (UNet: 23 GB). Priority-based order runs them right away: 6 GB, and faster
            so.execution_order = ort.ExecutionOrder.PRIORITY_BASED
            super().__init__(path, so, *a, **k)

    ort.InferenceSession = Lean


def qdq(src: Path, out: Path, reader: Reader | None, cache: Path, act: str = "u16", big: bool = False,
        fp16_names: list[str] | None = None, calibrate_only: bool = False, weights: str = "w8",
        resize8: bool = False, fold: bool = False):
    """A16W8 (A8W8, A16W16) QDQ model for QNN HTP. Calibration ranges are cached in `cache` (JSON) and reused
    (they are activation ranges of the float model, so they don't depend on the weight type)."""
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

    lean_sessions()
    out.parent.mkdir(parents=True, exist_ok=True)
    pre = out.with_name(out.stem + ".pre.onnx")
    t = time.time()
    if fold:   # Resize sizes computed by Shape -> Concat: QNN takes such a Resize only as a float op (no fp16
        # here: error 3110). ORT's basic optimizations fold them to constants first.
        import onnxruntime as ort
        folded = out.with_name(out.stem + ".fold.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(folded)
        ort.InferenceSession(str(src), so, providers=["CPUExecutionProvider"])
        src = folded
    model = pre if qnn_preprocess_model(str(src), str(pre), fuse_layernorm=True, save_as_external_data=big,
                                        all_tensors_to_one_file=True,
                                        external_data_location=pre.name + ".data") else src
    g = onnx.load(str(model), load_external_data=False).graph
    overrides = {}
    for n in g.node:
        if n.op_type == "GridSample":       # sampling positions: 8 bits would be a pixel off on 256 px maps
            overrides[n.input[1]] = [{"quant_type": QuantType.QUInt16}]
        if n.op_type == "LayerNormalization":   # QNN HTP LayerNorm takes a uint8 gamma only (int8: error 3110)
            overrides[n.input[1]] = [{"quant_type": QuantType.QUInt8}]
        if n.op_type == "Resize" and resize8:   # v73 HTP: 16-bit ResizeBilinear (align_corners) -> error 3110
            overrides[n.input[0]] = [{"quant_type": QuantType.QUInt8}]
            overrides[n.output[0]] = [{"quant_type": QuantType.QUInt8}]
    a = QuantType.QUInt16 if act == "u16" else QuantType.QUInt8
    w = QuantType.QInt16 if weights == "w16" else QuantType.QInt8
    cfg = get_qnn_qdq_config(str(model), reader, activation_type=a, weight_type=w, per_channel=True,
                             init_overrides=overrides or None)
    # (the calibrator keeps only per-tensor min/max per run, so even the UNet calibrates in a few GB of memory)
    extra = dict(cfg.extra_options or {})
    if calibrate_only:   # ranges only (merged over sizes later): quantize_static writes the cache first
        if cache.exists():
            pre.unlink(missing_ok=True)
            Path(str(pre) + ".data").unlink(missing_ok=True)
            return
    quantize_static(str(model), str(out), reader, calibrate_method=cfg.calibrate_method,
                    quant_format=QuantFormat.QDQ, activation_type=cfg.activation_type, weight_type=cfg.weight_type,
                    op_types_to_quantize=cfg.op_types_to_quantize, nodes_to_exclude=cfg.nodes_to_exclude,
                    per_channel=cfg.per_channel, use_external_data_format=big, extra_options=extra,
                    calibration_cache_path=str(cache))
    for f in (pre, Path(str(pre) + ".data"), out.with_name(out.stem + ".fold.onnx")):
        f.unlink(missing_ok=True)
    if fp16_names:
        fp16_io(out, fp16_names)
    size = out.stat().st_size + (Path(str(out) + ".data").stat().st_size if Path(str(out) + ".data").exists() else 0)
    print(f"\nwrote {out.relative_to(M)} ({size / 2**20:.0f} MB) in {time.time() - t:.0f}s", flush=True)


def total_mb(p: Path) -> float:
    d = p.with_name(p.name + ".data")
    return (p.stat().st_size + (d.stat().st_size if d.exists() else 0)) / 2**20


# --------------------------------------------------------------------------- IC-Light capture
def unet_src(size: str) -> Path:
    b1 = size in ("576x768", "768x576")
    return M / "unet_npu" / f"unet_{size}{'_b1' if b1 else ''}.onnx"


def unet_fp32(size: str) -> Path:
    return FP32 / "unet_npu" / unet_src(size).name


def iclight_engine(size: str, unet_path: Path, vae_dir: Path, record: dict | None = None):
    """glow_engine.IcLight driven on the CPU with the fixed-canvas models of one size (as the NPU path uses them)."""
    sys.path.insert(0, str(BASE))
    import glow_engine as ge
    cw, ch = map(int, size.split("x"))
    b1 = size in ("576x768", "768x576")

    class Rec:
        def __init__(self, sess, key):
            self.s, self.key = sess, key

        def get_inputs(self):
            return self.s.get_inputs()

        def get_providers(self):
            return self.s.get_providers()

        def run(self, names, feed, ro=None):
            if record is not None:
                record.setdefault(self.key, []).append({k: np.asarray(v, np.float32).copy() for k, v in feed.items()})
            return self.s.run(names, feed, ro)

    e = ge.IcLight()
    e.plan = lambda *a, **k: (cw, ch, True)
    e.npu_canvases = lambda: {(cw, ch)}
    unet = ge.cpu_session(unet_path)
    enc = ge.cpu_session(vae_dir / f"vae_enc_{size}.onnx")
    dec = ge.cpu_session(vae_dir / f"vae_dec_{size}.onnx")
    e.unet = {"key": (cw, ch, True), "session": Rec(unet, "unet"), "batch": 1 if b1 else 2, "label": "CPU"}
    e.vae = {"key": (cw, ch, True), "enc": Rec(enc, "vae_enc"), "dec": Rec(dec, "vae_dec"), "label": "CPU",
             "enc_portable": False, "dec_portable": False, "enc_gpu": False, "dec_gpu": False}
    e.load_unet = lambda *a, **k: "CPU"
    e.load_vae = lambda *a, **k: "CPU"
    return e, max(cw, ch)


PROMPTS = ["soft warm bedroom lighting, moody cinematic photography, detailed background",
           "sunset over the sea, golden hour, warm rim light",
           "neon city street at night, purple and blue light",
           "bright studio, soft white light, clean background",
           "forest, morning sun rays through the trees",
           "cozy cafe interior, warm lamps, bokeh"]
DIRS = ["left", "right", "top", "none", "top_left", "bottom_right"]


def cutout_masks(files: list[Path]) -> dict:
    """Subject masks with the fp32 cut-out model on the CPU (cached next to the calibration data)."""
    sys.path.insert(0, str(BASE))
    import glow_engine as ge
    s = ge.cpu_session(M / "birefnet-general-lite-npu.onnx")
    out = {}
    for f in files:
        im = load_rgb(f)
        y = s.run(None, {s.get_inputs()[0].name: birefnet_input(im)})[0][0, 0]
        out[f] = Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8)).resize(im.size, Image.LANCZOS)
    return out


def capture(per_size: int, steps: int):
    """Runs IC-Light on the CPU with the fp32 fixed-canvas models and saves the UNet / VAE inputs per canvas."""
    files = photos("calib")
    CALIB.mkdir(parents=True, exist_ok=True)
    for i, size in enumerate(CANVASES):
        dst = CALIB / f"iclight_{size}.npz"
        if dst.exists():
            print(f"have {dst.name}", flush=True)
            continue
        to_fp32(unet_src(size), unet_fp32(size))
        rec: dict = {}
        e, side = iclight_engine(size, unet_fp32(size), M / "vae_npu", rec)
        pick = files[i * per_size:(i + 1) * per_size] or files[:per_size]
        masks = cutout_masks(pick)
        t = time.time()
        for j, f in enumerate(pick):
            k = i * per_size + j
            e.run(load_rgb(f, 1400), masks[f], PROMPTS[k % len(PROMPTS)], "lowres, bad anatomy, worst quality",
                  DIRS[k % len(DIRS)], steps, 2.5, side, seed=1000 + k)
            print(f"  {size}: {j + 1}/{len(pick)} relit ({time.time() - t:.0f}s)", flush=True)
        arrays = {}
        for key, feeds in rec.items():
            for name in feeds[0]:
                arrays[f"{key}/{name}"] = np.stack([fd[name] for fd in feeds])
        np.savez(dst, **arrays)
        print(f"wrote {dst.name}: " + ", ".join(f"{k} {v.shape}" for k, v in arrays.items()), flush=True)
        del e, rec, arrays
        gc.collect()


def calib_feeds(size: str, key: str, limit: int, f16: bool = False):
    d = np.load(CALIB / f"iclight_{size}.npz")
    names = sorted({k.split("/", 1)[1] for k in d.files if k.startswith(key + "/")})
    n = d[f"{key}/{names[0]}"].shape[0]
    idx = np.unique(np.linspace(0, n - 1, min(limit, n)).round().astype(int))
    return [{nm: d[f"{key}/{nm}"][i] for nm in names} for i in idx]


# --------------------------------------------------------------------------- jobs
WEIGHTS = {"birefnet": "w16"}   # 8-bit weights: cut-out mask IoU 0.959 (min 0.77) vs fp32; see test_midrange.py

PHOTO_JOBS = {   # name: (fp32 source, output (relative to models/int8), input kind, calibration count)
    "realesrgan": (M / "phone" / "realesrgan_x4_256.onnx", "realesrgan_x4_256.onnx", "realesrgan", 48),
    "birefnet": (M / "birefnet-general-lite-npu.onnx", "birefnet-general-lite-npu.onnx", "birefnet", 24),
    "migan": (M / "eraser" / "migan_512.onnx", "eraser/migan_512.onnx", "migan", 48),
    "lowlight": (M / "restore" / "lowlight_curves_256.onnx", "restore_npu/lowlight_curves_256.onnx", "lowlight", 48),
    "nafnet": (M / "restore" / "nafnet_denoise_1024.onnx", "restore_npu/nafnet_denoise_1024.onnx", "nafnet", 16),
}


def photo_job(name: str, act: str, force: bool, folder: Path | None):
    src, rel, kind, n = PHOTO_JOBS[name]
    out = OUT / rel
    cache = CALIB / f"{name}_{act}.json"
    if force:
        cache.unlink(missing_ok=True)
    if out.exists() and not force:
        print(f"have {rel}", flush=True)
        return
    import onnxruntime as ort
    inp = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    files = photos("calib", folder)[:n]
    qdq(src, out, Reader(lambda: ({inp: x} for x in image_inputs(kind, files)), name), cache, act,
        weights=WEIGHTS.get(name, "w8"), fold=name == "birefnet")


def family_job(fam: str, act: str, force: bool, limit: int):
    """unet / vae_enc / vae_dec: calibrate every canvas, merge the ranges, quantize every canvas with them."""
    key = {"unet": "unet", "vae_enc": "vae_enc", "vae_dec": "vae_dec"}[fam]

    def src(size):
        if fam == "unet":
            to_fp32(unet_src(size), unet_fp32(size))
        return unique_names(unet_fp32(size) if fam == "unet" else M / "vae_npu" / f"{fam}_{size}.onnx")

    def out(size):
        name = unet_src(size).name if fam == "unet" else f"{fam}_{size}.onnx"
        return OUT / ("unet_npu" if fam == "unet" else "vae_npu") / name

    if all(out(s).exists() for s in CANVASES) and not force:
        print(f"have {fam} (all sizes)", flush=True)
        return
    merged = CALIB / f"{fam}_{act}_merged.json"
    if force:
        merged.unlink(missing_ok=True)
    if not merged.exists():
        parts = []
        for size in CANVASES:
            if fam == "unet":
                to_fp32(unet_src(size), unet_fp32(size))
            cache = CALIB / f"{fam}_{size}_{act}.json"
            if force:
                cache.unlink(missing_ok=True)
            if not cache.exists():
                feeds = calib_feeds(size, key, limit)
                # quantize_static calibrates, writes the cache, then quantizes: the model from this pass is redone
                # below with the merged ranges
                qdq(src(size), out(size), Reader(lambda f=feeds: iter(f), f"{fam} {size}"), cache, act,
                    big=fam == "unet")
                for f in (out(size), Path(str(out(size)) + ".data")):
                    f.unlink(missing_ok=True)
                gc.collect()
            parts.append(cache)
        merge_caches(parts, merged)
    for size in CANVASES:
        if out(size).exists() and not force:
            continue
        qdq(src(size), out(size), None, merged, act, big=fam == "unet",
            fp16_names=["sample", "encoder_hidden_states", "noise_pred"] if fam == "unet" else None)
        gc.collect()


ALL = list(PHOTO_JOBS) + ["vae_enc", "vae_dec", "unet"]

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--only", nargs="*", choices=ALL)
    a.add_argument("--act", choices=("u16", "u8"), default="u16", help="activations: u16 (A16W8) or u8 (A8W8)")
    a.add_argument("--force", action="store_true", help="recalibrate and rewrite")
    a.add_argument("--photos", type=Path)
    a.add_argument("--capture", action="store_true", help="capture IC-Light calibration inputs first")
    a.add_argument("--capture-photos", type=int, default=4, help="photos relit per canvas for --capture")
    a.add_argument("--steps", type=int, default=16)
    a.add_argument("--limit", type=int, default=40, help="UNet/VAE calibration samples per canvas")
    args = a.parse_args()
    if args.capture:
        capture(args.capture_photos, args.steps)
    for job in (args.only or ([] if args.capture else ALL)):
        print(f"=== {job} ({args.act})", flush=True)
        if job in PHOTO_JOBS:
            photo_job(job, args.act, args.force, args.photos)
        else:
            family_job(job, args.act, args.force, args.limit)
    print("All done", flush=True)
