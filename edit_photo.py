"""GlowJob - local AI photo editor for Snapdragon X (Hexagon NPU + Adreno GPU + Oryon CPU).

Modes:
  relight     keep the original photo, change only the lighting on the subject
  new_bg      keep the subject's original pixels, generate a new background
  relight_bg  new background + subject relit to match it
  remove_bg   transparent PNG cut-out
  enhance     Real-ESRGAN upscale only
  erase       object eraser: removes what --mask paints white and fills the gap (MI-GAN, eraser.py)
  portrait    background lens blur (bokeh) that grows with depth, subject sharp
  colourpop   subject in colour, background black-and-white
  tiltshift   miniature look: sharp band, depth-based blur above and below, richer colour
  motion      motion blur behind a sharp subject: panning streaks or a zoom burst
  denoise     remove camera noise (NAFNet; NPU, NVIDIA GPU or CPU)
  lowlight    brighten a dark photo, then denoise it (SGZ curves + NAFNet)
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter, ImageOps

try:   # no ONNX Runtime usage telemetry (Windows builds log it through ETW by default)
    ort.disable_telemetry_events()
except Exception:
    pass

import compositing
import eraser
import effects
import restore
import glow_engine as ge

from glowpaths import APP_DIR as BASE_DIR, MODELS_DIR, TOOLS_DIR   # noqa: E402
# BiRefNet-lite with native DeformConv (patch_birefnet_deformconv.py): same masks, ~3x faster and 1.6 GB instead
# of ~7 GB peak RAM. Falls back to the full model if the patched one is missing.
BIREFNET_PATH = MODELS_DIR / "birefnet-general-lite-dc.onnx"
if not BIREFNET_PATH.exists():
    BIREFNET_PATH = MODELS_DIR / "birefnet-general.onnx"
# The same model with every DeformConv rewritten as GridSample + 1x1 convs (patch_birefnet_npu.py): runs fully on
# the Snapdragon NPU (compiled program from compile_for_phone.py --target x1e) and on NVIDIA GPUs (TensorRT/CUDA).
BIREFNET_NPU_SRC = MODELS_DIR / "birefnet-general-lite-npu.onnx"
BIREFNET_NPU_CTX = MODELS_DIR / "birefnet-general-lite-npu.npu_ctx.onnx"
TRT_CACHE_DIR = MODELS_DIR / "trt_cache"
REALESRGAN_DIR = TOOLS_DIR / "realesrgan"   # Real-ESRGAN ncnn Vulkan: the program and models/
REALESRGAN_EXE = REALESRGAN_DIR / ("realesrgan-ncnn-vulkan.exe" if sys.platform == "win32" else "realesrgan-ncnn-vulkan")
if not REALESRGAN_EXE.exists() and shutil.which("realesrgan-ncnn-vulkan"):   # e.g. a distribution's package
    REALESRGAN_EXE = Path(shutil.which("realesrgan-ncnn-vulkan"))

MODES = ("relight", "new_bg", "relight_bg", "remove_bg", "remove_bg_up", "enhance", "portrait", "motion", "colourpop", "tiltshift", "denoise",
         "lowlight", "erase")
EFFECT_MODES = ("portrait", "motion", "colourpop", "tiltshift")   # camera effects on the photo itself, no generation
NO_MASK_MODES = ("tiltshift",)   # effect modes that need no cut-out

# Every core for the CPU parts (ONNX Runtime uses all cores by default), at High process priority.
try:
    import psutil

    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
except Exception:
    pass

_cache: dict = {}

# Hide ONNX Runtime's native warnings/retry notices (real failures still raise exceptions).
ort.set_default_logger_severity(4)

# ---- progress reporting: the GUI installs a callback(stage, done, total, detail)
_progress_cb = None
_cancel = __import__("threading").Event()


class Cancelled(Exception):
    """Raised inside the pipeline when the user cancels the current image."""


def request_cancel():
    _cancel.set()


def clear_cancel():
    _cancel.clear()


def check_cancel():
    if _cancel.is_set():
        raise Cancelled()


def set_progress_callback(cb):
    global _progress_cb
    _progress_cb = cb


def report(stage: str, done=None, total=None, detail: str = ""):
    """Reports a pipeline stage. done/total = None means 'busy, size unknown'. Also the cancellation point."""
    check_cancel()
    if _progress_cb is not None:
        try:
            _progress_cb(stage, done, total, detail)
        except Exception:
            pass


# --------------------------------------------------------------------------- hardware
def _qnn_devices() -> dict:
    """{'npu': dev, 'gpu': dev} from the Qualcomm QNN plugin, if installed (see glow_engine.qnn_devices)."""
    return ge.qnn_devices()


def _onnx_session(model_path: Path, prefer=("npu", "gpu", "cpu")) -> tuple[ort.InferenceSession, str]:
    """Creates an ONNX Runtime session on the first device in `prefer` that works."""
    devices = _qnn_devices()
    for target in prefer:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            if target == "cpu":
                return ort.InferenceSession(str(model_path), sess_options=so,
                                            providers=["CPUExecutionProvider"]), "CPU"
            if target not in devices:
                continue
            opts = {"htp_performance_mode": "burst", "enable_htp_fp16_precision": "1"} if target == "npu" else {}
            so.add_provider_for_devices([devices[target]], opts)
            sess = ort.InferenceSession(str(model_path), sess_options=so)
            return sess, f"QNN {target.upper()}"
        except Exception as e:
            print(f"[ONNX] {target.upper()} failed for {model_path.name}: {str(e).splitlines()[0][:200]}")
    raise RuntimeError(f"Could not create a session for {model_path}")


# --------------------------------------------------------------------------- segmentation
def segment_subject_npu(image: Image.Image) -> Image.Image:
    """Cuts out the subject using BiRefNet: Snapdragon NPU, else NVIDIA GPU, else CPU."""
    session, device = _get_birefnet()
    print(f"[BiRefNet] Segmenting on {device}...")
    report("Cutting out subject", detail=device)
    try:
        out = _run_birefnet(session, image)
        if device.startswith("GPU") and ge.gpu_tight():   # free the GPU for IC-Light (the mask is cached per file)
            _cache.pop("birefnet", None)
        return out
    except Cancelled:
        raise
    except Exception as e:   # an accelerator that loaded but fails at run time: redo on the CPU, stay there
        if device == "CPU":
            raise
        print(f"[BiRefNet] {device} failed ({str(e).splitlines()[0][:200]}), using the CPU")
        _cache["birefnet"] = _cpu_birefnet()
        return _run_birefnet(_cache["birefnet"][0], image)


def _cpu_birefnet():
    # the DeformConv model is ~3x faster on the CPU, but onnxruntime-directml (x64 installer, ORT 1.24) has no CPU
    # DeformConv kernel: then the GridSample version, which every build runs
    for path in (BIREFNET_PATH, BIREFNET_NPU_SRC):
        if not path.exists():
            continue
        try:
            return _onnx_session(path, prefer=("cpu",))
        except RuntimeError:
            continue
    raise FileNotFoundError(f"No BiRefNet model this ONNX Runtime can run: {BIREFNET_PATH}, {BIREFNET_NPU_SRC}")


def _npu_birefnet():
    """Session on the Hexagon NPU from the compiled program; without one, compiles the source once and keeps
    the program next to it (developer setup - the downloaded models include the program)."""
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")   # all on the NPU, or not at all
    src = BIREFNET_NPU_CTX
    if not BIREFNET_NPU_CTX.exists():
        src = BIREFNET_NPU_SRC
        so.add_session_config_entry("ep.context_enable", "1")
        so.add_session_config_entry("ep.context_file_path", str(BIREFNET_NPU_CTX))
        so.add_session_config_entry("ep.context_embed_mode", "0")
    so.add_provider_for_devices([_qnn_devices()["npu"]], {"htp_performance_mode": "burst",
                                                          "enable_htp_fp16_precision": "1"})
    return ort.InferenceSession(str(src), sess_options=so), "QNN NPU"


def _trt_dlls():
    """TensorRT 10 DLLs from the tensorrt-cu12-libs pip package, if installed (ORT does not find them itself)."""
    try:
        import tensorrt_libs
        d = Path(tensorrt_libs.__file__).parent
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(d))
        os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
        return True
    except Exception:
        return False


def _nvidia_birefnet():
    """NVIDIA GPU: CUDA (0.5-0.7 s on an RTX 3050 Ti laptop), or TensorRT fp16 (0.13 s) once its engine is in
    models/trt_cache. Building that engine takes ~13 min on a laptop GPU, so the app never does it on its own:
    `python test_cutout_npu.py --ep trt <photo>` builds it once. None without an NVIDIA GPU."""
    if not BIREFNET_NPU_SRC.exists() or not ge.gpu_available():
        return None
    if "TensorrtExecutionProvider" in ort.get_available_providers() and any(TRT_CACHE_DIR.glob("*.engine")) \
            and _trt_dlls():
        try:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            trt = {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                   "trt_engine_cache_path": str(TRT_CACHE_DIR), "trt_timing_cache_enable": True,
                   "trt_timing_cache_path": str(TRT_CACHE_DIR)}
            s = ort.InferenceSession(str(BIREFNET_NPU_SRC), sess_options=so,
                                     providers=[("TensorrtExecutionProvider", trt), "CUDAExecutionProvider"])
            if s.get_providers()[0] == "TensorrtExecutionProvider":
                return s, "NVIDIA TensorRT"
        except Exception as e:
            print(f"[ONNX] TensorRT failed for {BIREFNET_NPU_SRC.name}: {str(e).splitlines()[0][:200]}")
    try:
        return ge.gpu_session(BIREFNET_NPU_SRC), f"GPU ({ge.gpu_name()})"
    except Exception as e:
        print(f"[ONNX] CUDA failed for {BIREFNET_NPU_SRC.name}: {str(e).splitlines()[0][:200]}")
    return None


def _get_birefnet():
    if "birefnet" not in _cache:
        print("[BiRefNet] Loading...")
        report("Loading cut-out model")
        got = None
        # Snapdragon NPU: the compiled program (shipped per chip), or compile the source once and cache it
        if "npu" in _qnn_devices() and (BIREFNET_NPU_CTX.exists() or BIREFNET_NPU_SRC.exists()):
            try:
                got = _npu_birefnet()
            except Exception as e:
                print(f"[BiRefNet] NPU not usable ({str(e).splitlines()[0][:200]})")
        got = got or _nvidia_birefnet() or _cpu_birefnet()
        _cache["birefnet"] = got
    return _cache["birefnet"]


def _run_birefnet(session, image: Image.Image) -> Image.Image:
    orig_w, orig_h = image.size
    inp = image.convert("RGB").resize((1024, 1024), Image.LANCZOS)
    arr = np.asarray(inp, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]

    outputs = session.run(None, {session.get_inputs()[0].name: tensor})
    pred = np.squeeze(outputs[-1]).astype(np.float32)
    if pred.min() < 0.0 or pred.max() > 1.0:
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    mask = Image.fromarray((pred * 255).astype(np.uint8), mode="L")
    return mask.resize((orig_w, orig_h), Image.LANCZOS)


# --------------------------------------------------------------------------- IC-Light
# Runs on ONNX Runtime only (glow_engine.py): Snapdragon NPU programs where compiled, else the portable models.
LIGHT_DIRS = ("left", "right", "top", "bottom", "top_left", "top_right", "bottom_left", "bottom_right", "none")
light_falloff = ge.light_falloff


def make_light_gradient(width: int, height: int, direction: str) -> Image.Image:
    """Directional grayscale gradient (sides, corners or 'none') as an RGB image."""
    arr = (light_falloff(width, height, direction) * 255).round().astype(np.uint8)
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")


def calc_sd_size(orig_w: int, orig_h: int, max_side: int = 768) -> tuple[int, int]:
    """Working size: long side max_side, multiples of 64 (same rounding as the phone app)."""
    return ge.sd_size(orig_w, orig_h, max_side)


def run_ic_light(image, mask, prompt, negative_prompt, light_dir, steps, cfg, max_side, seed) -> Image.Image:
    """Generates a relit scene around the subject with IC-Light (SD 1.5) at working resolution."""
    return ge.ENGINE.run(image, mask, prompt, negative_prompt, light_dir, steps, cfg, max_side, seed, report=report)


# --------------------------------------------------------------------------- preloading
NEEDS = {  # what each mode loads before it can start
    "relight": ("cutout", "depth"),
    "new_bg": ("cutout", "iclight", "upscaler"),
    "relight_bg": ("cutout", "iclight", "upscaler"),
    "remove_bg": ("cutout",),
    "remove_bg_up": ("cutout", "upscaler"),
    "enhance": ("upscaler",),
    "erase": ("eraser",),
    "portrait": ("cutout", "depth"),
    "motion": ("cutout",),
    "colourpop": ("cutout",),
    "tiltshift": ("depth",),
    "denoise": ("denoise",),
    "lowlight": ("lowlight", "denoise"),
}


def preload(mode: str, max_side: int = 512, image_size=(3072, 4096), cfg: float = 2.5):
    """Loads every model `mode` needs (cut-out, Stable Diffusion, NPU program) so processing starts at once."""
    needs = NEEDS[mode]
    if "cutout" in needs:
        _get_birefnet()
    if "iclight" in needs:
        cw, ch, npu = ge.ENGINE.plan(*image_size, max_side)
        report("Loading IC-Light", detail=f"{cw}x{ch} · {'NPU' if npu else 'portable models'}")
        _cache["last_device"] = ge.ENGINE.preload(*image_size, max_side, cfg)
    if "depth" in needs:
        first_npu = "npu" in _qnn_devices() and not compositing.DEPTH_NPU.exists()
        report("Loading depth model", detail="preparing it for the NPU, first time only (~1 min)" if first_npu else "")
        compositing.estimate_depth(Image.new("RGB", (64, 64)))
    if "eraser" in needs:
        report("Loading eraser model")
        eraser.session()
    if "upscaler" in needs and not REALESRGAN_EXE.exists():
        raise FileNotFoundError(f"Real-ESRGAN binary not found: {REALESRGAN_EXE}")
    for kind in ("lowlight", "denoise"):
        if kind in needs:
            report("Loading restore model", detail=kind)
            restore.session(kind)
    report("Ready", 1, 1, mode)


def mode_status(mode: str, max_side: int = 512, image_size=(3072, 4096)) -> tuple[bool, str]:
    """(ready, short label) for a mode, without loading anything."""
    needs = NEEDS[mode]
    if "eraser" in needs:
        dev = eraser.device()
        return dev is not None, ("ready · " + ("NPU" if "NPU" in dev else "CPU" if dev.startswith("CPU") else "GPU")
                                 if dev else "not loaded")
    if "cutout" in needs and "birefnet" not in _cache:
        return False, "not loaded"
    if "depth" in needs:
        ok = compositing._depth_session is not None
        return ok, (f"ready · {compositing.depth_device}" if ok else "not loaded")
    if "iclight" in needs:
        dev = ge.ENGINE.device_for(*image_size, max_side)
        if dev is None:
            return False, "not loaded"
        return True, "ready · NPU" if "NPU" in dev else "ready · CPU"
    if "denoise" in needs:
        if "denoise" not in restore._sessions:
            return False, "not loaded"
        dev = restore._sessions["denoise"][1]
        return True, "ready · NPU" if "NPU" in dev else "ready · GPU" if "GPU" in dev else "ready · CPU"
    return True, "ready · GPU" if "upscaler" in needs else "ready"


# --------------------------------------------------------------------------- GPU upscale
def upscale_vulkan_gpu(image: Image.Image, scale: int, model_name: str) -> Image.Image:
    """Upscales on the Adreno GPU via Vulkan (Real-ESRGAN NCNN)."""
    if not REALESRGAN_EXE.exists():
        raise FileNotFoundError(f"Real-ESRGAN binary not found: {REALESRGAN_EXE}")

    print(f"[Real-ESRGAN] Upscaling {scale}x with {model_name} on GPU (Vulkan)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.png"
        out_path = Path(tmpdir) / "out.png"
        run_scale = scale
        if "x4" in model_name and "animevideo" not in model_name and scale < 4:
            # x4-only models always compute the full 4x and then shrink. Shrinking the input first gives the
            # same output size for a fraction of the GPU work (2x: 4x less, 3x: ~1.8x less).
            target = (image.width * scale, image.height * scale)
            image = image.resize((round(target[0] / 4), round(target[1] / 4)), Image.LANCZOS)
            run_scale = 4
        image.save(in_path)
        cmd = [str(REALESRGAN_EXE), "-i", str(in_path), "-o", str(out_path),
               "-m", str(REALESRGAN_DIR / "models"), "-n", model_name, "-s", str(run_scale), "-f", "png", "-g", "0"]
        report("Upscaling on GPU", 0, 100, f"{scale}x {model_name}")
        proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
                                cwd=REALESRGAN_EXE.parent, bufsize=1,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no console flash
        err_lines = []
        for line in proc.stderr:  # ncnn prints "12.34%" lines as it goes
            if _cancel.is_set():
                proc.kill()
                proc.wait()
                raise Cancelled()
            line = line.strip()
            err_lines.append(line)
            if line.startswith("[0 ") and "queueC" in line:
                print(f"[Real-ESRGAN] Device: {line[3:line.find(']')]}")
            elif line.endswith("%"):
                try:
                    report("Upscaling on GPU", float(line[:-1]), 100, f"{scale}x {model_name}")
                except ValueError:
                    pass
        proc.wait()
        proc.stderr = "\n".join(err_lines[-20:])
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"realesrgan-ncnn-vulkan failed:\n{proc.stderr}")
        with Image.open(out_path) as out_img:
            return out_img.convert("RGB").copy()


# --------------------------------------------------------------------------- compositing
def _luma(arr: np.ndarray) -> np.ndarray:
    return arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114


def _blur(arr: np.ndarray, radius: float) -> np.ndarray:
    """Smooth low-pass in float precision: box-downscale by ~radius, then bicubic upscale."""
    if arr.ndim == 3:
        return np.stack([_blur(arr[..., c], radius) for c in range(arr.shape[-1])], axis=-1)
    h, w = arr.shape
    f = max(1.0, radius)
    small = (max(2, int(w / f)), max(2, int(h / f)))
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    return np.asarray(img.resize(small, Image.BOX).resize((w, h), Image.BICUBIC), dtype=np.float32)


def soft_mask(mask: Image.Image, size, feather: float = 2.0) -> np.ndarray:
    m = mask.convert("L").resize(size, Image.LANCZOS).filter(ImageFilter.GaussianBlur(feather))
    return (np.asarray(m, dtype=np.float32) / 255.0)[..., None]


def transfer_lighting(orig: Image.Image, relit: Image.Image, mask: Image.Image, strength: float,
                      strong: bool = False) -> Image.Image:
    """IC-Light's light applied to the original photo in linear light, keeping hue and saturation
    (see compositing.relight_subject). `strong` lets more of IC-Light's shadows/highlights through."""
    if strong:
        return compositing.relight_subject(orig, relit, mask, strength, radius_frac=0.025, gain_range=(0.45, 2.2))
    return compositing.relight_subject(orig, relit, mask, strength)


def composite(subject: Image.Image, background: Image.Image, mask: Image.Image,
              original: Image.Image | None = None, clean_plate: bool = True) -> Image.Image:
    """Subject over a new background without a halo: the AI's own copy of the subject is removed from the
    background and edge pixels are cleaned of the old background's colour (see compositing.composite_clean)."""
    return compositing.composite_clean(subject, original if original is not None else subject, background, mask,
                                       clean_plate=clean_plate)


# --------------------------------------------------------------------------- pipeline
def mask_for(input_path, image: Image.Image) -> Image.Image:
    """Subject mask for an image, cached per file (BiRefNet works at 1024 px anyway, so a 1024 copy is kept)."""
    key = (str(Path(input_path).resolve()), os.path.getmtime(input_path))
    masks = _cache.setdefault("masks", {})
    if key not in masks:
        m = segment_subject_npu(image)
        m.thumbnail((1024, 1024), Image.LANCZOS)
        if len(masks) > 50:
            masks.clear()
        masks[key] = m
    else:
        report("Cutting out subject", detail="cached")
    return masks[key].resize(image.size, Image.LANCZOS)


def depth_for(input_path, image: Image.Image) -> np.ndarray:
    """Relative depth map for an image (Depth Anything V2 Small: NPU, GPU or ~0.3 s on the CPU), cached per file."""
    key = (str(Path(input_path).resolve()), os.path.getmtime(input_path))
    depths = _cache.setdefault("depths", {})
    if key not in depths:
        compositing.depth_session()
        report("Estimating depth", detail=f"Depth Anything V2 · {compositing.depth_device}")
        small = image.copy()
        small.thumbnail((1024, 1024), Image.LANCZOS)
        if len(depths) > 50:
            depths.clear()
        depths[key] = compositing.estimate_depth(small)
    d = depths[key]
    if d.shape == (image.size[1], image.size[0]):
        return d
    return np.asarray(Image.fromarray(d.astype(np.float32), mode="F").resize(image.size, Image.BICUBIC))


def _load_input(input_path):
    """Upright RGB image (EXIF stripped) + the input's own transparency mask if it has one."""
    src = ImageOps.exif_transpose(Image.open(input_path))
    alpha = src.getchannel("A") if src.mode in ("RGBA", "LA") and src.getchannel("A").getextrema()[0] < 250 else None
    return src.convert("RGB"), alpha


def _render_lighting(input_path, orig: Image.Image, mask: Image.Image, mode: str, *, prompt, negative_prompt,
                     light_dir, steps, cfg, max_side, seed, light_strength, softness, light_colour, bg_image,
                     scale, upscale_model, upscale_bg: bool, subject_light: str = "virtual") -> Image.Image:
    """The three lighting modes (shared by full renders and previews)."""
    if mode == "relight":  # depth-based virtual light on the photo itself: predictable, keeps colours
        depth = depth_for(input_path, orig)
        report("Lighting", detail="virtual light")
        return compositing.virtual_light(orig, mask, depth, light_dir, light_strength, softness, light_colour)

    if bg_image:  # the user's own background picture: no generation at all
        report("Placing your background")
        with Image.open(bg_image) as im:
            bg = compositing.fit_cover(ImageOps.exif_transpose(im), orig.size)
        subject = orig
        if mode == "relight_bg":
            d, col = compositing.estimate_scene_light(bg)
            print(f"[Light] Estimated from your background: from the {d.replace('_', ' ')}, colour {col}")
            depth = depth_for(input_path, orig)
            report("Lighting", detail=f"matching your background ({d.replace('_', ' ')})")
            subject = compositing.virtual_light(orig, mask, depth, d, light_strength, softness, col)
        report("Compositing")
        return composite(subject, bg, mask, orig, clean_plate=False)

    relit = run_ic_light(orig, mask, prompt, negative_prompt, light_dir, steps, cfg, max_side, seed)
    bg = relit
    if upscale_bg and scale > 1:  # sharpen the generated scene before stretching it to photo size
        bg = upscale_vulkan_gpu(bg, scale=scale, model_name=upscale_model)
    if mode == "new_bg":
        subject = orig
    elif subject_light == "virtual":  # IC-Light only paints the scene; the subject gets the 3-D virtual light
        depth = depth_for(input_path, orig)
        report("Lighting", detail="virtual light")
        subject = compositing.virtual_light(orig, mask, depth, light_dir, light_strength, softness, light_colour)
    else:  # IC-Light's own light, brightness only (colours kept)
        subject = transfer_lighting(orig, relit, mask, light_strength, strong=True)
    report("Compositing")
    return composite(subject, bg, mask, orig)


def _render_effect(input_path, orig: Image.Image, mask: Image.Image, mode: str, *, effect_strength: float,
                   bokeh: float, motion_angle: float, motion_style: str, tilt_focus: float = 0.6) -> Image.Image:
    """Portrait (depth-based lens blur), Motion (pan / zoom burst), Colour pop and Tilt-shift on the photo itself.
    mask is None for Tilt-shift (no cut-out)."""
    if mode == "portrait":
        depth = depth_for(input_path, orig)
        report("Lens blur", detail="portrait")
        return effects.portrait(orig, mask, depth, effect_strength, bokeh)
    if mode == "tiltshift":
        depth = depth_for(input_path, orig)
        report("Tilt-shift blur", detail="miniature")
        return effects.tilt_shift(orig, depth, effect_strength, tilt_focus)
    if mode == "colourpop":
        report("Colour pop")
        return effects.colour_pop(orig, mask, effect_strength)
    report("Motion blur", detail=motion_style)
    return effects.motion(orig, mask, effect_strength, motion_angle, motion_style)


def render_previews(input_path, mode: str, seeds, prompt: str, negative_prompt: str, light_dir: str, cfg: float,
                    max_side: int = 768, light_strength: float = 0.8, steps: int = 10, softness: float = 0.5,
                    light_colour: str = "#ffffff", bg_image=None, subject_light: str = "virtual",
                    effect_strength: float = 0.6, bokeh: float = 0.5, motion_angle: float = 0.0,
                    motion_style: str = "pan", tilt_focus: float = 0.6, **_ignored) -> list:
    """Fast look-ahead for the lighting modes on a ~1024 px copy, nothing saved. Generated backgrounds use the
    final's size and seed (so the composition matches) with fewer steps; Relight and own-picture modes are
    already fast and identical to the final."""
    if mode not in ("relight", "new_bg", "relight_bg") + EFFECT_MODES:
        raise ValueError("Previews are only for the lighting and effect modes")
    report("Reading image")
    orig, alpha = _load_input(input_path)
    small = orig.copy()
    small.thumbnail((1024, 1024), Image.LANCZOS)
    if mode in NO_MASK_MODES:
        mask = None
    else:
        mask = alpha.resize(small.size, Image.LANCZOS) if alpha is not None else mask_for(input_path, small)
    if mode == "relight" or bg_image or mode in EFFECT_MODES:
        seeds = seeds[:1]  # deterministic - variations would all be identical
    out = []
    for i, seed in enumerate(seeds):
        report("Preview", i, len(seeds), f"variation {seed}")
        if mode in EFFECT_MODES:
            out.append(_render_effect(input_path, small, mask, mode, effect_strength=effect_strength, bokeh=bokeh,
                                      motion_angle=motion_angle, motion_style=motion_style, tilt_focus=tilt_focus))
            continue
        img = _render_lighting(input_path, small, mask, mode, prompt=prompt, negative_prompt=negative_prompt,
                               light_dir=light_dir, steps=steps, cfg=cfg, max_side=max_side, seed=seed,
                               light_strength=light_strength, softness=softness, light_colour=light_colour,
                               bg_image=bg_image, scale=1, upscale_model="", upscale_bg=False,
                               subject_light=subject_light)
        if mode == "relight" and alpha is not None:  # transparent input stays transparent
            img = img.convert("RGBA")
            img.putalpha(mask)
        out.append(img)
    report("Preview", len(seeds), len(seeds), "done")
    return out


def process_image(
    input_path,
    output_path,
    mode: str = "relight_bg",
    prompt: str = "soft warm bedroom lighting, moody cinematic photography, detailed background",
    negative_prompt: str = "lowres, bad anatomy, plastic skin, oversaturated, blurry, watermark",
    light_dir: str = "left",
    steps: int = 16,
    cfg: float = 2.5,
    max_side: int = 768,
    scale: int = 4,
    upscale_model: str = "realesrgan-x4plus",
    light_strength: float = 0.8,
    seed: int = 42,
    softness: float = 0.5,
    light_colour: str = "#ffffff",
    bg_image=None,
    subject_light: str = "virtual",
    erase_mask=None,
    effect_strength: float = 0.6,
    bokeh: float = 0.5,
    motion_angle: float = 0.0,
    motion_style: str = "pan",
    tilt_focus: float = 0.6,
    restore_strength: float = 1.0,
    denoise_strength: float = 0.7,
) -> str:
    """Runs one image through the chosen mode. Returns the saved path (always at original resolution
    for the lighting modes, scaled for enhance)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    report("Reading image")
    orig, alpha_mask = _load_input(input_path)  # EXIF stripped; a transparent PNG carries its own mask
    out_path = str(output_path)

    if mode == "enhance":
        final = upscale_vulkan_gpu(orig, scale=max(2, scale), model_name=upscale_model)
    elif mode == "erase":   # erase_mask: a mask image or its path, white = remove
        if erase_mask is None:
            raise ValueError("The eraser needs a mask (white = what to remove)")
        m = erase_mask if isinstance(erase_mask, Image.Image) else Image.open(erase_mask)
        report("Loading eraser model")
        final = eraser.erase(orig, m, report=report)
    elif mode == "denoise":
        final = restore.denoise(orig, restore_strength, report=report)
    elif mode == "lowlight":
        final = restore.lowlight(orig, restore_strength, denoise_strength, report=report)
    elif mode in NO_MASK_MODES:
        final = _render_effect(input_path, orig, None, mode, effect_strength=effect_strength, bokeh=bokeh,
                               motion_angle=motion_angle, motion_style=motion_style, tilt_focus=tilt_focus)
    else:
        if alpha_mask is not None:
            print("[Mask] Using the input's transparency as the subject mask")
            mask = alpha_mask
        else:
            mask = mask_for(input_path, orig)
        if mode == "remove_bg":
            final = orig.convert("RGBA")
            final.putalpha(mask)
            out_path = str(Path(out_path).with_suffix(".png"))
        elif mode == "remove_bg_up":
            final = upscale_vulkan_gpu(orig, scale=max(2, scale), model_name=upscale_model).convert("RGBA")
            report("Scaling mask")
            final.putalpha(mask.convert("L").resize(final.size, Image.LANCZOS))
            out_path = str(Path(out_path).with_suffix(".png"))
        elif mode in EFFECT_MODES:
            final = _render_effect(input_path, orig, mask, mode, effect_strength=effect_strength, bokeh=bokeh,
                                   motion_angle=motion_angle, motion_style=motion_style, tilt_focus=tilt_focus)
        else:
            final = _render_lighting(input_path, orig, mask, mode, prompt=prompt, negative_prompt=negative_prompt,
                                     light_dir=light_dir, steps=steps, cfg=cfg, max_side=max_side, seed=seed,
                                     light_strength=light_strength, softness=softness, light_colour=light_colour,
                                     bg_image=bg_image, scale=scale, upscale_model=upscale_model, upscale_bg=True,
                                     subject_light=subject_light)

    if alpha_mask is not None and mode in ("relight", "enhance", "denoise", "lowlight", "erase"):
        # Transparent input (e.g. a cut-out): keep it transparent instead of revealing the hidden pixels.
        final = final.convert("RGBA")
        final.putalpha(alpha_mask.convert("L").resize(final.size, Image.LANCZOS))
        out_path = str(Path(out_path).with_suffix(".png"))

    save_kwargs = {"quality": 95} if out_path.lower().endswith((".jpg", ".jpeg")) else {}
    report("Saving")
    final.save(out_path, **save_kwargs)
    print(f"[DONE] Saved (no EXIF): {out_path}")
    return out_path


def main():
    p = argparse.ArgumentParser(description="GlowJob - local AI photo editor for Snapdragon X (NPU + GPU + CPU)")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("-o", "--output", default="output.jpg")
    p.add_argument("-m", "--mode", choices=MODES, default="relight_bg")
    p.add_argument("-p", "--prompt", default="soft warm bedroom lighting, moody cinematic photography, detailed background")
    p.add_argument("--neg", default="lowres, bad anatomy, plastic skin, oversaturated, blurry, watermark")
    p.add_argument("--light", choices=list(LIGHT_DIRS), default="left")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--cfg", type=float, default=2.5)
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--scale", type=int, choices=[1, 2, 4], default=4)
    p.add_argument("--upscale-model", default="realesrgan-x4plus")
    p.add_argument("--light-strength", type=float, default=0.8, help="0 = original light, 1 = full relight")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--effect-strength", type=float, default=0.6,
                   help="portrait / tiltshift: blur amount; motion: streak length; colourpop: how grey the "
                        "background gets (0.6 = fully grey, more also dims it). 0..1")
    p.add_argument("--bokeh", type=float, default=0.5, help="portrait: how much bright spots glow into discs, 0..1")
    p.add_argument("--motion-style", choices=list(effects.MOTION_STYLES), default="pan")
    p.add_argument("--motion-angle", type=float, default=0.0, help="motion pan: degrees, 0 = horizontal")
    p.add_argument("--tilt-focus", type=float, default=0.6, help="tiltshift: height of the sharp band, 0 = top, 1 = bottom")
    p.add_argument("--mask", help="erase mode: mask image, white = what to remove (any size, scaled to the photo)")
    p.add_argument("--strength", type=float, default=1.0, help="denoise / lowlight: how much (0..1)")
    p.add_argument("--denoise", type=float, default=0.7, help="lowlight: denoise after brightening (0 = off)")
    a = p.parse_args()
    process_image(a.input, a.output, mode=a.mode, prompt=a.prompt, negative_prompt=a.neg, light_dir=a.light,
                  steps=a.steps, cfg=a.cfg, max_side=a.max_side, scale=a.scale, upscale_model=a.upscale_model,
                  light_strength=a.light_strength, seed=a.seed, effect_strength=a.effect_strength, bokeh=a.bokeh,
                  motion_angle=a.motion_angle, motion_style=a.motion_style, tilt_focus=a.tilt_focus, restore_strength=a.strength,
                  denoise_strength=a.denoise, erase_mask=a.mask)


if __name__ == "__main__":
    main()
