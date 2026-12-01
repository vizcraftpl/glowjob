"""Colour-safe relighting and halo-free compositing.

- relight_subject(): applies IC-Light's *light* to the original photo in linear light, changing brightness only
  (hue and saturation are kept) with a soft highlight roll-off, plus an optional gentle light tint.
- composite_clean(): puts the subject on a new background without the bright outline:
  the AI's own copy of the subject is removed from the background plate, the subject's edge pixels are cleaned
  of the old background's colour (colour decontamination) and the soft edge is tightened slightly.
"""
import numpy as np
from PIL import Image, ImageFilter


# --------------------------------------------------------------------------- colour helpers
def to_linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB 0..255 -> linear 0..1."""
    c = srgb / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    """linear 0..1 -> sRGB 0..255."""
    c = np.clip(lin, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055) * 255.0


def luminance(lin: np.ndarray) -> np.ndarray:
    return lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722


def lowpass(arr: np.ndarray, radius: float) -> np.ndarray:
    """Smooth float low-pass (box down, bicubic up) for 2-D or 3-D arrays."""
    if arr.ndim == 3:
        return np.stack([lowpass(arr[..., c], radius) for c in range(arr.shape[-1])], axis=-1)
    h, w = arr.shape
    f = max(1.0, radius)
    small = (max(2, int(w / f)), max(2, int(h / f)))
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    return np.asarray(img.resize(small, Image.BOX).resize((w, h), Image.BICUBIC), dtype=np.float32)


def fill_holes(rgb: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Push-pull fill: replaces low-weight pixels with a smooth continuation of the high-weight surroundings."""
    h, w = weight.shape
    levels = [(rgb * weight[..., None], weight)]
    while min(levels[-1][1].shape) > 4:
        c, ww = levels[-1]
        nh, nw = max(1, c.shape[0] // 2), max(1, c.shape[1] // 2)
        down = lambda a: np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((nw, nh), Image.BOX))
        levels.append((np.stack([down(c[..., k]) for k in range(3)], axis=-1), down(ww)))
    c, ww = levels[-1]
    mean = (c.reshape(-1, 3).sum(0) / max(ww.sum(), 1e-6))
    result = np.where(ww[..., None] > 1e-4, c / np.maximum(ww, 1e-4)[..., None], mean)
    for c, ww in reversed(levels[:-1]):
        lh, lw = ww.shape
        up = np.stack([np.asarray(Image.fromarray(result[..., k].astype(np.float32), mode="F")
                                  .resize((lw, lh), Image.BILINEAR)) for k in range(3)], axis=-1)
        wn = np.clip(ww, 0, 1)[..., None]
        result = np.where(ww[..., None] > 1e-4, c / np.maximum(ww, 1e-4)[..., None], up) * wn + up * (1 - wn)
    return result


def _mask_arr(mask: Image.Image, size) -> np.ndarray:
    return np.asarray(mask.convert("L").resize(size, Image.LANCZOS), dtype=np.float32) / 255.0


# --------------------------------------------------------------------------- relighting
def relight_subject(orig: Image.Image, relit: Image.Image, mask: Image.Image, strength: float,
                    tint: float = 0.35, radius_frac: float = 0.05, gain_range=(0.55, 1.9)) -> Image.Image:
    """Re-lights the original photo with IC-Light's light while keeping the subject's own colours.

    The light map is the ratio of smooth luminance (IC-Light vs original) in *linear* light, normalised so
    overall exposure stays close to the original. It scales luminance only; chroma is preserved, highlights
    roll off softly instead of clipping. `tint` (0..1) adds a little of the light's colour.
    """
    size = orig.size
    o_lin = to_linear(np.asarray(orig.convert("RGB"), dtype=np.float32))
    r_lin = to_linear(np.asarray(relit.convert("RGB").resize(size, Image.LANCZOS), dtype=np.float32))
    alpha = _mask_arr(mask, size)
    radius = max(size) * radius_frac  # large radius: light falloff only, no local blotches

    lo = np.maximum(lowpass(luminance(o_lin), radius), 0)  # bicubic can undershoot in near-black areas
    lr = np.maximum(lowpass(luminance(r_lin), radius), 0)
    gain = (lr + 0.03) / (lo + 0.03)  # margin keeps very dark areas stable
    inside = alpha > 0.5
    if inside.any():
        med = float(np.median(gain[inside]))
        gain = gain / max(med, 1e-3) * float(np.clip(med, 0.85, 1.15))  # reshape the light, keep exposure
    gain = np.clip(gain, *gain_range) ** float(strength)

    lum = luminance(o_lin)
    new_lum = lum * gain
    new_lum = new_lum / (1 + np.maximum(new_lum - 0.8, 0) * 1.5)  # soft shoulder: no hard highlight clipping
    scale = (new_lum + 1e-5) / (lum + 1e-5)
    lit = o_lin * scale[..., None]

    if tint > 0 and inside.any():  # gentle, luminance-neutral light colour
        light_col = r_lin[inside].mean(0) / max(luminance(r_lin[inside].mean(0)[None])[0], 1e-4)
        base_col = o_lin[inside].mean(0) / max(luminance(o_lin[inside].mean(0)[None])[0], 1e-4)
        t = np.clip(light_col / np.maximum(base_col, 1e-4), 0.8, 1.25)
        t = t / luminance(t[None])[0]
        lit = lit * (1 + (t - 1) * tint * strength)

    a3 = alpha[..., None]
    out = to_srgb(lit) * a3 + np.asarray(orig.convert("RGB"), dtype=np.float32) * (1 - a3)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


# --------------------------------------------------------------------------- compositing
def composite_clean(subject: Image.Image, original: Image.Image, background: Image.Image,
                    mask: Image.Image, clean_plate: bool = True) -> Image.Image:
    """Subject over a new background without a halo.

    subject:    the (possibly relit) subject photo, same framing as `original`
    original:   the untouched photo (used to estimate the old background behind soft edges)
    background: the generated scene (contains the AI's own copy of the subject, which is removed here)
    """
    size = subject.size
    a = _mask_arr(mask, size)
    # tighten the soft edge a little (BiRefNet edges are upsampled from 1024 px and slightly wide)
    a = np.clip((a - 0.08) / 0.84, 0, 1)

    # 1) background plate without the AI's subject: fill a dilated subject area from the surrounding scene
    work = (max(64, size[0] // 4), max(64, size[1] // 4))  # fill at quarter res, it is smooth anyway
    bg_small = np.asarray(background.convert("RGB").resize(work, Image.LANCZOS), dtype=np.float32)
    m_small = Image.fromarray((a * 255).astype(np.uint8)).resize(work, Image.LANCZOS)
    m_small = m_small.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(2))
    keep = 1 - np.asarray(m_small, dtype=np.float32) / 255.0
    plate_small = fill_holes(bg_small, keep ** 2)
    plate = np.asarray(Image.fromarray(np.clip(plate_small, 0, 255).astype(np.uint8)).resize(size, Image.LANCZOS),
                       dtype=np.float32)
    bg_full = np.asarray(background.convert("RGB").resize(size, Image.LANCZOS), dtype=np.float32)
    far = np.asarray(Image.fromarray(((1 - keep) * 255).astype(np.uint8)).resize(size, Image.BILINEAR),
                     dtype=np.float32)[..., None] / 255.0
    bg_clean = bg_full * (1 - far) + plate * far  # real scene detail away from the subject, fill near it
    if not clean_plate:  # a real photo as background: nothing to remove, keep all its detail
        bg_clean = bg_full

    # 2) colour decontamination of the edge: remove the old background's contribution
    o_small = np.asarray(original.convert("RGB").resize(work, Image.LANCZOS), dtype=np.float32)
    bg_weight = (np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize(work, Image.LANCZOS)
                            .filter(ImageFilter.MaxFilter(5)), dtype=np.float32) / 255.0 < 0.02).astype(np.float32)
    old_bg_small = fill_holes(o_small, bg_weight)
    old_bg = np.asarray(Image.fromarray(np.clip(old_bg_small, 0, 255).astype(np.uint8)).resize(size, Image.BILINEAR),
                        dtype=np.float32)
    sub = np.asarray(subject.convert("RGB"), dtype=np.float32)
    a3 = a[..., None]
    edge = (a3 > 0.02) & (a3 < 0.98)
    fg = np.where(edge, (sub - (1 - a3) * old_bg) / np.maximum(a3, 0.15), sub)
    fg = np.clip(fg, 0, 255)

    out = fg * a3 + bg_clean * (1 - a3)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


# --------------------------------------------------------------------------- depth-based virtual light
_depth_session = None
DEPTH_MODEL = __import__("glowpaths").MODELS_DIR / "depth" / "onnx" / "model.onnx"

LIGHT_VECTORS = {  # (x right, y down, z towards camera) before normalising
    "left": (-1, 0, 0.55), "right": (1, 0, 0.55), "top": (0, -1, 0.55), "bottom": (0, 1, 0.55),
    "top_left": (-0.75, -0.75, 0.55), "top_right": (0.75, -0.75, 0.55),
    "bottom_left": (-0.75, 0.75, 0.55), "bottom_right": (0.75, 0.75, 0.55), "none": (0, -0.25, 1.0),
}


DEPTH_SIDE = 518                 # Depth Anything's working size (37 x 14 px patches)
DEPTH_NPU = __import__("glowpaths").MODELS_DIR / "depth_npu" / "depth_518.npu_ctx.onnx"   # compiled here, first use
depth_device = "CPU"


def depth_session():
    """Loads Depth Anything V2 Small on the best device: Snapdragon NPU (a fixed 518x518 program, compiled on this PC
    the first time, ~1 min), then an NVIDIA / DirectX 12 GPU, then the CPU. GLOWJOB_DEPTH_DEVICE=npu|gpu|cpu forces
    one (testing)."""
    global _depth_session, depth_device
    if _depth_session is not None:
        return _depth_session
    import os
    import onnxruntime as ort
    import glow_engine as ge
    force = os.environ.get("GLOWJOB_DEPTH_DEVICE", "").lower()
    cpu = ge.cpu_session(DEPTH_MODEL)
    if force in ("", "npu") and "npu" in ge.qnn_devices():
        try:
            shape = cpu.get_inputs()[0].shape          # e.g. ['batch_size', 3, 'height', 'width']
            dims = {n: v for n, v in zip(shape, (1, 3, DEPTH_SIDE, DEPTH_SIDE)) if isinstance(n, str)}
            _depth_session, depth_device = ge.npu_program(DEPTH_MODEL, DEPTH_NPU, dims), "NPU"
            return _depth_session
        except Exception as e:
            print(f"[Depth] NPU failed, next device: {str(e).splitlines()[0][:200]}")
    gpus = ge.gpu_providers() if force in ("", "gpu") else []
    if force == "" and ge.gpu_tight():   # DirectML under 8 GB: the GPU is IC-Light's (depth is ~0.3 s on the CPU)
        gpus = []
    if gpus and ge.gpu_available():   # the GPU the AI models use (right adapter; CUDA DLLs loaded)
        try:
            _depth_session = ge.gpu_session(DEPTH_MODEL)
            depth_device = f"GPU ({ge.gpu_name()})"
            return _depth_session
        except Exception as e:
            print(f"[Depth] GPU failed: {str(e).splitlines()[0][:200]}")
    if gpus:
        try:
            so = ort.SessionOptions()
            so.enable_mem_pattern = False                # DirectML needs these two
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            _depth_session = ort.InferenceSession(str(DEPTH_MODEL), so, providers=[gpus[0], "CPUExecutionProvider"])
            depth_device = "GPU (CUDA)" if gpus[0].startswith("CUDA") else "GPU (DirectML)"
            return _depth_session
        except Exception as e:
            print(f"[Depth] GPU failed, using the CPU: {str(e).splitlines()[0][:200]}")
    _depth_session, depth_device = cpu, "CPU"
    return _depth_session


def estimate_depth(img: Image.Image) -> np.ndarray:
    """Relative depth (Depth Anything V2 Small), 0..1, larger = closer, at the image's size."""
    import glow_engine as ge
    sess = depth_session()
    w, h = img.size
    S = DEPTH_SIDE
    if depth_device == "NPU":   # fixed 518x518: fit the long side, pad the short one with edge pixels, crop after
        k = S / max(w, h)
        dw, dh = min(S, max(1, round(w * k))), min(S, max(1, round(h * k)))
    else:                       # any size: long side 518, both sides multiples of 14
        k = S / max(w, h)
        dw, dh = max(14, round(w * k / 14) * 14), max(14, round(h * k / 14) * 14)
    x = np.asarray(img.convert("RGB").resize((dw, dh), Image.BICUBIC), dtype=np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    top = left = 0
    if depth_device == "NPU":
        top, left = (S - dh) // 2, (S - dw) // 2
        x = np.pad(x, ((top, S - dh - top), (left, S - dw - left), (0, 0)), mode="edge")
    d = ge.run(sess, {"pixel_values": x.transpose(2, 0, 1)[None]})[0]
    d = d[top:top + dh, left:left + dw]
    d = (d - d.min()) / (d.max() - d.min() + 1e-6)
    return np.asarray(Image.fromarray(d.astype(np.float32), mode="F").resize((w, h), Image.BICUBIC))


def normals_from_depth(depth: np.ndarray, relief: float = 6.0, smooth: float = 0.01) -> np.ndarray:
    """Surface normals (x right, y down, z to camera) from a relative depth map."""
    h, w = depth.shape
    d = lowpass(depth, max(1.0, max(h, w) * smooth))
    gy, gx = np.gradient(d * max(h, w) / 100.0)
    n = np.stack([-gx * relief, -gy * relief, np.ones_like(d)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def virtual_light(orig: Image.Image, mask: Image.Image, depth: np.ndarray, direction: str, intensity: float,
                  softness: float = 0.5, colour: str = "#ffffff", ambient: float = 0.35,
                  colour_amount: float = 0.35) -> Image.Image:
    """Re-lights the subject with a virtual light computed from its 3-D shape (depth -> normals -> Lambert).

    Brightness only, in linear light, so the subject's own colours are kept; the light's colour is added as a
    gentle tint that is stronger where the light falls. Exposure stays close to the original."""
    size = orig.size
    o_lin = to_linear(np.asarray(orig.convert("RGB"), dtype=np.float32))
    alpha = _mask_arr(mask, size)
    inside = alpha > 0.5
    dep = depth if depth.shape == (size[1], size[0]) else np.asarray(
        Image.fromarray(depth.astype(np.float32), mode="F").resize(size, Image.BICUBIC))

    n = normals_from_depth(dep, relief=6.0, smooth=0.004 + 0.02 * softness)
    lv = np.array(LIGHT_VECTORS.get(direction, LIGHT_VECTORS["none"]), dtype=np.float32)
    lv /= np.linalg.norm(lv)
    wrap = 0.15 + 0.85 * softness  # wrap lighting: softer = light reaches further around the form
    lam = np.clip(((n @ lv) + wrap) / (1 + wrap), 0, 1)

    # broad falloff across the subject from the light's side (big soft source a little off-frame)
    ys, xs = np.nonzero(inside) if inside.any() else (np.array([0, size[1] - 1]), np.array([0, size[0] - 1]))
    x = (np.arange(size[0], dtype=np.float32)[None, :] - xs.min()) / max(1, xs.max() - xs.min())
    y = (np.arange(size[1], dtype=np.float32)[:, None] - ys.min()) / max(1, ys.max() - ys.min())
    fall = 0.5 + 0.5 * (lv[0] * (x - 0.5) * 2 + lv[1] * (y - 0.5) * 2) / max(1e-3, abs(lv[0]) + abs(lv[1]))
    fall = np.clip(fall, 0, 1) if direction != "none" else np.ones_like(lam)

    shade = lam * (0.55 + 0.45 * fall)
    f = ambient + (1 - ambient) * shade
    if inside.any():
        f = f / max(float(np.median(f[inside])), 1e-3)  # keep overall exposure
    f = np.clip(f, 0.15, 3.0) ** (1.4 * float(intensity))
    f = np.clip(f, 0.3, 2.4)

    lum = luminance(o_lin)
    new_lum = lum * f
    new_lum = new_lum / (1 + np.maximum(new_lum - 0.8, 0) * 1.5)  # soft highlight shoulder
    lit = o_lin * ((new_lum + 1e-5) / (lum + 1e-5))[..., None]

    c = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
    c_lin = to_linear(c[None, None])[0, 0]
    c_lin = c_lin / max(luminance(c_lin[None])[0], 1e-4)
    shade_n = np.clip(shade / max(float(shade[inside].mean()) if inside.any() else 0.5, 1e-3), 0, 2)[..., None]
    lit = lit * (1 + (c_lin - 1) * colour_amount * float(intensity) * np.clip(shade_n, 0, 1.5))

    a3 = alpha[..., None]
    out = to_srgb(lit) * a3 + np.asarray(orig.convert("RGB"), dtype=np.float32) * (1 - a3)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


# --------------------------------------------------------------------------- user background pictures
def fit_cover(img: Image.Image, size) -> Image.Image:
    """Scales and centre-crops `img` to exactly fill `size` (like CSS background-size: cover)."""
    w, h = size
    k = max(w / img.width, h / img.height)
    r = img.convert("RGB").resize((max(w, round(img.width * k)), max(h, round(img.height * k))), Image.LANCZOS)
    x, y = (r.width - w) // 2, (r.height - h) // 2
    return r.crop((x, y, x + w, y + h))


def estimate_scene_light(bg: Image.Image) -> tuple[str, str]:
    """Guesses where the light comes from in a photo (one of the 9 positions) and its colour (#rrggbb),
    from the brightest areas of the image."""
    small = np.asarray(bg.convert("RGB").resize((96, 96), Image.BOX), dtype=np.float32)
    lum = luminance(to_linear(small))
    thr = np.quantile(lum, 0.85)
    ys, xs = np.nonzero(lum >= thr)
    dx, dy = (xs.mean() - 47.5) / 47.5, (ys.mean() - 47.5) / 47.5
    if np.hypot(dx, dy) < 0.18:
        direction = "none"
    else:
        h = "left" if dx < -0.2 else "right" if dx > 0.2 else ""
        v = "top" if dy < -0.2 else "bottom" if dy > 0.2 else ""
        direction = f"{v}_{h}" if v and h else (v or h)
    col = small[lum >= thr].mean(0)
    col = col / max(col.max(), 1) * 255
    return direction, "#%02x%02x%02x" % tuple(int(c) for c in col)
