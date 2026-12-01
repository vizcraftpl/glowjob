"""Camera effects built on the cut-out mask and the depth map (no extra models, CPU only).

- portrait(): lens blur (bokeh) that grows with distance from the subject's depth, bright spots turn into
  round discs, the subject stays sharp.
- motion(): a panning shot (background streaks along a direction) or a zoom burst (streaks out of the
  subject's centre), the subject stays sharp.
- colour_pop(): the subject keeps its colour, the background turns black-and-white.
- tilt_shift(): the miniature-world look: a sharp band at a chosen height, blur growing with distance from the
  band and from the focus depth (depth map), richer colour and contrast. No cut-out needed.

Blurs run in linear light at a working size (long side WORK_SIDE) and are only used where the photo is blurred,
so in-focus areas keep their full-resolution detail. The subject is pasted back with compositing.composite_clean
(edge colour decontamination), so no sharp sliver of the old background shows around it.
"""
import numpy as np
from PIL import Image, ImageFilter

import compositing as cp

WORK_SIDE = 1536          # blur resolution (blurred areas carry no fine detail anyway)
MOTION_STYLES = ("pan", "zoom")


# --------------------------------------------------------------------------- helpers
def _work_size(size, side=WORK_SIDE):
    w, h = size
    k = min(1.0, side / max(w, h))
    return max(8, round(w * k)), max(8, round(h * k))


def _resize_f(arr: np.ndarray, size, resample=Image.BICUBIC) -> np.ndarray:
    """Resizes a float 2-D or 3-D array to size (w, h)."""
    if arr.ndim == 3:
        return np.stack([_resize_f(arr[..., c], size, resample) for c in range(arr.shape[-1])], axis=-1)
    return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize(size, resample), dtype=np.float32)


def _convolve(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D convolution of an (h, w, c) image with a normalised kernel, via FFT, edges reflected."""
    kh, kw = kernel.shape
    py, px = kh // 2 + 1, kw // 2 + 1
    pad = np.pad(img, ((py, py), (px, px), (0, 0)), mode="reflect")
    H, W = pad.shape[:2]
    fh, fw = H + kh - 1, W + kw - 1
    fk = np.fft.rfft2(kernel, s=(fh, fw))
    out = np.empty_like(img)
    for c in range(img.shape[-1]):
        full = np.fft.irfft2(np.fft.rfft2(pad[..., c], s=(fh, fw)) * fk, s=(fh, fw))
        out[..., c] = full[kh // 2 + py: kh // 2 + py + img.shape[0], kw // 2 + px: kw // 2 + px + img.shape[1]]
    return out


def disc_kernel(radius: float) -> np.ndarray:
    """Anti-aliased round aperture of the given radius (px)."""
    r = max(0.5, float(radius))
    n = int(np.ceil(r)) + 1
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    k = np.clip(r + 0.5 - np.hypot(x, y), 0, 1)
    return k / k.sum()


def line_kernel(length: float, angle_deg: float) -> np.ndarray:
    """Anti-aliased straight streak of the given length (px) at angle_deg (0 = horizontal, 90 = vertical)."""
    L = max(1.0, float(length))
    n = int(np.ceil(L / 2)) + 1
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    a = np.deg2rad(angle_deg)
    dx, dy = np.cos(a), np.sin(a)
    along = x * dx + y * dy
    across = np.abs(-x * dy + y * dx)
    k = np.clip(1 - across, 0, 1) * np.clip(L / 2 + 0.5 - np.abs(along), 0, 1)
    return k / k.sum()


def _clean_plate(lin: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The photo with the subject replaced by a smooth continuation of its surroundings, so blurring the
    background does not smear the subject's colours into it (no halo)."""
    m = Image.fromarray((alpha * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
    m = np.asarray(m.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32) / 255.0
    keep = (1 - m) ** 2
    filled = cp.fill_holes(lin, keep)
    return lin * keep[..., None] + filled * (1 - keep[..., None])


def _bloom_gain(lum: np.ndarray, amount: float) -> np.ndarray:
    t = np.clip((lum - 0.55) / 0.4, 0, 1)
    return 1 + amount * 4.0 * t * t


def _bloom(lin: np.ndarray, amount: float) -> np.ndarray:
    """Lifts the brightest spots before blurring so they spread into bright discs/streaks like real lenses
    (a photo's highlights are clipped, the scene's were not). Undone after the blur with _unbloom."""
    if amount <= 0:
        return lin
    return lin * _bloom_gain(cp.luminance(lin), amount)[..., None]


def _unbloom(lin: np.ndarray, amount: float) -> np.ndarray:
    """Inverse of _bloom by luminance: flat areas come back exactly, spread-out highlights keep their glow."""
    if amount <= 0:
        return lin
    grid = np.linspace(0, 1.5, 600, dtype=np.float32)
    fwd = grid * _bloom_gain(grid, amount)          # monotone
    lum = cp.luminance(lin)
    back = np.interp(lum, fwd, grid)
    back = np.where(lum > fwd[-1], grid[-1] + (lum - fwd[-1]) / _bloom_gain(np.float32(1.5), amount), back)
    return lin * ((back + 1e-6) / (lum + 1e-6))[..., None]


def _finish(orig: Image.Image, blurred_lin: np.ndarray, sharp_w: np.ndarray, mask: Image.Image) -> Image.Image:
    """Full-size result: blurred plate (working size) where the photo is out of focus, original elsewhere, and
    the subject pasted back cleanly."""
    size = orig.size
    o = np.asarray(orig.convert("RGB"), dtype=np.float32)
    bl = cp.to_srgb(np.clip(_resize_f(blurred_lin, size), 0, None))
    s = np.clip(_resize_f(sharp_w, size, Image.BILINEAR), 0, 1)[..., None]
    plate = o * s + bl * (1 - s)
    bg = Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8), mode="RGB")
    return cp.composite_clean(orig, orig, bg, mask, clean_plate=False)


def _lens_blur(plate: np.ndarray, R: np.ndarray, max_r: float, bokeh: float) -> np.ndarray:
    """Variable round-aperture blur, radius R (px) per pixel: disc blurs at radii 0 .. max_r, each pixel blended
    from the two layers whose radii bracket its own."""
    src = _bloom(plate, bokeh)
    radii = [0.0] + list(np.geomspace(1.0, max(1.5, max_r), 6))
    layers = [plate] + [_unbloom(_convolve(src, disc_kernel(r)), bokeh) for r in radii[1:]]
    out = np.zeros_like(src)
    for i in range(len(radii) - 1):
        r0, r1 = radii[i], radii[i + 1]
        t = np.clip((R - r0) / (r1 - r0), 0, 1)
        sel = ((R >= r0) & (R < r1)) | ((i == len(radii) - 2) & (R >= r1))
        out = np.where(sel[..., None], layers[i] * (1 - t[..., None]) + layers[i + 1] * t[..., None], out)
    return out


# --------------------------------------------------------------------------- portrait (bokeh)
def blur_radius_map(depth: np.ndarray, alpha: np.ndarray, max_radius: float, focus: float | None = None
                    ) -> np.ndarray:
    """Blur radius (px) per pixel from relative depth (1 = closest): 0 at the subject's depth, growing behind
    it (and, more gently, in front of it); never on the subject itself."""
    inside = alpha > 0.5
    if focus is None:
        focus = float(np.median(depth[inside])) if inside.any() else float(np.quantile(depth, 0.9))
    behind = np.clip((focus - depth) / max(focus * 0.6, 0.08), 0, 1)
    front = np.clip((depth - focus) / 0.25, 0, 1) * 0.5
    r = np.maximum(behind, front) ** 0.8
    r = np.maximum(r, 0.35 * (1 - alpha))      # some blur everywhere off the subject (depth can be flat)
    return r * max_radius * (1 - alpha)


def portrait(orig: Image.Image, mask: Image.Image, depth: np.ndarray | None, strength: float = 0.6,
             bokeh: float = 0.5) -> Image.Image:
    """Portrait-mode lens blur. strength 0..1 (aperture), bokeh 0..1 (how much bright spots glow into discs)."""
    ws = _work_size(orig.size)
    lin = cp.to_linear(np.asarray(orig.convert("RGB").resize(ws, Image.LANCZOS), dtype=np.float32))
    alpha = np.asarray(mask.convert("L").resize(ws, Image.LANCZOS), dtype=np.float32) / 255.0
    if depth is None:
        dep = np.where(alpha > 0.5, 1.0, 0.0).astype(np.float32)
    else:
        dep = _resize_f(depth, ws)
    max_r = max(ws) * 0.025 * (0.15 + 1.6 * float(np.clip(strength, 0, 1)))
    R = blur_radius_map(dep, alpha, max_r)

    plate = _clean_plate(lin, alpha)
    out = _lens_blur(plate, R, max_r, bokeh)
    sharp = np.clip(1 - R / 1.5, 0, 1)   # under ~1.5 px of blur: keep the full-size original
    return _finish(orig, out, sharp, mask)


# --------------------------------------------------------------------------- motion blur
def _zoom_blur(img: np.ndarray, centre, amount: float, taps: int = 8, passes: int = 3) -> np.ndarray:
    """Radial blur: the average of copies scaled up to 1 + amount about centre (x, y in px). Done as
    `passes` rounds of `taps` copies with growing spacing, which equals taps**passes evenly spread copies
    (smooth streaks instead of a row of ghost images) for taps*passes resamples."""
    h, w = img.shape[:2]
    cx, cy = centre
    total = np.log1p(amount)
    out = img
    for p in range(passes):
        step = total / taps ** (passes - p)    # finest spacing first: offsets i0/512 + i1/64 + i2/8 of total
        acc = np.zeros_like(out)
        chans = [Image.fromarray(out[..., c].astype(np.float32), mode="F") for c in range(out.shape[-1])]
        for i in range(taps):
            s = float(np.exp(step * i))
            # output pixel q samples the input at centre + (q - centre) / s  (a copy scaled up by s)
            coeffs = (1 / s, 0, cx - cx / s, 0, 1 / s, cy - cy / s)
            for c, ch in enumerate(chans):
                acc[..., c] += np.asarray(ch.transform((w, h), Image.AFFINE, coeffs, Image.BILINEAR), np.float32)
        out = acc / taps
    return out


def motion(orig: Image.Image, mask: Image.Image, strength: float = 0.6, angle: float = 0.0,
           style: str = "pan") -> Image.Image:
    """Motion blur behind a sharp subject. style 'pan': streaks along angle (degrees, 0 = horizontal);
    'zoom': streaks out of the subject's centre. strength 0..1."""
    ws = _work_size(orig.size)
    lin = cp.to_linear(np.asarray(orig.convert("RGB").resize(ws, Image.LANCZOS), dtype=np.float32))
    alpha = np.asarray(mask.convert("L").resize(ws, Image.LANCZOS), dtype=np.float32) / 255.0
    src = _bloom(_clean_plate(lin, alpha), 0.35)
    k = float(np.clip(strength, 0, 1))
    if style == "zoom":
        ys, xs = np.nonzero(alpha > 0.5)
        centre = (xs.mean(), ys.mean()) if len(xs) else (ws[0] / 2, ws[1] / 2)
        out = _zoom_blur(src, centre, 0.04 + 0.30 * k)
    else:
        out = _convolve(src, line_kernel(max(ws) * (0.01 + 0.11 * k), angle))
    out = _unbloom(out, 0.35)
    return _finish(orig, out, np.zeros(alpha.shape, np.float32), mask)


# --------------------------------------------------------------------------- colour pop
def colour_pop(orig: Image.Image, mask: Image.Image, strength: float = 0.6) -> Image.Image:
    """Subject in colour, background black-and-white. strength 0..1: up to 0.6 the background loses its colour
    gradually (0.6 = fully grey); above that it is also dimmed (up to 25 %) so the subject stands out more."""
    k = float(np.clip(strength, 0, 1))
    grey = min(1.0, k / 0.6)
    dim = 1 - 0.25 * max(0.0, (k - 0.6) / 0.4)
    lin = cp.to_linear(np.asarray(orig.convert("RGB"), dtype=np.float32))
    a = np.asarray(mask.convert("L").resize(orig.size, Image.LANCZOS), dtype=np.float32)[..., None] / 255.0
    y = cp.luminance(lin)[..., None]
    bg = (lin * (1 - grey) + y * grey) * dim
    out = lin * a + bg * (1 - a)       # the cut-out's soft edge blends colour into grey (hair stays natural)
    return Image.fromarray(np.clip(cp.to_srgb(out) + 0.5, 0, 255).astype(np.uint8), mode="RGB")


# --------------------------------------------------------------------------- tilt-shift
def tilt_blur_map(shape, focus_y: float, depth: np.ndarray | None = None) -> np.ndarray:
    """Blur amount 0..1 per pixel for an image of shape (h, w): 0 in a sharp band around focus_y (0 = top,
    1 = bottom), growing with the distance from the band and, past the band, with the depth difference to what is
    in the band (things at the focus depth stay sharper there, nearer and farther things blur sooner)."""
    h, w = shape
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    off = np.maximum(np.abs(ys - focus_y) - 0.07, 0)              # distance past the band's edge
    v = np.broadcast_to(np.clip(off / 0.38, 0, 1)[:, None], (h, w))
    if depth is not None:
        row = int(np.clip(focus_y, 0, 1) * (h - 1))
        reach = max(1, h // 25)
        # focus on the nearer content in the band (a subject in front of a wall), not on the wall behind it
        fd = float(np.quantile(depth[max(0, row - reach): row + reach + 1], 0.7))
        spread = max(0.06, float(np.quantile(depth, 0.95) - np.quantile(depth, 0.05)) * 0.45)
        # the depth term only starts past the band (fully 0.1 beyond it): the band itself always stays sharp,
        # even on a subject that fills the frame and spans many depths
        gate = np.clip(off / 0.1, 0, 1)[:, None]
        v = np.maximum(v, np.clip(np.abs(depth - fd) / spread, 0, 1) * gate)
    return np.ascontiguousarray(v, dtype=np.float32) ** 1.3


def tilt_shift(orig: Image.Image, depth: np.ndarray | None, strength: float = 0.6, focus_y: float = 0.6
               ) -> Image.Image:
    """Tilt-shift miniature: sharp band at focus_y (0 = top, 1 = bottom), lens blur growing away from it (and
    with depth), punchier colour. strength 0..1 (blur and colour). Without a depth map: band only."""
    k = float(np.clip(strength, 0, 1))
    ws = _work_size(orig.size)
    lin = cp.to_linear(np.asarray(orig.convert("RGB").resize(ws, Image.LANCZOS), dtype=np.float32))
    dep = None if depth is None else _resize_f(depth, ws)
    max_r = max(ws) * 0.02 * (0.2 + 1.4 * k)
    R = tilt_blur_map((ws[1], ws[0]), float(np.clip(focus_y, 0, 1)), dep) * max_r
    out = _lens_blur(lin, R, max_r, 0.3)
    size = orig.size
    o = np.asarray(orig.convert("RGB"), dtype=np.float32)
    bl = cp.to_srgb(np.clip(_resize_f(out, size), 0, None))
    s = np.clip(_resize_f(np.clip(1 - R / 1.5, 0, 1), size, Image.BILINEAR), 0, 1)[..., None]
    img = o * s + bl * (1 - s)
    # miniature look: richer colour and a little more contrast (toy-like, brightly lit)
    sat, con = 1 + 0.45 * k, 1 + 0.18 * k
    y = (img * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1, keepdims=True)
    img = 127.5 + (y + (img - y) * sat - 127.5) * con
    return Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8), mode="RGB")
