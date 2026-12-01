"""GlowJob - modern ttk front-end (Sun Valley theme) for edit_photo.py.

Hexagon NPU: IC-Light UNet + VAE  ·  Adreno GPU: Real-ESRGAN  ·  Oryon CPU: BiRefNet cut-out
"""
import ctypes
import os
import queue
import random
import sys
import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageOps

import licences
import onboarding

from glowpaths import APP_DIR as BASE_DIR, DEFAULT_INPUT, DEFAULT_OUTPUT, TOOLS_DIR   # noqa: E402
# the GlowJob ttk theme: theme/ is the glowjob-theme repo (git submodule); the installed app bundles the package
sys.path.insert(0, str(BASE_DIR / "theme" / "tk"))
import glowjob_ttk  # noqa: E402
from glowjob_ttk import rounding as round_theme  # noqa: E402
MODELS_DIR = TOOLS_DIR / "realesrgan" / "models"   # Real-ESRGAN ncnn models (shipped with the app)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

DEFAULT_PROMPT = "soft warm bedroom lighting, moody cinematic photography, detailed background"
DEFAULT_NEG = "lowres, bad anatomy, plastic skin, oversaturated, blurry, watermark"
# (name, prompt, light colour, shadow colour, one-line description)
LOOKS = [
    ("Warm bedroom", DEFAULT_PROMPT, "#ffb15e", "#4a2e22", "Cozy warm lamp light, moody shadows"),
    ("Golden hour", "golden hour sunlight, outdoor park, warm backlight, bokeh, natural skin",
     "#ffd36e", "#c2552b", "Low warm sun, glowing rim light"),
    ("Studio", "professional studio portrait, softbox lighting, clean grey backdrop, sharp focus",
     "#f4f4f4", "#6d6d6d", "Clean, even, neutral studio light"),
    ("Neon night", "neon city street at night, cyberpunk pink and blue lights, cinematic, wet asphalt",
     "#ff4fb0", "#2457ff", "Pink and blue city neon at night"),
    ("Window light", "soft natural window light, bright minimal interior, airy, natural skin tones",
     "#eef6ff", "#9db6d4", "Bright, soft, airy daylight"),
    ("Beach sunset", "beach at sunset, orange sky, ocean in background, warm rim light",
     "#ff9752", "#6c3a86", "Orange sky, warm backlight"),
    ("Candlelight", "warm candlelight, dark cozy room, soft flickering orange light, intimate mood",
     "#ffae42", "#2a1608", "Warm candles, dark intimate mood"),
    ("Moonlight", "cool blue moonlight, night scene, soft silver light, deep shadows",
     "#b8cfff", "#0d1730", "Cool silver-blue night light"),
    ("Overcast", "soft overcast daylight, diffuse light, no harsh shadows, muted outdoor colours",
     "#dfe3e8", "#7d8590", "Soft, shadowless cloudy daylight"),
    ("Fireplace", "cozy fireplace glow, warm orange firelight, dark living room",
     "#ff7a2e", "#2b0f05", "Warm orange firelight"),
    ("Spotlight", "dramatic single spotlight, dark background, high contrast stage lighting",
     "#ffffff", "#050505", "One hard spotlight, high contrast"),
    ("Blue hour", "blue hour twilight, cool blue ambient light, warm city lights glowing in the distance",
     "#7aa6ff", "#1b2547", "Cool twilight with a warm city glow"),
    ("Club lights", "nightclub lighting, purple and magenta lights, light haze, colourful stage lights",
     "#c03cff", "#ff2e7a", "Purple and magenta party lights"),
    ("Rim light", "strong backlight, bright rim light outlining the subject, dark background, cinematic",
     "#fff3d6", "#121212", "Bright outline from behind, dark front"),
]
PRESETS = {name: prompt for name, prompt, *_ in LOOKS}
LIGHT_PHRASES = {
    "Warm bedroom": "soft warm lamp light, moody cinematic lighting",
    "Golden hour": "golden hour sunlight, warm backlight, glowing rim light",
    "Studio": "professional softbox studio lighting, even neutral light",
    "Neon night": "pink and blue neon lighting, cinematic night light",
    "Window light": "soft natural window daylight, bright and airy",
    "Beach sunset": "warm orange sunset light, golden rim light",
    "Candlelight": "warm flickering candlelight, soft orange glow, deep shadows",
    "Moonlight": "cool blue moonlight, soft silver light",
    "Overcast": "soft overcast daylight, diffuse shadowless light",
    "Fireplace": "warm orange firelight glow",
    "Spotlight": "single dramatic spotlight, high contrast",
    "Blue hour": "cool blue twilight light with warm accents",
    "Club lights": "purple and magenta club lights, colourful light haze",
    "Rim light": "strong backlight, bright rim light outlining the subject",
}
# Scene ideas: places only - no light, weather or time-of-day words (the look tile owns the lighting).
# background places (the look owns the light), as tiles - the same set as the Android app. "" = Auto.
SCENE_TILES = [("", "Auto", "#6b4d8f", "#2a1248"), ("rooftop terrace", "Rooftop", "#ffb36b", "#3b2a5c"),
               ("city street", "City street", "#7a8cff", "#2b2340"), ("sandy beach", "Beach", "#ffd98a", "#3aa6c9"),
               ("forest clearing", "Forest", "#7fd38a", "#1f4a2a"), ("mountain lake", "Mountain lake", "#9fd4ff", "#2f5a73"),
               ("park", "Park", "#b8e07a", "#3d6b35"), ("garden", "Garden", "#ff9ec4", "#3d6b35"),
               ("modern living room", "Living room", "#e8c9a8", "#5a4636"), ("bedroom", "Bedroom", "#ffb15e", "#4a2e22"),
               ("hotel room", "Hotel room", "#d9b38c", "#3b2a22"), ("cafe interior", "Café", "#c98b5a", "#3b2418"),
               ("industrial loft", "Loft", "#b0a49a", "#3a3330"), ("office", "Office", "#c9d3e0", "#3a4250"),
               ("gym", "Gym", "#ff6b6b", "#2b2b33"), ("plain grey studio backdrop", "Studio grey", "#c8c8c8", "#555555")]
LIGHT_MODES = ("relight", "relight_bg")  # modes where the look tile + light direction apply
BG_MODES = ("new_bg", "relight_bg")

# (mode key, label, description)
MODE_DEFS = [
    ("relight", "Relight", "Virtual 3-D light on your photo; colours and background stay"),
    ("new_bg", "New background", "Original subject pasted onto a generated scene"),
    ("relight_bg", "Relight + new background", "Generated scene, subject relit to match it"),
    ("remove_bg", "Remove background", "Transparent PNG cut-out"),
    ("remove_bg_up", "Remove background + upscale", "Transparent PNG, upscaled on the GPU"),
    ("enhance", "Upscale only", "Real-ESRGAN on the GPU"),
    ("erase", "Object eraser", "Paint over what should go; the AI fills the gap (NPU, GPU or CPU)"),
    ("portrait", "Portrait", "Lens blur that grows with distance, round bokeh, subject sharp"),
    ("motion", "Motion blur", "Panning streaks or a zoom burst behind a sharp subject"),
    ("colourpop", "Colour pop", "Subject stays in colour, the background turns black-and-white"),
    ("tiltshift", "Tilt-shift", "Miniature look: sharp band, blur above and below that follows depth"),
    ("denoise", "Denoise", "Removes camera noise (NAFNet on the NPU, NVIDIA GPU or CPU)"),
    ("lowlight", "Low-light fix", "Brightens a dark photo, then removes the noise that brings out"),
]
MODE_LABEL = {k: label for k, label, _ in MODE_DEFS}
# the mode cards' title and short line, as on the phone
MODE_CARD = {"relight": ("Relight", "New light, same photo"), "new_bg": ("New background", "AI scene, subject as shot"),
             "relight_bg": ("Relight + background", "AI scene, subject relit"),
             "remove_bg": ("Cut-out", "Transparent PNG"), "remove_bg_up": ("Cut-out + upscale", "Transparent, 2-4× bigger"),
             "enhance": ("Upscale", "2-4× bigger, sharper"),
             "portrait": ("Portrait", "Blurred background"), "motion": ("Motion blur", "Pan or zoom burst"),
             "colourpop": ("Colour pop", "Subject in colour"),
             "tiltshift": ("Tilt-shift", "Miniature-world look"),
             "denoise": ("Denoise", "Clean, grain-free photo"), "lowlight": ("Low-light fix", "Brighter, still clean"),
             "erase": ("Eraser", "Paint over, AI fills in")}
DEFAULT_MODE = "enhance"   # nothing to load (Real-ESRGAN is a small GPU program): ready right after start
GEN_MODES = ("relight", "new_bg", "relight_bg")
UPSCALE_MODES = ("new_bg", "relight_bg", "enhance", "remove_bg_up")
EFFECT_MODES = ("portrait", "motion", "colourpop", "tiltshift")   # camera effects: instant, live preview

# Share of one image's time (%) that each pipeline stage covers, per mode (drives the "Image" bar).
_GEN = {"Reading image": (0, 2), "Loading cut-out model": (2, 5), "Cutting out subject": (5, 12),
        "Loading IC-Light (Stable Diffusion)": (12, 20), "Preparing diffusion": (20, 23)}
STAGE_RANGES = {
    "relight": {"Reading image": (0, 5), "Loading cut-out model": (5, 12), "Cutting out subject": (12, 55),
                "Estimating depth": (55, 70), "Lighting": (70, 95), "Saving": (95, 100)},
    "new_bg": {**_GEN, "Diffusion": (23, 60), "Decoding image (VAE)": (60, 63), "Upscaling on GPU": (63, 95),
               "Compositing": (95, 98), "Saving": (98, 100)},
    "relight_bg": {**_GEN, "Diffusion": (23, 60), "Decoding image (VAE)": (60, 63), "Upscaling on GPU": (63, 95),
                   "Compositing": (95, 98), "Saving": (98, 100)},
    "remove_bg": {"Reading image": (0, 5), "Loading cut-out model": (5, 30), "Cutting out subject": (30, 95),
                  "Saving": (95, 100)},
    "remove_bg_up": {"Reading image": (0, 3), "Loading cut-out model": (3, 10), "Cutting out subject": (10, 35),
                     "Upscaling on GPU": (35, 85), "Scaling mask": (85, 90), "Saving": (90, 100)},
    "enhance": {"Reading image": (0, 5), "Upscaling on GPU": (5, 95), "Saving": (95, 100)},
    "erase": {"Reading image": (0, 5), "Loading eraser model": (5, 20), "Erasing": (20, 95), "Saving": (95, 100)},
    "portrait": {"Reading image": (0, 5), "Loading cut-out model": (5, 12), "Cutting out subject": (12, 50),
                 "Estimating depth": (50, 60), "Lens blur": (60, 95), "Saving": (95, 100)},
    "motion": {"Reading image": (0, 5), "Loading cut-out model": (5, 12), "Cutting out subject": (12, 55),
               "Motion blur": (55, 95), "Saving": (95, 100)},
    "colourpop": {"Reading image": (0, 5), "Loading cut-out model": (5, 15), "Cutting out subject": (15, 80),
                  "Colour pop": (80, 95), "Saving": (95, 100)},
    "tiltshift": {"Reading image": (0, 5), "Loading depth model": (5, 15), "Estimating depth": (15, 30),
                  "Tilt-shift blur": (30, 95), "Saving": (95, 100)},
    "denoise": {"Reading image": (0, 5), "Loading restore model": (5, 10), "Denoising": (10, 95), "Saving": (95, 100)},
    "lowlight": {"Reading image": (0, 5), "Loading restore model": (5, 10), "Brightening": (10, 20),
                 "Denoising": (20, 95), "Saving": (95, 100)},
    "preview": {**_GEN, "Estimating depth": (15, 25), "Preview": (25, 100)},
}

# GlowJob palette (same as the phone app)
_C = glowjob_ttk.COLORS   # the theme's palette
COL_MUTED, COL_OK, COL_BUSY, COL_ACCENT = _C["muted"], _C["ok"], _C["gold"], _C["pinkSoft"]
COL_PINK, COL_GOLD, COL_VIOLET = _C["pink"], _C["gold"], _C["purple"]   # the logo's neon sweep
COL_CAPTION = 0x00240412   # title bar colour, 0x00BBGGRR
BG, PANEL = glowjob_ttk.BG, "#180c27"   # window background (the ttk theme's), preview panels


# --------------------------------------------------------------------------- helpers
def fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 60}:{sec % 60:02d}"


def available_upscale_models() -> list[str]:
    names = sorted({p.stem for p in MODELS_DIR.glob("*.param")}) if MODELS_DIR.exists() else []
    return names or ["realesrgan-x4plus"]


def output_path_for(src: Path, out_dir: Path, mode: str) -> Path:
    suffix = {"relight": "_relit", "new_bg": "_newbg", "relight_bg": "_relit_newbg", "remove_bg": "_cutout",
              "remove_bg_up": "_cutout_up", "enhance": "_enhanced", "portrait": "_portrait", "motion": "_motion",
              "colourpop": "_colourpop", "tiltshift": "_tiltshift",
              "denoise": "_denoised", "lowlight": "_brightened", "erase": "_erased"}[mode]
    keeps_alpha = mode in ("relight", "enhance", "denoise", "lowlight") and src.suffix.lower() == ".png"  # transparent inputs stay PNG
    ext = ".png" if mode in ("remove_bg", "remove_bg_up") or keeps_alpha else ".jpg"
    return out_dir / f"{src.stem}{suffix}{ext}"


def image_size_of(path) -> tuple[int, int]:
    """Upright (w, h) without decoding pixels; falls back to 3:4 portrait."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):
                w, h = h, w
            return w, h
    except Exception:
        return 3072, 4096


_thumb_cache: dict[str, Image.Image] = {}


def load_thumb(path: str, max_side: int = 1400) -> Image.Image:
    """EXIF-rotated, RGB(A) image downscaled for previews (cached per path+mtime)."""
    key = f"{path}|{os.path.getmtime(path)}"
    if key not in _thumb_cache:
        with Image.open(path) as im:
            im.draft("RGB", (max_side, max_side))  # fast JPEG downscale while decoding
            img = ImageOps.exif_transpose(im)
            img = img.convert("RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB")
            img.thumbnail((max_side, max_side), Image.LANCZOS)
        if len(_thumb_cache) > 60:
            _thumb_cache.clear()
        _thumb_cache[key] = img
    return _thumb_cache[key]


def fit_for_display(img: Image.Image, box: tuple[int, int]) -> Image.Image:
    w, h = max(50, box[0]), max(50, box[1])
    im = img.copy()
    im.thumbnail((w, h), Image.LANCZOS)
    if im.mode == "RGBA":  # checkerboard behind transparency
        board = Image.new("RGBA", im.size, (58, 58, 58, 255))
        t = 12
        for y in range(0, im.size[1], t * 2):
            for x in range(0, im.size[0], t * 2):
                board.paste((80, 80, 80, 255), (x, y, x + t, y + t))
                board.paste((80, 80, 80, 255), (x + t, y + t, x + 2 * t, y + 2 * t))
        im = Image.alpha_composite(board, im).convert("RGB")
    return im


class QueueWriter:
    """print() from worker threads -> GUI log."""

    def __init__(self, q):
        self.q = q

    def write(self, text):
        if text:
            self.q.put(("log", text))

    def flush(self):
        pass


def enable_dpi_awareness():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def fix_theme_fonts():
    """Sun Valley defines its fonts in pixels, which ignore Windows display scaling; convert them to points."""
    import tkinter.font as tkfont
    for name in tkfont.names():
        f = tkfont.nametofont(name)
        size = f.cget("size")
        if size < 0:
            f.configure(size=max(7, round(-size * 0.75)))


def dark_title_bar(root):
    try:
        root.update()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        val = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
        cap = ctypes.c_int(COL_CAPTION)   # Windows 11: GlowJob purple title bar
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(cap), ctypes.sizeof(cap))
    except Exception:
        pass


def fix_scale(sc: ttk.Scale):
    """Click-to-position sliders. ttk's default moves the value by 1 *unit* per click on the track (with
    auto-repeat), which on a 0..1 slider means jumping to an end. Here a click puts the thumb where you
    clicked, dragging follows the mouse, and the mouse wheel makes fine steps."""
    lo, hi = float(sc.cget("from")), float(sc.cget("to"))
    step = 1.0 if hi - lo >= 10 else 0.01

    def to_value(x, y):
        v = float(sc.tk.call(sc, "get", x, y))
        v = round(v / step) * step
        return min(max(v, min(lo, hi)), max(lo, hi))

    def press(e):
        if str(sc.cget("state")) == "disabled" or sc.instate(["disabled"]):
            return "break"
        sc.focus_set()
        sc.set(to_value(e.x, e.y))
        return "break"

    def drag(e):
        if not sc.instate(["disabled"]):
            sc.set(to_value(e.x, e.y))
        return "break"

    def wheel(e):
        if not sc.instate(["disabled"]):
            k = 5 if hi - lo < 10 else 1  # 0.05 on 0..1 sliders, 1 on whole-number sliders
            v = float(sc.get()) + (step * k if e.delta > 0 else -step * k)
            sc.set(min(max(round(v / step) * step, min(lo, hi)), max(lo, hi)))
        return "break"

    sc.bind("<ButtonPress-1>", press)
    sc.bind("<B1-Motion>", drag)
    sc.bind("<ButtonRelease-1>", lambda e: "break")
    bind_wheel(sc, wheel)


def fix_all_scales(widget):
    for child in widget.winfo_children():
        if isinstance(child, ttk.Scale):
            fix_scale(child)
        fix_all_scales(child)


# Symbols in labels: Windows' fonts have them all (emoji included). Tk 8.6 on Linux can crash (segfault in its text
# layout) on emoji and on symbols the font lacks, so plain characters that every Linux font has are used there.
_ALL_SYMBOLS = sys.platform in ("win32", "darwin")


def sym(full: str, plain: str = "") -> str:
    return full if _ALL_SYMBOLS else plain


def to_photo(img: Image.Image) -> tk.PhotoImage:
    """A PIL image as a Tk photo, handed over as PPM data. Not PIL's ImageTk: in the packaged Linux app its Tk bridge
    can attach to a second copy of the Tk library and crash (segfault) the first time an image is drawn."""
    img = img.convert("RGB")
    return tk.PhotoImage(data=f"P6 {img.width} {img.height} 255 ".encode() + img.tobytes(), format="PPM")


def open_path(path):
    """Opens a file or folder with the system's default app."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        import subprocess
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# Windows: "Open in Affinity" (Affinity has no Linux version); elsewhere the photo opens in the default app
OPEN_EXTERNAL = "Open in Affinity" if sys.platform == "win32" else "Open in app"


def open_in_affinity(path) -> bool:
    """Opens a file in Affinity (registered as Affinity.exe); falls back to the default app."""
    if sys.platform == "win32":
        try:
            r = ctypes.windll.shell32.ShellExecuteW(None, "open", "Affinity.exe", f'"{path}"', None, 1)
            if r > 32:
                return True
        except Exception:
            pass
    open_path(path)
    return False


def bind_wheel(widget, handler, everywhere: bool = False):
    """Mouse wheel on every platform: Windows/macOS send <MouseWheel> with a delta, X11 (Linux) sends buttons 4
    and 5 - those get delta +-120 here, so handlers only look at e.delta."""
    def x11(e, d):
        e.delta = d
        return handler(e)
    bind = widget.bind_all if everywhere else widget.bind
    bind("<MouseWheel>", handler)
    if sys.platform.startswith("linux"):
        bind("<Button-4>", lambda e: x11(e, 120))
        bind("<Button-5>", lambda e: x11(e, -120))


def unbind_wheel(widget):
    for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        widget.unbind_all(seq)


# --------------------------------------------------------------------------- background jobs
def process_job(q, files: list[Path], out_dir: Path, params: dict, stop_flag: threading.Event):
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = QueueWriter(q)
    try:
        q.put(("stage", ("Loading AI libraries", None, None, "ONNX Runtime")))
        import edit_photo

        edit_photo.set_progress_callback(lambda *a: q.put(("stage", a)))
        edit_photo.clear_cancel()
        if stop_flag.is_set():  # cancelled while the libraries were loading
            edit_photo.request_cancel()
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(files, 1):
            if stop_flag.is_set():
                print("\n[CANCELLED] Remaining images skipped.\n")
                break
            q.put(("imgstart", (i, len(files), src.name)))
            print(f"\n=== [{i}/{len(files)}] {src.name} ===\n")
            t0 = time.time()
            try:
                saved = edit_photo.process_image(src, output_path_for(src, out_dir, params["mode"]), **params)
                print(f"Took {time.time() - t0:.1f}s\n")
                q.put(("result", saved))
            except edit_photo.Cancelled:
                print(f"\n[CANCELLED] {src.name} stopped after {time.time() - t0:.1f}s; nothing saved.\n")
                q.put(("cancelled", src.name))
                break
            except Exception:
                print(traceback.format_exc())
    except Exception:
        print(traceback.format_exc())
    finally:
        sys.stdout, sys.stderr = old
        q.put(("finished", None))


def preview_job(q, path: Path, params: dict, seeds: list[int]):
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = QueueWriter(q)
    try:
        q.put(("stage", ("Loading AI libraries", None, None, "ONNX Runtime")))
        import edit_photo

        edit_photo.set_progress_callback(lambda *a: q.put(("stage", a)))
        edit_photo.clear_cancel()
        t = time.time()
        p = dict(params, steps=10)
        imgs = edit_photo.render_previews(path, seeds=seeds, **{k: v for k, v in p.items() if k != "seed"})
        print(f"[Preview] {len(imgs)} preview(s) of {path.name} in {time.time() - t:.0f}s\n")
        q.put(("previews", (seeds, imgs)))
    except Exception as e:
        if type(e).__name__ == "Cancelled":
            print("[Preview] cancelled\n")
        else:
            print(traceback.format_exc())
    finally:
        sys.stdout, sys.stderr = old
        q.put(("preview_done", None))


def load_job(q, mode: str, max_side: int, size, cfg: float):
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = QueueWriter(q)
    try:
        q.put(("stage", ("Loading AI libraries", None, None, "ONNX Runtime")))
        import edit_photo

        edit_photo.set_progress_callback(lambda *a: q.put(("stage", a)))
        edit_photo.clear_cancel()
        t = time.time()
        edit_photo.preload(mode, max_side=max_side, image_size=size, cfg=cfg)
        print(f"[Load] {MODE_LABEL[mode]} ready in {time.time() - t:.0f}s\n")
    except Exception:
        print(traceback.format_exc())
    finally:
        sys.stdout, sys.stderr = old
        q.put(("loaded", mode))


# --------------------------------------------------------------------------- app
class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.q: queue.Queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.running = False
        self.rows: list[tuple[str, str]] = []  # Treeview rows: (kind, path), kind = up | dir | img
        self.last_results: list[str] = []
        self.prog = {"mode": DEFAULT_MODE, "img_t0": 0.0, "batch_t0": 0.0, "img_i": 0, "img_n": 0,
                     "img_frac": 0.0, "done_times": [], "indet": False}
        self.loading = None        # mode whose models are loading
        self.pending_load = None   # mode picked meanwhile: loaded next
        self.preview_src = {"in": None, "out": None}  # PIL images currently shown
        self._photo = {}  # keep the Tk photos alive
        self._gen_on = True
        self._ph_active = {}   # entries currently showing their grey hint text
        self._light_on = True
        self.live = False
        self.s = max(1.0, root.winfo_fpixels("1i") / 96)  # display scale (2.0 at 200 %)
        fix_theme_fonts()

        self._build_styles()
        self._build_ui()
        fix_all_scales(self.root)
        self.load_folder(self.folder_var.get())
        self.on_mode()
        root.bind("<Left>", lambda e: None if self._typing(e) else self.nav("prev"))
        root.bind("<Right>", lambda e: None if self._typing(e) else self.nav("next"))
        root.after(50, self.poll)
        root.after(500, self.tick)

    # ------------------------------------------------------------------ ui
    def _build_styles(self):
        st = ttk.Style()
        # named fonts, kept alive here: ttk styles given plain font descriptions crash Tk on Linux (segfault in
        # Tk_ComputeTextLayout) - ttk doesn't hold on to fonts it didn't create
        import tkinter.font as tkfont
        text, display = "Segoe UI Variable Text", "Segoe UI Variable Display"
        self.fonts = {name: tkfont.Font(self.root, name=f"glowjob_{name}", family=fam, size=size, weight=w,
                                        underline=u, exists=False)
                      for name, fam, size, w, u in (("body", text, 10, "normal", 0), ("title", display, 15, "bold", 0),
                                                     ("section", text, 10, "bold", 0), ("small", text, 9, "normal", 0),
                                                     ("link", text, 9, "normal", 1))}
        st.configure(".", font="glowjob_body")
        st.configure("Title.TLabel", font="glowjob_title")
        st.configure("Section.TLabel", font="glowjob_section")
        st.configure("Muted.TLabel", foreground=COL_MUTED, font="glowjob_small")
        st.configure("Chip.TLabel", font="glowjob_small", padding=(8, 2))
        st.configure("Link.TLabel", foreground=COL_ACCENT, font="glowjob_link")
        st.configure("Treeview", rowheight=int(22 * self.s))

    @staticmethod
    def _typing(e) -> bool:
        return isinstance(e.widget, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox))

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=(14, 10, 14, 12))
        outer.pack(fill="both", expand=True)

        head = ttk.Frame(outer)
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="Glow", style="Title.TLabel", foreground="#ffd15c").pack(side="left")   # wordmark
        ttk.Label(head, text="Job", style="Title.TLabel", foreground="#ff5ec4").pack(side="left")
        lic = ttk.Label(head, text="Licences", style="Link.TLabel", cursor="hand2")
        lic.pack(side="right", padx=(12, 0))
        lic.bind("<Button-1>", lambda e: licences.show_licences(self.root))
        if onboarding.npu_request_applies():
            req = ttk.Label(head, text="Request NPU support", style="Link.TLabel", cursor="hand2")
            req.pack(side="right", padx=(12, 0))
            req.bind("<Button-1>", lambda e: onboarding.open_npu_request())
        for txt in ("CPU · cut-out", "GPU · upscale", "NPU · diffusion + VAE"):
            ttk.Label(head, text=txt, style="Chip.TLabel", foreground=COL_MUTED).pack(side="right", padx=(6, 0))

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)
        body.columnconfigure(2, weight=1)
        body.rowconfigure(0, weight=1)
        self._build_files(body).grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        self._build_settings(body).grid(row=0, column=1, sticky="nsw", padx=(0, 12))
        self._build_view(body).grid(row=0, column=2, sticky="nsew")

    @staticmethod
    def _card(parent, title, padding=(10, 6)):
        return ttk.LabelFrame(parent, text=f" {title} ", padding=padding)

    # ---- files column
    def _build_files(self, parent):
        col = ttk.Frame(parent, width=int(300 * self.s))
        col.grid_propagate(False)
        col.columnconfigure(0, weight=1)
        col.rowconfigure(2, weight=1)

        # modes: cards as on the phone; picking one loads its models
        modes = ttk.Frame(col)
        modes.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.mode_var = tk.StringVar(value=DEFAULT_MODE)
        self.mode_tiles = {}
        gap = int(6 * self.s)
        mw, mh = (int(300 * self.s) - gap) // 2, int(64 * self.s)
        for i, (k, _label, desc) in enumerate(MODE_DEFS):
            title, sub = MODE_CARD[k]
            t = ModeTile(modes, k, title, sub, mw, mh, command=self.pick_mode, scale=self.s)
            t.grid(row=i // 2, column=i % 2, padx=(0, gap if i % 2 == 0 else 0), pady=(0, gap))
            Tooltip(t, desc)
            self.mode_tiles[k] = t
        self.mode_tiles[DEFAULT_MODE].set_selected(True)

        top = ttk.Frame(col)
        top.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        top.columnconfigure(1, weight=1)
        ttk.Button(top, text="↑", width=3, command=self.go_up).grid(row=0, column=0, padx=(0, 6))
        self.folder_var = tk.StringVar(value=str(DEFAULT_INPUT))
        ent = ttk.Entry(top, textvariable=self.folder_var)
        ent.grid(row=0, column=1, sticky="ew")
        ent.bind("<Return>", lambda e: self.load_folder(self.folder_var.get()))
        ttk.Button(top, text="…", width=3, command=self.pick_folder).grid(row=0, column=2, padx=(6, 0))

        tf = ttk.Frame(col)
        tf.grid(row=2, column=0, sticky="nsew")
        tf.columnconfigure(0, weight=1)
        tf.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(tf, show="tree", selectmode="extended")
        self.tree.column("#0", width=int(270 * self.s))
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.on_select())
        self.tree.bind("<Double-1>", lambda e: self.open_row())
        self.tree.bind("<Return>", lambda e: self.open_row())

        nav = ttk.Frame(col)
        nav.grid(row=3, column=0, sticky="ew", pady=(8, 2))
        for label, cmd in ((sym("⏮", "«"), "first"), ("◀", "prev"), ("▶", "next"), (sym("⏭", "»"), "last")):
            ttk.Button(nav, text=label, width=3, command=lambda c=cmd: self.nav(c)).pack(side="left", padx=(0, 4))
        ttk.Button(nav, text="+ Files", command=self.add_files).pack(side="right")
        ttk.Button(nav, text="All", command=self.select_all).pack(side="right", padx=(0, 4))
        self.count_lbl = ttk.Label(col, text="", style="Muted.TLabel")
        self.count_lbl.grid(row=4, column=0, sticky="w", pady=(2, 10))

        out = ttk.Frame(col)
        out.grid(row=5, column=0, sticky="ew")
        out.columnconfigure(0, weight=1)
        ttk.Label(out, text="Output folder", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.out_var = tk.StringVar(value=str(DEFAULT_OUTPUT))
        ttk.Entry(out, textvariable=self.out_var).grid(row=1, column=0, sticky="ew")
        ttk.Button(out, text="…", width=3, command=self.pick_out).grid(row=1, column=1, padx=(6, 0))
        ttk.Button(out, text="Open", command=self.open_out).grid(row=1, column=2, padx=(6, 0))
        return col

    # ---- settings column
    def _build_settings(self, parent):
        outer = ttk.Frame(parent, width=int(400 * self.s))
        outer.grid_propagate(False)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)
        col = self._scroll_area(outer)   # the cards scroll when the screen is too short; Process stays below
        col.columnconfigure(0, weight=1)

        self._build_effect_card(col)

        lc = self._card(col, "Look & light")
        lc.grid(row=1, column=0, sticky="ew")
        lc.columnconfigure(1, weight=1)
        self.gen_widgets = []
        self.preset_var = tk.StringVar(value="Warm bedroom")
        self.prompt_var = tk.StringVar(value=DEFAULT_PROMPT)
        self.neg_var = tk.StringVar(value=DEFAULT_NEG)
        self.light_var = tk.StringVar(value="left")
        self.size_var = tk.StringVar(value="768")
        self.steps_var = tk.DoubleVar(value=16)
        self.cfg_var = tk.DoubleVar(value=2.5)
        self.lstr_var = tk.DoubleVar(value=0.8)
        self.seed_var = tk.StringVar(value="42")

        tiles = ttk.Frame(lc)
        tiles.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.tiles = {}
        tw, th = int(70 * self.s), int(38 * self.s)
        for i, (name, prompt, c1, c2, desc) in enumerate(LOOKS + [("Custom", None, "#2f1e44", "#1d0f2e",
                                                                     "Write your own scene / light description")]):
            t = LookTile(tiles, name, c1, c2, tw, th, command=self.pick_look, scale=self.s)
            t.grid(row=i // 5, column=i % 5, padx=(0, int(4 * self.s)), pady=(0, int(4 * self.s)))
            Tooltip(t, desc + ("" if prompt is None else f"\n\nPrompt: {prompt}"))
            self.tiles[name] = t
        self.tiles["Warm bedroom"].set_selected(True)
        self.look_desc = ttk.Label(lc, text=LOOKS[0][4], style="Muted.TLabel")
        self.look_desc.grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 6))

        self.compass = LightPicker(lc, self.light_var, size=int(104 * self.s), command=self.on_light)
        self.compass.grid(row=2, column=0, rowspan=4, sticky="nw", padx=(0, 10))
        Tooltip(self.compass, "Click a side or corner for where the light comes from (centre = soft, all-round light)")

        right = ttk.Frame(lc)
        right.grid(row=2, column=1, sticky="new")
        right.columnconfigure(1, weight=1)
        self.light_lbl = ttk.Label(right, text="Light from the left", style="Section.TLabel")
        self.light_lbl.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(right, text="Effect").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.lstr_scale = ttk.Scale(right, from_=0.0, to=1.0, variable=self.lstr_var, orient="horizontal")
        self.lstr_scale.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=(6, 0))
        self.effect_lbl = ttk.Label(right, text="", style="Muted.TLabel")
        self.effect_lbl.grid(row=2, column=1, columnspan=2, sticky="w", padx=(6, 0))
        self.lstr_var.trace_add("write", lambda *_: self._effect_text())
        self._effect_text()
        Tooltip(self.lstr_scale, "How strongly the new light reshapes your photo. Colours are always kept.")

        ttk.Label(right, text="Variation").grid(row=3, column=0, sticky="w", pady=(6, 0))
        se = ttk.Entry(right, textvariable=self.seed_var, width=9)
        se.grid(row=3, column=1, sticky="w", padx=(6, 0), pady=(6, 0))
        rnd = ttk.Button(right, text=sym("🎲", "↻"), width=3, command=self.random_seed)
        rnd.grid(row=3, column=2, sticky="w", padx=(4, 0), pady=(6, 0))
        Tooltip(se, "Each number gives a different take on the same look. Same number = same result.")
        Tooltip(rnd, "Try a random variation")

        ttk.Label(right, text="Detail").grid(row=4, column=0, sticky="w", pady=(6, 0))
        scb = ttk.Combobox(right, textvariable=self.size_var, values=["512", "768", "640", "896", "1024"],
                           state="readonly", width=6)
        scb.grid(row=4, column=1, sticky="w", padx=(6, 0), pady=(6, 0))
        self.soft_var = tk.DoubleVar(value=0.5)
        ttk.Label(right, text="Softness").grid(row=5, column=0, sticky="w", pady=(6, 0))
        self.soft_scale = ttk.Scale(right, from_=0.0, to=1.0, variable=self.soft_var, orient="horizontal")
        self.soft_scale.grid(row=5, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=(6, 0))
        Tooltip(self.soft_scale, "Hard, defined shadows (left) ↔ soft light that wraps around the body (right)")
        self.soft_var.trace_add("write", lambda *_: self._schedule_live())
        self.lstr_var.trace_add("write", lambda *_: self._schedule_live())
        scb.bind("<<ComboboxSelected>>", lambda e: (self.refresh_status(), self.ensure_loaded(self.mode_var.get())))
        Tooltip(scb, "Working size of the AI. 512 = faster, 768 = more detail. Both run on the NPU; "
                     "other sizes fall back to the CPU.")

        pb = ttk.Frame(lc)
        pb.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        pb.columnconfigure((0, 1), weight=1, uniform="pb")
        self.preview_btn = ttk.Button(pb, text=sym("👁  ") + "Preview", command=lambda: self.preview(1))
        self.preview_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.var_btn = ttk.Button(pb, text=sym("🎲  ") + "4 variations", command=lambda: self.preview(4))
        self.var_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        Tooltip(self.preview_btn, "Quick real preview of the selected photo with these settings (~10-20 s)")
        Tooltip(self.var_btn, "Four takes side by side - click the one you like, then Process for full quality")
        adv = ttk.Button(lc, text="Advanced…", command=self.open_advanced)
        adv.grid(row=7, column=0, columnspan=2, sticky="w", pady=(6, 0))
        sl = ttk.Frame(lc)
        sl.grid(row=7, column=0, columnspan=2, sticky="e", pady=(6, 0))
        self.subject_light_var = tk.StringVar(value="virtual")
        ttk.Label(sl, text="Subject light").pack(side="left", padx=(0, 6))
        self.sl_virtual = ttk.Radiobutton(sl, text="Virtual 3-D", value="virtual", variable=self.subject_light_var,
                                          command=self._on_subject_light)
        self.sl_virtual.pack(side="left")
        self.sl_ai = ttk.Radiobutton(sl, text="IC-Light", value="iclight", variable=self.subject_light_var,
                                     command=self._on_subject_light)
        self.sl_ai.pack(side="left", padx=(6, 0))
        Tooltip(self.sl_virtual, "Relight + new background: light your subject with the predictable 3-D virtual "
                                 "light (direction, look colour, Effect, Softness). IC-Light only paints the scene.")
        Tooltip(self.sl_ai, "Relight + new background: use IC-Light's own AI light on your subject "
                            "(brightness only, colours kept). Less predictable.")
        Tooltip(adv, "Prompt text, negative prompt, quality steps and prompt strength")
        self.gen_widgets += [se, rnd, scb, adv, self.preview_btn, self.var_btn]
        self.seed_entry, self.rnd_btn, self.scb, self.adv_btn = se, rnd, scb, adv

        bc = self._card(col, "Background scene · new-background modes")
        bc.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        bc.columnconfigure(0, weight=1)
        self.bg_var = tk.StringVar(value="")
        # place tiles (like the look tiles) + your own place; a tile's place is not repeated in the text field
        st = ttk.Frame(bc)
        st.grid(row=0, column=0, sticky="ew")
        self.scene_tiles = {}
        sw, sh = int(68 * self.s), int(30 * self.s)
        for i, (value, label, c1, c2) in enumerate(SCENE_TILES):
            t = LookTile(st, label, c1, c2, sw, sh, command=lambda _n, v=value: self.pick_scene(v), scale=self.s)
            t.grid(row=i // 5, column=i % 5, padx=(0, int(4 * self.s)), pady=(0, int(4 * self.s)))
            Tooltip(t, "Auto: the look's own scene" if not value else f"Background: {value}")
            self.scene_tiles[value] = t
        self.scene_tiles[""].set_selected(True)
        self.own_scene_var = tk.StringVar(value="")
        self.bg_cb = ttk.Entry(bc, textvariable=self.own_scene_var)
        self.bg_cb.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        self._placeholder(self.bg_cb, self.own_scene_var, "Or describe a place…")
        self.own_scene_var.trace_add("write", lambda *_: self._own_scene())
        self.bg_hint = ttk.Label(bc, text="", style="Muted.TLabel", wraplength=int(370 * self.s))
        self.bg_hint.grid(row=3, column=0, sticky="w", pady=(4, 0))
        prow = ttk.Frame(bc)
        prow.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        prow.columnconfigure(1, weight=1)
        self.bg_image_var = tk.StringVar(value="")
        self.pic_btn = ttk.Button(prow, text=sym("🖼  ") + "Use my picture…", command=self.pick_bg_image)
        self.pic_btn.grid(row=0, column=0, sticky="w")
        self.pic_lbl = ttk.Label(prow, text="", style="Muted.TLabel")
        self.pic_lbl.grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.pic_clear = ttk.Button(prow, text="✕", width=3, command=lambda: self.set_bg_image(""))
        self.pic_clear.grid(row=0, column=2, sticky="e")
        Tooltip(self.pic_btn, "Use your own photo as the background instead of generating one")
        Tooltip(self.pic_clear, "Stop using the picture (generate a background again)")
        self.bg_var.trace_add("write", lambda *_: self._bg_text())
        Tooltip(self.bg_cb, "Describe the new background - the place only (pick an idea or type your own).\n"
                            "New background: only this text is used, with neutral light.\n"
                            "Relight + new background: the look tile adds the light; empty = the look's own scene.")

        uc = self._card(col, "Upscale · Real-ESRGAN (GPU)")
        uc.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        uc.columnconfigure(3, weight=1)
        ttk.Label(uc, text="Scale").grid(row=0, column=0, sticky="w")
        self.scale_var = tk.StringVar(value="2×")
        self.scale_btns = []
        for i, s in enumerate(("Off", "2×", "4×")):
            b = ttk.Radiobutton(uc, text=s, value=s, variable=self.scale_var)
            b.grid(row=0, column=1 + i, sticky="w", padx=(8, 0))
            self.scale_btns.append(b)
        ttk.Label(uc, text="Model").grid(row=1, column=0, sticky="w", pady=(4, 0))
        models = available_upscale_models()
        self.upmodel_var = tk.StringVar(value="realesrgan-x4plus" if "realesrgan-x4plus" in models else models[0])
        self.upmodel_cb = ttk.Combobox(uc, textvariable=self.upmodel_var, values=models, state="readonly")
        self.upmodel_cb.grid(row=1, column=1, columnspan=3, sticky="ew", pady=(4, 0))

        act = ttk.Frame(outer)
        act.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        act.columnconfigure(0, weight=1)
        self.run_btn = ttk.Button(act, text="▶  Process selected", style="Accent.TButton", command=self.run)
        self.run_btn.grid(row=0, column=0, sticky="ew", ipady=4)
        self.stop_btn = ttk.Button(act, text="✕  Cancel", command=self.stop, state="disabled")
        Tooltip(self.stop_btn, "Stop the current image right away and skip the rest of the batch")
        self.stop_btn.grid(row=0, column=1, padx=(8, 0), ipady=4)
        return outer

    def _build_effect_card(self, col):
        """Portrait / Motion blur / Colour pop / Tilt-shift settings: shown only while one of those modes is picked
        (row 0, on top)."""
        ec = self._card(col, "Effect")
        ec.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ec.columnconfigure(1, weight=1)
        self.effect_card = ec
        self.fx_strength_var = tk.DoubleVar(value=0.6)
        self.bokeh_var = tk.DoubleVar(value=0.5)
        self.motion_style_var = tk.StringVar(value="pan")
        self.motion_angle_var = tk.DoubleVar(value=0.0)
        self.tilt_focus_var = tk.DoubleVar(value=0.6)

        ttk.Label(ec, text="Strength").grid(row=0, column=0, sticky="w")
        self.fx_strength_scale = ttk.Scale(ec, from_=0.0, to=1.0, variable=self.fx_strength_var, orient="horizontal")
        self.fx_strength_scale.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(6, 0))
        Tooltip(self.fx_strength_scale, "Portrait: how blurred the background gets (like a wider aperture).\n"
                                        "Motion: how long the streaks are.\n"
                                        "Colour pop: how grey the background gets (past the middle it also dims).\n"
                                        "Tilt-shift: how blurred and how toy-like the colours get.")
        self.bokeh_lbl = ttk.Label(ec, text="Bokeh")
        self.bokeh_lbl.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.bokeh_scale = ttk.Scale(ec, from_=0.0, to=1.0, variable=self.bokeh_var, orient="horizontal")
        self.bokeh_scale.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=(6, 0))
        Tooltip(self.bokeh_scale, "How much bright spots (lamps, sun through leaves) glow into round discs")

        self.motion_row = ttk.Frame(ec)
        self.motion_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.motion_row.columnconfigure(4, weight=1)
        ttk.Label(self.motion_row, text="Style").grid(row=0, column=0, sticky="w")
        self.style_pan = ttk.Radiobutton(self.motion_row, text="Pan", value="pan", variable=self.motion_style_var,
                                         command=self._on_effect)
        self.style_pan.grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.style_zoom = ttk.Radiobutton(self.motion_row, text="Zoom burst", value="zoom",
                                          variable=self.motion_style_var, command=self._on_effect)
        self.style_zoom.grid(row=0, column=2, sticky="w", padx=(8, 0))
        Tooltip(self.style_pan, "Panning shot: the background streaks in one direction")
        Tooltip(self.style_zoom, "Zoom burst: streaks fly out from the subject")
        self.angle_lbl = ttk.Label(self.motion_row, text="Direction")
        self.angle_lbl.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.angle_scale = ttk.Scale(self.motion_row, from_=-90.0, to=90.0, variable=self.motion_angle_var,
                                     orient="horizontal")
        self.angle_scale.grid(row=1, column=1, columnspan=4, sticky="ew", padx=(8, 0), pady=(6, 0))
        self.angle_txt = ttk.Label(self.motion_row, text="", style="Muted.TLabel", width=5)
        self.angle_txt.grid(row=1, column=5, sticky="e", padx=(6, 0), pady=(6, 0))
        Tooltip(self.angle_scale, "Direction of the streaks: 0° = horizontal, ±90° = vertical")

        self.tilt_lbl = ttk.Label(ec, text="Focus height")
        self.tilt_lbl.grid(row=4, column=0, sticky="w", pady=(6, 0))
        self.tilt_scale = ttk.Scale(ec, from_=0.0, to=1.0, variable=self.tilt_focus_var, orient="horizontal")
        self.tilt_scale.grid(row=4, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=(6, 0))
        Tooltip(self.tilt_scale, "Where the sharp band sits: left = top of the photo, right = bottom")

        self.fx_preview_btn = ttk.Button(ec, text=sym("👁  ") + "Preview", command=lambda: self.preview(1))
        self.fx_preview_btn.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        Tooltip(self.fx_preview_btn, "Quick preview of the selected photo; moving a slider afterwards updates it live")
        for v in (self.fx_strength_var, self.bokeh_var, self.motion_angle_var, self.tilt_focus_var):
            v.trace_add("write", lambda *_: self._on_effect())
        self._angle_text()
        ec.grid_remove()

    def _angle_text(self):
        self.angle_txt.configure(text=f"{round(self.motion_angle_var.get()):d}°")

    def _on_effect(self):
        self._angle_text()
        self._apply_specifics()
        self._schedule_live()

    def _scroll_area(self, parent) -> ttk.Frame:
        """A frame in parent's row 0 that scrolls vertically (wheel or scrollbar) when it is taller than the
        space it gets; the scrollbar only shows then."""
        cv = tk.Canvas(parent, bg=BG, highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(parent, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        cv.grid(row=0, column=0, sticky="nsew")
        inner = ttk.Frame(cv)
        win = cv.create_window(0, 0, window=inner, anchor="nw")

        def update(_e=None):
            cv.configure(scrollregion=(0, 0, inner.winfo_reqwidth(), inner.winfo_reqheight()))
            if inner.winfo_reqheight() > cv.winfo_height() > 1:
                sb.grid(row=0, column=1, sticky="ns", padx=(4, 0))
            else:
                sb.grid_remove()
                cv.yview_moveto(0)

        def wheel(e):
            if inner.winfo_reqheight() > cv.winfo_height():
                cv.yview_scroll(int(-e.delta / 120), "units")

        inner.bind("<Configure>", update)
        cv.bind("<Configure>", lambda e: (cv.itemconfigure(win, width=e.width), update()))
        # wheel anywhere over the column (its children would otherwise swallow it)
        parent.bind("<Enter>", lambda e: bind_wheel(self.root, wheel, everywhere=True), add="+")
        def leave(e):   # also fires when the pointer moves onto a child: only unbind when really outside
            w = self.root.winfo_containing(e.x_root, e.y_root)
            if w is None or not str(w).startswith(str(parent)):
                unbind_wheel(self.root)
        parent.bind("<Leave>", leave, add="+")
        return inner

    # ---- view column
    def _build_view(self, parent):
        col = ttk.Frame(parent)
        col.columnconfigure(0, weight=1)
        col.rowconfigure(0, weight=1)

        pv = ttk.Frame(col)
        pv.grid(row=0, column=0, sticky="nsew")
        pv.columnconfigure((0, 1), weight=1, uniform="pv")
        pv.rowconfigure(1, weight=1)
        ttk.Label(pv, text="Original", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 4))
        ttk.Label(pv, text="Result", style="Section.TLabel").grid(row=0, column=1, sticky="w", padx=(10, 0),
                                                                  pady=(0, 4))
        aff_in = ttk.Button(pv, text=OPEN_EXTERNAL, command=self.affinity_input)
        aff_in.grid(row=0, column=0, sticky="e", pady=(0, 4))
        aff_out = ttk.Button(pv, text=OPEN_EXTERNAL, command=self.affinity_output)
        aff_out.grid(row=0, column=1, sticky="e", pady=(0, 4))
        Tooltip(aff_in, "Open the selected input photo in " + ("Affinity" if sys.platform == "win32" else "its default app"))
        Tooltip(aff_out, "Open the result in " + ("Affinity" if sys.platform == "win32" else "its default app") + " (a preview is saved to a temporary file first)")
        self.pv_in = tk.Label(pv, bg=BG, bd=0)     # redraw_previews() draws the rounded panels
        self.pv_out = tk.Label(pv, bg=BG, bd=0)
        self.pv_in.grid(row=1, column=0, sticky="nsew")
        self.pv_out.grid(row=1, column=1, sticky="nsew", padx=(10, 0))
        self._resize_job = None
        pv.bind("<Configure>", lambda e: self._schedule_redraw())
        self.pv_out.bind("<Button-1>", self.on_result_click)
        self.pv_in.bind("<Button-1>", self.on_original_click)
        self.pv_in.configure(cursor="hand2")
        self.pv_out.configure(cursor="hand2")
        Tooltip(self.pv_in, "Click to view large (wheel = zoom, drag = pan)")
        Tooltip(self.pv_out, "Click to view large (wheel = zoom, drag = pan)")
        self.grid_pick = None

        res = ttk.Frame(col)
        res.grid(row=1, column=0, sticky="ew", pady=(6, 4))
        res.columnconfigure(0, weight=1)
        self.result_lbl = ttk.Label(res, text="", style="Link.TLabel", cursor="hand2")
        self.result_lbl.grid(row=0, column=0, sticky="w")
        self.result_lbl.bind("<Button-1>", lambda e: self.open_result())
        self.cont_btn = ttk.Button(res, text=sym("⤷", "↳") + " Continue with result", command=self.continue_with_result,
                                   state="disabled")
        self.cont_btn.grid(row=0, column=1)
        Tooltip(self.cont_btn, "Use the last task's result(s) as input for the next step (e.g. relight → upscale)")

        pr = ttk.Frame(col)
        pr.grid(row=2, column=0, sticky="ew", pady=(4, 6))
        pr.columnconfigure(1, weight=1)
        self.bars, self.bar_txt = {}, {}
        for i, (key, lbl) in enumerate((("step", "Step"), ("image", "Image"), ("batch", "Batch"))):
            ttk.Label(pr, text=lbl, width=6).grid(row=i, column=0, sticky="w")
            b = ttk.Progressbar(pr, maximum=100, mode="determinate")
            b.grid(row=i, column=1, sticky="ew", pady=3)
            t = ttk.Label(pr, text="Idle" if key == "step" else "", width=60, style="Muted.TLabel")
            t.grid(row=i, column=2, sticky="w", padx=(10, 0))
            self.bars[key], self.bar_txt[key] = b, t

        lf = ttk.Frame(col)
        lf.grid(row=3, column=0, sticky="ew")
        lf.columnconfigure(0, weight=1)
        self.log = tk.Text(lf, height=7, bg="#140921", fg="#c5c0cb", relief="flat", font=("Cascadia Mono", 9),
                           padx=8, pady=6, state="disabled", wrap="none")
        lsb = ttk.Scrollbar(lf, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=lsb.set)
        self.log.grid(row=0, column=0, sticky="ew")
        lsb.grid(row=0, column=1, sticky="ns")
        return col

    # ------------------------------------------------------------------ files
    def load_folder(self, folder: str):
        p = Path(folder)
        if not p.is_dir():
            return
        self.folder_var.set(str(p))
        self.rows.clear()
        self.tree.delete(*self.tree.get_children())
        if p.parent != p:
            self.rows.append(("up", str(p.parent)))
        dirs, imgs = [], []
        try:
            for f in sorted(p.iterdir(), key=lambda x: x.name.lower()):
                if f.is_dir() and not f.name.startswith("."):
                    dirs.append(str(f))
                elif f.suffix.lower() in IMG_EXTS:
                    imgs.append(str(f))
        except PermissionError:
            pass
        self.rows += [("dir", d) for d in dirs] + [("img", i) for i in imgs]
        for i, (k, path) in enumerate(self.rows):
            text = "↑  .." if k == "up" else (sym("📁  ", "▸ ") + Path(path).name if k == "dir" else sym("🖼  ", "   ") + Path(path).name)
            self.tree.insert("", "end", iid=str(i), text=text)
        self.count_lbl.configure(text=f"{len(imgs)} image(s)   ·   ← / → to browse")

    def selected_rows(self) -> list[int]:
        return sorted(int(i) for i in self.tree.selection())

    def selected_images(self) -> list[Path]:
        return [Path(self.rows[i][1]) for i in self.selected_rows() if self.rows[i][0] == "img"]

    def image_rows(self) -> list[int]:
        return [i for i, (k, _) in enumerate(self.rows) if k == "img"]

    def on_select(self):
        self.live = False
        sel = [i for i in self.selected_rows() if self.rows[i][0] == "img"]
        if sel:
            onboarding.privacy_note(self.root)   # once, on the first photo
            self.show_preview(self.rows[sel[-1]][1])
        self.refresh_status()

    def open_row(self):
        sel = self.selected_rows()
        if sel and self.rows[sel[0]][0] in ("dir", "up"):
            self.load_folder(self.rows[sel[0]][1])

    def go_up(self):
        self.load_folder(str(Path(self.folder_var.get()).parent))

    def pick_folder(self):
        d = filedialog.askdirectory(initialdir=self.folder_var.get())
        if d:
            self.load_folder(d)

    def pick_out(self):
        d = filedialog.askdirectory(initialdir=self.out_var.get())
        if d:
            self.out_var.set(d)

    def open_out(self):
        out = Path(self.out_var.get())
        out.mkdir(parents=True, exist_ok=True)
        open_path(out)

    def add_files(self):
        files = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff")])
        have = {p for _, p in self.rows}
        for f in files:
            if f not in have:
                self.rows.append(("img", f))
                self.tree.insert("", "end", iid=str(len(self.rows) - 1), text=sym("🖼  ", "   ") + Path(f).name)

    def select_all(self):
        self.tree.selection_set([str(i) for i in self.image_rows()])

    def nav(self, where: str):
        imgs = self.image_rows()
        if not imgs:
            return
        cur = self.selected_rows()
        pos = imgs.index(cur[-1]) if cur and cur[-1] in imgs else -1
        pos = {"first": 0, "last": len(imgs) - 1, "next": min(len(imgs) - 1, pos + 1),
               "prev": max(0, pos - 1)}[where]
        iid = str(imgs[pos])
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self.tree.see(iid)

    # ------------------------------------------------------------------ previews
    def show_preview(self, path: str):
        try:
            self.preview_src["in"] = load_thumb(path)
        except Exception as e:
            self.log_write(f"Preview failed: {e}\n")
            self.preview_src["in"] = None
        out = output_path_for(Path(path), Path(self.out_var.get()), self.mode_var.get())
        if out.exists():
            self.preview_src["out"] = load_thumb(str(out))
            self.result_lbl.configure(text=str(out))
        else:
            self.preview_src["out"] = None
            self.result_lbl.configure(text="")
        self.redraw_previews()

    def _schedule_redraw(self):
        if self._resize_job:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(120, self.redraw_previews)

    def redraw_previews(self):
        """Rounded panels (14 dp, like the phone's preview) with the photo's corners rounded too."""
        for key, lbl in (("in", self.pv_in), ("out", self.pv_out)):
            w, h = lbl.winfo_width() - 4, lbl.winfo_height() - 4
            if w < 50 or h < 50:   # not laid out yet
                continue
            rp, ri = 14 * self.s, round_theme.BUTTON_DP * self.s
            panel = round_theme.round_image(Image.new("RGB", (w, h), PANEL), rp, BG)
            img = self.preview_src[key]
            if img is not None:
                pad = int(6 * self.s)
                pic = fit_for_display(img, (w - 2 * pad, h - 2 * pad))
                panel.paste(round_theme.round_image(pic, ri, PANEL),
                            ((w - pic.width) // 2, (h - pic.height) // 2))
            self._photo[key] = to_photo(panel)
            lbl.configure(image=self._photo[key])

    def open_result(self):
        p = self.result_lbl.cget("text")
        if p and Path(p).exists():
            open_path(p)

    # ------------------------------------------------------------------ modes / status
    def set_prompt(self, text):
        self.prompt_var.set(text)

    # ---- friendly lighting controls
    def pick_look(self, name: str):
        if not self._light_on:
            return
        for n, t in self.tiles.items():
            t.set_selected(n == name)
        self.preset_var.set(name)
        if name == "Custom":
            self.look_desc.configure(text="Your own description - edit it in Advanced…")
            self.open_advanced()
        else:
            look = next(lk for lk in LOOKS if lk[0] == name)
            self.set_prompt(look[1])
            self.look_desc.configure(text=look[4])
            self._bg_text()
            self.compass.set_colour(look[2])
            self._schedule_live()

    def on_light(self):
        self._schedule_live()
        d = self.light_var.get()
        self.light_lbl.configure(text="Soft, all-round light" if d == "none"
                                 else f"Light from the {d.replace('_', ' ')}")

    def compose_prompt(self, mode: str | None = None) -> str:
        """Final prompt per mode:
        relight     - the look prompt
        new_bg      - the background scene only, no lighting words (subject is kept exactly as shot)
        relight_bg  - 'scene, look light' (or the look's own scene when Background is empty)"""
        mode = mode or self.mode_var.get()
        look = self.preset_var.get()
        scene = self.bg_var.get().strip()
        base = self.prompt_var.get().strip()
        if mode == "new_bg":
            return f"{scene or 'natural indoor room'}, detailed background, high quality photo"
        if mode == "relight_bg" and scene:
            light = base if look == "Custom" else LIGHT_PHRASES.get(look, base)
            return f"{scene}, {light}, detailed background, high quality photo"
        return base

    def _bg_text(self):
        pic = self.bg_image_var.get() if hasattr(self, "bg_image_var") else ""
        if pic and self.mode_var.get() in BG_MODES:
            how = ("light is matched to it" if self.mode_var.get() == "relight_bg" else "subject pasted as shot")
            self.bg_hint.configure(text=f"Using your picture ({Path(pic).name}) · {how} · no AI generation")
            return
        if self.mode_var.get() not in BG_MODES:
            self.bg_hint.configure(text="Used in New background and Relight + new background")
        elif self.mode_var.get() == "new_bg" or self.bg_var.get().strip():
            self.bg_hint.configure(text=f"Prompt: {self.compose_prompt()}")
        else:
            self.bg_hint.configure(text=f"Empty → the look's own scene: {self.prompt_var.get()[:70]}…")

    def _effect_text(self):
        v = self.lstr_var.get()
        word = "subtle" if v < 0.35 else "balanced" if v < 0.7 else "strong" if v < 0.9 else "maximum"
        self.effect_lbl.configure(text=f"{word}  ({v:.2f})")

    def random_seed(self):
        self.seed_var.set(str(random.randint(1, 99999)))

    def open_advanced(self):
        if getattr(self, "_adv", None) is not None and self._adv.winfo_exists():
            self._adv.lift()
            return
        w = self._adv = tk.Toplevel(self.root)
        w.title("Advanced lighting settings")
        w.transient(self.root)
        f = ttk.Frame(w, padding=16)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)
        ttk.Label(f, text="Scene / light description", style="Section.TLabel").grid(row=0, column=0, columnspan=3,
                                                                                    sticky="w")
        txt = tk.Text(f, height=4, width=56, wrap="word", font=("Segoe UI Variable Text", 10), relief="flat",
                      bg="#211334", fg="#e5e4e6", insertbackground="#e5e4e6", padx=6, pady=4)
        txt.insert("1.0", self.prompt_var.get())
        txt.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(4, 10))

        def sync(_=None):
            text = txt.get("1.0", "end").strip()
            if text != self.prompt_var.get():
                self.prompt_var.set(text)
                if not any(text == lk[1] for lk in LOOKS):
                    for n, t in self.tiles.items():
                        t.set_selected(n == "Custom")
                    self.preset_var.set("Custom")
                    self.look_desc.configure(text="Your own description")
        txt.bind("<KeyRelease>", sync)
        final = ttk.Label(f, text="", style="Muted.TLabel", wraplength=520)
        final.grid(row=9, column=0, columnspan=3, sticky="w", pady=(12, 0))

        def show_final(*_):
            if final.winfo_exists():
                final.configure(text=f"Final prompt for {MODE_LABEL[self.mode_var.get()]}:  {self.compose_prompt()}")
        for v in (self.prompt_var, self.bg_var, self.preset_var):
            v.trace_add("write", show_final)
        show_final()
        ttk.Label(f, text="Avoid").grid(row=2, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.neg_var).grid(row=2, column=1, columnspan=2, sticky="ew", pady=2)
        rows = (("Quality steps", self.steps_var, 8, 40, "{:.0f}", "fewer = faster, more = finer detail"),
                ("Prompt strength", self.cfg_var, 1.0, 6.0, "{:.1f}", "low = natural, high = follows the text "
                                                                      "literally (2-3 works best)"))
        for i, (lbl, var, lo, hi, fmt, hint) in enumerate(rows, start=3):
            ttk.Label(f, text=lbl).grid(row=i * 2 - 3, column=0, sticky="w", pady=(10, 0))
            ttk.Scale(f, from_=lo, to=hi, variable=var, orient="horizontal").grid(
                row=i * 2 - 3, column=1, sticky="ew", padx=8, pady=(10, 0))
            vl = ttk.Label(f, text=fmt.format(var.get()), width=5)
            vl.grid(row=i * 2 - 3, column=2, sticky="e", pady=(10, 0))
            var.trace_add("write", lambda *_, v=var, l=vl, fm=fmt: l.winfo_exists() and l.configure(
                text=fm.format(v.get())))
            ttk.Label(f, text=hint, style="Muted.TLabel").grid(row=i * 2 - 2, column=1, sticky="w", padx=8)
        ttk.Button(f, text="Done", style="Accent.TButton", command=lambda: (sync(), w.destroy())).grid(
            row=10, column=2, sticky="e", pady=(14, 0))
        fix_all_scales(w)
        dark_title_bar(w)

    def on_mode(self):
        self.live = False
        mode = self.mode_var.get()
        for k, t in self.mode_tiles.items():
            t.set_selected(k == mode)
        gen = mode in GEN_MODES
        self._gen_on = gen
        for w in self.gen_widgets:
            self._set_state(w, gen and not self.running)
        light_on = mode in LIGHT_MODES  # New background keeps the subject as shot: no look / light direction
        self._light_on = light_on
        for t in self.tiles.values():
            t.set_enabled(light_on)
        self.compass.set_enabled(light_on)
        if mode == "new_bg":
            self.light_lbl.configure(text="Neutral light")
            self.look_desc.configure(text="New background keeps your subject as shot - look & light are not used")
        else:
            self.on_light()
            look = next((lk for lk in LOOKS if lk[0] == self.preset_var.get()), None)
            self.look_desc.configure(text=look[4] if look else "Your own description")
        self._set_state(self.lstr_scale, mode in ("relight", "relight_bg"))
        ups = mode in UPSCALE_MODES
        must_scale = mode in ("enhance", "remove_bg_up")
        for i, b in enumerate(self.scale_btns):
            self._set_state(b, ups and not (i == 0 and must_scale))
        if must_scale and self.scale_var.get() == "Off":
            self.scale_var.set("2×")
        self._set_state(self.upmodel_cb, ups)
        self._set_scene_enabled(mode in BG_MODES)
        self._bg_text()
        self._apply_specifics()
        self.run_btn.configure(text="✎  Open eraser" if mode == "erase" else "▶  Process selected")
        sel = [i for i in self.selected_rows() if self.rows[i][0] == "img"]
        if sel:
            self.show_preview(self.rows[sel[-1]][1])
        self.refresh_status()

    def deterministic(self) -> bool:
        """Relight (virtual light) and own-picture backgrounds give the same result every time."""
        mode = self.mode_var.get()
        return mode in ("relight",) + EFFECT_MODES or (mode in BG_MODES and bool(self.bg_image_var.get()))

    def _apply_specifics(self):
        """Greys out whatever the current mode/background choice does not use."""
        mode, pic, idle = self.mode_var.get(), bool(self.bg_image_var.get()), not self.running
        fx = mode in EFFECT_MODES
        if fx:
            self.effect_card.grid()
        else:
            self.effect_card.grid_remove()
        zoom = self.motion_style_var.get() == "zoom"
        for w in (self.fx_strength_scale, self.fx_preview_btn):
            self._set_state(w, fx and idle)
        self._set_state(self.bokeh_scale, mode == "portrait" and idle)
        for ws, on in (((self.bokeh_lbl, self.bokeh_scale), mode == "portrait"), ((self.motion_row,), mode == "motion"),
                       ((self.tilt_lbl, self.tilt_scale), mode == "tiltshift")):
            for w in ws:
                w.grid() if on else w.grid_remove()
        self._set_state(self.tilt_scale, mode == "tiltshift" and idle)
        for w in (self.style_pan, self.style_zoom):
            self._set_state(w, mode == "motion" and idle)
        self._set_state(self.angle_scale, mode == "motion" and not zoom and idle)
        gen = mode in GEN_MODES
        uses_ai = mode in BG_MODES and not pic  # IC-Light generation involved
        for w in (self.var_btn, self.scb, self.adv_btn, self.seed_entry, self.rnd_btn):
            self._set_state(w, gen and uses_ai and idle)
        self._set_state(self.preview_btn, gen and idle)
        light_on = mode == "relight" or (mode == "relight_bg" and not pic)
        self._light_on = light_on
        for t in self.tiles.values():
            t.set_enabled(light_on)
        self.compass.set_enabled(light_on)
        virtual = self.subject_light_var.get() == "virtual"
        self._set_state(self.soft_scale, mode == "relight" or (mode == "relight_bg" and (pic or virtual)))
        for rb in (self.sl_virtual, self.sl_ai):  # only meaningful for a generated scene in Relight + new bg
            self._set_state(rb, mode == "relight_bg" and not pic and idle)
        self._set_scene_enabled(mode in BG_MODES and not pic)
        self._set_state(self.pic_btn, mode in BG_MODES and idle)
        self._set_state(self.pic_clear, mode in BG_MODES and pic and idle)
        if mode == "relight_bg" and pic:
            self.light_lbl.configure(text="Light matched to your picture")
            self.look_desc.configure(text="Direction and colour of the light are taken from your background picture")

    def _on_subject_light(self):
        self._apply_specifics()
        self._schedule_live()

    def pick_scene(self, value: str):
        """A place tile: it becomes the scene; the own-place field is cleared."""
        if str(self.bg_cb.cget("state")) == "disabled":
            return
        self._scene_from_tile = True
        if not self._ph_active.get(id(self.bg_cb)):
            self.own_scene_var.set("")
        self._scene_from_tile = False
        self.bg_var.set(value)
        for v, t in self.scene_tiles.items():
            t.set_selected(v == value)

    def _own_scene(self):
        if getattr(self, "_scene_from_tile", False) or self._ph_active.get(id(self.bg_cb)):
            return
        text = self.own_scene_var.get().strip()
        self.bg_var.set(text)
        for v, t in self.scene_tiles.items():
            t.set_selected(v == text)

    def _set_scene_enabled(self, on: bool):
        self.bg_cb.configure(state="normal" if on else "disabled")
        for t in self.scene_tiles.values():
            t.set_enabled(on)

    def _placeholder(self, entry, var, text: str):
        """Grey hint text in an empty entry (Tk has none)."""
        act = self._ph_active

        def show(_=None):
            if not var.get():
                act[id(entry)] = True
                var.set(text)
                entry.configure(foreground=COL_MUTED)

        def hide(_=None):
            if act.get(id(entry)):
                act[id(entry)] = False
                var.set("")
                entry.configure(foreground="")

        entry.bind("<FocusIn>", hide)
        entry.bind("<FocusOut>", show)
        show()

    def pick_bg_image(self):
        f = filedialog.askopenfilename(title="Background picture",
                                       filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff")])
        if f:
            self.set_bg_image(f)

    def set_bg_image(self, path: str):
        self.bg_image_var.set(path)
        self.pic_lbl.configure(text=Path(path).name if path else "")
        self.live = False
        self.on_mode()

    def _schedule_live(self):
        """After a fast (deterministic) preview, re-render it automatically when a light control changes."""
        if not getattr(self, "live", False) or self.running or not self.deterministic():
            return
        if getattr(self, "_live_job", None):
            self.root.after_cancel(self._live_job)
        self._live_job = self.root.after(450, lambda: self.preview(1) if not self.running else None)

    def affinity_input(self):
        sel = self.selected_images()
        if sel:
            open_in_affinity(str(sel[-1]))
        else:
            self.bar_txt["step"].configure(text="Select a photo first", foreground=COL_BUSY)

    def affinity_output(self):
        path = self.result_lbl.cget("text")
        if path and Path(path).exists():
            open_in_affinity(path)
            return
        img = self.preview_src.get("out")
        if img is None:
            self.bar_txt["step"].configure(text="No result yet", foreground=COL_BUSY)
            return
        import tempfile
        tmp = Path(tempfile.gettempdir()) / f"glowjob_preview_{int(time.time())}.png"
        img.save(tmp)
        open_in_affinity(str(tmp))

    @staticmethod
    def _set_state(w, on: bool):
        if isinstance(w, tk.Text):
            w.configure(state="normal" if on else "disabled", fg="#e5e4e6" if on else "#6c5b81")
        elif isinstance(w, ttk.Combobox):
            w.configure(state="readonly" if on else "disabled")
        else:
            w.state(["!disabled"] if on else ["disabled"])

    def current_size(self) -> tuple[int, int]:
        sel = self.selected_images()
        return image_size_of(sel[-1]) if sel else (3072, 4096)

    def mode_ready(self, mode: str) -> tuple[bool, str]:
        ep = sys.modules.get("edit_photo")
        if ep is None:   # nothing imported yet, not even ONNX Runtime
            return False, "not loaded"
        try:
            return ep.mode_status(mode, int(self.size_var.get()), self.current_size())
        except Exception:
            return False, "not loaded"

    def refresh_status(self):
        for k, t in self.mode_tiles.items():
            if k == self.loading:
                t.set_status(sym("⏳", "◌") + " loading…", COL_BUSY)
            elif k == self.pending_load:
                t.set_status(sym("⏳", "◌") + " next", COL_BUSY)
            else:
                ready, text = self.mode_ready(k)
                t.set_status(("● " if ready else "○ ") + text, COL_OK if ready else COL_MUTED)

    def pick_mode(self, mode: str):
        """A mode card was clicked: switch to it and load its models in the background."""
        if self.running and not self.loading:   # processing: modes are locked
            return
        self.mode_var.set(mode)
        self.on_mode()
        self.ensure_loaded(mode)

    def ensure_loaded(self, mode: str):
        if self.loading:   # one load at a time: the last mode picked meanwhile loads next
            self.pending_load = mode if mode != self.loading else None
            self.refresh_status()
            return
        if self.running or self.mode_ready(mode)[0]:
            return
        self.load_mode(mode)

    # ------------------------------------------------------------------ actions
    def params(self) -> dict:
        try:
            seed = int(self.seed_var.get())
        except ValueError:
            seed = 42
        return dict(
            mode=self.mode_var.get(), prompt=self.compose_prompt(),
            negative_prompt=self.neg_var.get().strip(),
            light_dir="none" if self.mode_var.get() == "new_bg" else self.light_var.get(),
            steps=int(round(self.steps_var.get())), cfg=round(float(self.cfg_var.get()), 2),
            max_side=int(self.size_var.get()), scale={"Off": 1, "2×": 2, "4×": 4}[self.scale_var.get()],
            upscale_model=self.upmodel_var.get(), light_strength=round(float(self.lstr_var.get()), 2), seed=seed,
            softness=round(float(self.soft_var.get()), 2), light_colour=self.light_colour(),
            subject_light=self.subject_light_var.get(),
            effect_strength=round(float(self.fx_strength_var.get()), 2), bokeh=round(float(self.bokeh_var.get()), 2),
            motion_style=self.motion_style_var.get(), motion_angle=round(float(self.motion_angle_var.get())),
            tilt_focus=round(float(self.tilt_focus_var.get()), 2),
            bg_image=self.bg_image_var.get() if self.mode_var.get() in BG_MODES and self.bg_image_var.get() else None,
        )

    def light_colour(self) -> str:
        look = next((lk for lk in LOOKS if lk[0] == self.preset_var.get()), None)
        return look[2] if look else "#ffffff"

    def set_busy(self, on: bool, loading: bool = False):
        self.running = on
        self.run_btn.state(["disabled"] if on else ["!disabled"])
        self.stop_btn.state(["!disabled"] if on and not loading else ["disabled"])
        for t in self.mode_tiles.values():   # modes stay pickable while models load, not while processing
            t.set_enabled(not on or loading)
        self._apply_specifics()

    def reset_bars(self):
        for b in self.bars.values():
            b.stop()
            b.configure(mode="determinate", value=0)
        for t in self.bar_txt.values():
            t.configure(text="", foreground="")

    def run(self):
        if self.running:
            return
        files = self.selected_images()
        if not files:
            self.bar_txt["step"].configure(text="Select one or more images first", foreground=COL_BUSY)
            return
        p = self.params()
        if p["mode"] == "erase":   # interactive: paint on one photo at a time
            from eraser_window import EraserWindow
            src = files[-1]
            out = Path(self.out_var.get()) / (src.name if src.stem.endswith("_erased") else output_path_for(src, Path("."), "erase").name)
            EraserWindow(self, src, out, glowjob_ttk.COLORS, self.s)
            return
        self.prog.update(mode=p["mode"], batch_t0=time.time(), img_n=len(files), img_i=0, img_frac=0.0,
                         done_times=[], indet=False)
        self.last_results.clear()
        self.cont_btn.state(["disabled"])
        self.reset_bars()
        self.stop_flag.clear()
        self.set_busy(True)
        threading.Thread(target=process_job, daemon=True,
                         args=(self.q, files, Path(self.out_var.get()), p, self.stop_flag)).start()

    def preview(self, n: int):
        if self.running or self.mode_var.get() not in GEN_MODES + EFFECT_MODES:
            return
        files = self.selected_images()
        if not files:
            self.bar_txt["step"].configure(text="Select a photo to preview first", foreground=COL_BUSY)
            return
        p = self.params()
        try:
            base = int(p["seed"])
        except ValueError:
            base = 42
        seeds = [base] if n == 1 else [base] + [random.randint(1, 99999) for _ in range(n - 1)]
        self.prog.update(mode="preview", batch_t0=time.time(), img_n=1, img_i=1, img_t0=time.time(), img_frac=0.0,
                         done_times=[], indet=False)
        self.reset_bars()
        self.stop_flag.clear()
        self.set_busy(True)
        self.grid_pick = None
        threading.Thread(target=preview_job, daemon=True, args=(self.q, files[-1], p, seeds)).start()

    def show_previews(self, seeds, imgs):
        self.live = self.deterministic()
        if len(imgs) == 1:
            self.preview_src["out"] = imgs[0]
            self.result_lbl.configure(
                text="Preview · moving a slider updates it live - Process for full size" if self.live
                else f"Preview · variation {seeds[0]} · fast draft - Process for full quality")
            self.grid_pick = None
        else:
            cell_w = max(i.width for i in imgs)
            cell_h = max(i.height for i in imgs)
            gap = 12
            transparent = any(im.mode == "RGBA" for im in imgs)
            grid = Image.new("RGBA" if transparent else "RGB", (cell_w * 2 + gap, cell_h * 2 + gap),
                             (32, 32, 32, 0) if transparent else (32, 32, 32))
            boxes = []
            for k, im in enumerate(imgs[:4]):
                x, y = (k % 2) * (cell_w + gap), (k // 2) * (cell_h + gap)
                grid.paste(im.convert(grid.mode), (x, y))  # keeps transparency (shown on a checkerboard)
                boxes.append((x, y, x + cell_w, y + cell_h))
            from PIL import ImageDraw, ImageFont
            d = ImageDraw.Draw(grid)
            try:
                font = ImageFont.truetype("segoeuib.ttf", max(18, cell_w // 14))
            except OSError:
                font = None
            for k, (x0, y0, _, _) in enumerate(boxes):
                d.rounded_rectangle((x0 + 10, y0 + 10, x0 + 10 + cell_w // 4, y0 + 10 + cell_w // 9),
                                    radius=8, fill=(0, 0, 0))
                d.text((x0 + 20, y0 + 14), f"#{seeds[k]}", fill=(255, 255, 255), font=font)
            self.preview_src["out"] = grid
            self.grid_pick = {"seeds": seeds, "imgs": imgs, "boxes": boxes, "size": grid.size}
            self.result_lbl.configure(text="Click the variation you like ↓ (then Process for full quality)")
        self.redraw_previews()

    def on_result_click(self, event):
        """Click on the Result pane: open it large. On a variation grid, open the clicked variation with 'Use'."""
        g = getattr(self, "grid_pick", None)
        if g:
            lw, lh = self.pv_out.winfo_width(), self.pv_out.winfo_height()
            gw, gh = g["size"]
            pad = 4 + 2 * int(6 * self.s)   # as in redraw_previews()
            k = min((lw - pad) / gw, (lh - pad) / gh, 1.0)
            x = (event.x - (lw - gw * k) / 2) / k
            y = (event.y - (lh - gh * k) / 2) / k
            for i, (x0, y0, x1, y1) in enumerate(g["boxes"]):
                if x0 <= x <= x1 and y0 <= y <= y1:
                    seed = g["seeds"][i]
                    ImageViewer(self.root, g["imgs"][i], f"Variation #{seed} · fast draft",
                                actions=[(f"✓  Use variation #{seed}", lambda i=i: self.use_variation(i))])
                    return
            return
        path = self.result_lbl.cget("text")
        if path and Path(path).exists():
            ImageViewer(self.root, path, Path(path).name)
        elif self.preview_src["out"] is not None:
            ImageViewer(self.root, self.preview_src["out"], "Preview · fast draft")

    def on_original_click(self, _event=None):
        sel = self.selected_images()
        if sel:
            ImageViewer(self.root, str(sel[-1]), sel[-1].name)

    def use_variation(self, i: int):
        g = self.grid_pick
        if not g:
            return
        self.seed_var.set(str(g["seeds"][i]))
        self.preview_src["out"] = g["imgs"][i]
        self.grid_pick = None
        self.result_lbl.configure(text=f"Variation {g['seeds'][i]} picked · press Process for full quality")
        self.redraw_previews()

    def stop(self):
        self.stop_flag.set()
        ep = sys.modules.get("edit_photo")
        if ep is not None:
            ep.request_cancel()
        self.stop_btn.state(["disabled"])
        self.bar_txt["step"].configure(text="Cancelling…", foreground=COL_BUSY)

    def load_mode(self, mode: str):
        if self.running:
            return
        self.prog.update(mode=mode, img_i=0, img_n=0, img_frac=0.0, indet=False)
        self.reset_bars()
        self.loading = mode
        self.set_busy(True, loading=True)
        self.refresh_status()
        threading.Thread(target=load_job, daemon=True,
                         args=(self.q, mode, int(self.size_var.get()), self.current_size(),
                               float(self.cfg_var.get()))).start()

    def continue_with_result(self):
        if not self.last_results or self.running:
            return
        out_dir = str(Path(self.last_results[0]).parent)
        self.load_folder(out_dir)
        wanted = {str(Path(r)) for r in self.last_results}
        iids = [str(i) for i, (k, p) in enumerate(self.rows) if k == "img" and str(Path(p)) in wanted]
        if iids:
            self.tree.selection_set(iids)
            self.tree.see(iids[0])
        self.bar_txt["step"].configure(text=f"{len(iids)} result(s) selected as input · choose a mode and Process",
                                       foreground=COL_ACCENT)
        self.log_write(f"[Continue] Using {len(iids)} result(s) from {out_dir} as input\n")

    # ------------------------------------------------------------------ progress
    def log_write(self, text: str):
        text = text.replace("\r", "")
        if not text:
            return
        self.log.configure(state="normal")
        self.log.insert("end", text)
        if int(self.log.index("end-1c").split(".")[0]) > 2000:
            self.log.delete("1.0", "500.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def set_step(self, stage, d, t, detail):
        bar, txt = self.bars["step"], self.bar_txt["step"]
        indet = d is None or not t
        if indet and not self.prog["indet"]:
            bar.configure(mode="indeterminate")
            bar.start(12)
        elif not indet:
            if self.prog["indet"]:
                bar.stop()
                bar.configure(mode="determinate")
            bar["value"] = 100 * d / t
        self.prog["indet"] = indet
        if indet:
            label = f"{stage}…"
        elif stage == "Diffusion":
            label = f"{stage}  {int(d)}/{int(t)}"
        else:
            label = f"{stage}  {100 * d / t:.0f}%"
        txt.configure(text=label + (f"   ·   {detail}" if detail else ""), foreground="")
        a, b = STAGE_RANGES.get(self.prog["mode"], {}).get(stage, (self.prog["img_frac"], self.prog["img_frac"]))
        self.prog["img_frac"] = max(self.prog["img_frac"], a + (b - a) * (0 if indet else d / t))
        self.bars["image"]["value"] = self.prog["img_frac"]

    def tick(self):
        """Elapsed/ETA texts, twice per second while busy."""
        if self.running and self.prog["img_i"]:
            now, p = time.time(), self.prog
            el, frac = now - p["img_t0"], p["img_frac"]
            eta = f"   ·   ~{fmt_time(el / frac * (100 - frac))} left" if frac > 25 else ""
            self.bar_txt["image"].configure(text=f"{frac:.0f}%   ·   {fmt_time(el)} elapsed{eta}")
            n, i = p["img_n"], p["img_i"]
            done = i - 1 + frac / 100
            self.bars["batch"]["value"] = 100 * done / n
            times = p["done_times"]
            left = f"   ·   ~{fmt_time(sum(times) / len(times) * (n - done))} left" if times else ""
            self.bar_txt["batch"].configure(text=f"image {i}/{n}   ·   {fmt_time(now - p['batch_t0'])} elapsed{left}")
        self.root.after(500, self.tick)

    def _finish_bars(self, text):
        self.set_busy(False)
        self.bars["step"].stop()
        self.prog["indet"] = False
        self.bar_txt["step"].configure(text=text, foreground=COL_OK)
        self.refresh_status()

    def poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "log":
                    self.log_write(data)
                elif kind == "stage":
                    self.set_step(*data)
                elif kind == "imgstart":
                    i, n, _ = data
                    if self.prog["img_i"]:
                        self.prog["done_times"].append(time.time() - self.prog["img_t0"])
                    self.prog.update(img_i=i, img_n=n, img_t0=time.time(), img_frac=0.0)
                    self.bars["image"]["value"] = 0
                elif kind == "result":
                    self.on_result(data)
                elif kind == "previews":
                    self.show_previews(*data)
                elif kind == "preview_done":
                    self.bars["step"].stop()
                    self.prog["indet"] = False
                    cancelled = self.stop_flag.is_set()
                    self._finish_bars("Preview cancelled" if cancelled else "Preview ready")
                    if not cancelled:
                        for b in self.bars.values():
                            b.configure(mode="determinate", value=100)
                        self.bar_txt["image"].configure(text=f"{fmt_time(time.time() - self.prog['img_t0'])}")
                        self.bar_txt["batch"].configure(text="")
                    self.prog["img_i"] = 0
                elif kind == "cancelled":
                    self.prog["cancelled"] = data
                elif kind == "finished":
                    cancelled = self.prog.pop("cancelled", None) or self.stop_flag.is_set()
                    for b in self.bars.values():
                        b.stop()
                        b.configure(mode="determinate", value=b["value"] if cancelled else 100)
                    if cancelled:
                        self._finish_bars("Cancelled")
                        self.bar_txt["step"].configure(foreground=COL_BUSY)
                        self.bar_txt["batch"].configure(
                            text=f"Cancelled · {len(self.last_results)}/{self.prog['img_n']} done")
                        continue
                    self._finish_bars("Finished")
                    if self.prog["img_i"]:
                        self.bar_txt["image"].configure(text=f"100%   ·   {fmt_time(time.time() - self.prog['img_t0'])}")
                    self.bar_txt["batch"].configure(text=f"Done {len(self.last_results)}/{self.prog['img_n']} in "
                                                         f"{fmt_time(time.time() - self.prog['batch_t0'])}")
                elif kind == "loaded":
                    self.loading = None
                    self.bars["step"].configure(mode="determinate", value=100)
                    self._finish_bars(f"Models loaded · {MODE_LABEL[data]}")
                    nxt, self.pending_load = self.pending_load, None
                    if nxt:
                        self.ensure_loaded(nxt)
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def on_result(self, saved: str):
        self.last_results.append(saved)
        self.prog["img_frac"] = 100.0
        self.bars["image"]["value"] = 100
        self.result_lbl.configure(text=saved)
        try:
            self.preview_src["out"] = load_thumb(saved)
            src = next((p for k, p in self.rows if k == "img" and Path(saved).stem.startswith(Path(p).stem)), None)
            if src:
                self.preview_src["in"] = load_thumb(src)
            self.redraw_previews()
        except Exception as e:
            self.log_write(f"Preview failed: {e}\n")
        self.cont_btn.configure(text=sym("⤷", "↳") + " Continue with result" + ("s" if len(self.last_results) > 1 else ""))
        self.cont_btn.state(["!disabled"])


class LookTile(tk.Canvas):
    """A clickable colour swatch for a lighting look."""

    def __init__(self, parent, name, c1, c2, w, h, command, scale=1.0):
        super().__init__(parent, width=w, height=h, highlightthickness=0, bd=0, bg="#150a23", cursor="hand2")
        self.name, self.c1, self.c2, self.w, self.h, self.s = name, c1, c2, w, h, scale
        self.selected, self.enabled = False, True
        self.bind("<Button-1>", lambda e: command(name))
        self.draw()

    @staticmethod
    def _mix(a, b, t):
        a = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
        b = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
        return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))

    @staticmethod
    def _rgb(c):
        return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)

    def draw(self):
        """Rounded tile (8 dp corners, like the phone): light-to-shadow gradient, darker band behind the name,
        neon outline when selected."""
        self.delete("all")
        w, h = self.w, self.h
        r = round_theme.BUTTON_DP * self.s
        t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        img = self._rgb(self.c1) * (1 - t) + self._rgb(self.c2) * t
        img = np.repeat(img, h, 0)
        img[int(h * 0.55):] *= 0.5                                   # band behind the name
        if not self.enabled:
            img = img * 0.35 + self._rgb(BG) * 0.65
        if self.selected:   # neon frame: violet -> pink -> gold, like the logo
            neon = np.where(t < 0.5, self._rgb(COL_VIOLET) * (1 - t * 2) + self._rgb(COL_PINK) * t * 2,
                            self._rgb(COL_PINK) * (2 - t * 2) + self._rgb(COL_GOLD) * (t * 2 - 1))
            a = round_theme.ring(w, h, r, max(2.0, 2.5 * self.s))[..., None]
            img = img * (1 - a) + neon * a
        a = round_theme.rounded(w, h, r)[..., None]
        img = img * a + self._rgb(BG) * (1 - a)
        self._img = to_photo(Image.fromarray(img.round().clip(0, 255).astype(np.uint8), "RGB"))
        self.create_image(0, 0, image=self._img, anchor="nw")
        self.create_text(int(7 * self.s), h - int(5 * self.s), text=self.name, anchor="sw",
                         fill="#ffffff" if self.enabled else "#7f7091",
                         font=("Segoe UI Variable Text",
                               8 if len(self.name) <= 10 else 7 if len(self.name) <= 11 else 6, "bold"))

    def set_selected(self, on):
        self.selected = on
        self.draw()

    def set_enabled(self, on):
        self.enabled = on
        self.configure(cursor="hand2" if on else "arrow")
        self.draw()


class ModeTile(tk.Canvas):
    """A mode card as on the phone: rounded panel with title, short description and the models' status; the
    selected one gets a deeper fill and the neon outline."""

    FILL, FILL_SEL = glowjob_ttk.COLORS["panel"], glowjob_ttk.COLORS["cardSel"]   # as the phone's mode cards

    def __init__(self, parent, key, title, sub, w, h, command, scale=1.0):
        super().__init__(parent, width=w, height=h, highlightthickness=0, bd=0, bg=BG, cursor="hand2")
        self.key, self.title, self.sub, self.w, self.h, self.s = key, title, sub, w, h, scale
        self.selected, self.enabled = False, True
        self.status, self.status_col = "", COL_MUTED
        self.bind("<Button-1>", lambda e: self.enabled and command(key))
        self.draw()

    def draw(self):
        self.delete("all")
        w, h, s = self.w, self.h, self.s
        r = 10 * s
        rgb = LookTile._rgb
        img = np.broadcast_to(rgb(self.FILL_SEL if self.selected else self.FILL), (h, w, 3)).astype(np.float32)
        if self.selected:
            t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
            neon = np.where(t < 0.5, rgb(COL_VIOLET) * (1 - t * 2) + rgb(COL_PINK) * t * 2,
                            rgb(COL_PINK) * (2 - t * 2) + rgb(COL_GOLD) * (t * 2 - 1))
            a = round_theme.ring(w, h, r, max(1.5, 1.5 * s))[..., None]
            img = img * (1 - a) + neon * a
        a = round_theme.rounded(w, h, r)[..., None]
        img = img * a + rgb(BG) * (1 - a)
        self._img = to_photo(Image.fromarray(img.round().clip(0, 255).astype(np.uint8), "RGB"))
        self.create_image(0, 0, image=self._img, anchor="nw")
        x, dim = int(10 * s), not self.enabled
        self.create_text(x, int(7 * s), text=self.title, anchor="nw", fill="#7f7091" if dim else "#ffffff",
                         font=("Segoe UI Variable Text", 10 if len(self.title) <= 18 else 9, "bold"))
        self.create_text(x, int(25 * s), text=self.sub, anchor="nw",
                         fill=COL_ACCENT if self.selected and not dim else COL_MUTED,
                         font=("Segoe UI Variable Text", 8))
        self.create_text(x, h - int(6 * s), text=self.status, anchor="sw", fill=self.status_col,
                         font=("Segoe UI Variable Text", 7))

    def set_selected(self, on):
        if on != self.selected:
            self.selected = on
            self.draw()

    def set_enabled(self, on):
        if on != self.enabled:
            self.enabled = on
            self.configure(cursor="hand2" if on else "arrow")
            self.draw()

    def set_status(self, text, colour):
        if (text, colour) != (self.status, self.status_col):
            self.status, self.status_col = text, colour
            self.draw()


class LightPicker(tk.Canvas):
    """Figure in a box; click a side, a corner or the centre to choose where the light comes from."""

    POS = {"left": (0.1, 0.5), "right": (0.9, 0.5), "top": (0.5, 0.1), "bottom": (0.5, 0.9),
           "top_left": (0.12, 0.12), "top_right": (0.88, 0.12), "bottom_left": (0.12, 0.88),
           "bottom_right": (0.88, 0.88), "none": (0.5, 0.5)}

    def __init__(self, parent, var, size, command):
        super().__init__(parent, width=size, height=size, highlightthickness=0, bd=0, bg="#150a23",
                         cursor="hand2")
        self.var, self.n, self.command = var, size, command
        self.colour, self.enabled = "#ffb15e", True
        self._wash = None
        self.bind("<Button-1>", self.click)
        self.draw()

    def set_colour(self, c):
        self.colour = c
        self.draw()

    def set_enabled(self, on):
        self.enabled = on
        self.draw()

    def click(self, e):
        if not self.enabled:
            return
        x, y = e.x / self.n, e.y / self.n
        best = min(self.POS, key=lambda k: (self.POS[k][0] - x) ** 2 + (self.POS[k][1] - y) ** 2)
        self.var.set(best)
        self.draw()
        self.command()

    @staticmethod
    def falloff(n: int, d: str) -> np.ndarray:
        """Same light shape the pipeline uses: 1 at the light's side/corner, 0 opposite."""
        x = np.linspace(0, 1, n, dtype=np.float32)[None, :]
        y = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        ones = np.ones((n, n), dtype=np.float32)
        fx, fy = {"left": 1 - x, "right": x}, {"top": 1 - y, "bottom": y}
        if d in fx:
            return fx[d] * ones
        if d in fy:
            return fy[d] * ones
        if "_" in d:
            v, h = d.split("_")
            return (fy[v] * ones + fx[h] * ones) / 2
        r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)  # 'none': soft glow all round
        return np.clip(0.75 - r, 0, 1) * ones

    def draw(self):
        self.delete("all")
        n, d = self.n, self.var.get()
        light = self.colour if self.enabled else "#493660"
        lc = np.array([int(light[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
        bg = np.array([38, 38, 38], dtype=np.float32)
        f = self.falloff(n, d) ** 1.6
        rgb = bg + (lc - bg) * f[..., None]
        r = n * 12 / 104   # 12 dp corners at the usual 104 dp size, like the phone's light picker
        a = round_theme.ring(n, n, r, max(1.0, n / 104))[..., None]                 # thin outline
        rgb = rgb * (1 - a) + LookTile._rgb("#2f1e44") * a
        a = round_theme.rounded(n, n, r)[..., None]
        rgb = rgb * a + LookTile._rgb(BG) * (1 - a)
        self._wash = to_photo(Image.fromarray(rgb.round().clip(0, 255).astype(np.uint8), "RGB"))
        self.create_image(0, 0, image=self._wash, anchor="nw")
        mix = LookTile._mix
        body = mix(light, "#0c0515", 0.55) if self.enabled else "#2f1e44"
        self.create_oval(n * 0.40, n * 0.26, n * 0.60, n * 0.46, fill=body, outline="")
        self.create_arc(n * 0.27, n * 0.48, n * 0.73, n * 0.95, start=0, extent=180, fill=body, outline="")
        for k, (px, py) in self.POS.items():
            if k == "none":
                continue
            cx, cy, r = px * n, py * n, n * (0.05 if "_" in k else 0.055)
            on = k == d
            self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=light if on else "#3e2b55",
                             outline=COL_GOLD if on else "", width=2 if on else 1)
        if d == "none":
            r = n * 0.06
            self.create_oval(n / 2 - r, n * 0.12 - r, n / 2 + r, n * 0.12 + r, outline="#ffffff")


class ImageViewer(tk.Toplevel):
    """Large pop-out image view: fits the window, wheel = zoom at cursor, drag = pan, double-click = fit/100 %,
    Esc = close. Optional action buttons along the bottom."""

    def __init__(self, root, src, title: str, actions=None):
        super().__init__(root)
        self.configure(bg="#10071c")
        if isinstance(src, Image.Image):
            img = src
        else:
            with Image.open(src) as im:
                img = ImageOps.exif_transpose(im)
                img.load()
        self.img = img.convert("RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB")
        self.base_title = f"{title}  ·  {self.img.width}×{self.img.height}"
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = int(sw * 0.9), int(sh * 0.88)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 3}")
        self.transient(root)

        self.canvas = tk.Canvas(self, bg="#10071c", highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="Wheel: zoom   ·   Drag: pan   ·   Double-click: fit / 100%   ·   Esc: close",
                  style="Muted.TLabel").pack(side="left")
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="right")
        for label, cb in (actions or []):
            ttk.Button(bar, text=label, style="Accent.TButton",
                       command=lambda cb=cb: (cb(), self.destroy())).pack(side="right", padx=(0, 8))

        self.zoom, self.cx, self.cy = 1.0, self.img.width / 2, self.img.height / 2
        self._photo, self._drag, self._job = None, None, None
        self.canvas.bind("<Configure>", lambda e: self.render())
        bind_wheel(self.canvas, self.on_wheel)
        self.canvas.bind("<ButtonPress-1>", lambda e: setattr(self, "_drag", (e.x, e.y)))
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<Double-Button-1>", self.toggle_100)
        self.bind("<Escape>", lambda e: self.destroy())
        dark_title_bar(self)
        self.focus_set()

    def fit(self) -> float:
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        return min(cw / self.img.width, ch / self.img.height)

    def render(self, fast=False):
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return
        s = self.fit() * self.zoom
        vw, vh = cw / s, ch / s  # viewport size in image pixels
        self.cx = min(max(self.cx, min(vw, self.img.width) / 2), self.img.width - min(vw, self.img.width) / 2)
        self.cy = min(max(self.cy, min(vh, self.img.height) / 2), self.img.height - min(vh, self.img.height) / 2)
        x0, y0 = max(0, self.cx - vw / 2), max(0, self.cy - vh / 2)
        x1, y1 = min(self.img.width, self.cx + vw / 2), min(self.img.height, self.cy + vh / 2)
        crop = self.img.crop((int(x0), int(y0), int(x1 + 0.999), int(y1 + 0.999)))
        dw, dh = max(1, round(crop.width * s)), max(1, round(crop.height * s))
        crop = crop.resize((dw, dh), Image.BILINEAR if fast or s > 1 else Image.LANCZOS)
        if crop.mode == "RGBA":
            crop = fit_for_display(crop, (dw, dh))
        self._photo = to_photo(crop)
        self.canvas.delete("all")
        self.canvas.create_image((cw - dw) / 2 if dw < cw else 0, (ch - dh) / 2 if dh < ch else 0,
                                 image=self._photo, anchor="nw")
        self.title(f"{self.base_title}  ·  {s * 100:.0f}%")
        if fast:  # sharpen once interaction pauses
            if self._job:
                self.after_cancel(self._job)
            self._job = self.after(180, self.render)

    def on_wheel(self, e):
        s_old = self.fit() * self.zoom
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        # image point under the cursor stays under the cursor
        px = self.cx + (e.x - cw / 2) / s_old
        py = self.cy + (e.y - ch / 2) / s_old
        self.zoom = min(max(self.zoom * (1.25 if e.delta > 0 else 0.8), 1.0), 8.0 / max(self.fit(), 1e-6))
        s_new = self.fit() * self.zoom
        self.cx = px - (e.x - cw / 2) / s_new
        self.cy = py - (e.y - ch / 2) / s_new
        self.render(fast=True)

    def on_drag(self, e):
        if not self._drag:
            return
        s = self.fit() * self.zoom
        self.cx -= (e.x - self._drag[0]) / s
        self.cy -= (e.y - self._drag[1]) / s
        self._drag = (e.x, e.y)
        self.render(fast=True)

    def toggle_100(self, e):
        f = self.fit()
        if abs(self.zoom - 1.0) < 1e-3 and f < 1:
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            self.cx += (e.x - cw / 2) / f
            self.cy += (e.y - ch / 2) / f
            self.zoom = 1.0 / f
        else:
            self.zoom = 1.0
        self.render()


class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text, self.tip = widget, text, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")

    def show(self, _=None):
        if self.tip:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, bg="#231436", fg="#e5e4e6", padx=8, pady=4, wraplength=360,
                 justify="left", font=("Segoe UI Variable Text", 9)).pack()

    def hide(self, _=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


class _Tee:
    """Writes to the log file and, when there is one (Linux started from a terminal), the console too."""
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, text):
        for s in self.streams:
            try:
                s.write(text)
                s.flush()
            except Exception:
                pass

    def flush(self):
        pass


def _log_to_file():
    r"""The installed app's messages go to glowjob.log (last run) in its data folder: %LOCALAPPDATA%\GlowJob on
    Windows (no console there), ~/.local/share/glowjob on Linux (also printed to the terminal)."""
    import glowpaths
    if not glowpaths.FROZEN:
        return
    try:
        glowpaths.DATA_DIR.mkdir(parents=True, exist_ok=True)
        f = open(glowpaths.DATA_DIR / "glowjob.log", "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = _Tee(f, sys.__stdout__)
        import faulthandler   # a crash in native code (Tk, ONNX Runtime) still leaves the Python stack in the log
        faulthandler.enable(f)
        import onboarding
        print(f"GlowJob {onboarding.version()} - {time.strftime('%Y-%m-%d %H:%M:%S')}")
    except Exception:
        pass


def set_glow_theme(root):
    """The GlowJob ttk theme (glowjob-theme repo): GlowJob colours, phone-like rounded corners."""
    glowjob_ttk.set_theme(root)


def main():
    _log_to_file()
    enable_dpi_awareness()
    try:   # own taskbar group, so Windows shows the GlowJob icon instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("pl.vizcraft.glowjob")
    except Exception:
        pass
    root = tk.Tk(className="glowjob")   # Linux: WM_CLASS, matches the .desktop file's StartupWMClass
    if sys.platform.startswith("linux") and not os.environ.get("XMODIFIERS"):
        # no input method server (XMODIFIERS unset, e.g. a bare X session or Xvfb): Tk's fallback, libX11's local
        # input method, crashes (segfault in XCreateIC) while the window is built. Desktops with ibus/fcitx keep it.
        root.tk.call("tk", "useinputmethods", "0")
    root.title("GlowJob")
    try:
        if sys.platform == "win32":
            root.iconbitmap(default=str(BASE_DIR / "glowjob.ico"))
        else:
            root.iconphoto(True, tk.PhotoImage(file=str(BASE_DIR / "glowjob.png")))
    except Exception:
        pass
    # the model loader points sys.stdout at the app's log panel while it runs, so the checks keep today's stdout
    smoke_out = sys.stdout
    smoke_step = (lambda m: print(f"[smoke] {m}", file=smoke_out, flush=True)) if os.environ.get("GLOWJOB_SMOKE")         else (lambda m: None)
    smoke_step("tk ready")
    set_glow_theme(root)
    smoke_step("theme set")
    root.minsize(1100, 680)
    app = App(root)
    smoke_step("window built")
    dark_title_bar(root)
    try:
        root.state("zoomed")                 # maximised: Windows (and macOS)
    except tk.TclError:
        root.attributes("-zoomed", True)     # X11
    root.app = app
    def startup():
        # first start: the AI models' use restrictions (CreativeML OpenRAIL-M) must be accepted before use
        if not licences.ask_terms(root):
            root.destroy()
            return
        onboarding.download_models(root)   # installed app: this PC's AI models, once
        onboarding.npu_request(root)       # Snapdragon PC without NPU programs: offer a GitHub request, once
        app.ensure_loaded(app.mode_var.get())   # the default mode, ready by the time a photo is picked
    if os.environ.get("GLOWJOB_SMOKE"):   # packaging check: the window opens, the AI runtime loads, then quit
        def smoke():
            import onnxruntime
            app.ensure_loaded(app.mode_var.get())
            smoke_step(f"window ok, onnxruntime {onnxruntime.__version__}, upscaler "
                       f"{'found' if __import__('edit_photo').REALESRGAN_EXE.exists() else 'MISSING'}")
            try:   # HTTPS as the model download does it (certificates found on this system)
                import urllib.request
                import model_download as md
                req = urllib.request.Request(md.url(), headers={"User-Agent": md.USER_AGENT})
                with urllib.request.urlopen(req, timeout=30) as r:
                    smoke_step(f"https ok ({len(md.parse(r.read().decode()))} model files listed, "
                               f"certificates: {os.environ.get('SSL_CERT_FILE', 'default')})")
            except Exception as e:
                smoke_step(f"https FAILED: {e}")

            def shot_and_quit():
                if os.environ.get("GLOWJOB_SMOKE_SHOT"):   # a screenshot of the window, for the build log
                    from PIL import ImageGrab
                    root.update()
                    x, y = root.winfo_rootx(), root.winfo_rooty()
                    ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height())).save(
                        os.environ["GLOWJOB_SMOKE_SHOT"])
                root.destroy()
            root.after(int(os.environ["GLOWJOB_SMOKE"]) * 1000, shot_and_quit)
        root.after(500, smoke)
        smoke_step("main loop")
    else:
        root.after(200, startup)
    root.mainloop()


if __name__ == "__main__":
    main()
