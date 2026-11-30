"""Rounded corners like the phone app (cards 12 dp, buttons, fields and tiles 8 dp).

Sun Valley draws buttons, fields and cards from small fixed-size sprites with 4-5 px corners, which nearly
vanish on a 150-200 % display. prepare() tells glow_theme/theme/dark.tcl how big the corners will be (its
-border values), apply() redraws those sprites at the display scale with the new radius. rounded() and
round_image() are for the GUI's own canvas tiles and previews.
"""
import base64
import io
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

BUTTON_DP, CARD_DP = 8, 12
THEME = Path(__file__).resolve().parent / "glow_theme" / "theme"
# sprites drawn as rounded boxes, and which radius they get
ROUNDED = {"button": BUTTON_DP, "textbox": BUTTON_DP, "card": CARD_DP}
SS = 4   # supersampling for smooth edges
# Tk fills a widget by tiling the part of the image between the borders, so keep that part wide: with a few
# px it draws thousands of copies per redraw and the window crawls (tens of seconds to start)
MIDDLE = 128


def radii(scale: float) -> tuple[int, int]:
    return round(BUTTON_DP * scale), round(CARD_DP * scale)


def prepare(root, scale: float):
    """Before sv_ttk.set_theme(): the corner sizes dark.tcl uses for its 9-slice borders."""
    rb, rc = radii(scale)
    root.tk.eval(f"namespace eval ::glow {{ variable rb {rb}; variable rc {rc} }}")


def sd_round_box(x, y, w, h, r):
    """Signed distance to a w x h box with corner radius r (negative inside); x, y measured from its centre."""
    qx = np.abs(x) - w / 2 + r
    qy = np.abs(y) - h / 2 + r
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    return outside + np.minimum(np.maximum(qx, qy), 0) - r


def _grid(w, h):
    ys, xs = np.mgrid[0:h * SS, 0:w * SS].astype(np.float32)
    return (xs + 0.5) / SS - w / 2, (ys + 0.5) / SS - h / 2


def _down(a, w, h):
    """Averages the SS x SS samples back to pixels."""
    return a.reshape(h, SS, w, SS, *a.shape[2:]).mean((1, 3))


def _edge_field(w: int, h: int, r: float, reach: float, f, inside: float) -> np.ndarray:
    """f(depth in from the rounded edge) averaged per pixel, for a w x h box. Only one corner patch is
    supersampled; the other corners are its mirror images, the straight edges copies of its last row/column and
    the middle is `inside` - a full-size preview costs a few ms instead of seconds."""
    c = int(min(np.ceil(max(r, reach)) + 2, w // 2, h // 2))
    out = np.full((h, w), inside, np.float32)
    if c <= 0:
        return out
    ys, xs = np.mgrid[0:c * SS, 0:c * SS].astype(np.float32)
    x, y = (xs + 0.5) / SS - w / 2, (ys + 0.5) / SS - h / 2          # the top-left corner, box-centred
    p = _down(f(-sd_round_box(x, y, w, h, r)).astype(np.float32), c, c)
    out[:c, :c], out[:c, w - c:] = p, p[:, ::-1]
    out[h - c:, :c], out[h - c:, w - c:] = p[::-1], p[::-1, ::-1]
    out[:c, c:w - c], out[h - c:, c:w - c] = p[:, -1:], p[::-1, -1:]  # straight edges
    out[c:h - c, :c], out[c:h - c, w - c:] = p[-1:, :], p[-1:, ::-1]
    return out


@lru_cache(maxsize=128)
def rounded(w: int, h: int, r: float) -> np.ndarray:
    """Coverage (0..1, h x w) of a rounded box filling w x h. Cached: don't modify the result."""
    m = _edge_field(w, h, r, 1, lambda d: np.clip(d, 0, 1), 1.0)
    m.flags.writeable = False
    return m


@lru_cache(maxsize=128)
def ring(w: int, h: int, r: float, width: float) -> np.ndarray:
    """Coverage of a rounded outline `width` px thick along the edge of w x h. Cached: don't modify it."""
    m = _edge_field(w, h, r, width, lambda d: (d >= 0) & (d < width), 0.0)
    m.flags.writeable = False
    return m


def round_image(img: Image.Image, r: float, bg: str) -> Image.Image:
    """img with rounded corners on a solid bg colour (RGB)."""
    w, h = img.size
    m = Image.fromarray((rounded(w, h, r) * 255).round().astype(np.uint8), "L")
    out = Image.new("RGB", (w, h), bg)
    out.paste(img.convert("RGB"), (0, 0), m)
    return out


def redraw_sprite(sprite: np.ndarray, r: int, scale: float) -> np.ndarray:
    """A Sun Valley box sprite (RGBA) redrawn as a (2r+MIDDLE)-px square with radius r.

    Each pixel takes the colour the original has at the same depth in from the nearest edge (so 1 px strokes,
    the darker bottom edge and focus rings keep their look, scaled with the display) and the centre colour
    further in."""
    h0, w0 = sprite.shape[:2]
    depth = min(w0, h0) // 2 - 1
    cy, cx = h0 // 2, w0 // 2
    prof = {"top": sprite[:depth, cx], "bottom": sprite[::-1][:depth, cx],
            "left": sprite[cy, :depth], "right": sprite[cy, ::-1][:depth]}
    centre = sprite[cy, cx].astype(np.float32)
    n = 2 * r + MIDDLE
    x, y = _grid(n, n)
    d = -sd_round_box(x, y, n, n, r)                       # depth in from the rounded edge
    k = np.clip((d / max(scale, 1)).astype(int), 0, depth)  # same depth in the original's pixels
    side = np.argmin(np.stack([y + n / 2, n / 2 - y, x + n / 2, n / 2 - x]), 0)
    out = np.empty((*d.shape, 4), np.float32)
    out[:] = centre
    for i, s in enumerate(("top", "bottom", "left", "right")):
        p = np.vstack([prof[s].astype(np.float32), centre[None]])
        sel = side == i
        out[sel] = p[k[sel]]
    out[d < 0] = 0
    # average with premultiplied alpha, so transparent samples don't darken the edge
    a = out[..., 3:4] / 255
    rgb, al = _down(out[..., :3] * a, n, n), _down(a, n, n)
    return np.concatenate([rgb / np.maximum(al, 1e-6), al * 255], -1).round().clip(0, 255).astype(np.uint8)


def _sprites():
    txt = (THEME / "sprites_dark.tcl").read_text(encoding="utf-8")
    return {m[0]: tuple(map(int, m[1:])) for m in re.findall(r"([\w-]+) (\d+) (\d+) (\d+) (\d+)", txt)}


def apply(root, scale: float):
    """After sv_ttk.set_theme(): replaces the button, field and card images with rounder ones."""
    sheet = np.array(Image.open(THEME / "spritesheet_dark.png").convert("RGBA"))
    rb, rc = radii(scale)
    for name, (x, y, w, h) in _sprites().items():
        kind = name.split("-")[0]
        if kind not in ROUNDED:
            continue
        r = rc if kind == "card" else rb
        img = redraw_sprite(sheet[y:y + h, x:x + w], r, scale)
        buf = io.BytesIO()
        Image.fromarray(img, "RGBA").save(buf, "PNG")
        tkname = root.tk.eval(f"set ttk::theme::sv_dark::I({name})")
        root.tk.call(tkname, "blank")
        root.tk.call(tkname, "configure", "-width", 0, "-height", 0, "-format", "png",
                     "-data", base64.b64encode(buf.getvalue()).decode())
