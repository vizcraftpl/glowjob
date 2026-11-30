"""Builds glow_theme/: a GlowJob-coloured copy of the Sun Valley ttk theme (sv_ttk) used by gui.py.

Sun Valley draws its widgets from a sprite sheet, so the colours live in pixels as well as in dark.tcl.
This recolours both: neutral greys get the GlowJob deep-purple tint (dark greys strongly, light greys
barely, so text stays readable) and the blue accent becomes neon pink. The installed sv_ttk package is
not modified. Re-run after upgrading sv_ttk:   .venv\\Scripts\\python.exe make_glow_theme.py
"""
import colorsys
import re
import shutil
from pathlib import Path

import numpy as np
import sv_ttk
from PIL import Image

SRC = Path(sv_ttk.__file__).parent
OUT = Path(__file__).with_name("glow_theme")

PINK_HUE = 326 / 360        # #ff2ea6
TINT = np.array([0.68, 0.18, 1.30])   # multiplier that turns grey L into the GlowJob purple at that level


def recolor_rgb(rgb: np.ndarray) -> np.ndarray:
    """rgb: (..., 3) floats 0..255 -> recoloured."""
    rgb = rgb.astype(np.float64)
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    out = rgb.copy()

    grey = sat < 0.18
    L = rgb.mean(-1)
    f = (1 - L / 255) ** 2                                   # how much tint: dark = lots, light = almost none
    tinted = np.clip(L[..., None] * TINT, 0, 255)
    g_out = L[..., None] * (1 - f[..., None]) + tinted * f[..., None]
    out[grey] = g_out[grey]

    # blue accents (hue ~170-260 deg) -> neon pink, same brightness
    flat = rgb.reshape(-1, 3) / 255
    hsv = np.array([colorsys.rgb_to_hsv(*p) for p in flat]) if flat.shape[0] < 50 else None
    if hsv is None:   # vectorised hue for images
        r, g, b = flat.T
        mxf, mnf = flat.max(1), flat.min(1)
        d = np.maximum(mxf - mnf, 1e-6)
        h = np.where(mxf == r, ((g - b) / d) % 6, np.where(mxf == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
        hsv = np.stack([h, (mxf - mnf) / np.maximum(mxf, 1e-6), mxf], 1)
    hsv = hsv.reshape(rgb.shape)
    blue = (~grey) & (hsv[..., 0] > 0.47) & (hsv[..., 0] < 0.72)
    if blue.any():
        s = np.maximum(hsv[..., 1], 0.78)
        v = hsv[..., 2]
        pink = np.array([colorsys.hsv_to_rgb(PINK_HUE, si, vi) for si, vi in zip(s[blue], v[blue])]) * 255
        out[blue] = pink
    return np.clip(out, 0, 255)


def recolor_hex(h: str) -> str:
    rgb = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)]], dtype=float)
    r, g, b = recolor_rgb(rgb)[0].round().astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def recolor_text(s: str) -> str:
    # lower-case only: sv_ttk writes its colours in lower case; the upper-case ones set in main() stay as they are
    return re.sub(r"#[0-9a-f]{6}\b", lambda m: recolor_hex(m.group(0)), s)


def round_corners(dark: str) -> str:
    """Corner sizes from round_theme.prepare() (::glow::rb buttons/fields, ::glow::rc cards; Sun Valley's own
    4/5 px if unset). The inner padding stays as it was, so widgets don't grow."""
    head = ("namespace eval ::glow {\n  if {![info exists rb]} {variable rb 4}\n"
            "  if {![info exists rc]} {variable rc 5}\n}\n")
    dark = head + dark
    dark = dark.replace("] -border 4 -sticky nsew", "] -border $::glow::rb -padding 4 -sticky nsew")
    dark = dark.replace("] -border 5 -sticky nsew", "] -border $::glow::rb -padding 5 -sticky nsew")
    dark = dark.replace("] -border 5\n", "] -border $::glow::rb -padding 5\n")          # Combobox.field
    dark = dark.replace("image $I(card) -border 10 -padding 4", "image $I(card) -border $::glow::rc -padding 4")
    dark = dark.replace("image $I(card) -border 5 -padding 4", "image $I(card) -border $::glow::rc -padding 4")
    dark = dark.replace("image $I(card) -border 5 -width 0 -height 0", "image $I(card) -border $::glow::rc -padding 3")
    # round_theme's images are large (a wide middle keeps Tk's tiling fast); without a minimum size of 1 every
    # widget would be at least as big as its image
    for v in ("$::glow::rb", "$::glow::rc"):
        dark = dark.replace(f"-border {v} ", f"-border {v} -width 1 -height 1 ")
    return dark


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns("__pycache__", "*.py", "py.typed", "*light*"))
    sv = (SRC / "sv.tcl").read_text(encoding="utf-8")
    sv = sv.replace("source [file join [file dirname [info script]] theme light.tcl]\n", "")
    (OUT / "sv.tcl").write_text(recolor_text(sv), encoding="utf-8")

    dark = (SRC / "theme" / "dark.tcl").read_text(encoding="utf-8")
    dark = dark.replace('-selbg   "#2f60d8"', '-selbg   "#8F2BFF"')          # selection: logo violet
    dark = dark.replace('-accent  "#57c8ff"', '-accent  "#FF2EA6"')
    # text on the (now pink) accent buttons: white instead of black
    dark = dark.replace('Accent.TButton -padding {8 2 8 3} -anchor center -foreground "#000000"',
                        'Accent.TButton -padding {8 2 8 3} -anchor center -foreground "#FFFFFF"')
    dark = dark.replace('selected "#000000"', 'selected "#FFFFFF"')
    dark = recolor_text(dark)                                                   # (upper-case hexes above are kept)
    dark = round_corners(dark)                                                  # see round_theme.py
    (OUT / "theme" / "dark.tcl").write_text(dark, encoding="utf-8")

    im = np.array(Image.open(SRC / "theme" / "spritesheet_dark.png").convert("RGBA"))
    im[..., :3] = recolor_rgb(im[..., :3]).round().astype(np.uint8)
    Image.fromarray(im).save(OUT / "theme" / "spritesheet_dark.png")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
