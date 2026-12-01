"""Portrait / Motion blur / Colour pop / Tilt-shift effects on a synthetic photo (no models needed).

Run:  python -m pytest tests/test_effects.py -q
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import effects  # noqa: E402


def scene(w=900, h=600):
    img = Image.new("RGB", (w, h), (40, 60, 90))
    d = ImageDraw.Draw(img)
    for x in range(0, w, 30):
        d.line([(x, 0), (x, h)], fill=(200, 180, 120), width=3)
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rectangle([350, 150, 550, h], fill=255)
    img.paste((210, 150, 120), mask=m)
    for x in range(350, 550, 8):
        d.line([(x, 150), (x, h)], fill=(90, 40, 30), width=2)
    depth = np.full((h, w), 0.2, np.float32)
    depth[np.asarray(m) > 128] = 0.9
    return img, m, depth


def detail(a: np.ndarray) -> float:
    return float(np.abs(np.diff(a.astype(np.float32), axis=1)).mean())


def regions(out, img):
    o, r = np.asarray(img), np.asarray(out)
    return (o[200:, 380:520], r[200:, 380:520]), (o[:, :300], r[:, :300])


def check(out, img):
    assert out.size == img.size and out.mode == "RGB"
    (s0, s1), (b0, b1) = regions(out, img)
    assert np.abs(s0.astype(int) - s1.astype(int)).mean() < 2      # subject untouched
    assert detail(b1) < detail(b0) * 0.5                            # background blurred
    assert abs(float(b1.mean()) - float(b0.mean())) < 12            # exposure kept


def test_portrait():
    img, m, depth = scene()
    check(effects.portrait(img, m, depth, 0.7, 0.5), img)


def test_portrait_without_depth():
    img, m, _ = scene()
    check(effects.portrait(img, m, None, 0.7, 0.5), img)


def test_motion_pan_and_zoom():
    img, m, _ = scene()
    check(effects.motion(img, m, 0.6, 0, "pan"), img)
    check(effects.motion(img, m, 0.6, 0, "zoom"), img)


def test_vertical_pan_keeps_vertical_lines():
    img, m, _ = scene()
    out = effects.motion(img, m, 0.6, 90, "pan")
    (_, _), (b0, b1) = regions(out, img)
    assert detail(b1) > detail(b0) * 0.6   # streaks along the lines leave them mostly intact


def chroma(a: np.ndarray) -> float:
    a = a.astype(np.float32)
    return float((a.max(-1) - a.min(-1)).mean())


def test_colour_pop():
    img, m, _ = scene()
    out = effects.colour_pop(img, m, 0.6)
    assert out.size == img.size and out.mode == "RGB"
    (s0, s1), (b0, b1) = regions(out, img)
    assert np.abs(s0.astype(int) - s1.astype(int)).mean() < 2      # subject keeps its colour
    assert chroma(b0) > 30 and chroma(b1) < 2                       # background black-and-white
    assert abs(float(b1.mean()) - float(b0.mean())) < 25            # roughly the same brightness
    dim = np.asarray(effects.colour_pop(img, m, 1.0))[:, :300]
    assert chroma(dim) < 2 and dim.mean() < b1.mean() - 5          # top of the slider also dims it
    half = np.asarray(effects.colour_pop(img, m, 0.3))[:, :300]
    assert 5 < chroma(half) < chroma(b0)                            # partial


def tilt_scene(w=900, h=600):
    img = Image.new("RGB", (w, h), (60, 120, 60))
    d = ImageDraw.Draw(img)
    for x in range(0, w, 12):
        d.line([(x, 0), (x, h)], fill=(220, 220, 200), width=2)
    depth = np.tile(np.linspace(0.1, 1.0, h, dtype=np.float32)[:, None], (1, w))   # ground plane, near at the bottom
    return img, depth


def test_tilt_shift_band_sharp_edges_blurred():
    img, depth = tilt_scene()
    for dep in (depth, None):
        out = effects.tilt_shift(img, dep, 0.6, 0.5)
        assert out.size == img.size and out.mode == "RGB"
        o, r = np.asarray(img.convert("L")), np.asarray(out.convert("L"))
        mid, top, bot = slice(285, 315), slice(0, 60), slice(540, 600)
        assert detail(r[mid]) > detail(o[mid]) * 0.8                  # focus band stays sharp
        assert detail(r[top]) < detail(o[top]) * 0.4                  # far away: blurred
        assert detail(r[bot]) < detail(o[bot]) * 0.4                  # close up: blurred
    hsv = np.asarray(out.convert("HSV"))[..., 1].astype(float).mean()
    assert hsv > np.asarray(img.convert("HSV"))[..., 1].astype(float).mean()   # richer colour


def test_tilt_blur_map_follows_depth():
    depth = np.full((100, 100), 0.5, np.float32)
    depth[30:36, :10] = 0.95             # something much closer just above the focus band
    b = effects.tilt_blur_map((100, 100), 0.5, depth)
    assert b[50, 75] == 0 and b[33, 5] > 0.9 and b[33, 75] < 0.3 and b[2, 75] > 0.5


def test_tilt_keeps_a_subject_in_the_band_sharp():
    depth = np.full((100, 100), 0.03, np.float32)      # wall behind
    depth[40:80, 30:70] = 0.24                          # car in front, 40 % of the band's width
    b = effects.tilt_blur_map((100, 100), 0.6, depth)
    assert b[60, 50] == 0                                # the car stays sharp


def test_tilt_band_stays_sharp_on_a_frame_filling_subject():
    depth = np.tile(np.linspace(0.2, 1.0, 100, dtype=np.float32)[None], (100, 1))   # depth varies across the band
    b = effects.tilt_blur_map((100, 100), 0.6, depth)
    assert b[53:67].max() == 0
