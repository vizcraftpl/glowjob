"""Portrait / Motion blur effects on a synthetic photo (no models needed).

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
