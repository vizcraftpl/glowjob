"""Object eraser (eraser.py): regions, crops and pasting, with the model replaced by a stub (no model needed).
With models/eraser/migan_512.onnx present, test_real_model_fills_a_gradient also checks the real MI-GAN fill."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eraser  # noqa: E402


@pytest.fixture
def stub(monkeypatch):
    calls = []

    def fill(rgb, hole):
        assert rgb.shape == (512, 512, 3) and hole.shape == (512, 512) and hole.any()
        calls.append(hole.mean())
        return np.full_like(rgb, 77.0)

    monkeypatch.setattr(eraser, "fill_tile", fill)
    monkeypatch.setattr(eraser, "session", lambda: (None, "stub"))
    return calls


def _photo(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    return Image.fromarray(np.stack([xx * 255 // w, yy * 255 // h, 0 * xx + 128], -1).astype(np.uint8))


def test_separate_strokes_are_separate_regions():
    m = np.zeros((2000, 3000), bool)
    m[400:600, 400:600] = True
    m[1500:1900, 2500:2700] = True
    boxes = eraser.regions(m, 40)
    assert len(boxes) == 2
    for x0, y0, x1, y1 in boxes:
        assert x0 >= 0 and y0 >= 0 and x1 <= 3000 and y1 <= 2000


def test_close_strokes_merge():
    m = np.zeros((1000, 1000), bool)
    m[100:200, 100:200] = True
    m[100:200, 215:300] = True
    assert len(eraser.regions(m, 20)) == 1


def test_context_square_stays_inside_and_has_context():
    x, y, s = eraser.context_square((10, 10, 60, 60), 4000, 3000)
    assert (x, y, s) == (0, 0, 512)
    x, y, s = eraser.context_square((3900, 2900, 4000, 3000), 4000, 3000)
    assert x + s == 4000 and y + s == 3000
    x, y, s = eraser.context_square((0, 0, 1500, 1500), 4000, 3000)
    assert s == 3000


def test_only_the_painted_area_changes(stub):
    img = _photo(1600, 1200)
    mask = Image.new("L", img.size)
    ImageDraw.Draw(mask).rectangle([500, 400, 700, 600], fill=255)
    out = np.asarray(eraser.erase(img, mask)).astype(int)
    src = np.asarray(img).astype(int)
    assert len(stub) == 1
    assert (out[420:580, 520:680] == 77).all()                 # filled
    assert (out[:300] == src[:300]).all()                     # far away: untouched
    assert (out[:, 900:] == src[:, 900:]).all()


def test_small_photo_and_edge_strokes(stub):
    img = _photo(300, 200)   # smaller than the model's tile: mirrored context
    mask = Image.new("L", (600, 400))   # any mask size: scaled to the photo
    ImageDraw.Draw(mask).rectangle([0, 0, 80, 80], fill=255)
    out = eraser.erase(img, mask)
    assert out.size == (300, 200)
    assert np.asarray(out)[5, 5].tolist() == [77, 77, 77]


def test_empty_mask_returns_the_photo(stub):
    img = _photo(640, 480)
    assert np.array_equal(np.asarray(eraser.erase(img, Image.new("L", img.size))), np.asarray(img))
    assert stub == []


@pytest.mark.skipif(not eraser.MODEL.exists(), reason="eraser model not exported (export_eraser.py)")
def test_real_model_fills_a_gradient():
    eraser.release()
    img = _photo(1024, 768)
    truth = np.asarray(img).astype(float)
    ImageDraw.Draw(img).ellipse([300, 300, 450, 450], fill=(255, 0, 0))
    mask = Image.new("L", img.size)
    ImageDraw.Draw(mask).ellipse([290, 290, 460, 460], fill=255)
    out = np.asarray(eraser.erase(img, mask)).astype(float)
    assert np.abs(out[310:440, 310:440] - truth[310:440, 310:440]).mean() < 8   # the red disc is gone
