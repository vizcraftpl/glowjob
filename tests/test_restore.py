"""Denoise / Low-light fix maths (restore.py), without the models.  Run:  python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import restore  # noqa: E402


class Fake:
    """Stands in for an ONNX session: identity (denoise) or a constant curve map (low light)."""

    def __init__(self, out=None):
        self.out = out
        self.calls = []

    def get_inputs(self):
        return [type("I", (), {"name": "image", "type": "tensor(float)"})()]

    def run(self, _names, feed):
        x = feed["image"]
        self.calls.append(x.shape)
        return [x.copy() if self.out is None else np.full_like(x, self.out)]


def test_denoise_tiles_cover_every_pixel_exactly(monkeypatch):
    fake = Fake()
    monkeypatch.setitem(restore._sessions, "denoise", (fake, "test", 256))
    rgb = np.random.default_rng(1).random((300, 517, 3), dtype=np.float32)
    out = restore.denoise_array(rgb)
    assert out.shape == rgb.shape
    assert np.abs(out - rgb).max() < 1e-5            # identity model -> identical image, no seams
    assert all(s == (1, 3, 256, 256) for s in fake.calls)


def test_denoise_small_image_and_strength(monkeypatch):
    monkeypatch.setitem(restore._sessions, "denoise", (Fake(0.5), "test", 256))
    rgb = np.zeros((40, 30, 3), np.float32)
    assert np.allclose(restore.denoise_array(rgb, 0.5), 0.25)


def test_curves_brighten_dark_pixels_and_keep_black_and_white():
    x = np.array([[[0.0, 0.1, 1.0]]], np.float32)
    out = restore.apply_curves(x, np.full_like(x, -0.8))
    assert out[0, 0, 0] == 0 and abs(out[0, 0, 2] - 1) < 1e-6
    assert out[0, 0, 1] > 0.3
    assert np.allclose(restore.apply_curves(x, np.full_like(x, -0.8), strength=0), x)


def test_lowlight_runs_curve_net_at_256(monkeypatch):
    fake = Fake(-0.5)
    monkeypatch.setitem(restore._sessions, "lowlight", (fake, "test", None))
    r = restore.curves_for(np.full((90, 160, 3), 0.1, np.float32))
    assert fake.calls == [(1, 3, 256, 256)] and r.shape == (90, 160, 3) and np.allclose(r, -0.5)
