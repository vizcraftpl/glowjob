"""Checks glow_engine's torch-free pieces against the reference implementations (diffusers / transformers / Java).

Run:  .venv\\Scripts\\python.exe -m pytest tests -q      (needs the tooling packages: diffusers, transformers)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import glow_engine as ge  # noqa: E402

PROMPTS = [
    "",
    "beautiful woman, detailed face, sunshine from window",
    "Golden hour, warm sunlight; RIM light!! 35mm photo, f/1.8 — café, naïve 'quote' don't",
    "a   lot   of    spaces\tand\nnewlines, numbers 1234 and 3.14, emoji 🌅 and ümlauts",
    "word " * 100,   # longer than 77 tokens: truncated
]


def test_tokenizer_matches_transformers():
    from transformers import CLIPTokenizer
    ref = CLIPTokenizer.from_pretrained("SG161222/Realistic_Vision_V5.1_noVAE", subfolder="tokenizer",
                                        local_files_only=True)   # SD 1.5's own tokenizer config
    tok = ge.ClipTokenizer()
    for p in PROMPTS:
        want = ref(p, padding="max_length", max_length=77, truncation=True).input_ids
        got = tok.encode(p)[0].tolist()
        # transformers pads with the EOS id for SD's tokenizer config, same as the phone/engine
        assert got == want, p


@pytest.mark.parametrize("steps", [1, 2, 8, 20, 25])
@pytest.mark.parametrize("strength", [0.9, 0.95, 1.0])
def test_scheduler_matches_diffusers(steps, strength):
    import torch
    from diffusers import DPMSolverMultistepScheduler
    ref = DPMSolverMultistepScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                      num_train_timesteps=1000, algorithm_type="dpmsolver++", solver_type="midpoint",
                                      use_karras_sigmas=True, steps_offset=1)
    ref.set_timesteps(steps)
    t_start = max(steps - min(int(steps * strength), steps), 0)
    if t_start >= steps:
        pytest.skip("strength leaves no steps to run")
    ref.set_begin_index(t_start)
    ours = ge.DpmSolver(steps)
    ours.step_index = t_start
    assert ours.timesteps.tolist() == ref.timesteps.tolist()

    rng = np.random.default_rng(steps)
    x0 = rng.standard_normal((1, 4, 8, 6)).astype(np.float32)
    noise = rng.standard_normal(x0.shape).astype(np.float32)
    a = ours.add_noise(x0, noise, t_start)
    b = ref.add_noise(torch.from_numpy(x0), torch.from_numpy(noise), ref.timesteps[t_start:t_start + 1]).numpy()
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
    for t in ref.timesteps[t_start:]:
        eps = rng.standard_normal(x0.shape).astype(np.float32)
        a = ours.step(eps, a)
        b = ref.step(torch.from_numpy(eps), t, torch.from_numpy(b)).prev_sample.numpy()
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def test_java_random_matches_java():
    # java.util.Random(42): nextDouble() x2 then nextGaussian() x3 (values from the JDK)
    r = ge.JavaRandom(42)
    assert r.next_double() == pytest.approx(0.7275636800328681, abs=1e-15)
    assert r.next_double() == pytest.approx(0.6832234717598454, abs=1e-15)
    g = ge.JavaRandom(42)
    assert [round(g.next_gaussian(), 12) for _ in range(3)] == [
        round(v, 12) for v in (1.1419053154730547, 0.9194079489827879, -0.9498666368908959)]
    h = ge.JavaRandom(-7)   # negative seeds (the app's seeds are longs)
    assert [round(h.next_gaussian(), 12) for _ in range(2)] == [
        round(v, 12) for v in (-1.1860262593274535, 0.8896355203316739)]


def test_light_falloff_shapes():
    f = ge.light_falloff(48, 64, "top_left")
    assert f.shape == (64, 48) and f[0, 0] == pytest.approx(1) and f[-1, -1] == pytest.approx(0)
    assert np.all(ge.light_falloff(8, 8, "none") == 0.5)


def test_sd_size_matches_phone():
    assert ge.sd_size(2304, 4096, 512) == (320, 512)
    assert ge.sd_size(4096, 3072, 768) == (768, 576)
    assert ge.sd_size(3000, 3000, 512) == (512, 512)
