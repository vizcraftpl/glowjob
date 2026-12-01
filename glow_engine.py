"""GlowJob's IC-Light engine: Stable Diffusion 1.5 + IC-Light on ONNX Runtime only (no torch / diffusers).

Same pipeline as the phone app (glowjob-android Diffusion.kt / ClipTokenizer.kt), so a given seed draws the same
noise on both. Model sets, best first:
  * Snapdragon NPU programs (models/unet_npu, models/vae_npu): fixed canvases, compiled per chip.
  * NVIDIA GPU models (models/nvidia, export_nvidia_models.py): fp16 portable set on CUDA (onnxruntime-gpu).
  * Portable models (models/portable, export_portable_models.py): any size, any ONNX Runtime backend.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

# official Windows builds of ONNX Runtime log usage events through Windows' diagnostics (ETW) by default: off
try:
    ort.disable_telemetry_events()
except Exception:
    pass

from glowpaths import APP_DIR as BASE_DIR, MODELS_DIR   # noqa: E402  (models: repo or user profile)
ICLIGHT_PATH = MODELS_DIR / "iclight_sd15_fc.safetensors"   # tooling only (sd_torch.py)
PORTABLE_DIR = MODELS_DIR / "portable"
UNET_NPU_DIR = MODELS_DIR / "unet_npu"
VAE_NPU_DIR = MODELS_DIR / "vae_npu"
SCALING = 0.18215
NPU_OPTS = {"htp_performance_mode": "burst", "enable_htp_fp16_precision": "1"}

ort.set_default_logger_severity(4)   # hide native warnings; real failures still raise


def _first(*paths: Path) -> Path:
    return next((p for p in paths if p.exists()), paths[0])


TEXT_ENCODER = _first(PORTABLE_DIR / "text_encoder.onnx", MODELS_DIR / "phone" / "text_encoder.onnx")
TOKENIZER_DIR = _first(PORTABLE_DIR / "tokenizer", MODELS_DIR / "phone" / "tokenizer")
# fp16 portable set for GPUs (export_nvidia_models.py): CUDA (onnxruntime-gpu) or DirectML (the x64 installer).
# models/gpu is the downloaded set; models/nvidia the name older exports used.
GPU_DIR = _first(MODELS_DIR / "gpu", MODELS_DIR / "nvidia")
NVIDIA_DIR = GPU_DIR   # old name


# =========================================================================== CLIP tokenizer
class ClipTokenizer:
    """CLIP BPE tokenizer; same ids as transformers' CLIPTokenizer for SD 1.5 prompts."""
    BOS, EOS = 49406, 49407

    def __init__(self, folder: Path = TOKENIZER_DIR):
        import regex   # \p{L} / \p{N} classes (re has none)
        self.encoder = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        lines = (folder / "merges.txt").read_text(encoding="utf-8").split("\n")[1:49152 - 256 - 2 + 1]
        self.ranks = {tuple(l.split()): i for i, l in enumerate(lines) if len(l.split()) == 2}
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs, n = bs[:], 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        self.byte_enc = {b: chr(c) for b, c in zip(bs, cs)}
        self.pat = regex.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
                                 regex.IGNORECASE)
        self.cache: dict[str, list[str]] = {}

    def _bpe(self, token: str) -> list[str]:
        if token in self.cache:
            return self.cache[token]
        word = list(token[:-1]) + [token[-1] + "</w>"]
        while len(word) > 1:
            pairs = [(self.ranks.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(word, word[1:]))]
            rank, _ = min(pairs)
            if rank == 1 << 30:
                break
            first, second = next((word[i], word[i + 1]) for r, i in pairs if r == rank)
            new, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new.append(first + second); i += 2
                else:
                    new.append(word[i]); i += 1
            word = new
        self.cache[token] = word
        return word

    def encode(self, text: str, max_len: int = 77) -> np.ndarray:
        ids = [self.BOS]
        clean = re.sub(r"\s+", " ", text).strip().lower()
        for m in self.pat.findall(clean):
            tok = "".join(self.byte_enc[b] for b in m.encode("utf-8"))
            ids += [self.encoder[t] for t in self._bpe(tok) if t in self.encoder]
        out = np.full((1, max_len), self.EOS, dtype=np.int64)
        n = min(len(ids), max_len - 1)
        out[0, :n] = ids[:n]
        return out


# =========================================================================== scheduler
class DpmSolver:
    """diffusers' DPMSolverMultistepScheduler as used here: dpmsolver++, midpoint, order 2, Karras sigmas,
    epsilon prediction, scaled_linear betas 0.00085..0.012 over 1000 steps, final sigma 0."""

    def __init__(self, steps: int):
        n = 1000
        betas = np.linspace(math.sqrt(0.00085), math.sqrt(0.012), n, dtype=np.float64) ** 2
        cum = np.cumprod(1 - betas)
        all_sig = np.sqrt((1 - cum) / cum)
        log_sig = np.log(all_sig)
        rho, s_min, s_max = 7.0, all_sig[0], all_sig[-1]
        ramp = np.linspace(0, 1, steps) if steps > 1 else np.zeros(1)
        kar = (s_max ** (1 / rho) + ramp * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho
        self.timesteps = np.array([round(self._sigma_to_t(s, log_sig)) for s in kar], dtype=np.int64)
        self.sigmas = np.append(kar, 0.0)
        self.step_index = 0
        self._prev_x0 = None
        self._lower_order_nums = 0

    @staticmethod
    def _sigma_to_t(sigma, log_sig):
        ls = math.log(max(sigma, 1e-10))
        low = min(int(np.nonzero(ls - log_sig >= 0)[0].max(initial=0)), len(log_sig) - 2)
        lo, hi = log_sig[low], log_sig[low + 1]
        w = min(max((lo - ls) / (lo - hi), 0.0), 1.0)
        return (1 - w) * low + w * (low + 1)

    @staticmethod
    def _alpha_sigma(s):
        a = 1 / math.sqrt(s * s + 1)
        return a, s * a

    def add_noise(self, x0: np.ndarray, noise: np.ndarray, begin: int) -> np.ndarray:
        a, s = self._alpha_sigma(self.sigmas[begin])
        return (a * x0 + s * noise).astype(np.float32)

    def step(self, eps: np.ndarray, sample: np.ndarray) -> np.ndarray:
        i = self.step_index
        a0, s0 = self._alpha_sigma(self.sigmas[i])
        x0 = (sample.astype(np.float64) - s0 * eps) / a0
        sig_t = self.sigmas[i + 1]
        at, st = self._alpha_sigma(sig_t)
        l0 = math.log(a0) - math.log(s0)
        first_order = self._lower_order_nums < 1 or i == len(self.timesteps) - 1
        if first_order:
            h = (math.inf if sig_t == 0 else math.log(at) - math.log(st)) - l0
            out = (st / s0) * sample - at * (math.exp(-h) - 1.0) * x0
        else:
            a1, s1 = self._alpha_sigma(self.sigmas[i - 1])
            h = math.log(at) - math.log(st) - l0
            r0 = (l0 - (math.log(a1) - math.log(s1))) / h
            k2 = at * (math.exp(-h) - 1.0)
            out = (st / s0) * sample - k2 * x0 - 0.5 * k2 * (1.0 / r0) * (x0 - self._prev_x0)
        self._prev_x0 = x0
        self._lower_order_nums = min(self._lower_order_nums + 1, 2)
        self.step_index += 1
        return out.astype(np.float32)


class JavaRandom:
    """java.util.Random (LCG + polar nextGaussian) so a seed gives the same noise as the phone app."""
    _MUL, _MASK = 0x5DEECE66D, (1 << 48) - 1

    def __init__(self, seed: int):
        self.seed = (seed ^ self._MUL) & self._MASK
        self._next_gaussian = None

    def _next(self, bits: int) -> int:
        self.seed = (self.seed * self._MUL + 0xB) & self._MASK
        return self.seed >> (48 - bits)

    def next_double(self) -> float:
        return ((self._next(26) << 27) + self._next(27)) * (1.0 / (1 << 53))

    def next_gaussian(self) -> float:
        if self._next_gaussian is not None:
            g, self._next_gaussian = self._next_gaussian, None
            return g
        while True:
            v1, v2 = 2 * self.next_double() - 1, 2 * self.next_double() - 1
            s = v1 * v1 + v2 * v2
            if 0 < s < 1:
                break
        mul = math.sqrt(-2 * math.log(s) / s)
        self._next_gaussian = v2 * mul
        return v1 * mul

    def gaussians(self, n: int) -> np.ndarray:
        return np.array([self.next_gaussian() for _ in range(n)], dtype=np.float32)


# =========================================================================== hardware / sessions
_qnn = None


def qnn_devices() -> dict:
    """Registers the Qualcomm QNN plugin once (if installed) and returns {'npu': dev, 'gpu': dev}."""
    global _qnn
    if _qnn is not None:
        return _qnn
    found = {}
    if os.environ.get("GLOWJOB_NO_NPU"):   # behave like a machine without a Snapdragon NPU (testing)
        _qnn = found
        return found
    try:
        import onnxruntime_qnn as qnn
        try:
            from glowpaths import ascii_path   # the plugin cannot load from a non-ASCII path
            ort.register_execution_provider_library(qnn.get_ep_name(), str(ascii_path(Path(qnn.get_library_path()))))
        except Exception as e:   # already registered in this process
            if "already" not in str(e).lower():
                raise
        for d in ort.get_ep_devices():
            if d.ep_name == "QNNExecutionProvider":
                if d.device.type == ort.OrtHardwareDeviceType.NPU:
                    found["npu"] = d
                elif d.device.type == ort.OrtHardwareDeviceType.GPU:
                    found["gpu"] = d
    except ImportError:
        pass
    except Exception as e:
        print(f"[QNN] Plugin not available ({e})")
    _qnn = found
    return found


def cpu_session(path: Path, threads: int | None = None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads or os.cpu_count() or 8
    # no arena / memory patterns: big models keep ~3x less memory and run as fast or faster (measured on the UNet)
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


_gpu = None


DML_MIN_MB = 3500   # the fp16 UNet is 1.7 GB; integrated GPUs (shared memory, ~2.6 s/step on Iris Xe) stay off


def _nvidia_smi() -> tuple[str, int]:
    """(name, memory in MB) of the first NVIDIA GPU from the driver's nvidia-smi, ("", 0) without one."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if out.returncode == 0 and out.stdout.strip():
            name, mb = out.stdout.strip().splitlines()[0].rsplit(",", 1)
            return name.strip(), int(float(mb))
    except Exception:
        pass
    return "", 0


def _dml_mb(d) -> int:
    m = re.match(r"(\d+)\s*MB", d.device.metadata.get("DxgiVideoMemory", ""))
    return int(m.group(1)) if m else 0


def gpu_device() -> dict | None:
    """The GPU the AI models use, or None: {"ep": "cuda"|"dml", "name", "device_id"}.
    CUDA: an NVIDIA GPU with onnxruntime-gpu (CUDA/cuDNN from pip, or downloaded next to the models).
    DirectML: the biggest discrete DirectX 12 GPU with at least DML_MIN_MB of its own memory (onnxruntime-directml,
    the x64 installer): NVIDIA, AMD or Intel Arc. GLOWJOB_NO_GPU=1 hides the GPU (testing)."""
    global _gpu
    if _gpu is not None:
        return _gpu or None
    _gpu = {}
    if os.environ.get("GLOWJOB_NO_GPU"):
        return None
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        try:
            if hasattr(ort, "preload_dlls"):   # CUDA / cuDNN DLLs from the nvidia-* pip packages, if installed
                ort.preload_dlls()
            name, mb = _nvidia_smi()
            if name:
                _gpu = {"ep": "cuda", "name": name, "device_id": 0, "mb": mb}
        except Exception as e:
            print(f"[CUDA] Not available ({e})")
    if not _gpu and "DmlExecutionProvider" in avail and hasattr(ort, "get_ep_devices"):
        try:
            devs = [d for d in ort.get_ep_devices() if d.ep_name == "DmlExecutionProvider"
                    and d.device.metadata.get("Discrete") == "1" and _dml_mb(d) >= DML_MIN_MB]
            if devs:
                d = max(devs, key=_dml_mb)
                _gpu = {"ep": "dml", "name": d.device.metadata.get("Description", "GPU"),
                        "device_id": int(d.device.metadata.get("DxgiAdapterNumber", 0)), "mb": _dml_mb(d)}
        except Exception as e:
            print(f"[DirectML] Not available ({e})")
    if _gpu:
        print(f"[GPU] {_gpu['name']} ({'CUDA' if _gpu['ep'] == 'cuda' else 'DirectML'})")
    return _gpu or None


def gpu_available() -> bool:
    """A GPU for the AI models (gpu_device)."""
    return gpu_device() is not None


def gpu_tight() -> bool:
    """A GPU under 8 GB: sessions keep their working memory, and the cut-out's (1024 px) beside IC-Light's overfills
    a 4 GB card (UNet 0.32 -> 1.1 s/step on DirectML, 0.2 -> 3 s on CUDA). The cut-out is then closed after use and
    depth runs on the CPU (~0.3 s)."""
    d = gpu_device()
    return bool(d) and d.get("mb", 0) < 8000


def gpu_name(default: str = "GPU") -> str:
    d = gpu_device()
    return d["name"] if d else default


def gpu_session(path: Path, warmup: bool = True) -> ort.InferenceSession:
    dev = gpu_device()   # (CUDA: loads the CUDA / cuDNN DLLs first)
    if dev is None:
        raise RuntimeError("no GPU for the AI models")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if dev["ep"] == "cuda":
        ep = ("CUDAExecutionProvider",
              {"cudnn_conv_algo_search": "HEURISTIC",          # EXHAUSTIVE re-tunes for every new working size
               "arena_extend_strategy": "kSameAsRequested"})   # 4 GB laptop GPUs: grow only as much as needed
    else:
        so.enable_mem_pattern = False   # DirectML needs these two
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        ep = ("DmlExecutionProvider", {"device_id": str(dev["device_id"])})
    s = ort.InferenceSession(str(path), so, providers=[ep, "CPUExecutionProvider"])
    if s.get_providers()[0] != ep[0]:   # CUDA/cuDNN DLLs missing: ORT fell back to the CPU
        raise RuntimeError(f"{ep[0]} could not start (CUDA: CUDA 12 / cuDNN 9 libraries not found)")
    if warmup and dev["ep"] == "cuda":   # DirectML: a small first run makes every later, bigger one far slower
        _warm_up(s)                       # (measured: UNet 768 1.1 s -> 59 s per step)
    return s


def _warm_up(s: ort.InferenceSession):
    """One small run right after opening. If the first run is a full-size one, the CUDA arena fragments and, on a
    4 GB GPU, fills it: every later run then takes 3-7x longer (measured: denoise tile 2.8 s -> 0.7 s, IC-Light UNet
    first step 3.3 s -> 0.7 s). Dynamic dims get 1 for the batch (first) axis, 64 elsewhere; fixed dims are kept."""
    feed = {}
    for i in s.get_inputs():
        shape = [d if isinstance(d, int) else (1 if k == 0 else 64) for k, d in enumerate(i.shape)]
        dt = {"tensor(float16)": np.float16, "tensor(int64)": np.int64, "tensor(int32)": np.int32}.get(i.type, np.float32)
        feed[i.name] = np.zeros(shape, dt)
    try:
        s.run(None, feed)
    except Exception as e:   # a model with stricter shape rules: no warm-up, still usable
        print(f"[GPU] warm-up skipped ({str(e).splitlines()[0][:100]})")


def nvidia_ready() -> bool:
    return gpu_available() and all((GPU_DIR / f"{p}.onnx").exists() for p in ("unet", "vae_enc", "vae_dec"))


def npu_session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.add_provider_for_devices([qnn_devices()["npu"]], NPU_OPTS)
    return ort.InferenceSession(str(path), so)


def gpu_providers() -> list:
    """ONNX Runtime GPU backends in this build, best first: CUDA (NVIDIA, onnxruntime-gpu) and DirectML (any DirectX 12
    GPU, NVIDIA included, onnxruntime-directml). Empty with the plain CPU build. GLOWJOB_NO_GPU hides them (testing)."""
    if os.environ.get("GLOWJOB_NO_GPU"):
        return []
    avail = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in avail]


def npu_program(src: Path, ctx: Path, dims: dict) -> ort.InferenceSession:
    """NPU session from a program compiled on this PC: `ctx` (EP context, .npu_ctx.onnx + _qnn.bin). The first call
    compiles `src` with its free dimensions fixed to `dims` (the NPU needs fixed sizes); later calls just load it.
    A program that no longer loads (new QNN driver / plugin) is compiled again once. Raises if the NPU can't run it."""
    dev = qnn_devices()["npu"]
    from glowpaths import ascii_path   # the QNN plugin can't open programs in non-ASCII paths
    ctx.parent.mkdir(parents=True, exist_ok=True)   # QNN doesn't create the folder: no program, "Failed to open context cache file"
    ctx = ascii_path(ctx.parent) / ctx.name
    binf = ctx.with_name(ctx.name.removesuffix(".onnx") + "_qnn.bin")
    failed = ctx.with_suffix(".failed")   # a compile that failed with this ONNX Runtime isn't retried on every start
    if failed.exists() and failed.read_text(encoding="utf-8").split("\n")[0] == ort.__version__:
        raise RuntimeError(f"{src.name} failed to compile for the NPU before (delete {failed.name} to retry)")

    def load():
        so = ort.SessionOptions()
        so.add_provider_for_devices([dev], NPU_OPTS)
        return ort.InferenceSession(str(ctx), so)

    if ctx.exists() and binf.exists():
        try:
            return load()
        except Exception as e:
            print(f"[NPU] {ctx.name} no longer loads, compiling again ({str(e).splitlines()[0][:160]})")
    for f in (ctx, binf):
        f.unlink(missing_ok=True)
    so = ort.SessionOptions()
    for name, size in dims.items():
        so.add_free_dimension_override_by_name(name, size)
    so.add_session_config_entry("ep.context_enable", "1")
    so.add_session_config_entry("ep.context_file_path", str(ctx))
    so.add_session_config_entry("ep.context_embed_mode", "0")
    so.add_provider_for_devices([dev], NPU_OPTS)
    t = time.time()
    try:
        ort.InferenceSession(str(src), so)
        if not (ctx.exists() and binf.exists()):
            raise RuntimeError(f"compiling {src.name} for the NPU produced no program")
    except Exception as e:
        failed.write_text(f"{ort.__version__}\n{e}", encoding="utf-8")
        raise
    failed.unlink(missing_ok=True)
    print(f"[NPU] compiled {src.name} -> {ctx.name} in {time.time() - t:.0f}s")
    return load()


_SHRINK = None


def run(sess: ort.InferenceSession, feed: dict, release: bool = False) -> np.ndarray:
    """Runs with each input cast to the dtype the model wants (NPU programs take fp16, portable models fp32).
    release: on the GPU, give the run's working memory back afterwards (for big one-off runs like the VAE: else its
    arena keeps ~1.7 GB at Detail 768 and the UNet, on a 4 GB GPU, slows from 0.4 to 2 s per step)."""
    global _SHRINK
    want = {i.name: (np.float16 if i.type == "tensor(float16)" else None) for i in sess.get_inputs()}
    feed = {k: (v.astype(want[k]) if want.get(k) is not None and v.dtype != want[k] else v) for k, v in feed.items()}
    ro = None
    if release and sess.get_providers()[0] == "CUDAExecutionProvider":
        if _SHRINK is None:
            _SHRINK = ort.RunOptions()
            _SHRINK.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        ro = _SHRINK
    out = sess.run(None, feed) if ro is None else sess.run(None, feed, ro)
    return out[0].astype(np.float32)


# =========================================================================== IC-Light
def sd_size(w: int, h: int, max_side: int) -> tuple[int, int]:
    """Working size: long side `max_side`, both sides multiples of 64 (at least 256)."""
    s = max_side / max(w, h)
    up = lambda v: int(math.floor(v + 0.5))   # round half up, like Kotlin's roundToInt on the phone
    return max(256, up(w * s / 64) * 64), max(256, up(h * s / 64) * 64)


def light_falloff(width: int, height: int, direction: str) -> np.ndarray:
    """0..1 brightness map: 1 at the light's side/corner, 0 at the opposite one (0.5 everywhere for 'none')."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    ones = np.ones((height, width), dtype=np.float32)
    fx = {"left": 1 - x, "right": x}
    fy = {"top": 1 - y, "bottom": y}
    if direction in fx:
        return fx[direction] * ones
    if direction in fy:
        return fy[direction] * ones
    if "_" in direction:
        v, hz = direction.split("_")
        return (fy[v] * ones + fx[hz] * ones) / 2
    return 0.5 * ones


class IcLight:
    """Loads models lazily and keeps them; one instance per process (see ENGINE)."""

    def __init__(self):
        self.tokenizer = None
        self.text = None
        self.emb_cache: dict[str, np.ndarray] = {}
        self.unet = None          # {"key", "session", "batch", "label"}
        self.vae: dict = {}       # {"key", "enc", "dec", "label"}
        self.failed: set[Path] = set()

    # ---- what can run where
    def npu_canvases(self) -> set[tuple[int, int]]:
        if "npu" not in qnn_devices():
            return set()
        out = set()
        for f in UNET_NPU_DIR.glob("unet_*.npu_ctx.onnx"):
            m = re.match(r"unet_(\d+)x(\d+)", f.name)
            if m and f not in self.failed:
                out.add((int(m.group(1)), int(m.group(2))))
        return out

    @staticmethod
    def portable_ready() -> bool:
        return (nvidia_ready() or all((PORTABLE_DIR / f).exists() for f in ("unet.onnx", "vae_enc.onnx", "vae_dec.onnx"))) \
            and TEXT_ENCODER.exists()

    def plan(self, img_w: int, img_h: int, max_side: int) -> tuple[int, int, bool]:
        """(canvas w, canvas h, on NPU). NPU: compiled canvas with the same long side and best fill; otherwise the
        portable models at exactly the working size."""
        w, h = sd_size(img_w, img_h, max_side)
        sizes = self.npu_canvases()
        if (w, h) in sizes:
            return w, h, True
        best = None
        for cw, ch in sizes:
            if max(cw, ch) != max(w, h):
                continue
            k = min(cw / w, ch / h, 1.0)
            fill = (w * k) * (h * k) / (cw * ch)
            if fill > 0.5 and (best is None or fill > best[0]):
                best = (fill, (cw, ch))
        if best:
            return *best[1], True
        if not self.portable_ready():
            raise FileNotFoundError(
                f"No IC-Light models for {w}x{h}: neither an NPU program in {UNET_NPU_DIR} nor the portable set in "
                f"{PORTABLE_DIR} (run export_portable_models.py).")
        return w, h, False

    # ---- loading
    def embed(self, prompt: str) -> np.ndarray:
        if prompt in self.emb_cache:
            return self.emb_cache[prompt]
        if self.tokenizer is None:
            self.tokenizer = ClipTokenizer()
        if self.text is None:
            self.text = cpu_session(TEXT_ENCODER)
        e = self.text.run(None, {"input_ids": self.tokenizer.encode(prompt)})[0].astype(np.float32)
        if len(self.emb_cache) > 8:
            self.emb_cache.pop(next(iter(self.emb_cache)))
        self.emb_cache[prompt] = e
        return e

    def load_unet(self, cw: int, ch: int, npu: bool, batch: int) -> str:
        key = (cw, ch, npu) if npu else ("portable",)
        if self.unet and self.unet["key"] == key and (not npu or batch % self.unet["batch"] == 0):
            return self.unet["label"]
        self.unet = None
        if npu:
            for gb in ([2] if batch == 2 else []) + [1]:
                f = UNET_NPU_DIR / f"unet_{cw}x{ch}{'_b1' if gb == 1 else ''}.npu_ctx.onnx"
                if not f.exists() or f in self.failed:
                    continue
                try:
                    s = npu_session(f)
                except Exception as e:
                    self.failed.add(f)
                    print(f"[IC-Light] NPU program {f.name} could not load ({str(e).splitlines()[0][:120]})")
                    continue
                label = "Hexagon NPU" + (" (2 passes/step)" if gb == 1 and batch == 2 else "")
                self.unet = {"key": key, "session": s, "batch": gb, "label": label}
                return label
            raise RuntimeError(f"No NPU program for {cw}x{ch} could be loaded")
        if nvidia_ready() and not os.environ.get("GLOWJOB_UNET"):
            try:
                s = gpu_session(GPU_DIR / "unet.onnx")
                self.unet = {"key": key, "session": s, "batch": None, "label": gpu_name()}
                return self.unet["label"]
            except Exception as e:
                print(f"[IC-Light] GPU model could not load ({str(e).splitlines()[0][:120]}) - using the CPU")
        # GLOWJOB_UNET: use another portable UNet file (e.g. the int8 phone model, for testing)
        s = cpu_session(Path(os.environ.get("GLOWJOB_UNET", PORTABLE_DIR / "unet.onnx")))
        self.unet = {"key": key, "session": s, "batch": None, "label": f"CPU ({os.cpu_count()} threads)"}
        return self.unet["label"]

    def load_vae(self, cw: int, ch: int, npu: bool) -> str:
        key = (cw, ch, npu)
        if self.vae.get("key") == key:
            return self.vae["label"]
        parts, on_npu, on_gpu = {}, [], []
        for part in ("enc", "dec"):
            f = VAE_NPU_DIR / f"vae_{part}_{cw}x{ch}.npu_ctx.onnx"
            if npu and f.exists() and f not in self.failed:
                try:
                    parts[part] = npu_session(f); on_npu.append(part)
                    continue
                except Exception as e:
                    self.failed.add(f)
                    print(f"[VAE] NPU program {f.name} could not load ({str(e).splitlines()[0][:120]})")
            old = self.vae.get(part)
            if old is not None and self.vae.get(part + "_portable"):   # any-size model: keep it
                parts[part] = old
                if self.vae.get(part + "_gpu"):
                    on_gpu.append(part)
                continue
            if nvidia_ready():
                try:
                    parts[part] = gpu_session(GPU_DIR / f"vae_{part}.onnx"); on_gpu.append(part)
                    continue
                except Exception as e:
                    print(f"[VAE] GPU model could not load ({str(e).splitlines()[0][:120]}) - using the CPU")
            parts[part] = cpu_session(PORTABLE_DIR / f"vae_{part}.onnx")
        label = "NPU" if len(on_npu) == 2 else ("NPU " + on_npu[0] if on_npu else "GPU" if on_gpu else "CPU")
        self.vae = {"key": key, **parts, "label": label,
                    **{p + "_portable": p not in on_npu for p in ("enc", "dec")},
                    **{p + "_gpu": p in on_gpu for p in ("enc", "dec")}}
        return label

    def release(self):
        self.unet, self.vae, self.text = None, {}, None

    def preload(self, img_w: int, img_h: int, max_side: int, cfg: float) -> str:
        cw, ch, npu = self.plan(img_w, img_h, max_side)
        self.embed("")   # loads tokenizer + text encoder
        label = self.load_unet(cw, ch, npu, 2 if cfg > 1.0 else 1)
        self.load_vae(cw, ch, npu)
        return label

    def device_for(self, img_w: int, img_h: int, max_side: int) -> str | None:
        """Label of the loaded UNet if it is the one this size would use, else None."""
        try:
            cw, ch, npu = self.plan(img_w, img_h, max_side)
        except FileNotFoundError:
            return None
        key = (cw, ch, npu) if npu else ("portable",)
        return self.unet["label"] if self.unet and self.unet["key"] == key else None

    # ---- generation
    def _encode(self, chw: np.ndarray, rng: JavaRandom | None) -> np.ndarray:
        moments = run(self.vae["enc"], {"image": chw[None].astype(np.float32)}, release=True)
        mean, logvar = moments[:, :4], np.clip(moments[:, 4:], -30, 20)
        if rng is None:
            return mean * SCALING
        noise = rng.gaussians(mean.size).reshape(mean.shape)
        return (mean + np.exp(0.5 * logvar) * noise) * SCALING

    def run(self, image: Image.Image, mask: Image.Image, prompt: str, negative: str, light_dir: str, steps: int,
            cfg: float, max_side: int, seed: int, report=lambda *a, **k: None) -> Image.Image:
        """Generates a relit scene around the subject. Returns it at the image's aspect, working resolution.
        If the size only fits a compiled NPU canvas, the image is centred (padded) into it and cropped back."""
        sw, sh = sd_size(*image.size, max_side)
        cw, ch, npu = self.plan(*image.size, max_side)
        k = min(cw / sw, ch / sh, 1.0)
        iw, ih = round(sw * k), round(sh * k)
        bx, by = (cw - iw) // 2, (ch - ih) // 2
        guided = cfg > 1.0
        print(f"[IC-Light] {sw}x{sh} on {'NPU canvas ' if npu else 'portable models '}{cw}x{ch}, {steps} steps")

        report("Preparing diffusion", detail="text encoder")
        cond = self.embed(prompt)
        uncond = self.embed(negative) if guided else None
        report("Loading IC-Light", detail=f"{cw}x{ch}")
        device = self.load_unet(cw, ch, npu, 2 if guided else 1)
        vae_dev = self.load_vae(cw, ch, npu)
        report("Preparing diffusion", detail=device)

        # foreground over 127 grey, centred in the canvas
        sub = np.asarray(image.convert("RGB").resize((iw, ih), Image.LANCZOS), dtype=np.float32)
        a = np.asarray(mask.convert("L").resize((iw, ih), Image.LANCZOS), dtype=np.float32)[..., None] / 255
        fg = np.full((ch, cw, 3), 127.0, np.float32)
        fg[by:by + ih, bx:bx + iw] = sub * a + 127.0 * (1 - a)
        concat = self._encode((fg / 127.5 - 1).transpose(2, 0, 1), None)
        report("Preparing diffusion", detail=device)

        fall = np.round(light_falloff(cw, ch, light_dir) * 255) / 127.5 - 1
        rng = JavaRandom(seed)
        init = self._encode(np.repeat(fall[None], 3, 0), rng)

        sched = DpmSolver(steps)
        strength = 0.90 if light_dir != "none" else 0.95
        t_start = max(steps - min(int(steps * strength), steps), 0)
        sched.step_index = t_start
        lat = sched.add_noise(init, rng.gaussians(init.size).reshape(init.shape), t_start)

        sess, gb = self.unet["session"], self.unet["batch"]
        ehs = np.concatenate([uncond, cond]) if guided else cond
        todo, t0 = steps - t_start, time.time()
        report("Diffusion", 0, todo, device)
        for i in range(t_start, steps):
            x = np.concatenate([lat, concat], 1)
            x = np.concatenate([x, x]) if guided else x
            ts = np.array([sched.timesteps[i]], np.float32)
            b = x.shape[0]
            if gb is None or gb == b:
                eps = run(sess, {"sample": x, "timestep": ts, "encoder_hidden_states": ehs})
            else:   # batch-1 NPU program: the two guidance passes one after the other
                eps = np.concatenate([run(sess, {"sample": x[j:j + 1], "timestep": ts,
                                                 "encoder_hidden_states": ehs[j:j + 1]}) for j in range(b)])
            e = eps[:1] + cfg * (eps[1:] - eps[:1]) if guided else eps
            lat = sched.step(e, lat)
            done = i - t_start + 1
            per = (time.time() - t0) / done
            report("Diffusion", done, todo, f"{device} · {per:.1f} s/step · ~{per * (todo - done):.0f}s left")

        report("Decoding image (VAE)", detail=vae_dev)
        img = run(self.vae["dec"], {"latent": lat / SCALING}, release=True)[0]
        out = np.clip((img.transpose(1, 2, 0) + 1) * 127.5, 0, 255).round().astype(np.uint8)
        return Image.fromarray(out[by:by + ih, bx:bx + iw], "RGB")


ENGINE = IcLight()
