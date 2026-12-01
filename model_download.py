"""Downloads the PC app's AI models from huggingface.co/vizcraft/glowjob-models (the pc/ folder) - the PC version of
the Android app's model download (same manifest format, resume, SHA-256 checks, cleanup).

manifest.json lists every file with its size, SHA-256 and set:
  shared         cut-out, depth, text encoder, tokenizer, licences - every PC
  npu/<chip>     NPU programs for one Snapdragon X family (X1E = X Elite), unet_npu/ + vae_npu/
  gpu            AI backgrounds on a discrete GPU (fp16 IC-Light UNet, VAE; DirectML or CUDA), stored as gpu/x
  cpu            AI backgrounds on the CPU (8-bit IC-Light UNet, VAE) for every other PC
A PC gets the shared files plus its chip's NPU programs, the GPU set or the CPU set. Server paths: npu/<chip>/x and cpu/x are
stored locally as x, under glowpaths.MODELS_DIR.

Each app release is pinned to one upload (MANIFEST_URL), so later uploads never change what it downloads.
GLOWJOB_MODELS_URL overrides it (e.g. serve_models.py for testing).
"""
import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from glowpaths import FROZEN, MODELS_DIR

# pinned to one upload of huggingface.co/vizcraft/glowjob-models (pc/): new models = new upload + new commit here
MANIFEST_URL = "https://huggingface.co/vizcraft/glowjob-models/resolve/07bcbe01a5e35844804466d569985c1dbd63267a/pc/manifest.json"
LOCAL_MANIFEST = MODELS_DIR / "manifest.json"
USER_AGENT = "GlowJob-PC"


def url() -> str:
    return os.environ.get("GLOWJOB_MODELS_URL") or MANIFEST_URL


def managed() -> bool:
    """The installed app (or GLOWJOB_MODELS / GLOWJOB_MODELS_URL) downloads its models; a source checkout uses the
    models built in its own models/ folder."""
    return FROZEN or bool(os.environ.get("GLOWJOB_MODELS") or os.environ.get("GLOWJOB_MODELS_URL"))


# ----------------------------------------------------------------------------------------------- this PC
def cpu_name() -> str:
    try:
        import onnxruntime as ort
        for d in ort.get_ep_devices():
            if d.device.type == ort.OrtHardwareDeviceType.CPU:
                return d.device.metadata.get("Description", "")
    except Exception:
        pass
    import platform
    return platform.processor()


def chip() -> str | None:
    """Snapdragon X family of this PC ("X1E" = X Elite, "X1P" = X Plus), None on other processors."""
    m = re.search(r"\b(X1[A-Z])[-\s]?\d", cpu_name())
    return m.group(1) if m else None


def has_npu() -> bool:
    try:
        from glow_engine import qnn_devices
        return "npu" in qnn_devices()
    except Exception as e:
        print(f"[models] NPU check failed: {e}")
        return False


# ------------------------------------------------------------------------------------------------ manifest
def parse(text: str) -> list[dict]:
    return [dict(f, sha256=f["sha256"].lower()) for f in json.loads(text)["files"]]


def has_gpu() -> bool:
    try:
        from glow_engine import gpu_available
        return gpu_available()
    except Exception as e:
        print(f"[models] GPU check failed: {e}")
        return False


def set_for(files: list[dict], chip_: str | None, npu: bool, gpu: bool = False) -> str:
    """This PC's set: its chip's NPU programs if there are any (and it has a usable NPU), else the GPU set (a
    discrete GPU the engine can use, see glow_engine.gpu_device), else the CPU set."""
    if npu and chip_ and any(f["set"].lower() == f"npu/{chip_}".lower() for f in files):
        return next(f["set"] for f in files if f["set"].lower() == f"npu/{chip_}".lower())
    if gpu and any(f["set"] == "gpu" for f in files):
        return "gpu"
    return "cpu"


def local_path(f: dict) -> str:
    p = f["path"]
    if f["set"] == "cpu":
        return p.removeprefix("cpu/")
    if f["set"].startswith("npu/"):
        return p.split("/", 2)[2]
    return p


def needed(files: list[dict], set_: str) -> list[tuple[dict, str]]:
    """Files this PC needs, small shared ones first (cut-out and Relight work early)."""
    sel = [f for f in files if f["set"] in ("shared", set_)]
    sel.sort(key=lambda f: (f["set"] != "shared", f["size"]))
    return [(f, local_path(f)) for f in sel]


def ready() -> bool:
    """All models of the last completed download are present (offline check: sizes only)."""
    if not managed():
        return True
    try:
        files = parse(LOCAL_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return False
    s = set_for(files, chip(), has_npu(), has_gpu())
    return all((MODELS_DIR / p).is_file() and (MODELS_DIR / p).stat().st_size == f["size"] for f, p in needed(files, s))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ download
class ChecksumError(Exception):
    pass


class Download:
    """Runs in a thread; the UI polls .state / .done / .total / .file / .bps / .error and can call .stop()."""

    def __init__(self, manifest_url: str | None = None):
        self.url = manifest_url or url()
        self.state = "idle"          # idle, running, done, failed, stopped
        self.done = self.total = self.bps = 0
        self.file = ""
        self.error = ""
        self.set = ""
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self):
        self.state = "running"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop.set()

    def _get(self, u: str, start: int = 0):
        req = urllib.request.Request(u, headers={"User-Agent": USER_AGENT})
        if start:
            req.add_header("Range", f"bytes={start}-")
        return urllib.request.urlopen(req, timeout=60)   # follows Hugging Face's redirects to its CDN

    def _run(self):
        try:
            if not self.url:
                raise RuntimeError("No download address in this build")
            with self._get(self.url) as r:
                text = r.read().decode("utf-8")
            files = parse(text)
            self.set = set_for(files, chip(), has_npu(), has_gpu())
            print(f"[models] processor: {cpu_name()!r} -> chip {chip()}, NPU {has_npu()} -> set {self.set}")
            need = needed(files, self.set)
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            # the set this PC doesn't use (an earlier install, or a different processor)
            other = [f for f in files if f["set"] not in ("shared", self.set)]
            keep = {p for _, p in need}
            for f in other:
                p = local_path(f)
                if p not in keep:
                    (MODELS_DIR / p).unlink(missing_ok=True)
            # a file counts as present only with the right content (same-size files can differ)
            self.file = "Checking the models on this PC"
            todo = [(f, p) for f, p in need
                    if not ((MODELS_DIR / p).is_file() and (MODELS_DIR / p).stat().st_size == f["size"]
                            and sha256(MODELS_DIR / p) == f["sha256"])]
            self.total = sum(f["size"] for f, _ in need)
            self.done = self.total - sum(f["size"] for f, _ in todo)
            left = sum(f["size"] - min(f["size"], _part(MODELS_DIR / p).stat().st_size if _part(MODELS_DIR / p).exists() else 0)
                       for f, p in todo)
            free = shutil.disk_usage(MODELS_DIR).free
            if left + (300 << 20) > free:
                raise RuntimeError(f"Not enough disk space: needs {left / 1e9:.1f} GB more, {free / 1e9:.1f} GB free")
            base = self.url.rsplit("/", 1)[0]
            t0, done0 = time.time(), self.done
            for f, p in todo:
                start = self.done   # bytes done before this file (a retry counts the file from here again)
                for tries in range(1, 7):
                    try:
                        self._fetch(f"{base}/{f['path']}", f, MODELS_DIR / p, t0, done0, start)
                        break
                    except (urllib.error.URLError, OSError, TimeoutError) as e:
                        if self._stop.is_set() or tries == 6:
                            raise
                        time.sleep(2 * tries)   # brief dropouts: continue from the .part file
            LOCAL_MANIFEST.write_text(text, encoding="utf-8")
            self.state = "done"
        except _Stopped:
            self.state = "stopped"
        except Exception as e:
            self.error = str(e)
            self.state = "failed"

    def _fetch(self, u: str, f: dict, dst: Path, t0: float, done0: int, before: int):
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = _part(dst)
        if part.exists() and part.stat().st_size > f["size"]:
            part.unlink()
        have = part.stat().st_size if part.exists() else 0
        h = hashlib.sha256()
        if have:
            with open(part, "rb") as fh:
                while b := fh.read(1 << 20):
                    h.update(b)
        self.file = f["path"].split("/")[-1]
        if have < f["size"]:
            with self._get(u, have) as r:
                if have and r.status != 206:   # the server ignored the range: start over
                    have, h = 0, hashlib.sha256()
                with open(part, "r+b" if have else "wb") as out:
                    out.seek(have)
                    out.truncate()
                    while True:
                        if self._stop.is_set():
                            raise _Stopped()
                        b = r.read(1 << 20)
                        if not b:
                            break
                        out.write(b)
                        h.update(b)
                        have += len(b)
                        self.done = before + have
                        self.bps = int((self.done - done0) / max(0.5, time.time() - t0))
        if have < f["size"]:
            raise OSError(f"connection ended at {have >> 20} of {f['size'] >> 20} MB")   # keep .part: resume
        if have != f["size"] or h.hexdigest() != f["sha256"]:
            part.unlink(missing_ok=True)
            raise ChecksumError(f"{f['path']} is damaged (checksum mismatch) - try again")
        dst.unlink(missing_ok=True)
        part.replace(dst)
        self.done = before + f["size"]


class _Stopped(Exception):
    pass


def _part(p: Path) -> Path:
    return p.with_name(p.name + ".part")
