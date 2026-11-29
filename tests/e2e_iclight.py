"""End-to-end check of the torch-free IC-Light path: Relight + new background on a test photo.

  .venv\\Scripts\\python.exe tests\\e2e_iclight.py 1.jpg out_dir            (NPU where compiled)
  set GLOWJOB_NO_NPU=1 & .venv\\Scripts\\python.exe tests\\e2e_iclight.py ...  (portable models on the CPU)
Prints the time and device per stage; asserts torch was never imported.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import edit_photo as ep  # noqa: E402

src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
last = [time.time(), None]


def cb(stage, done, total, detail):
    if stage != last[1] or (done is not None and done == total):
        print(f"  {time.time() - last[0]:6.1f}s  {stage}  {'' if done is None else f'{done}/{total}'}  {detail}",
              flush=True)
        last[1] = stage


ep.set_progress_callback(cb)
for detail in (512, 768):
    t = time.time()
    out = out_dir / f"{src.stem}_relit_newbg_{detail}.jpg"
    print(f"Relight + new background, Detail {detail} -> {out.name}")
    ep.process_image(src, out, mode="relight_bg", max_side=detail, scale=1, seed=42, steps=16)
    print(f"  total {time.time() - t:.1f}s")
    if "--512-only" in sys.argv:
        break
assert "torch" not in sys.modules and "diffusers" not in sys.modules, "torch got imported"
print("torch imported: no")
