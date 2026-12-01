"""Builds the PC app's model folder for hosting: dist/GlowJob-pc-models/ = the pc/ folder of
huggingface.co/vizcraft/glowjob-models (model_download.py downloads from it).

  (shared)       birefnet-general-lite-dc.onnx, depth/onnx/model.onnx, portable/text_encoder.onnx,
                 portable/tokenizer/, restore/ (Denoise, Low-light fix), eraser/migan_512.onnx (export_eraser.py),
                 LICENSES/
  npu/X1E/       unet_npu/, vae_npu/   weight-shared NPU programs for Snapdragon X Elite
                 eraser/               object eraser NPU program (python compile_eraser.py --target x1e)
                                       (python compile_for_phone.py --target x1e --shared -> models/pc_npu/X1E)
                 restore_npu/          Denoise / Low-light fix (python compile_restore.py --target x1e)
  cpu/           portable/unet.onnx (8-bit IC-Light, export_phone_cpu_models.py), portable/vae_enc/dec (+ .data)
  manifest.json  path, size, sha256, set of every file

Files are hard links to models/ (no extra space). Upload:
  hf upload vizcraft/glowjob-models dist/GlowJob-pc-models pc
then put the new commit into MANIFEST_URL in model_download.py.
"""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
M = BASE / "models"
OUT = BASE / "dist" / "GlowJob-pc-models"

SHARED = {
    "birefnet-general-lite-dc.onnx": M / "birefnet-general-lite-dc.onnx",
    "depth/onnx/model.onnx": M / "depth" / "onnx" / "model.onnx",
    "portable/text_encoder.onnx": M / "phone" / "text_encoder.onnx",
    "portable/tokenizer/vocab.json": M / "phone" / "tokenizer" / "vocab.json",
    "portable/tokenizer/merges.txt": M / "phone" / "tokenizer" / "merges.txt",
    "eraser/migan_512.onnx": M / "eraser" / "migan_512.onnx",   # object eraser, every PC (NPU program: npu/<chip>/)
    # Denoise / Low-light fix (export_restore_models.py): CPU and NVIDIA GPU; NPU programs come with npu/<chip>/
    "restore/nafnet_denoise.onnx": M / "restore" / "nafnet_denoise.onnx",
    "restore/lowlight_curves_256.onnx": M / "restore" / "lowlight_curves_256.onnx",
}
CPU = {   # 8-bit UNet (0.9 GB instead of 3.4 GB fp32), any working size
    "cpu/portable/unet.onnx": M / "phone_cpu" / "unet_cpu.onnx",
    "cpu/portable/vae_enc.onnx": M / "phone_cpu" / "vae_enc.onnx",
    "cpu/portable/vae_enc.onnx.data": M / "phone_cpu" / "vae_enc.onnx.data",
    "cpu/portable/vae_dec.onnx": M / "phone_cpu" / "vae_dec.onnx",
    "cpu/portable/vae_dec.onnx.data": M / "phone_cpu" / "vae_dec.onnx.data",
}


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    files = dict(SHARED)
    for p in sorted((BASE / "packaging" / "licenses").glob("*.txt")):
        files[f"LICENSES/{p.name}"] = p
    for chip_dir in sorted((M / "pc_npu").glob("*")):
        progs = list(chip_dir.rglob("*.npu_ctx*"))
        if sum(1 for p in progs if p.name.startswith("unet_") and p.name.endswith(".npu_ctx.onnx")) < 4:
            print(f"{chip_dir.name}: NPU programs incomplete - left out")
            continue
        for p in progs:
            files[f"npu/{chip_dir.name}/" + p.relative_to(chip_dir).as_posix()] = p
    files.update(CPU)
    missing = [str(s) for s in files.values() if not s.exists()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    if OUT.exists():
        shutil.rmtree(OUT)
    entries = []
    for rel, src in sorted(files.items()):
        link(src, OUT / rel)
        s = "npu/" + rel.split("/")[1] if rel.startswith("npu/") else "cpu" if rel.startswith("cpu/") else "shared"
        print(f"hashing {rel}", flush=True)
        entries.append({"path": rel, "size": src.stat().st_size, "sha256": sha256(src), "set": s, "optional": False})
    manifest = {"format": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": entries}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="ascii")
    sets = {}
    for e in entries:
        sets[e["set"]] = sets.get(e["set"], 0) + e["size"]
    shared = sets.pop("shared")
    for s, n in sets.items():
        print(f"{s:10} {(shared + n) / 1e9:.1f} GB per PC")
    print(f"{len(entries)} files -> {OUT}")


if __name__ == "__main__":
    main()
