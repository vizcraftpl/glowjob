# GlowJob

**AI photo relighting, new backgrounds, cut-outs and upscaling – on your own computer.** GlowJob runs IC-Light
(Stable Diffusion 1.5 relighting) locally with ONNX Runtime: on the Snapdragon X Elite's Hexagon NPU, the GPU and
the CPU. No cloud, no uploads.

This repository holds:

- **The PC app** – `gui.py` (Tk, GlowJob theme) and `edit_photo.py` (command line), on a torch-free ONNX engine
  (`glow_engine.py`).
- **The model tooling** – the scripts that export, compress and compile the models for the PC and for
  [GlowJob for Android](https://github.com/vizcraftpl/glowjob-android), and build the install package.

How to use the PC app: **[User guide](docs/USER_GUIDE.md)**. The phone app has its own
[README](https://github.com/vizcraftpl/glowjob-android) and [guide](https://github.com/vizcraftpl/glowjob-android/blob/main/docs/USER_GUIDE.md).

## Install (Windows)

1. Download **GlowJob-Setup-….exe** from the [latest release](https://github.com/vizcraftpl/glowjob/releases/latest)
   and run it. Windows may say it protected your PC (the installer isn't code-signed yet): click **More info** ›
   **Run anyway**. No administrator rights are needed.
2. Start GlowJob from the Start menu or the desktop, agree to the AI models' use terms, and let it download its AI
   models once (2–3 GB; a broken connection continues where it stopped).

The installer is for **Windows 11 on Snapdragon X** (ARM64). Snapdragon X Elite PCs run the AI backgrounds on the
NPU; other Snapdragon X PCs use the CPU and can request NPU support from the app. Uninstall from Windows Settings ›
Apps (it offers to remove the downloaded models too).

## Status

Windows on Snapdragon X is supported (NPU for the AI backgrounds, GPU for upscaling). Linux, Intel/AMD PCs and
automatic GPU backends are planned.

## Run from source

Requirements: Windows 11 on ARM64 (Snapdragon X), Python 3.12 (ARM64).

```
python -m venv .venv
.venv\Scripts\pip install onnxruntime onnxruntime-qnn numpy pillow regex psutil sv-ttk
.venv\Scripts\python gui.py
```

Command line: `.venv\Scripts\python edit_photo.py -i photo.jpg -o out.jpg -m relight_bg -p "golden hour, park"`
(`--help` lists every option).

On first start GlowJob shows the use restrictions of the AI background models (CreativeML OpenRAIL-M) and asks
you to agree. **Licences** in the top bar lists every licence.

From source the app uses the models in `models/` (below). The installed app keeps its models in
`%LOCALAPPDATA%\GlowJob\models` and downloads them from
[huggingface.co/vizcraft/glowjob-models](https://huggingface.co/vizcraft/glowjob-models) (`pc/` folder;
`model_download.py`, pinned to one upload in `MANIFEST_URL`). Set `GLOWJOB_MODELS` (folder) or
`GLOWJOB_MODELS_URL` (manifest address) to try the download from source.

## Build the installer

```
.\build_pc.ps1              # dist\GlowJob-Setup-<version>.exe  (version 1.3.<commit count>)
.\build_pc.ps1 -Release     # also publish it as a GitHub release
```

PyInstaller freezes the app (no Python needed on the user's PC), Inno Setup wraps it into a per-user installer.
Needs `pip install pyinstaller` in the venv and Inno Setup 6 (`winget install JRSoftware.InnoSetup`).
The PC model folder for hosting is built by `make_pc_models.py` → `dist/GlowJob-pc-models`, uploaded with
`hf upload vizcraft/glowjob-models dist/GlowJob-pc-models pc`.

## Models

The app looks for its models in `models/` (not in git):

| File | Used for | Made by |
|---|---|---|
| `models/birefnet-general-lite-dc.onnx` | Cut-out | `export_birefnet_lite.py`, or `patch_birefnet_deformconv.py` on rembg's BiRefNet-general-lite |
| `models/depth/onnx/model.onnx` | 3-D relight | Depth Anything V2 Small (onnx-community/depth-anything-v2-small) |
| `models/portable/` | AI backgrounds on any CPU, any size | `export_portable_models.py` |
| `models/unet_npu/`, `models/vae_npu/` | AI backgrounds on the Snapdragon X NPU | `export_unet_onnx.py`, `export_vae_onnx.py`, compiled by `test_unet_npu.py` |
| `tools/realesrgan/` | Upscaling on the GPU | Real-ESRGAN ncnn Vulkan release, unpacked there |

The export scripts are tooling: they need PyTorch, diffusers and transformers, the IC-Light weights
(`models/iclight_sd15_fc.safetensors` from lllyasviel/ic-light) and Realistic Vision V5.1 (downloaded by
diffusers). The app itself needs none of them.

## Phone models and the install package

```
python export_phone_models.py                 # text encoder, tokenizer, Real-ESRGAN tile model -> models/phone
python export_phone_cpu_models.py             # 8-bit CPU set -> models/phone_cpu
python compile_for_phone.py --target motorola --shared    # NPU programs for one chip -> models/phone_npu/<SoC>
.\make_packages.ps1                           # dist\GlowJob: APK, models, manifest.json, USB installer, README
```

- `compile_for_phone.py` cross-compiles the NPU programs on the PC (phones run out of memory compiling the UNet).
  `--shared` compiles the four canvas sizes with QNN weight sharing: one set of weights per model, 2.2 GB per chip.
  Targets: `motorola` (SM8845, Hexagon v81), `flip6` (SM8650, v75).
- `make_packages.ps1` builds the package with the shared models, every chip's NPU programs and the CPU set, the
  licences (`packaging/licenses`) and `manifest.json` (size, SHA-256 and set of every file).
  `-Only SM8845` or `-Only cpu` builds a smaller package.
- **Hosting:** upload `dist\GlowJob\models` as it is to [huggingface.co/vizcraft/glowjob-models](https://huggingface.co/vizcraft/glowjob-models)
  (`hf upload vizcraft/glowjob-models dist/GlowJob/models .`), then put the new commit into
  `ModelSource.DEFAULT_URL` in the Android app.
- `serve_models.py` serves a models folder locally for testing the app's download (with `--drop-after-mb` to test
  resuming). `push_models.ps1` copies models to a phone over adb (developer shortcut).

## Tests

```
.venv\Scripts\python -m pytest tests -q
```

`tests/test_engine.py` compares the torch-free engine with diffusers/transformers (needs the tooling packages);
`tests/test_licences.py` checks the licence texts and terms handling.

## Licence

GlowJob is Copyright 2026 Vizcraft.pl Jacek Jabłonowski, licensed under the [Apache License 2.0](LICENSE); see
[NOTICE](NOTICE). The AI models are not covered by it: each has its own licence, and the AI background models
(IC-Light, Realistic Vision 5.1) come with the CreativeML OpenRAIL-M use restrictions – see
[packaging/licenses/MODEL_NOTICES.txt](packaging/licenses/MODEL_NOTICES.txt).
