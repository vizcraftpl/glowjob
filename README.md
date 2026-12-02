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

1. Download the installer for your PC from the [latest release](https://github.com/vizcraftpl/glowjob/releases/latest)
   and run it: **GlowJob-Setup-…-arm64.exe** for Snapdragon X, **GlowJob-Setup-…-x64.exe** for Intel or AMD
   (Settings › System › About › System type tells which). Windows may say it protected your PC (the installer isn't code-signed yet): click **More info** ›
   **Run anyway**. No administrator rights are needed.
2. Start GlowJob from the Start menu or the desktop, agree to the AI models' use terms, and let it download its AI
   models once (2–3 GB; a broken connection continues where it stopped).

For **Windows 11**. Snapdragon X Elite PCs run the AI backgrounds on the NPU; other Snapdragon X PCs use the CPU
and can request NPU support from the app. Intel and AMD PCs run the AI on a graphics card with 4 GB or more of its own memory (NVIDIA, AMD, Intel Arc; DirectML), else on the CPU (slower). Uninstall from Windows Settings ›
Apps (it offers to remove the downloaded models too).

## Install (Linux)

The [latest release](https://github.com/vizcraftpl/glowjob/releases/latest) has packages for **x86_64** and
**ARM64 (aarch64)**:

| Distribution | Install |
|---|---|
| Debian, Ubuntu, Mint, Pop!_OS | `sudo apt install ./glowjob_<version>_amd64.deb` (or `_arm64.deb`) |
| Fedora, openSUSE, RHEL | `sudo dnf install ./glowjob-<version>-1.x86_64.rpm` (or `.aarch64.rpm`) |
| Arch, Manjaro, EndeavourOS | `sudo pacman -U glowjob-<version>-1-x86_64.pkg.tar.zst` (or `-aarch64`) |
| Any other | `chmod +x GlowJob-<version>-x86_64.AppImage` and run it |
| By hand | unpack `glowjob-<version>-linux-<arch>.tar.gz`, run `glowjob/glowjob` |

The packages put GlowJob in `/opt/glowjob`, add `glowjob` to the path and a menu entry. Models and settings go to
`~/.local/share/glowjob` and `~/.config/glowjob`. On Linux the AI runs on the CPU (there is no NPU support there)
and upscaling uses Vulkan: your GPU's driver, or Mesa's software Vulkan (`mesa-vulkan-drivers`, recommended by the
packages). "Open in Affinity" becomes "Open in app" (the system's default image viewer).

The packages are built by `.github/workflows/linux.yml` on GitHub's x86_64 and ARM64 machines when a release is
published, and tested there: installed on Ubuntu, Fedora and Arch, started headless, and the upscaler run. To build
them yourself: `bash packaging/linux/build_linux.sh` (needs Python 3.10+ with tkinter, git, curl, unzip; on ARM64
also cmake, g++, libvulkan-dev and glslang-tools, because Real-ESRGAN is compiled there).

## Status

Windows on Snapdragon X: NPU for the AI backgrounds, GPU for upscaling. Linux (x86_64, ARM64): CPU for the AI,
Vulkan for upscaling. x64 Windows: the AI on graphics cards with 4 GB+ (DirectML; from source also CUDA, below), else the CPU.

## Run from source

Requirements: Windows 11 on ARM64 (Snapdragon X), Python 3.12 (ARM64).

```
git clone --recursive https://github.com/vizcraftpl/glowjob.git
cd glowjob
python -m venv .venv
.venv\Scripts\pip install onnxruntime onnxruntime-qnn numpy pillow regex psutil
.venv\Scripts\python gui.py
```

The look (colours, rounded corners) is the [GlowJob theme](https://github.com/vizcraftpl/glowjob-theme)'s Tk
package, in the git submodule `theme/`. In an existing clone, run `git submodule update --init`. To take a newer
theme, run `git -C theme pull origin main` and commit the updated `theme` pointer.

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
.\build_pc.ps1              # dist\GlowJob-Setup-<version>-arm64.exe  (version 1.3.<commit count>)
.\build_pc.ps1 -Release     # also publish it as a GitHub release
```

Publishing a release starts two GitHub Actions workflows that build, install-test and attach the other packages:
`windows.yml` (the x64 installer) and `linux.yml` (Linux packages). To add the x64 installer to an older release,
run **Windows x64 installer** from the Actions tab with that release's tag.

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
| `models/eraser/migan_512.onnx` | Object eraser | `export_eraser.py` (MI-GAN, MIT); NPU programs by `compile_eraser.py` |
| `models/portable/` | AI backgrounds on any CPU, any size | `export_portable_models.py` |
| `models/gpu/` | AI backgrounds on graphics cards (DirectML or CUDA), any size | `export_nvidia_models.py` |
| `models/unet_npu/`, `models/vae_npu/` | AI backgrounds on the Snapdragon X NPU | `export_unet_onnx.py`, `export_vae_onnx.py`, compiled by `test_unet_npu.py` |
| `tools/realesrgan/` | Upscaling on the GPU | Real-ESRGAN ncnn Vulkan release, unpacked there |

The export scripts are tooling: they need PyTorch, diffusers and transformers, the IC-Light weights
(`models/iclight_sd15_fc.safetensors` from lllyasviel/ic-light) and Realistic Vision V5.1 (downloaded by
diffusers). The app itself needs none of them.

## Graphics cards (GPU set)

`export_nvidia_models.py` turns the portable set into `models/gpu/` (the `gpu` set of the download): fp16 (UNet 1.7 GB, fits 4 GB GPUs), fused
attention, fp32 inputs and outputs. It is plain ONNX, so one set serves every GPU (no per-architecture compile).
The engine (`glow_engine.gpu_device`) uses it with CUDA when `onnxruntime-gpu` finds an NVIDIA GPU, else with
DirectML (`onnxruntime-directml`, the x64 installer) on the biggest discrete DirectX 12 GPU with 3.5 GB or more.
`GLOWJOB_NO_GPU=1` turns it off. The download gives such PCs the `gpu` set instead of the CPU set. On GPUs under
8 GB the cut-out closes after each photo and depth runs on the CPU, so IC-Light has the card to itself.

Upload, from the PC that exported it (keeps every other hosted file):
`python make_pc_models.py --add-to <MANIFEST_URL>`, then `hf upload vizcraft/glowjob-models dist/GlowJob-pc-models pc`
and the new commit into `MANIFEST_URL`.

```
.venv\Scripts\pip install "onnxruntime-gpu[cuda,cudnn]"   # instead of onnxruntime; CUDA + cuDNN come from pip
.venv\Scripts\python export_nvidia_models.py               # exports models/portable first if it is missing
```

Only the display driver is needed on the PC (CUDA: no toolkit, it comes from pip). Measured in the full app on an
RTX 3050 Ti Laptop (4 GB): CUDA 0.2 s per step at Detail 512, 0.4 s at 768; DirectML 0.4 s and 1.2 s.

## Phone models and the install package

```
python export_phone_models.py                 # text encoder, tokenizer, Real-ESRGAN tile model -> models/phone
python export_phone_cpu_models.py             # 8-bit CPU set -> models/phone_cpu
python compile_for_phone.py --target motorola --shared    # NPU programs for one chip -> models/phone_npu/<SoC>
python export_eraser.py                       # object eraser (MI-GAN) -> models/eraser, models/phone/eraser
python compile_eraser.py                      # its NPU programs: X Elite PC, 8 Gen 5, 8 Gen 3, 7 Gen 4 (--target nvidia: GPU check)
.\make_packages.ps1                           # dist\GlowJob: APK, models, manifest.json, USB installer, README
```

- `compile_for_phone.py` cross-compiles the NPU programs on the PC (phones run out of memory compiling the UNet).
  `--shared` compiles the four canvas sizes with QNN weight sharing: one set of weights per model, 2.2 GB per chip.
  Targets: `motorola` (SM8845, Hexagon v81), `flip6` (SM8650, v75), `sd7gen4` (SM7750, Snapdragon 7 Gen 4, v73).
  `sd7gen4` is an int8 target: that NPU has no fp16, so `python quantize_midrange.py --capture` first makes 16/8-bit
  QDQ models (`models/int8`), and `test_midrange.py` checks them against the float models.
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
`tests/test_licences.py` checks the licence texts and terms handling; `tests/test_effects.py` checks the Portrait,
Motion blur, Colour pop and Tilt-shift effects on a synthetic photo.

## Licence

GlowJob is Copyright 2026 Vizcraft.pl Jacek Jabłonowski, licensed under the [Apache License 2.0](LICENSE); see
[NOTICE](NOTICE). The AI models are not covered by it: each has its own licence, and the AI background models
(IC-Light, Realistic Vision 5.1) come with the CreativeML OpenRAIL-M use restrictions – see
[packaging/licenses/MODEL_NOTICES.txt](packaging/licenses/MODEL_NOTICES.txt).
