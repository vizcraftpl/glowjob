# GlowJob user guide (PC)

## Install and first start

1. Download the installer for your PC from the [latest release](https://github.com/vizcraftpl/glowjob/releases/latest)
   and run it: **GlowJob-Setup-…-arm64.exe** for Snapdragon X, **GlowJob-Setup-…-x64.exe** for Intel or AMD
   (Settings › System › About › System type). If Windows says it protected your PC, click **More info** › **Run anyway** (the installer isn't
   code-signed yet). Click through the setup; no administrator rights are needed.
2. Start **GlowJob** from the Start menu or the desktop.
3. **Before you start:** read the AI models' use restrictions and click **I agree** (**Licences** in the top bar
   shows every licence later).
4. **Getting GlowJob ready:** GlowJob downloads its AI models once (2–3 GB). **Continue later** stops it; the next
   start continues where it stopped.
5. On a Snapdragon X PC that GlowJob has no NPU programs for, it asks once whether you want to request them on
   GitHub (a pre-filled request with your processor, Windows version and RAM; you send it yourself).

**On Linux:** install the package for your distribution from the
[latest release](https://github.com/vizcraftpl/glowjob/releases/latest) (`.deb`, `.rpm`, Arch `.pkg.tar.zst`, or the
AppImage for any distribution; the [README](../README.md#install-linux) has the commands), then start **GlowJob**
from the applications menu or type `glowjob`. Steps 3 and 4 above are the same. On Linux the AI runs on the CPU.

The window has three columns: **modes and files** on the left, **settings** in the middle, **original and result**
on the right.

## 1. Pick photos

- The folder field at the top left shows a folder's images (your Pictures folder at first); **↑** goes up a level,
  **…** picks another folder, double-click a folder to open it. **+ Files** adds single images from anywhere.
- Click an image to see it under **Original**; **←** / **→** browse. Select several (Ctrl/Shift-click, or
  **All**) to process them in one go. The first time, GlowJob reminds you that your photos stay on your PC.
- **Output folder** (bottom left) is where results are saved (Pictures\GlowJob at first); **Open** opens it.

## 2. Choose a mode

The mode cards are at the top left:

| Mode | Result |
|---|---|
| **Relight** | New, virtual 3-D light on your photo. Colours and background stay. |
| **New background** | The subject as shot, on an AI-generated scene or your own picture. |
| **Relight + background** | AI scene, subject relit to match it. |
| **Cut-out** | Transparent PNG cut-out. |
| **Cut-out + upscale** | Transparent PNG, upscaled on the GPU. |
| **Upscale** | Real-ESRGAN on the GPU. |
| **Eraser** | Paint over things you don't want (a person in the back, a bin, a wire); the AI fills the gap. |
| **Portrait** | Background lens blur that grows with distance, round bokeh, subject sharp. |
| **Motion blur** | Panning streaks (any direction) or a zoom burst behind a sharp subject. |
| **Colour pop** | Subject stays in colour, the background turns black-and-white. |
| **Tilt-shift** | Miniature-world look: a sharp band, blur above and below that follows depth, richer colour. |

Clicking a card loads that mode's AI models in the background. Each card shows their status (○ not loaded,
⏳ loading…, ● ready). **Upscale** is selected at start because it has no AI models to load. The AI-background
modes take the longest to load.

### Eraser

Pick **Eraser**, select a photo and click **✎ Open eraser**. In the eraser window:

- **Paint** over what should go with the left mouse button. Cover it fully, with a little margin.
- **Right mouse** (or Shift + left) un-paints. **Mouse wheel** or **[ ]** changes the brush size.
- **Erase** fills the painted area (about a second). Paint more and erase again as often as you like.
- **Undo** (Ctrl+Z) takes back the last stroke, or the last erase. **Save** writes `<name>_erased.jpg` into the
  output folder; it also shows up as the result in the main window.

Only the painted area changes; every other pixel of the photo stays as it was, at full resolution.

**Portrait**, **Motion blur**, **Colour pop** and **Tilt-shift** show an **Effect** card at the top of the settings:
**Strength** (how blurred / how long the streaks / how grey the background: past the middle Colour pop also dims
it), **Bokeh** (Portrait: how much bright spots glow into discs), **Style** (Pan or Zoom burst) and **Direction**
(Pan: 0° = horizontal, ±90° = vertical), **Focus height** (Tilt-shift: where the sharp band sits, left = top).
After a **Preview**, moving a slider updates it live. They use the cut-out and depth models the app already has,
nothing new to download (Tilt-shift needs only depth, no cut-out).

## 3. Look & light

- **Look tiles** (Warm bedroom, Golden hour, Studio, Neon night, …) set the light's colour and mood; **Custom**
  is your own description (edit it in **Advanced…**).
- **Light direction:** click where the light should come from; the middle is soft, all-round light.
- **Effect** – strength of the new light. **Softness** – how soft its shadows are.
- **Subject light** (Relight + new background): **Virtual 3-D** lights the subject with the 3-D light
  (predictable), **IC-Light** lets the AI relight it (more natural blend, can change details).
- **Advanced…** – the full scene / light description, what to avoid, steps and guidance.

## 4. Background scene (new-background modes)

- Pick a **place tile** (Rooftop, City street, Beach, …), or type your own place under the tiles. **Auto** lets
  the look decide.
- Or click **🖼 Use my picture…** to put the subject in front of your own picture (the light is then matched to
  it); **✕** removes it.
- **Detail** – the working size of the AI scene (larger = finer and slower).
- **Variation** – each number gives a different scene; **🎲** picks another.

## 5. Upscale

**Scale** (1×, 2×, 4×) and the Real-ESRGAN **Model**. In the new-background modes the AI scene is sharpened
before it is scaled to photo size.

## 6. Preview and process

- **👁 Preview** – a quick, smaller result of the selected photo.
- **🎲 4 variations** – four AI scenes side by side; click one to see it large and **Use** it.
- **▶ Process selected** – full-size results for every selected photo, saved to the output folder. The progress
  bar shows the stage and time left; **✕ Cancel** stops the job (photos already finished stay saved).
- Click **Original** or **Result** to see it large (scroll to zoom, drag to move). **Open in Affinity** opens the
  image in Affinity Photo if it is installed (on Linux the button is **Open in app** and uses your default image
  viewer).
- **⤷ Continue with result** uses the result as the new input (for example relight it, then cut it out).

## Command line

`edit_photo.py` does the same without the window:

```
.venv\Scripts\python edit_photo.py -i photo.jpg -o out.jpg -m relight_bg -p "golden hour, park" --light left --scale 2
```

Modes: `relight`, `new_bg`, `relight_bg`, `remove_bg`, `remove_bg_up`, `enhance`, `portrait`, `motion`, `colourpop`,
`tiltshift`, `erase`.
`--help` lists the rest (steps, guidance, seed, light strength, maximum size, upscale model, `--effect-strength`,
`--bokeh`, `--motion-style pan|zoom`, `--motion-angle`, `--tilt-focus`).

Eraser: `edit_photo.py -i photo.jpg -o clean.jpg -m erase --mask mask.png` (white in the mask = remove; any size).

## Where things run

| Part | Snapdragon X Elite | Other Snapdragon X | Linux |
|---|---|---|---|
| Cut-out (BiRefNet) | CPU | CPU | CPU |
| AI background (IC-Light UNet + VAE) | Hexagon NPU, fixed sizes | CPU (portable models), any size | CPU (portable models), any size |
| Upscale (Real-ESRGAN) | GPU (Vulkan) | GPU (Vulkan) | GPU or software Vulkan |
| Eraser (MI-GAN) | Hexagon NPU | CPU | CPU |
| Depth (Relight, Portrait, Tilt-shift) | CPU | CPU | CPU |
| Portrait / Motion blur / Colour pop / Tilt-shift (image maths) | CPU | CPU | CPU |

On a PC with an NVIDIA graphics card and `onnxruntime-gpu`, the eraser runs on the card: CUDA, or TensorRT (about 3x faster, ~25 ms) with `tensorrt-cu12-libs==10.*` installed.

## Privacy

Everything runs on your computer; no photo is uploaded.
