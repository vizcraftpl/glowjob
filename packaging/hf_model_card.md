---
license: creativeml-openrail-m
license_link: https://huggingface.co/vizcraft/glowjob-models/blob/main/LICENSES/CreativeML-OpenRAIL-M.txt
tags:
  - image-to-image
  - relighting
  - background-removal
  - onnx
  - qualcomm
  - android
pipeline_tag: image-to-image
---

# GlowJob models

Model files for **GlowJob**, a photo relighting and background app for Android and PC by Vizcraft.pl Jacek
Jabłonowski. The GlowJob app downloads these files by itself; **they are components of the app, not a standalone
model release**. To use them, install GlowJob.

## What is here

| Path | Used for | Original model | Licence |
|---|---|---|---|
| `npu/<chip>/unet_npu/`, `cpu/unet_cpu.onnx` | AI backgrounds, relighting | IC-Light fc on Realistic Vision V5.1 | CreativeML OpenRAIL-M |
| `npu/<chip>/vae_npu/`, `cpu/vae_*.onnx` | AI backgrounds | stabilityai/sd-vae-ft-mse | MIT |
| `text_encoder.onnx`, `tokenizer/` | AI backgrounds | CLIP ViT-L/14 text encoder (as in SD 1.5 / Realistic Vision) | CreativeML OpenRAIL-M / MIT |
| `birefnet-general-lite-dc.onnx` | Cut-out | BiRefNet-lite (via rembg) | MIT |
| `depth.onnx` | 3-D relight | Depth Anything V2 Small | Apache-2.0 |
| `npu/<chip>/realesrgan_x4_256.*`, `cpu/realesrgan_x4_256.onnx` | Upscaling | Real-ESRGAN x4plus | BSD-3-Clause |

Every file is a modified version of the original: converted to ONNX, given fixed input sizes, compressed to 8 bit
(`cpu/`) or compiled for Qualcomm Hexagon NPUs (`npu/<chip>/`, e.g. `SM8845` = Snapdragon 8 Gen 5,
`SM8650` = Snapdragon 8 Gen 3, `SM7750` = Snapdragon 7 Gen 4; that one's NPU has no fp16, so its programs are
compiled from 16-bit-activation / 8-bit-weight quantized models). `manifest.json` lists every file with its size and SHA-256 and which chip set it
belongs to. Sources, changes and full licence texts: [`LICENSES/`](LICENSES/MODEL_NOTICES.txt).

The root of this repository is the **Android** set. **`pc/`** is the **Windows** set, with its own
`pc/manifest.json`: the same models, with NPU programs for Snapdragon X Elite PCs (`pc/npu/X1E/`, SC8380XP) and an
8-bit CPU set (`pc/cpu/`) for other PCs.

The NPU programs were compiled with Qualcomm AI Engine Direct (QNN) and are provided only for use by the GlowJob
app. Qualcomm, Snapdragon and Hexagon are trademarks of Qualcomm Incorporated.

## Use restrictions

The AI background models are licensed under the CreativeML OpenRAIL-M licence. You may not use them, or any
derivative of them:

- In any way that violates any applicable national, federal, state, local or international law or regulation;
- For the purpose of exploiting, harming or attempting to exploit or harm minors in any way;
- To generate or disseminate verifiably false information and/or content with the purpose of harming others;
- To generate or disseminate personal identifiable information that can be used to harm an individual;
- To defame, disparage or otherwise harass others;
- For fully automated decision making that adversely impacts an individual's legal rights or otherwise creates or
  modifies a binding, enforceable obligation;
- For any use intended to or which has the effect of discriminating against or harming individuals or groups based
  on online or offline social behavior or known or predicted personal or personality characteristics;
- To exploit any of the vulnerabilities of a specific group of persons based on their age, social, physical or
  mental characteristics, in order to materially distort the behavior of a person pertaining to that group in a
  manner that causes or is likely to cause that person or another person physical or psychological harm;
- For any use intended to or which has the effect of discriminating against individuals or groups based on legally
  protected characteristics or categories;
- To provide medical advice and medical results interpretation;
- To generate or disseminate information for the purpose to be used for administration of justice, law
  enforcement, immigration or asylum processes, such as predicting an individual will commit fraud/crime
  commitment (e.g. by text profiling, drawing causal relationships between assertions made in documents,
  indiscriminate and arbitrarily-targeted use).

Anyone you pass these models on to must be bound by the same restrictions.

## Credits

IC-Light (Lvmin Zhang), Realistic Vision V5.1 (SG161222), Stable Diffusion VAE (Stability AI), CLIP (OpenAI),
BiRefNet (Peng Zheng et al.), rembg (Daniel Gatis), Depth Anything V2 (Lihe Yang et al.), Real-ESRGAN (Xintao Wang
et al.).
