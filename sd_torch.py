"""Model tooling only (not used by the app at runtime): builds the IC-Light SD 1.5 pipeline in torch/diffusers.

The export scripts (export_unet_onnx.py, export_vae_onnx.py, export_portable_models.py, export_phone_models.py)
turn it into ONNX models; the app itself (edit_photo.py / glow_engine.py) runs those ONNX models without torch.
"""
import os
import warnings

import torch
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from diffusers.utils import logging as diffusers_logging
from safetensors.torch import load_file

from glow_engine import ICLIGHT_PATH

warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="diffusers")
diffusers_logging.disable_progress_bar()
torch.set_num_threads(os.cpu_count() or 8)

BASE_MODEL = "SG161222/Realistic_Vision_V5.1_noVAE"
VAE_MODEL = "stabilityai/sd-vae-ft-mse"
_pipe = None


def load_ic_light_pipe():
    """SD 1.5 (Realistic Vision 5.1 + ft-mse VAE) with the IC-Light fc UNet (8 input channels), fp32 on CPU.
    The UNet takes cat(noisy latent, foreground latent) as its 8-channel `sample`."""
    global _pipe
    if _pipe is not None:
        return _pipe
    if not ICLIGHT_PATH.exists():
        raise FileNotFoundError(f"IC-Light weights not found: {ICLIGHT_PATH}")
    vae = AutoencoderKL.from_pretrained(VAE_MODEL, torch_dtype=torch.float32)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        BASE_MODEL, vae=vae, safety_checker=None, requires_safety_checker=False, torch_dtype=torch.float32)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", solver_type="midpoint", use_karras_sigmas=True)
    unet = pipe.unet
    with torch.no_grad():
        new_conv_in = torch.nn.Conv2d(8, unet.conv_in.out_channels, unet.conv_in.kernel_size,
                                      unet.conv_in.stride, unet.conv_in.padding)
        new_conv_in.weight.zero_()
        new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
        new_conv_in.bias.copy_(unet.conv_in.bias)
        unet.conv_in = new_conv_in
        sd_offset = load_file(str(ICLIGHT_PATH))
        sd_origin = unet.state_dict()
        for k, v in sd_offset.items():
            sd_origin[k] = sd_origin[k] + v.to(sd_origin[k].dtype)
        unet.load_state_dict(sd_origin, strict=True)
    pipe.set_progress_bar_config(disable=True)
    _pipe = pipe
    return pipe
