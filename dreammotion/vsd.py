"""LoRA branch for Variational Score Distillation (ProlificDreamer) on the Zeroscope UNet3D.

VSD replaces the random noise in SDS by the prediction of a LoRA-adapted copy of the UNet that is trained
online on the current (edited) latents:  grad = eps_theta(z_t, y) - eps_lora(z_t, y).
Delta-VSD (our editing variant) subtracts the same quantity evaluated at the source video, mirroring DDS:
  grad = [eps_theta(z_t^tgt, y_tgt) - eps_lora(z_t^tgt, y_tgt)] - [eps_theta(z_t^src, y_src) - eps_lora(z_t^src, y_src)].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.tuners_utils import BaseTunerLayer

TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]  # all attention projections (spatial + temporal, self + cross)


def add_lora(unet, rank: int = 4) -> list[torch.nn.Parameter]:
    # UNet3DConditionModel lacks diffusers' PeftAdapterMixin, so inject with peft directly
    cfg = LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=TARGETS)
    inject_adapter_in_model(cfg, unet, adapter_name="vsd")
    params = [p for n, p in unet.named_parameters() if "lora_" in n]
    for p in params:  # keep trainable weights in fp32 for AdamW; peft casts activations as needed
        p.data = p.data.float()
        p.requires_grad_(True)
    set_lora_enabled(unet, False)
    return params


def set_lora_enabled(unet, enabled: bool) -> None:
    for m in unet.modules():
        if isinstance(m, BaseTunerLayer):
            m.enable_adapters(enabled)


def lora_denoise_loss(unet, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, noise: torch.Tensor, dtype) -> torch.Tensor:
    """Standard eps-prediction loss for the LoRA branch (adapters must be enabled by the caller)."""
    pred = unet(z_t.detach().to(dtype), t, encoder_hidden_states=cond).sample.float()
    return F.mse_loss(pred, noise.float())
