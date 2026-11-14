from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt
from diffusers import DDIMScheduler, TextToVideoSDPipeline

ZEROSCOPE = "cerspense/zeroscope_v2_576w"


class Zeroscope:
    """Thin wrapper around diffusers' TextToVideoSDPipeline exposing what score distillation needs."""

    def __init__(self, model_id: str = ZEROSCOPE, device: str = "cuda", dtype=torch.float16, vae_on_cpu: bool = False):
        self.device = device
        self.dtype = dtype
        self.pipe = TextToVideoSDPipeline.from_pretrained(model_id, torch_dtype=dtype)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)
        self.unet = self.pipe.unet.to(device).eval().requires_grad_(False)
        self.text_encoder = self.pipe.text_encoder.to(device).eval().requires_grad_(False)
        self.vae = self.pipe.vae.eval().requires_grad_(False)
        self.vae.to("cpu" if vae_on_cpu else device)
        self.tokenizer = self.pipe.tokenizer
        self.scheduler = self.pipe.scheduler
        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        self.num_train_timesteps = self.scheduler.config.num_train_timesteps
        self.scaling = self.vae.config.scaling_factor

    # ---- text -------------------------------------------------------------------------------
    @torch.no_grad()
    def encode_prompt(self, prompt: str, negative: str = "") -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (uncond, cond) embeddings each (1, 77, C)."""
        pos, neg = self.pipe.encode_prompt(prompt, self.device, 1, True, negative_prompt=negative)  # diffusers returns (cond, uncond)
        return neg, pos

    # ---- vae --------------------------------------------------------------------------------
    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """(1, 3, N, H, W) in [-1,1] -> latents (1, 4, N, H/8, W/8) already scaled."""
        b, c, n, h, w = video.shape
        x = video.permute(0, 2, 1, 3, 4).reshape(b * n, c, h, w).to(self.vae.device, self.dtype)
        z = self.vae.encode(x).latent_dist.mean * self.scaling
        return z.reshape(b, n, 4, h // 8, w // 8).permute(0, 2, 1, 3, 4).to(self.device, torch.float32)

    @torch.no_grad()
    def decode_latents(self, z: torch.Tensor) -> torch.Tensor:
        """latents (1, 4, N, h, w) -> video (1, 3, N, H, W) float in [-1, 1]."""
        vae_dev = self.vae.device
        return self.pipe.decode_latents(z.to(vae_dev, self.dtype)).to(self.device)

    # ---- diffusion ----------------------------------------------------------------------------
    def add_noise(self, z0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        a = self.alphas_cumprod[t].float()
        return a.sqrt() * z0 + (1 - a).sqrt() * noise

    def predict_eps(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        uncond: torch.Tensor,
        cond: torch.Tensor,
        guidance_scale: float,
        grad: bool = False,
    ) -> torch.Tensor:
        """CFG epsilon prediction. Batch is [uncond, cond] so hooks see the cond half at index 1."""
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            z_in = torch.cat([z_t, z_t]).to(self.dtype)
            emb = torch.cat([uncond, cond])
            out = self.unet(z_in, t, encoder_hidden_states=emb).sample.float()
            e_u, e_c = out.chunk(2)
            return e_u + guidance_scale * (e_c - e_u)

    def predict_eps_cond(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, grad: bool = True) -> torch.Tensor:
        """Conditional-only epsilon (batch 1). Used for the SSM pass that must backprop through the UNet."""
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            return self.unet(z_t.to(self.dtype), t, encoder_hidden_states=cond).sample.float()

    def set_lora(self, enabled: bool) -> None:
        if getattr(self, "has_lora", False):
            from .vsd import set_lora_enabled
            set_lora_enabled(self.unet, enabled)

    @torch.no_grad()
    def invert_source(self, z0: torch.Tensor, uncond: torch.Tensor, cond: torch.Tensor, n_steps: int = 50, guidance_scale: float = 1.0) -> dict[int, torch.Tensor]:
        """Deterministic DDIM inversion of z0 (SDI-style). Returns {t: eps_t} where eps_t is the noise that
        maps z0 to the inverted z_t:  z_t = sqrt(a_t) z0 + sqrt(1-a_t) eps_t.  Shared by both DDS branches."""
        ac = self.alphas_cumprod
        ts = torch.linspace(0, self.num_train_timesteps - 1, n_steps + 1).round().long().tolist()[1:]
        z, t_prev, out = z0.clone(), -1, {}
        for t in ts:
            a_prev = ac[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=self.device)
            a_t = ac[t]
            t_eval = torch.tensor([max(t_prev, 0)], device=self.device)
            eps = self.predict_eps(z, t_eval, uncond, cond, guidance_scale)
            x0 = (z - (1 - a_prev).sqrt() * eps) / a_prev.sqrt()
            z = a_t.sqrt() * x0 + (1 - a_t).sqrt() * eps
            out[t] = ((z - a_t.sqrt() * z0) / (1 - a_t).sqrt()).detach()
            t_prev = t
        return out

    # ---- memory -------------------------------------------------------------------------------
    def enable_block_checkpointing(self) -> None:
        """diffusers' 3D blocks ignore enable_gradient_checkpointing(); wrap each block manually."""
        blocks = list(self.unet.down_blocks) + [self.unet.mid_block] + list(self.unet.up_blocks)
        for blk in blocks:
            if getattr(blk, "_dm_wrapped", False):
                continue
            orig = blk.forward

            def wrapped(*args, _orig=orig, **kwargs):
                if torch.is_grad_enabled():
                    return ckpt.checkpoint(lambda *a: _orig(*a, **kwargs), *args, use_reentrant=False)
                return _orig(*args, **kwargs)

            blk.forward = wrapped
            blk._dm_wrapped = True
