from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from tqdm import tqdm

from .features import KeyRecorder
from .losses import dds_gradient, ssm_losses
from .vsd import add_lora, lora_denoise_loss
from .model import Zeroscope


@dataclass
class EditConfig:
    steps: int = 200
    lr: float = 0.4
    guidance_scale: float = 9.0
    t_min: float = 0.05
    t_max: float = 0.95
    lambda_dds: float = 1.0
    dds_weighting: str = "dds"   # "dds": w(t)=1 (official DDS code) | "sds": w(t)=1-alpha_t
    dds_grad_scale: float = 2000.0  # official DDS code multiplies the loss by 2000
    lambda_s: float = 1.0     # S-SSM weight (paper does not report; sweep)
    lambda_t: float = 1.0     # T-SSM weight
    ssm_layers: list[int] | None = None  # indices into decoder self-attn layers; None = all
    ssm_every: int = 1        # compute SSM (needs UNet backprop) every k steps
    ssm_loss_scale: float = 1e6  # loss scaling for the fp16 backward (divided out afterwards)
    ssm_t_max: float = 1.0       # compute SSM only when t < ssm_t_max * T (features are noise-dominated at large t)
    ssm_mask_grad: bool = False  # restrict the SSM gradient to the DDS mask
    ssm_grad_clip: float = 0.0   # if > 0, clip SSM grad RMS to ssm_grad_clip * DDS grad RMS
    checkpointing: bool = True
    seed: int = 0
    log_every: int = 20
    save_every: int = 0       # 0 = only final
    distill: str = "dds"       # dds | vsd | dvsd  (score-distillation term)
    lora_rank: int = 4
    lora_lr: float = 1e-4
    lora_train_src: bool = True  # dvsd: also fit the LoRA on the source pair (alternating steps)
    noise_mode: str = "random"  # random | inverted  (SDI-style: noise from a cached DDIM inversion of the source)
    inv_steps: int = 50
    inv_cfg: float = 1.0

    def __post_init__(self):
        # coerce numeric fields (YAML reads "1e3" / "1.0e6" as strings)
        for f in ("lr", "guidance_scale", "t_min", "t_max", "lambda_dds", "lambda_s", "lambda_t", "ssm_loss_scale", "dds_grad_scale", "ssm_t_max", "ssm_grad_clip"):
            setattr(self, f, float(getattr(self, f)))
        self.lora_lr = float(self.lora_lr)
        self.inv_cfg = float(self.inv_cfg)
        for f in ("steps", "ssm_every", "seed", "log_every", "save_every", "lora_rank", "inv_steps"):
            setattr(self, f, int(getattr(self, f)))


def optimize_video(
    model: Zeroscope,
    z_src: torch.Tensor,
    src_prompt: str,
    tgt_prompt: str,
    mask: torch.Tensor,
    cfg: EditConfig,
    out_dir: str | Path | None = None,
    negative_prompt: str = "",
) -> torch.Tensor:
    """DreamMotion optimisation: returns edited latents (1, 4, N, h, w)."""
    g = torch.Generator(device=model.device).manual_seed(cfg.seed)
    n = z_src.shape[2]
    use_ssm = (cfg.lambda_s > 0 or cfg.lambda_t > 0)

    unc, c_src = model.encode_prompt(src_prompt, negative_prompt)
    _, c_tgt = model.encode_prompt(tgt_prompt, negative_prompt)

    use_lora = cfg.distill in ("vsd", "dvsd")
    lora_opt = None
    if use_lora:
        if not getattr(model, "has_lora", False):
            model.lora_params = add_lora(model.unet, cfg.lora_rank)
            model.has_lora = True
        lora_opt = torch.optim.AdamW(model.lora_params, lr=cfg.lora_lr, weight_decay=0.0)
    model.set_lora(False)
    if cfg.checkpointing and (use_ssm or use_lora):
        model.enable_block_checkpointing()

    inv_noise = None
    if cfg.noise_mode == "inverted":
        inv_noise = model.invert_source(z_src, unc, c_src, cfg.inv_steps, cfg.inv_cfg)
        inv_ts = torch.tensor(sorted(inv_noise.keys()), device=model.device)

    z_tgt = z_src.detach().clone().float().requires_grad_(True)
    opt = torch.optim.SGD([z_tgt], lr=cfg.lr)
    rec = KeyRecorder(model.unet, "up", cfg.ssm_layers) if use_ssm else None

    t_lo, t_hi = int(cfg.t_min * model.num_train_timesteps), int(cfg.t_max * model.num_train_timesteps)
    history = []
    out_dir = Path(out_dir) if out_dir else None
    pbar = tqdm(range(cfg.steps), desc="DreamMotion", dynamic_ncols=True)
    t0 = time.time()
    for step in pbar:
        t = torch.randint(t_lo, t_hi, (1,), generator=g, device=model.device)
        if inv_noise is None:
            noise = torch.randn(z_src.shape, generator=g, device=model.device)
        else:  # snap t to the nearest cached inversion timestep and reuse its noise
            t = inv_ts[(inv_ts - t).abs().argmin()].view(1)
            noise = inv_noise[int(t)]
        zt_src = model.add_noise(z_src, noise, t)
        zt_tgt = model.add_noise(z_tgt, noise, t)
        do_ssm = use_ssm and (step % cfg.ssm_every == 0) and (int(t) < cfg.ssm_t_max * model.num_train_timesteps)

        # (a) CFG eps for source and target, no grad (DDS term needs no UNet backprop)
        if rec is not None:
            rec.enabled = do_ssm
        eps_src = model.predict_eps(zt_src, t, unc, c_src, cfg.guidance_scale, grad=False)
        keys_src = rec.pop() if do_ssm else None
        if rec is not None:
            rec.enabled = False
        eps_tgt = model.predict_eps(zt_tgt, t, unc, c_tgt, cfg.guidance_scale, grad=False)
        # (b) cond-only forward WITH grad on the target to record keys for S-SSM / T-SSM
        keys_tgt = None
        if do_ssm:
            rec.enabled = True
            model.predict_eps_cond(zt_tgt, t, c_tgt, grad=True)
            keys_tgt = rec.pop()
            rec.enabled = False  # checkpoint recompute during backward must not re-record

        # (c) gradients: SSM via scaled backward (fp16 UNet underflows otherwise), DDS added analytically
        opt.zero_grad(set_to_none=True)
        ls = lt = torch.zeros(())
        if do_ssm:
            ls, lt = ssm_losses(keys_tgt, keys_src, n)
            loss_ssm = cfg.lambda_s * ls + cfg.lambda_t * lt
            scale = cfg.ssm_loss_scale  # dynamic loss scaling: fp16 UNet underflows tiny grads, overflows huge ones
            while True:
                (scale * loss_ssm).backward(retain_graph=True)
                if torch.isfinite(z_tgt.grad).all():
                    z_tgt.grad.div_(scale)
                    break
                z_tgt.grad = None
                scale /= 64.0
                if scale < 1e-3:
                    z_tgt.grad = torch.zeros_like(z_tgt)
                    break
            del loss_ssm
        if cfg.distill == "dds":
            g_dds = cfg.lambda_dds * dds_gradient(eps_tgt, eps_src, mask, t, model.alphas_cumprod, z_tgt.shape[-2:], cfg.dds_weighting, cfg.dds_grad_scale)
        else:
            # (d) VSD / Delta-VSD: LoRA branch (cond-only) stands in for the noise / the source calibration
            model.set_lora(True)
            eps_lora_tgt = model.predict_eps_cond(zt_tgt.detach(), t, c_tgt, grad=False)
            delta_tgt = eps_tgt - eps_lora_tgt
            if cfg.distill == "dvsd":
                eps_lora_src = model.predict_eps_cond(zt_src, t, c_src, grad=False)
                delta_tgt = delta_tgt - (eps_src - eps_lora_src)
            g_dds = cfg.lambda_dds * dds_gradient(delta_tgt, torch.zeros_like(delta_tgt), mask, t, model.alphas_cumprod, z_tgt.shape[-2:], cfg.dds_weighting, cfg.dds_grad_scale)
            # LoRA update: denoising loss on the current latents (alternate with the source pair for dvsd)
            lora_opt.zero_grad(set_to_none=True)
            if cfg.distill == "dvsd" and cfg.lora_train_src and step % 2 == 1:
                lora_denoise_loss(model.unet, zt_src, t, c_src, noise, model.dtype).backward()
            else:
                lora_denoise_loss(model.unet, zt_tgt, t, c_tgt, noise, model.dtype).backward()
            lora_opt.step()
            model.set_lora(False)
        if z_tgt.grad is not None:
            if cfg.ssm_mask_grad:
                z_tgt.grad.mul_(mask)
            if cfg.ssm_grad_clip > 0:
                r_ssm, r_dds = z_tgt.grad.pow(2).mean().sqrt(), g_dds.pow(2).mean().sqrt()
                lim = cfg.ssm_grad_clip * r_dds
                if r_ssm > lim > 0:
                    z_tgt.grad.mul_(lim / r_ssm)
        g_ssm_rms = float(z_tgt.grad.pow(2).mean().sqrt()) if z_tgt.grad is not None else 0.0
        z_tgt.grad = g_dds if z_tgt.grad is None else z_tgt.grad + g_dds
        grad_rms = float(g_dds.pow(2).mean().sqrt())
        opt.step()

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            rowd = dict(step=step, t=int(t), g_dds=grad_rms, g_ssm=g_ssm_rms, s_ssm=float(ls), t_ssm=float(lt),
                        mem_gb=torch.cuda.max_memory_allocated() / 2**30, sec=time.time() - t0)
            history.append(rowd)
            pbar.set_postfix({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in rowd.items() if k != "step"})
        if out_dir and cfg.save_every and step and step % cfg.save_every == 0:
            torch.save(z_tgt.detach().cpu(), out_dir / f"z_step{step:04d}.pt")

    if rec is not None:
        rec.remove()
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "history.json").write_text(json.dumps(dict(config=asdict(cfg), history=history), indent=1))
    return z_tgt.detach()
