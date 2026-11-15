from __future__ import annotations

import torch
import torch.nn.functional as F


def dds_surrogate_loss(z_tgt: torch.Tensor, eps_tgt: torch.Tensor, eps_src: torch.Tensor, mask: torch.Tensor, t: torch.Tensor, alphas_cumprod: torch.Tensor, weighting: str = "dds", grad_scale: float = 2000.0) -> tuple[torch.Tensor, float]:
    """Video DDS (Eq. 10 of DreamMotion): grad = w(t) * (eps_tgt - eps_src) * mask.

    Returned as a surrogate loss whose gradient w.r.t. z_tgt equals the DDS gradient (eps terms are
    detached, so this term needs no backprop through the UNet). Normalisation follows the official DDS
    notebook: w(t) = 1, loss = sum(z * grad) / (h * w), then multiplied by 2000 before backward.
    Also returns the RMS of the (masked) gradient for logging.
    """
    if weighting == "sds":
        w = (1 - alphas_cumprod[t]).float()
    else:  # "dds": alpha_exp = sigma_exp = 0 in the official code
        w = torch.ones((), device=z_tgt.device)
    grad = torch.nan_to_num(w * (eps_tgt.detach() - eps_src.detach()) * mask)
    h, w_ = z_tgt.shape[-2:]
    loss = grad_scale * (grad * z_tgt).sum() / (h * w_)
    return loss, float(grad.pow(2).mean().sqrt())


def dds_gradient(eps_tgt: torch.Tensor, eps_src: torch.Tensor, mask: torch.Tensor, t: torch.Tensor, alphas_cumprod: torch.Tensor, latent_hw: tuple[int, int], weighting: str = "dds", grad_scale: float = 2000.0) -> torch.Tensor:
    """The DDS gradient dL/dz itself (same normalisation as dds_surrogate_loss), no autograd needed."""
    w = (1 - alphas_cumprod[t]).float() if weighting == "sds" else torch.ones((), device=eps_tgt.device)
    grad = torch.nan_to_num(w * (eps_tgt.detach() - eps_src.detach()) * mask)
    return grad_scale * grad / (latent_hw[0] * latent_hw[1])


def _cond_half(k: torch.Tensor, num_frames: int) -> torch.Tensor:
    """(B*N, HW, C) with B=2 (uncond, cond) -> cond frames (N, HW, C)."""
    return k[-num_frames:]


def spatial_self_similarity(k: torch.Tensor) -> torch.Tensor:
    """(N, HW, C) -> (N, HW, HW) cosine similarity between all spatial pairs per frame."""
    kn = F.normalize(k.float(), dim=-1)
    return kn @ kn.transpose(1, 2)


def temporal_self_similarity(k: torch.Tensor) -> torch.Tensor:
    """(N, HW, C) -> spatial marginal mean (N, C) -> (N, N) cosine similarity across frames."""
    m = F.normalize(k.float().mean(dim=1), dim=-1)
    return m @ m.T


def _frame_ssm_mse(kt_i: torch.Tensor, ks_i: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(spatial_self_similarity(kt_i[None]), spatial_self_similarity(ks_i[None]))


def _spatial_ssm_mse_chunked(kt: torch.Tensor, ks: torch.Tensor) -> torch.Tensor:
    """== F.mse_loss(spatial_self_similarity(kt), spatial_self_similarity(ks)), computed frame by frame under
    gradient checkpointing so only one (HW x HW) map is alive at a time (16 frames x 2880^2 fp32 OOMs on 16 GB)."""
    from torch.utils.checkpoint import checkpoint
    n = kt.shape[0]
    total = torch.zeros((), device=kt.device)
    for i in range(n):
        if kt.requires_grad:
            total = total + checkpoint(_frame_ssm_mse, kt[i], ks[i], use_reentrant=False)
        else:
            total = total + _frame_ssm_mse(kt[i], ks[i])
    return total / n


def ssm_losses(keys_tgt: list[torch.Tensor], keys_src: list[torch.Tensor], num_frames: int, max_tokens: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Spatial (S-SSM) and temporal (T-SSM) self-similarity matching, averaged over recorded layers.

    Layers whose token count exceeds max_tokens are skipped for S-SSM (HW x HW map too large) but
    still used for T-SSM.
    """
    s_loss = torch.zeros((), device=keys_tgt[0].device)
    t_loss = torch.zeros((), device=keys_tgt[0].device)
    n_s = 0
    for kt, ks in zip(keys_tgt, keys_src):
        kt, ks = _cond_half(kt, num_frames), _cond_half(ks, num_frames).detach()
        t_loss = t_loss + F.mse_loss(temporal_self_similarity(kt), temporal_self_similarity(ks))
        if kt.shape[1] <= max_tokens:
            s_loss = s_loss + _spatial_ssm_mse_chunked(kt, ks)
            n_s += 1
    return s_loss / max(n_s, 1), t_loss / len(keys_tgt)
