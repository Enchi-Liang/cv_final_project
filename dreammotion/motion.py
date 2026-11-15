"""Motion-fidelity metrics between a source and an edited video, following DMT (Yatim et al., CVPR 2024):
tracklets from CoTracker3 on both videos; corr(tau, tau') = mean_k cos(d_k(tau), d_k(tau')) over per-step
displacements; score = 0.5 * (mean_out max_in corr + mean_in max_out corr), over moving tracklets.
Because the same query grid is used on both videos we also report the mean trajectory error in pixels.
CoTracker is imported from a pinned local clone (data/co-tracker-dl/co-tracker) rather than torch.hub.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CT_ROOT = Path(__file__).resolve().parents[1] / "data" / "co-tracker-dl" / "co-tracker"
CT_CKPT = CT_ROOT / "checkpoints" / "scaled_offline.pth"


class MotionFidelity:
    def __init__(self, device: str = "cuda", grid_size: int = 20):
        if str(CT_ROOT) not in sys.path:
            sys.path.insert(0, str(CT_ROOT))
        from cotracker.predictor import CoTrackerPredictor

        self.device, self.grid_size = device, grid_size
        self.model = CoTrackerPredictor(checkpoint=None, window_len=60, v2=False)
        self.model.model.load_state_dict(torch.load(CT_CKPT, map_location="cpu"))
        self.model = self.model.to(device).eval()

    @torch.no_grad()
    def tracks(self, frames: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """frames (T, H, W, 3) uint8 -> tracks (T, N, 2) float, visibility (T, N) bool."""
        v = torch.from_numpy(np.ascontiguousarray(frames[..., :3])).permute(0, 3, 1, 2)[None].float().to(self.device)
        tr, vis = self.model(v, grid_size=self.grid_size)
        return tr[0], vis[0].bool()

    @staticmethod
    def _corr_matrix(d_a: torch.Tensor, d_b: torch.Tensor) -> torch.Tensor:
        """d_a (K, Na, 2), d_b (K, Nb, 2) per-step displacements -> (Na, Nb) mean cosine similarity."""
        a = F.normalize(d_a, dim=-1, eps=1e-6)
        b = F.normalize(d_b, dim=-1, eps=1e-6)
        return torch.einsum("kac,kbc->ab", a, b) / a.shape[0]

    @torch.no_grad()
    def __call__(self, src: np.ndarray, edit: np.ndarray, min_motion_px: float = 0.5) -> dict[str, float]:
        ts, vs = self.tracks(src)
        te, ve = self.tracks(edit)
        d_s, d_e = ts[1:] - ts[:-1], te[1:] - te[:-1]  # (T-1, N, 2)
        moving_s = d_s.norm(dim=-1).mean(0) > min_motion_px
        moving_e = d_e.norm(dim=-1).mean(0) > min_motion_px
        if moving_s.sum() == 0 or moving_e.sum() == 0:
            mf = float("nan")
        else:
            C = self._corr_matrix(d_s[:, moving_s], d_e[:, moving_e])
            mf = 0.5 * (C.max(0).values.mean() + C.max(1).values.mean()).item()
        vis = vs.all(0)
        err = (ts[:, vis] - te[:, vis]).norm(dim=-1).mean().item() if vis.any() else float("nan")
        out = dict(motion_fidelity=mf, track_err_px=err, n_moving=int(moving_s.sum()))
        out["mf_dmt"] = self.dmt_official(src, edit)
        return out

    @torch.no_grad()
    def dmt_official(self, src: np.ndarray, edit: np.ndarray, grid_size: int = 55) -> float:
        """Motion-fidelity score exactly as in DMT's motion_fidelity_score.py (the metric DreamMotion reports):
        55x55 CoTracker grid, no mask, no visibility / motion filtering, edit tracks are the rows,
        identity subtracted from the similarity matrix, mean over rows of the row max.
        Only change: eps=1e-6 in the normalisation (the original divides 0/0 for static points -> NaN)."""
        def tr(v):
            x = torch.from_numpy(np.ascontiguousarray(v[..., :3])).permute(0, 3, 1, 2)[None].float().to(self.device)
            t, _ = self.model(x, grid_size=grid_size)
            return t[0].permute(1, 0, 2)  # (N, T, 2)
        te, ts = tr(edit), tr(src)
        de = F.normalize(te[:, 1:] - te[:, :-1], dim=-1, eps=1e-6)
        ds = F.normalize(ts[:, 1:] - ts[:, :-1], dim=-1, eps=1e-6)
        S = torch.einsum("ntc,mtc->nmt", de, ds).mean(-1)
        S = S - torch.eye(S.shape[0], device=S.device)
        return S.max(dim=1).values.mean().item()
