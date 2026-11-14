from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class Evaluator:
    """CLIP-T (prompt vs frames), CLIP-F (neighbouring frames), Frame-LPIPS (neighbouring frames)."""

    def __init__(self, device: str = "cuda", clip_name: str = "ViT-B-32", clip_pretrained: str = "laion2b_s34b_b79k"):
        import lpips
        import open_clip

        self.device = device
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(clip_name, pretrained=clip_pretrained, device=device)
        self.clip.eval()
        self.tok = open_clip.get_tokenizer(clip_name)
        self.lpips = lpips.LPIPS(net="alex").to(device).eval()

    @torch.no_grad()
    def _img_feats(self, frames: np.ndarray) -> torch.Tensor:
        from PIL import Image

        x = torch.stack([self.preprocess(Image.fromarray(f)) for f in frames]).to(self.device)
        return F.normalize(self.clip.encode_image(x).float(), dim=-1)

    @torch.no_grad()
    def __call__(self, frames: np.ndarray, prompt: str) -> dict[str, float]:
        """frames: (N, H, W, 3) uint8."""
        f = self._img_feats(frames)
        t = F.normalize(self.clip.encode_text(self.tok([prompt]).to(self.device)).float(), dim=-1)
        clip_t = (f @ t.T).mean().item()
        clip_f = (f[:-1] * f[1:]).sum(-1).mean().item()
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().to(self.device) / 127.5 - 1
        lp = self.lpips(x[:-1], x[1:]).mean().item()
        return dict(clip_t=clip_t, clip_f=clip_f, frame_lpips=lp)

    @torch.no_grad()
    def lpips_pair(self, a: np.ndarray, b: np.ndarray) -> float:
        """Mean LPIPS between corresponding frames of two (N, H, W, 3) uint8 videos (structure preservation)."""
        x = torch.from_numpy(a).permute(0, 3, 1, 2).float().to(self.device) / 127.5 - 1
        y = torch.from_numpy(b).permute(0, 3, 1, 2).float().to(self.device) / 127.5 - 1
        return self.lpips(x, y).mean().item()
