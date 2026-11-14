from __future__ import annotations

import os
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def _read_frames(path: str | Path) -> list[np.ndarray]:
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)
        if not files:
            raise FileNotFoundError(f"no image frames under {path}")
        return [iio.imread(f) for f in files]
    # mp4 / gif
    frames = iio.imread(path)  # (N, H, W, C)
    return [f for f in frames]


def load_video(
    path: str | Path,
    num_frames: int = 8,
    height: int = 320,
    width: int = 576,
    start: int = 0,
    stride: int = 1,
    device: str = "cuda",
) -> torch.Tensor:
    """Returns float tensor in [-1, 1] with shape (1, 3, N, H, W)."""
    frames = _read_frames(path)
    idx = list(range(start, start + num_frames * stride, stride))
    if idx[-1] >= len(frames):
        raise ValueError(f"video has {len(frames)} frames, requested indices up to {idx[-1]}")
    arr = np.stack([frames[i][..., :3] for i in idx]).astype(np.float32) / 127.5 - 1.0  # (N,H,W,3)
    x = torch.from_numpy(arr).permute(0, 3, 1, 2)  # (N,3,H,W)
    x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
    return x.permute(1, 0, 2, 3)[None].to(device)


def load_masks(
    path: str | Path | None,
    num_frames: int,
    latent_hw: tuple[int, int],
    start: int = 0,
    stride: int = 1,
    device: str = "cuda",
) -> torch.Tensor:
    """Binary per-frame masks resized to latent resolution: (1, 1, N, h, w). None -> all ones."""
    if path is None:
        return torch.ones(1, 1, num_frames, *latent_hw, device=device)
    frames = _read_frames(path)
    idx = list(range(start, start + num_frames * stride, stride))
    arr = np.stack([frames[i] for i in idx]).astype(np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]
    m = torch.from_numpy(arr)[:, None] / 255.0  # (N,1,H,W)
    m = F.interpolate(m, size=latent_hw, mode="bilinear", align_corners=False)
    m = (m > 0.5).float()
    return m.permute(1, 0, 2, 3)[None].to(device)


def tensor_to_uint8(video: torch.Tensor) -> np.ndarray:
    """(1, 3, N, H, W) in [-1, 1] -> (N, H, W, 3) uint8."""
    v = video[0].detach().float().clamp(-1, 1).permute(1, 2, 3, 0).cpu().numpy()
    return ((v + 1.0) * 127.5).round().astype(np.uint8)


def save_video(video: torch.Tensor | np.ndarray, out: str | Path, fps: int = 8, frames_dir: bool = True) -> None:
    """Writes out.mp4 + out.gif (+ frames/*.png if frames_dir)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = video if isinstance(video, np.ndarray) else tensor_to_uint8(video)
    iio.imwrite(out.with_suffix(".mp4"), arr, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1)
    iio.imwrite(out.with_suffix(".gif"), arr, duration=1000 // fps, loop=0)
    if frames_dir:
        d = out.parent / f"{out.stem}_frames"
        d.mkdir(exist_ok=True)
        for i, f in enumerate(arr):
            iio.imwrite(d / f"{i:03d}.png", f)
