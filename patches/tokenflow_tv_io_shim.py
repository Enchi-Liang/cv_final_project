"""Minimal stand-in for torchvision.io.read_video / write_video (removed in torchvision 0.26), via imageio."""
import imageio.v3 as iio
import numpy as np
import torch


def read_video(path, output_format="THWC", **_):
    v = torch.from_numpy(np.ascontiguousarray(iio.imread(path, plugin="pyav")))  # T,H,W,C uint8
    if output_format == "TCHW":
        v = v.permute(0, 3, 1, 2)
    return v, torch.empty(0), {}


def write_video(filename, video_array, fps, video_codec="libx264", options=None, **_):
    a = video_array.cpu().numpy() if torch.is_tensor(video_array) else np.asarray(video_array)
    iio.imwrite(filename, a.astype(np.uint8), fps=fps, codec=video_codec or "libx264", plugin="pyav")
