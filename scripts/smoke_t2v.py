"""Sanity check: plain Zeroscope text-to-video on this GPU, report peak memory and time."""
import argparse, time
import _common  # noqa: F401
import torch
from dreammotion.model import Zeroscope
from dreammotion.video_io import save_video

p = argparse.ArgumentParser()
p.add_argument("--prompt", default="a dog running on the beach, high quality")
p.add_argument("--frames", type=int, default=8)
p.add_argument("--height", type=int, default=320)
p.add_argument("--width", type=int, default=576)
p.add_argument("--steps", type=int, default=30)
p.add_argument("--out", default="outputs/smoke_t2v/dog")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

m = Zeroscope()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
g = torch.Generator("cuda").manual_seed(a.seed)
res = m.pipe(a.prompt, num_frames=a.frames, height=a.height, width=a.width, num_inference_steps=a.steps, guidance_scale=9.0, generator=g, output_type="pt")
video = res.frames  # (1, N, 3, H, W) in [0,1]? check
video = torch.as_tensor(video)
if video.ndim == 5 and video.shape[1] == a.frames:  # (B,N,C,H,W) in [0,1]
    video = video.permute(0, 2, 1, 3, 4) * 2 - 1
print(f"frames tensor {tuple(video.shape)} range [{video.min():.2f},{video.max():.2f}]")
print(f"T2V {a.frames}f {a.height}x{a.width} {a.steps} steps: {time.time()-t0:.1f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
save_video(video, a.out)
print("saved", a.out)
