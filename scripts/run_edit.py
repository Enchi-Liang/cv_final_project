"""Edit a video with DreamMotion.

Example:
  python scripts/run_edit.py --video data/davis/dog --mask data/davis_masks/dog \
      --src "a dog running" --tgt "a wolf running" --out outputs/dog_wolf
"""
import argparse, time
import _common  # noqa: F401
import torch, yaml
from dreammotion.model import Zeroscope
from dreammotion.optimize import EditConfig, optimize_video
from dreammotion.video_io import load_masks, load_video, save_video

p = argparse.ArgumentParser()
p.add_argument("--video", required=True, help="mp4/gif or directory of frames")
p.add_argument("--mask", default=None, help="mp4/gif or directory of per-frame binary masks (optional)")
p.add_argument("--src", required=True, help="source prompt describing the input video")
p.add_argument("--tgt", required=True, help="target prompt")
p.add_argument("--neg", default="")
p.add_argument("--out", required=True)
p.add_argument("--config", default="configs/default.yaml")
p.add_argument("--set", nargs="*", default=[], help="override edit params, e.g. steps=50 lambda_s=0")
a = p.parse_args()

cfg_all = yaml.safe_load(open(a.config))
v, e = cfg_all["video"], cfg_all["edit"]
def _parse(val):
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)  # accepts 1e3, which YAML would read as a string
    except ValueError:
        return yaml.safe_load(val)

for kv in a.set:
    k, val = kv.split("=", 1)
    e[k] = _parse(val)
cfg = EditConfig(**e)

m = Zeroscope()
video = load_video(a.video, v["num_frames"], v["height"], v["width"], v["start"], v["stride"])
z_src = m.encode_video(video)
mask = load_masks(a.mask, v["num_frames"], z_src.shape[-2:], v["start"], v["stride"])
print(f"latents {tuple(z_src.shape)}  mask coverage {mask.mean():.2f}")

torch.cuda.reset_peak_memory_stats(); t0 = time.time()
z_tgt = optimize_video(m, z_src, a.src, a.tgt, mask, cfg, out_dir=a.out, negative_prompt=a.neg)
print(f"optimised in {time.time()-t0:.1f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")

save_video(m.decode_latents(z_src), f"{a.out}/source", fps=v["fps"])
save_video(m.decode_latents(z_tgt), f"{a.out}/edited", fps=v["fps"])
torch.save(z_tgt.cpu(), f"{a.out}/z_tgt.pt")
print("saved to", a.out)
