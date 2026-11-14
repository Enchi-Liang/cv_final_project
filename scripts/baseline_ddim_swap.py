"""Baseline: DDIM inversion of the source video under the source prompt, then DDIM sampling with the
target prompt (word-swap), on the same Zeroscope backbone. Used by DreamMotion as a reference baseline.
Usage: python scripts/baseline_ddim_swap.py --video data/davis/dog --src "..." --tgt "..." --out outputs/baseline/dog
"""
import argparse, time
import _common  # noqa: F401
import torch, yaml
from tqdm import tqdm
from dreammotion.model import Zeroscope
from dreammotion.video_io import load_video, save_video

p = argparse.ArgumentParser()
p.add_argument("--video", required=True)
p.add_argument("--src", required=True)
p.add_argument("--tgt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--config", default="configs/default.yaml")
p.add_argument("--steps", type=int, default=50)
p.add_argument("--inv_cfg", type=float, default=1.0, help="guidance during inversion (1 = unconditional-free)")
p.add_argument("--cfg", type=float, default=9.0)
a = p.parse_args()
v = yaml.safe_load(open(a.config))["video"]

m = Zeroscope()
sch = m.scheduler
sch.set_timesteps(a.steps)
ts = sch.timesteps.to(m.device)  # descending
ac = m.alphas_cumprod
unc, c_src = m.encode_prompt(a.src); _, c_tgt = m.encode_prompt(a.tgt)
video = load_video(a.video, v["num_frames"], v["height"], v["width"], v["start"], v["stride"])
z = m.encode_video(video)
t0 = time.time()

@torch.no_grad()
def ddim_step(z, eps, t_from, t_to):
    a_from = ac[t_from]; a_to = ac[t_to] if t_to >= 0 else torch.tensor(1.0, device=z.device)
    x0 = (z - (1 - a_from).sqrt() * eps) / a_from.sqrt()
    return a_to.sqrt() * x0 + (1 - a_to).sqrt() * eps

# inversion: go up the chain t_i -> t_{i+1}
zi = z.clone()
rev = list(reversed(ts.tolist()))  # ascending
for i in tqdm(range(len(rev)), desc="invert"):
    t_cur = rev[i - 1] if i > 0 else -1
    t_next = rev[i]
    t_eval = torch.tensor([max(t_cur, 0)], device=m.device) if i > 0 else torch.tensor([t_next], device=m.device)
    eps = m.predict_eps(zi, t_eval, unc, c_src, a.inv_cfg)
    a_cur = ac[t_cur] if t_cur >= 0 else torch.tensor(1.0, device=m.device); a_next = ac[t_next]
    x0 = (zi - (1 - a_cur).sqrt() * eps) / a_cur.sqrt()
    zi = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
# sampling with the target prompt
zs = zi.clone()
tl = ts.tolist()
for i in tqdm(range(len(tl)), desc="sample"):
    t = torch.tensor([tl[i]], device=m.device)
    eps = m.predict_eps(zs, t, unc, c_tgt, a.cfg)
    zs = ddim_step(zs, eps, tl[i], tl[i + 1] if i + 1 < len(tl) else -1)
print(f"done in {time.time()-t0:.1f}s")
save_video(m.decode_latents(z), f"{a.out}/source", fps=v["fps"])
save_video(m.decode_latents(zs), f"{a.out}/edited", fps=v["fps"])
