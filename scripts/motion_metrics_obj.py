"""Object-region motion metrics (strong-edit experiment). Writes results/motionobj_<tag>.csv.

The paper's motion-fidelity score (dreammotion/motion.py: MotionFidelity.dmt_official) averages over a 55x55 grid on
the whole frame. With masked editing most of the grid sits on an unedited background, which pushes the score towards 1
for any method that leaves the background alone. This script computes the same quantities restricted to the edited
object: grid points that lie inside the (dilated) frame-0 object mask.

  mf_obj        DMT formula (edit tracks as rows, identity removed, row max, mean) over object rows only
  track_err_obj mean |track_edit - track_src| (px) of the same grid points, object points only
  mf_bg         the DMT formula over background rows, for reference
  n_obj         number of object grid points

Usage: python scripts/motion_metrics_obj.py --pairs data/davis_pairs16.yaml --tags p16_dds_s0 p16_full_s0
"""
import argparse, csv, statistics as st
from pathlib import Path
import _common  # noqa: F401
import cv2
import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from dreammotion.motion import MotionFidelity

p = argparse.ArgumentParser()
p.add_argument("--tags", nargs="+", required=True)
p.add_argument("--pairs", default="data/davis_pairs16.yaml")
p.add_argument("--mask_dir", default=None, help="default: pairs file mask_dir")
p.add_argument("--grid", type=int, default=55)
p.add_argument("--device", default="cuda")
p.add_argument("--dilate", type=int, default=8, help="mask dilation in pixels at video resolution")
a = p.parse_args()
cfg = yaml.safe_load(open(a.pairs))
mask_dir = Path(a.mask_dir or cfg.get("mask_dir", "data/davis_masks"))
mf = MotionFidelity(device=a.device)


def tracks(v):
    x = torch.from_numpy(np.ascontiguousarray(v[..., :3])).permute(0, 3, 1, 2)[None].float().to(mf.device)
    t, _ = mf.model(x, grid_size=a.grid)
    return t[0].permute(1, 0, 2)  # (N, T, 2)


def obj_mask(seq, h, w):
    f = sorted((mask_dir / seq).glob("*"))[0]
    m = cv2.resize((iio.imread(f) > 127).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if a.dilate > 0:
        m = cv2.dilate(m, np.ones((2 * a.dilate + 1, 2 * a.dilate + 1), np.uint8))
    return m.astype(bool)


@torch.no_grad()
def score(src, edit, m):
    te, ts = tracks(edit), tracks(src)
    de = F.normalize(te[:, 1:] - te[:, :-1], dim=-1, eps=1e-6)
    ds = F.normalize(ts[:, 1:] - ts[:, :-1], dim=-1, eps=1e-6)
    S = torch.einsum("ntc,mtc->nm", de, ds) / de.shape[1]
    S = S - torch.eye(S.shape[0], device=S.device)
    row = S.max(dim=1).values
    # grid points start at the same frame-0 positions in both videos (CoTracker grid queries)
    p0 = ts[:, 0].round().long()
    p0[:, 0].clamp_(0, m.shape[1] - 1); p0[:, 1].clamp_(0, m.shape[0] - 1)
    inside = torch.from_numpy(m).to(p0.device)[p0[:, 1], p0[:, 0]]
    err = (te - ts).norm(dim=-1).mean(1)
    nan = float("nan")
    return dict(mf_obj=row[inside].mean().item() if inside.any() else nan,
                track_err_obj=err[inside].mean().item() if inside.any() else nan,
                mf_bg=row[~inside].mean().item() if (~inside).any() else nan,
                n_obj=int(inside.sum()))


for tag in a.tags:
    rows = []
    for c in cfg["clips"]:
        d = Path("outputs") / tag / c["seq"]
        if not (d / "edited.mp4").exists() or not (mask_dir / c["seq"]).exists():
            continue
        src, edit = iio.imread(d / "source.mp4"), iio.imread(d / "edited.mp4")
        r = score(src, edit, obj_mask(c["seq"], *src.shape[1:3]))
        rows.append(dict(tag=tag, seq=c["seq"], **r)); print(tag, c["seq"], r, flush=True)
    if not rows:
        print("no outputs for", tag); continue
    with open(Path("results") / f"motionobj_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("MEAN", tag, {k: round(st.mean(x[k] for x in rows if x[k] == x[k]), 4) for k in ["mf_obj", "track_err_obj", "mf_bg"]})
