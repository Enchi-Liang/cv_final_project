"""Batch: run a method over data/davis_pairs.yaml and evaluate. Appends rows to results/<tag>.csv.
Usage: python scripts/run_davis.py --tag dm_full --method dreammotion --set lambda_s=... lambda_t=...
       python scripts/run_davis.py --tag ddim_swap --method ddim_swap
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path
import _common  # noqa: F401
import imageio.v3 as iio
import yaml

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--method", choices=["dreammotion", "ddim_swap", "tokenflow"], default="dreammotion")
p.add_argument("--pairs", default="data/davis_pairs.yaml")
p.add_argument("--masks", default=None, help="dir with <seq>/ masks; '' = no masks (default: pairs file mask_dir or data/davis_masks)")
p.add_argument("--config", default="configs/default.yaml", help="video/edit config passed to run_edit.py / baseline_ddim_swap.py")
p.add_argument("--tf_tag", default="tokenflow", help="outputs/<tf_tag>/ holds TokenFlow results (method tokenflow)")
p.add_argument("--set", nargs="*", default=[])
p.add_argument("--only", nargs="*", default=None)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
cfg = yaml.safe_load(open(a.pairs))
data_dir = cfg.get("data_dir", "data/davis")
if a.masks is None:
    a.masks = cfg.get("mask_dir", "data/davis_masks")
py = sys.executable
Path("results").mkdir(exist_ok=True)
from dreammotion.metrics import Evaluator
ev = None
rows = []
for c in cfg["clips"]:
    if a.only and c["seq"] not in a.only:
        continue
    out = Path("outputs") / (a.tf_tag if a.method == "tokenflow" else a.tag) / c["seq"]
    if a.method == "tokenflow" and not (out / "edited.mp4").exists():
        print("missing tokenflow output for", c["seq"]); continue
    if not (out / "edited.mp4").exists():
        if a.method == "dreammotion":
            cmd = [py, "scripts/run_edit.py", "--config", a.config, "--video", f"{data_dir}/{c['seq']}", "--src", c["src"], "--tgt", c["tgt"], "--out", str(out), "--set", f"seed={a.seed}", *a.set]
            mdir = Path(a.masks) / c["seq"] if a.masks else None
            if mdir and mdir.exists():
                cmd += ["--mask", str(mdir)]
        else:
            cmd = [py, "scripts/baseline_ddim_swap.py", "--config", a.config, "--video", f"{data_dir}/{c['seq']}", "--src", c["src"], "--tgt", c["tgt"], "--out", str(out)]
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    ev = ev or Evaluator()
    e_frames, s_frames = iio.imread(out / "edited.mp4"), iio.imread(out / "source.mp4")
    met = ev(e_frames, c["tgt"])
    src_met = ev(s_frames, c["tgt"])
    met["lpips_to_src"] = ev.lpips_pair(e_frames, s_frames)
    row = dict(tag=a.tag, seq=c["seq"], seed=a.seed, **met, src_clip_t=src_met["clip_t"], src_clip_f=src_met["clip_f"], src_lpips=src_met["frame_lpips"])
    print(json.dumps(row), flush=True)
    rows.append(row)
fn = Path("results") / f"{a.tag}.csv"
with open(fn, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
import statistics as st
print("MEAN", {k: round(st.mean(r[k] for r in rows), 4) for k in ["clip_t", "clip_f", "frame_lpips", "lpips_to_src"]})
