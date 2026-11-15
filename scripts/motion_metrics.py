"""Motion-fidelity metrics for finished runs. Writes results/motion_<tag>.csv.
Usage: python scripts/motion_metrics.py --tags dm_dds_only dm_full ddim_swap tokenflow"""
import argparse, csv, statistics as st
from pathlib import Path
import _common  # noqa: F401
import imageio.v3 as iio
import yaml
from dreammotion.motion import MotionFidelity

p = argparse.ArgumentParser()
p.add_argument("--tags", nargs="+", required=True)
p.add_argument("--pairs", default="data/davis_pairs.yaml")
a = p.parse_args()
clips = yaml.safe_load(open(a.pairs))["clips"]
mf = MotionFidelity()
for tag in a.tags:
    rows = []
    for c in clips:
        d = Path("outputs") / tag / c["seq"]
        if not (d / "edited.mp4").exists():
            continue
        r = mf(iio.imread(d / "source.mp4"), iio.imread(d / "edited.mp4"))
        rows.append(dict(tag=tag, seq=c["seq"], **r)); print(tag, c["seq"], r, flush=True)
    with open(Path("results") / f"motion_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("MEAN", tag, {k: round(st.mean(x[k] for x in rows if x[k] == x[k]), 4) for k in ["motion_fidelity", "track_err_px", "mf_dmt"]})
