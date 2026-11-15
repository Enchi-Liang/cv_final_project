"""Side-by-side table: DreamMotion paper (Table 1 / Table 3, arXiv 2403.12002v2) vs. our reproduction.

Per tag family (e.g. p16_full_s{0,1,2}) the clip mean is taken per seed, then mean ± std over seeds
(std over clips if only one seed). Columns follow the paper: Text-Align, Frame-Con, Motion-Fidelity, Frame-LPIPS.
Our metric definitions: scripts/paper_metrics.py (CLIP ViT-L/14) and dreammotion/motion.py (mf_dmt).

Usage: python scripts/summarize_paper.py --rows "Ours full=p16_full" "w/o SSM=p16_dds" "TokenFlow=p16_tokenflow" ...
       (a family name matches results/paper_<family>.csv and results/paper_<family>_s<k>.csv)
"""
import argparse, csv, glob, re, statistics as st
from pathlib import Path

# Paper numbers, copied from arXiv 2403.12002v2: Table 1 (Zeroscope, non-cascaded) and Table 3 (ablation).
PAPER = {
    "Tune-A-Video": (0.8177, 0.9218, 0.6947, 0.4172),
    "ControlVideo": (0.7850, 0.9678, None, 0.3763),
    "Control-A-Video": (0.7848, 0.9297, 0.8453, 0.3829),
    "Gen-1": (0.8192, 0.9704, None, None),
    "TokenFlow": (0.7813, 0.9576, 0.9184, 0.3427),
    "DreamMotion (full)": (0.8209, 0.9726, 0.9259, 0.3042),
    "w/o S-SSM + T-SSM": (0.8202, 0.9648, 0.8426, 0.3247),
    "w/o T-SSM": (0.8114, 0.9567, 0.9011, 0.3186),
    "w/o masks": (0.8180, 0.9695, 0.8653, 0.3416),
}

p = argparse.ArgumentParser()
p.add_argument("--rows", nargs="+", required=True, help='"Label=family" pairs')
p.add_argument("--clips", default=None, help="restrict to clip ids in this pairs yaml")
a = p.parse_args()
keep = None
if a.clips:
    import yaml
    keep = {c["seq"] for c in yaml.safe_load(open(a.clips))["clips"]}


def load(fn, key_cols):
    out = {}
    if not Path(fn).exists():
        return out
    for r in csv.DictReader(open(fn)):
        if keep is None or r["seq"] in keep:
            out[r["seq"]] = {k: float(r[k]) for k in key_cols if k in r}
    return out


def family_files(fam):
    fs = sorted(glob.glob(f"results/paper_{fam}_s[0-9]*.csv"))
    if not fs and Path(f"results/paper_{fam}.csv").exists():
        fs = [f"results/paper_{fam}.csv"]
    return [Path(f).stem[len("paper_"):] for f in fs]


def fmt(vals):
    vals = [v for v in vals if v == v]
    if not vals:
        return "–"
    return f"{st.mean(vals):.4f}" + (f" ± {st.stdev(vals):.4f}" if len(vals) > 1 else "")


print("| | Method | n clips × seeds | Text-Align ↑ | Frame-Con ↑ | Motion-Fidelity ↑ | Frame-LPIPS ↓ |")
print("|---|---|---|---|---|---|---|")
for name, v in PAPER.items():
    cells = [f"{x:.4f}" if x is not None else "–" for x in v]
    print(f"| paper | {name} | 26 pairs | " + " | ".join(cells) + " |")
src_done = False
for spec in a.rows:
    label, fam = spec.split("=", 1)
    tags = family_files(fam)
    if not tags:
        print(f"| ours | {label} | (no results for {fam}) | | | | |"); continue
    per_seed = {k: [] for k in ("text_align", "frame_con", "mf_dmt", "lpips_src")}
    n = 0
    for tag in tags:
        pm = load(f"results/paper_{tag}.csv", ["text_align", "frame_con", "lpips_src", "src_text_align", "src_frame_con"])
        mm = load(f"results/motion_{tag}.csv", ["mf_dmt"])
        n = len(pm)
        if not src_done and pm:
            print(f"| ours | source video (no edit) | {n} | {fmt([x['src_text_align'] for x in pm.values()])} | "
                  f"{fmt([x['src_frame_con'] for x in pm.values()])} | 1 | 0 |")
            src_done = True
        for k in ("text_align", "frame_con", "lpips_src"):
            per_seed[k].append([x[k] for x in pm.values()])
        per_seed["mf_dmt"].append([mm[s]["mf_dmt"] for s in pm if s in mm and "mf_dmt" in mm[s]])
    if len(tags) > 1:  # mean over clips per seed, then mean ± std over seeds
        cells = [fmt([st.mean(v) for v in per_seed[k] if v]) for k in ("text_align", "frame_con", "mf_dmt", "lpips_src")]
    else:
        cells = [fmt(per_seed[k][0]) for k in ("text_align", "frame_con", "mf_dmt", "lpips_src")]
    print(f"| ours | {label} | {n} × {len(tags)} | " + " | ".join(cells) + " |")
