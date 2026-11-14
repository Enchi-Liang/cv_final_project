"""Markdown table over results/*.csv (+ results/motion_*.csv): mean ± std per tag."""
import csv, glob, statistics as st
from collections import defaultdict
from pathlib import Path

rows, motion = defaultdict(list), defaultdict(dict)
for fn in sorted(glob.glob("results/*.csv")):
    name = Path(fn).stem
    for r in csv.DictReader(open(fn)):
        if name.startswith("motion_"):
            motion[r["tag"]][r["seq"]] = r
        else:
            rows[r["tag"]].append(r)
def ms(v):
    v = [x for x in v if x == x]
    return f"{st.mean(v):.4f} ± {st.stdev(v):.4f}" if len(v) > 1 else (f"{v[0]:.4f}" if v else "–")
def col(rs, k): return [float(r.get(k, "nan")) for r in rs]
def mcol(tag, rs, k): return [float(motion[tag].get(r["seq"], {}).get(k, "nan")) for r in rs]
print("| method | n | CLIP-T ↑ | CLIP-F ↑ | Frame-LPIPS ↓ | LPIPS to source ↓ | Motion fidelity ↑ | Track err (px) ↓ |")
print("|---|---|---|---|---|---|---|---|")
first = next(iter(rows.values()))
print(f"| source video (no edit) | {len(first)} | {ms(col(first,'src_clip_t'))} | {ms(col(first,'src_clip_f'))} | {ms(col(first,'src_lpips'))} | 0 | 1 | 0 |")
for tag, rs in rows.items():
    print(f"| {tag} | {len(rs)} | {ms(col(rs,'clip_t'))} | {ms(col(rs,'clip_f'))} | {ms(col(rs,'frame_lpips'))} | {ms(col(rs,'lpips_to_src'))} | {ms(mcol(tag,rs,'motion_fidelity'))} | {ms(mcol(tag,rs,'track_err_px'))} |")
