"""Package the 16-frame result videos for sharing (zip, ~tens of MB). Re-run after more runs finish.

share/p16_videos/
  README.txt                    method tags, prompts, which clips each method has
  source/<seq>.mp4              input clip (16 frames, 576x320, 8 fps)
  <tag>/<seq>.mp4               edited clip per method
  compare/<seq>.mp4             labelled grid: source + every method that has this clip
-> share/p16_videos_<date>.zip

Usage: python scripts/make_share.py [--tags ...]
"""
import argparse, datetime, shutil, zipfile
from pathlib import Path
import _common  # noqa: F401
import cv2
import imageio.v3 as iio
import numpy as np
import yaml

METHODS = {  # tag -> label (order = grid order)
    "p16_dds_s0": "V-DDS only",
    "p16_sssm_s0": "V-DDS + S-SSM",
    "p16_full_s0": "Full (DreamMotion)",
    "p16_imp_s0": "IMP",
    "p16_vsd01_s0": "VSD",
    "p16_sdi_s0": "SDI",
    "p16_tokenflow": "TokenFlow",
    "p16_ddim_swap": "DDIM swap",
    "se_dds": "no mask: V-DDS",   # strong-edit analysis (not the paper setting)
    "se_full": "no mask: Full",
    "se_imp": "no mask: IMP",
}
p = argparse.ArgumentParser()
p.add_argument("--tags", nargs="*", default=list(METHODS))
p.add_argument("--pairs", default="data/davis_pairs16.yaml")
p.add_argument("--cols", type=int, default=3)
a = p.parse_args()
clips = yaml.safe_load(open(a.pairs))["clips"]
out = Path("share/p16_videos")
if out.exists():
    shutil.rmtree(out)
(out / "source").mkdir(parents=True)
(out / "compare").mkdir()


def label(frames, text):
    f = frames.copy()
    for im in f:
        cv2.rectangle(im, (0, 0), (len(text) * 13 + 12, 30), (0, 0, 0), -1)
        cv2.putText(im, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return f


have = {t: [] for t in a.tags}
for c in clips:
    seq = c["seq"]
    panels = []
    src = None
    for t in a.tags:
        d = Path("outputs") / t / seq
        if not (d / "edited.mp4").exists():
            continue
        (out / t).mkdir(exist_ok=True)
        shutil.copy(d / "edited.mp4", out / t / f"{seq}.mp4")
        have[t].append(seq)
        if src is None:
            src = iio.imread(d / "source.mp4")
            shutil.copy(d / "source.mp4", out / "source" / f"{seq}.mp4")
        e = iio.imread(d / "edited.mp4")
        panels.append(label(e[: len(src)], METHODS.get(t, t)))
    if src is None:
        continue
    panels.insert(0, label(src, "source"))
    rows = [panels[i:i + a.cols] for i in range(0, len(panels), a.cols)]
    blank = np.zeros_like(src)
    grid = np.concatenate([np.concatenate(r + [blank] * (a.cols - len(r)), axis=2) for r in rows], axis=1)
    bar = np.zeros((grid.shape[0], 40, grid.shape[2], 3), np.uint8)
    txt = f"{seq}: \"{c['src']}\" -> \"{c['tgt']}\""
    for im in bar:
        cv2.putText(im, txt, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    iio.imwrite(out / "compare" / f"{seq}.mp4", np.concatenate([bar, grid], axis=1), fps=8, codec="libx264",
                macro_block_size=8)
    print(seq, len(panels) - 1, "methods", flush=True)

lines = ["DreamMotion reproduction, 16-frame DAVIS results (Zeroscope v2 576w, 576x320, 8 fps, seed 0; 'no mask' = strong-edit analysis, not the paper setting)",
         f"generated {datetime.datetime.now():%Y-%m-%d %H:%M}; see results/P16_RUN_NOTES.md in the repo for settings and metrics",
         "", "folders:", "  source/   input clips", "  compare/  labelled grid per clip: source + all methods", ""]
for t in a.tags:
    lines.append(f"  {t + '/':16s} {METHODS.get(t, t):20s} {len(have[t])}/{len(clips)} clips")
lines += ["", "prompts (source -> target):"] + [f"  {c['seq']:16s} {c['src']}  ->  {c['tgt']}" for c in clips]
(out / "README.txt").write_text("\n".join(lines) + "\n")
zp = Path("share") / f"p16_videos_{datetime.date.today():%Y%m%d}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:  # mp4 is already compressed
    for f in sorted(out.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(out.parent))
print("wrote", zp, f"{zp.stat().st_size / 1e6:.1f} MB")
