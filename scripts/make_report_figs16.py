"""Figures for the 16-frame report (report/figs/*16.jpg) from outputs/<tag>/<seq>/{source,edited}.mp4.

  teaser16.jpg  rows = clips, columns = source / DDIM swap / TokenFlow / ours (Full), one frame each
  ext16.jpg     rows = clips, columns = source / DDS / VSD / SDI
Usage: python scripts/make_report_figs16.py [--frame 8]
"""
import argparse
from pathlib import Path
import _common  # noqa: F401
import cv2
import imageio.v3 as iio
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--frame", type=int, default=8)
p.add_argument("--teaser", nargs="+", default=["blackswan", "horsejump-high", "goat", "train"])
p.add_argument("--ext", nargs="+", default=["camel", "pigs", "bear"])
a = p.parse_args()
W, H, GAP = 432, 240, 4


def frame(tag, seq, which="edited"):
    v = iio.imread(Path("outputs") / tag / seq / f"{which}.mp4")
    return cv2.resize(v[min(a.frame, len(v) - 1)][..., :3], (W, H), interpolation=cv2.INTER_AREA)


def header(texts):
    bar = np.full((34, len(texts) * (W + GAP) - GAP, 3), 255, np.uint8)
    for i, t in enumerate(texts):
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(bar, t, (i * (W + GAP) + (W - tw) // 2, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return bar


def grid(rows, cols, cells):
    out = [header(cols)]
    for seq in rows:
        ims = cells(seq)
        r = np.concatenate(sum([[im, np.full((H, GAP, 3), 255, np.uint8)] for im in ims], [])[:-1], axis=1)
        cv2.putText(r, seq, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        out += [np.full((GAP, r.shape[1], 3), 255, np.uint8), r]
    return np.concatenate(out, axis=0)


Path("report/figs").mkdir(parents=True, exist_ok=True)
t = grid(a.teaser, ["Source", "DDIM inv. + swap", "TokenFlow", "Ours (Full)"],
         lambda s: [frame("p16_full_s0", s, "source"), frame("p16_ddim_swap", s), frame("p16_tokenflow", s), frame("p16_full_s0", s)])
iio.imwrite("report/figs/teaser16.jpg", t, quality=88)
e = grid(a.ext, ["Source", "DDS (V-DDS only)", "VSD (lr 0.1)", "SDI-style noise"],
         lambda s: [frame("p16_dds_s0", s, "source"), frame("p16_dds_s0", s), frame("p16_vsd01_s0", s), frame("p16_sdi_s0", s)])
iio.imwrite("report/figs/ext16.jpg", e, quality=88)
print("wrote report/figs/teaser16.jpg", t.shape, "report/figs/ext16.jpg", e.shape)
