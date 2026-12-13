"""README figure: source / DreamMotion paper result / our result on the same DAVIS sequence.

Paper GIFs come from the authors' project page (https://hyeonho99.github.io/dreammotion/); the paper (arXiv 2403.12002)
is CC BY 4.0. The paper's clips are other crops / time windows of the same DAVIS sequences, so the source rows are not
frame-aligned. Shared sequences: blackswan (paper: show1/swan, Show-1 cascaded model) and car-turn (paper:
zeroscope/car_turn, Zeroscope like ours).

Writes assets/compare_<seq>.gif (animated 2x2) and assets/compare_<seq>.png (4 frames per row).
Usage:
  python scripts/make_paper_compare.py --seq blackswan --paper_src swan_input.gif --paper_edit swan_pink.gif \
      --paper_label "DreamMotion paper (Show-1): pink swan" --our_label "Ours (Zeroscope, Full): white swan"
"""
import argparse
from pathlib import Path
import _common  # noqa: F401
import cv2
import imageio.v3 as iio
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--seq", required=True)
p.add_argument("--paper_src", required=True)
p.add_argument("--paper_edit", required=True)
p.add_argument("--paper_label", required=True)
p.add_argument("--our_label", required=True)
p.add_argument("--tag", default="p16_full_s0")
a = p.parse_args()
W, H = 384, 214  # our videos are 576x320 (1.8:1)


def fit(frames, n=16):
    """Center-crop to W:H (only the paper's clips need it) and resize; resample to n frames."""
    out = []
    for f in frames[np.linspace(0, len(frames) - 1, n).round().astype(int)]:
        f = f[..., :3]
        h, w = f.shape[:2]
        if w / h > W / H + 0.01:
            nw = int(h * W / H); f = f[:, (w - nw) // 2:(w - nw) // 2 + nw]
        elif w / h < W / H - 0.01:
            nh = int(w * H / W); f = f[(h - nh) // 2:(h - nh) // 2 + nh]
        out.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def label(frames, text):
    f = frames.copy()
    for im in f:
        cv2.rectangle(im, (0, 0), (len(text) * 9 + 10, 22), (0, 0, 0), -1)
        cv2.putText(im, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
    return f


od = Path("outputs") / a.tag / a.seq
cells = [(fit(iio.imread(a.paper_src, index=None)), "Source (paper's clip)"),
         (fit(iio.imread(a.paper_edit, index=None)), a.paper_label),
         (fit(iio.imread(od / "source.mp4")), "Source (our clip)"),
         (fit(iio.imread(od / "edited.mp4")), a.our_label)]
cells = [label(v, t) for v, t in cells]
gap = 6
white = lambda *s: np.full(s, 255, np.uint8)
rows = [np.concatenate([cells[i], white(16, H, gap, 3), cells[i + 1]], axis=2) for i in (0, 2)]
grid = np.concatenate([rows[0], white(16, gap, rows[0].shape[2], 3), rows[1]], axis=1)
Path("assets").mkdir(exist_ok=True)
gif, png = Path(f"assets/compare_{a.seq}.gif"), Path(f"assets/compare_{a.seq}.png")
iio.imwrite(gif, grid, duration=125, loop=0)

idx = [0, 5, 10, 15]
strips = []
for k, v in enumerate(cells):
    strips.append(np.concatenate([np.concatenate([v[i], white(H, gap if j < 3 else 0, 3)], axis=1)
                                  for j, i in enumerate(idx)], axis=1))
    if k < 3:
        strips.append(white(3 * gap if k == 1 else gap, strips[-1].shape[1], 3))
iio.imwrite(png, np.concatenate(strips, axis=0))
for f in (gif, png):
    print(f, f"{f.stat().st_size / 1e6:.2f} MB")
