"""Metrics for every run under a sweep root: CLIP-T, CLIP-F, Frame-LPIPS, plus LPIPS(edited_i, source_i)
(structure preservation) and the same metrics on the untouched source for reference."""
import argparse, json
from pathlib import Path
import _common  # noqa: F401
import imageio.v3 as iio
import torch
from dreammotion.metrics import Evaluator

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--prompt", required=True)
a = p.parse_args()
ev = Evaluator()
rows = []
runs = sorted(d for d in Path(a.root).iterdir() if (d / "edited.mp4").exists())
src = iio.imread(runs[0] / "source.mp4")
ref = ev(src, a.prompt)
print(f"{'run':16s} clip_t  clip_f  frame_lpips  lpips_to_src")
print(f"{'source':16s} {ref['clip_t']:.4f} {ref['clip_f']:.4f} {ref['frame_lpips']:.4f}  0.0000")
for d in runs:
    e = iio.imread(d / "edited.mp4")
    met = ev(e, a.prompt)
    x = torch.from_numpy(e).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1
    y = torch.from_numpy(src).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1
    with torch.no_grad():
        met["lpips_to_src"] = ev.lpips(x, y).mean().item()
    rows.append(dict(run=d.name, **met))
    print(f"{d.name:16s} {met['clip_t']:.4f} {met['clip_f']:.4f} {met['frame_lpips']:.4f}  {met['lpips_to_src']:.4f}")
(Path(a.root) / "metrics.json").write_text(json.dumps(dict(source=ref, runs=rows), indent=1))
