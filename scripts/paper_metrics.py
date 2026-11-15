"""Paper-style automatic metrics (DreamMotion Table 1 columns) for finished runs -> results/paper_<tag>.csv.

  text_align  : mean cosine(CLIP image, CLIP target text) over frames      (CLIPScore-style "Text-Align")
  frame_con   : mean cosine between CLIP features of neighbouring frames   ("Frame-Con")
  lpips_src   : mean LPIPS(edited frame i, source frame i)                 ("Frame-LPIPS", see note)
CLIP is OpenAI ViT-L/14, the backbone most video-editing papers (Tune-A-Video, TokenFlow, ...) use; the paper does
not name its CLIP model or any CLIPScore rescaling, so absolute values are not expected to match (its Text-Align of
~0.8 implies a rescaled score). Rankings and gaps between methods are what we compare.
Note on Frame-LPIPS: the paper's values (0.30-0.42) are 2x the neighbouring-frame LPIPS of the untouched source
(~0.15), and its Table 4 uses it to compare localized editors, so we read it as source-vs-edit LPIPS. Our
TokenFlow reproduction lands at 0.37 vs. the paper's 0.34 under this reading.

Usage: python scripts/paper_metrics.py --pairs data/davis_pairs16.yaml --tags p16_full_s0 p16_dds_s0 ...
"""
import argparse, csv, statistics as st
from pathlib import Path
import _common  # noqa: F401
import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
import yaml

p = argparse.ArgumentParser()
p.add_argument("--tags", nargs="+", required=True)
p.add_argument("--pairs", default="data/davis_pairs16.yaml")
p.add_argument("--clip", default="ViT-L-14")
p.add_argument("--clip_pretrained", default="openai")
a = p.parse_args()

import lpips
import open_clip
from PIL import Image

dev = "cuda"
model, _, pre = open_clip.create_model_and_transforms(a.clip, pretrained=a.clip_pretrained, device=dev)
model.eval(); tok = open_clip.get_tokenizer(a.clip)
lp = lpips.LPIPS(net="alex").to(dev).eval()
clips = yaml.safe_load(open(a.pairs))["clips"]


@torch.no_grad()
def feats(frames):
    x = torch.stack([pre(Image.fromarray(f)) for f in frames]).to(dev)
    return F.normalize(model.encode_image(x).float(), dim=-1)


@torch.no_grad()
def lpips_pair(x, y):
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1
    y = torch.from_numpy(y).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1
    return lp(x, y).mean().item()


for tag in a.tags:
    rows = []
    for c in clips:
        d = Path("outputs") / tag / c["seq"]
        if not (d / "edited.mp4").exists():
            continue
        e, s = iio.imread(d / "edited.mp4")[..., :3], iio.imread(d / "source.mp4")[..., :3]
        with torch.no_grad():
            t = F.normalize(model.encode_text(tok([c["tgt"]]).to(dev)).float(), dim=-1)
        fe, fs = feats(e), feats(s)
        rows.append(dict(tag=tag, seq=c["seq"],
                         text_align=(fe @ t.T).mean().item(), frame_con=(fe[:-1] * fe[1:]).sum(-1).mean().item(),
                         lpips_src=lpips_pair(e, s), lpips_adj=lpips_pair(e[:-1], e[1:]),
                         src_text_align=(fs @ t.T).mean().item(), src_frame_con=(fs[:-1] * fs[1:]).sum(-1).mean().item(),
                         src_lpips_adj=lpips_pair(s[:-1], s[1:])))
    if not rows:
        print("no outputs for", tag); continue
    with open(Path("results") / f"paper_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("MEAN", tag, len(rows), {k: round(st.mean(r[k] for r in rows), 4) for k in ["text_align", "frame_con", "lpips_src"]}, flush=True)
