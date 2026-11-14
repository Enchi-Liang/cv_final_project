"""Per-frame box masks with Grounding DINO (transformers), as in DreamMotion (bounding boxes of the edited object).
Usage: python scripts/make_masks.py --frames data/davis/dog --text "dog" --out data/davis_masks/dog [--dilate 0.05]
Writes one binary PNG per frame (255 inside union of boxes).
"""
import argparse
from pathlib import Path
import _common  # noqa: F401
import numpy as np
import torch
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--frames", required=True)
p.add_argument("--text", required=True, help="object phrase, e.g. 'dog' (end with '.' automatically)")
p.add_argument("--out", required=True)
p.add_argument("--box_thr", type=float, default=0.35)
p.add_argument("--text_thr", type=float, default=0.25)
p.add_argument("--dilate", type=float, default=0.05, help="enlarge boxes by this fraction of their size")
p.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

proc = AutoProcessor.from_pretrained(a.model)
model = AutoModelForZeroShotObjectDetection.from_pretrained(a.model).to(a.device).eval()
text = a.text.strip().rstrip(".") + "."
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in Path(a.frames).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
last = None
for f in files:
    img = Image.open(f).convert("RGB")
    W, H = img.size
    inputs = proc(images=img, text=text, return_tensors="pt").to(a.device)
    with torch.no_grad():
        o = model(**inputs)
    res = proc.post_process_grounded_object_detection(o, inputs.input_ids, threshold=a.box_thr, text_threshold=a.text_thr, target_sizes=[(H, W)])[0]
    m = np.zeros((H, W), np.uint8)
    boxes = res["boxes"].cpu().numpy()
    if len(boxes) == 0 and last is not None:
        m = last  # fall back to previous frame's mask
    for x0, y0, x1, y1 in boxes:
        dx, dy = a.dilate * (x1 - x0), a.dilate * (y1 - y0)
        x0, y0 = max(0, int(x0 - dx)), max(0, int(y0 - dy))
        x1, y1 = min(W, int(x1 + dx)), min(H, int(y1 + dy))
        m[y0:y1, x0:x1] = 255
    last = m
    Image.fromarray(m).save(out / f.name)
    print(f"{f.name}: {len(boxes)} box(es), coverage {m.mean()/255:.2f}")
