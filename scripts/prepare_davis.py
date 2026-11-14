"""Copy the first `frames*stride` JPEG frames of each sequence in davis_pairs.yaml into data/davis/<seq>/ (as png)."""
import argparse, shutil
from pathlib import Path
import yaml

p = argparse.ArgumentParser()
p.add_argument("--davis_root", default="data/davis_dl/DAVIS")
p.add_argument("--pairs", default="data/davis_pairs.yaml")
p.add_argument("--out", default="data/davis")
a = p.parse_args()
cfg = yaml.safe_load(open(a.pairs))
n, s = cfg["frames"], cfg["stride"]
for c in cfg["clips"]:
    src = Path(a.davis_root) / "JPEGImages" / "480p" / c["seq"]
    files = sorted(src.glob("*.jpg"))
    assert len(files) >= n * s, (c["seq"], len(files))
    dst = Path(a.out) / c["seq"]; dst.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files[: n * s : s]):
        shutil.copy(f, dst / f"{i:03d}.jpg")
    print(c["seq"], "->", dst, f"{n} frames (stride {s}) of {len(files)}")
