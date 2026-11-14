"""CLIP-T / CLIP-F / Frame-LPIPS for one or more edited videos.
Usage: python scripts/eval_metrics.py --video outputs/dog_wolf/edited.mp4 --prompt "a wolf running"
"""
import argparse, json
import _common  # noqa: F401
import imageio.v3 as iio
from dreammotion.metrics import Evaluator

p = argparse.ArgumentParser()
p.add_argument("--video", required=True, nargs="+")
p.add_argument("--prompt", required=True)
a = p.parse_args()
ev = Evaluator()
for vpath in a.video:
    frames = iio.imread(vpath)
    print(vpath, json.dumps(ev(frames, a.prompt)))
