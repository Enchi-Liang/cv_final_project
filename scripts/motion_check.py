"""Sanity check of the motion-fidelity metric on one clip across methods.
Usage: python scripts/motion_check.py [--seq dog] [--tags dm_dds_only tokenflow ddim_swap]"""
import argparse
import _common  # noqa: F401
import imageio.v3 as iio
from dreammotion.motion import MotionFidelity

p = argparse.ArgumentParser()
p.add_argument("--seq", default="dog")
p.add_argument("--tags", nargs="+", default=["dm_dds_only", "dm_full", "tokenflow", "ddim_swap"])
a = p.parse_args()
mf = MotionFidelity()
s = iio.imread(f"outputs/{a.tags[0]}/{a.seq}/source.mp4")
print(f"{'self':12s}", mf(s, s))
for t in a.tags:
    print(f"{t:12s}", mf(s, iio.imread(f"outputs/{t}/{a.seq}/edited.mp4")))
