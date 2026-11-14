"""Peak-memory probe for the SSM backward pass under different settings."""
import argparse, time
import _common  # noqa: F401
import torch
from dreammotion.model import Zeroscope
from dreammotion.optimize import EditConfig, optimize_video

p = argparse.ArgumentParser()
p.add_argument("--frames", type=int, nargs="+", default=[8])
p.add_argument("--hw", type=str, nargs="+", default=["320x576"])
p.add_argument("--ckpt", type=int, nargs="+", default=[1])
p.add_argument("--steps", type=int, default=3)
a = p.parse_args()
m = Zeroscope()
unc, c = m.encode_prompt("a dog running on the beach")
for n in a.frames:
    for hw in a.hw:
        h, w = map(int, hw.split("x"))
        for ck in a.ckpt:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            z = torch.randn(1, 4, n, h // 8, w // 8, device="cuda")
            mask = torch.ones(1, 1, n, h // 8, w // 8, device="cuda")
            cfg = EditConfig(steps=a.steps, checkpointing=bool(ck), log_every=1)
            t0 = time.time()
            try:
                optimize_video(m, z, "a dog running on the beach", "a wolf running on the beach", mask, cfg)
                print(f"frames={n} {hw} ckpt={ck}: OK peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB, {(time.time()-t0)/a.steps:.1f} s/step", flush=True)
            except torch.OutOfMemoryError:
                print(f"frames={n} {hw} ckpt={ck}: OOM (peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB)", flush=True)
            torch.cuda.empty_cache()
