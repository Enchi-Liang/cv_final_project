"""TokenFlow (PnP) baseline on the DAVIS pairs. Runs inside data/TokenFlow with its own venv.
Usage: python scripts/run_tokenflow.py [--only dog bear]
Outputs: outputs/tokenflow/<seq>/{source,edited}.mp4 (576x320, 8 frames)"""
import argparse, os, shutil, subprocess
from pathlib import Path
import _common  # noqa: F401
import imageio.v3 as iio
import numpy as np
import yaml
from dreammotion.video_io import load_video, save_video

p = argparse.ArgumentParser()
p.add_argument("--pairs", default="data/davis_pairs.yaml")
p.add_argument("--only", nargs="*", default=None)
p.add_argument("--H", type=int, default=320)
p.add_argument("--W", type=int, default=576)
p.add_argument("--inv_steps", type=int, default=500)
a = p.parse_args()
cfg = yaml.safe_load(open(a.pairs))
TF = Path("data/TokenFlow").resolve()
py = str(TF / ".venv/bin/python")
n, s = cfg["frames"], cfg["stride"]
for c in cfg["clips"]:
    if a.only and c["seq"] not in a.only:
        continue
    out = Path("outputs/tokenflow") / c["seq"]
    if (out / "edited.mp4").exists():
        print("skip", c["seq"]); continue
    # 1) source clip as mp4 at the working resolution
    vid = load_video(f"data/davis/{c['seq']}", n, a.H, a.W, 0, 1, device="cpu")  # frames already subsampled
    (TF / "data").mkdir(exist_ok=True)
    save_video(vid, TF / "data" / f"{c['seq']}", fps=10, frames_dir=False)
    mp4 = TF / "data" / f"{c['seq']}.mp4"
    # 2) inversion
    subprocess.run([py, "preprocess.py", "--data_path", str(mp4), "--H", str(a.H), "--W", str(a.W), "--n_frames", str(n),
                    "--steps", str(a.inv_steps), "--save_steps", "50", "--batch_size", str(n), "--inversion_prompt", c["src"]], cwd=TF, check=True)
    # 3) editing config + run
    conf = dict(seed=1, device="cuda", output_path="tokenflow-results", data_path=f"data/{c['seq']}", latents_path="latents",
                n_inversion_steps=a.inv_steps, n_frames=n, sd_version="2.1", guidance_scale=7.5, n_timesteps=50,
                prompt=c["tgt"], negative_prompt="ugly, blurry, low res, unrealistic, unaesthetic", batch_size=n,
                pnp_attn_t=0.5, pnp_f_t=0.8)
    cpath = TF / "configs" / f"davis_{c['seq']}.yaml"
    yaml.safe_dump(conf, open(cpath, "w"))
    subprocess.run([py, "run_tokenflow_pnp.py", "--config_path", str(cpath)], cwd=TF, check=True)
    # 4) collect
    res = sorted((TF / "tokenflow-results_pnp_SD_2.1" / c["seq"]).rglob("tokenflow_PnP_fps_10.mp4"))
    assert res, "no tokenflow output"
    out.mkdir(parents=True, exist_ok=True)
    edited = iio.imread(res[-1])
    save_video(edited, out / "edited", fps=cfg.get("fps", 8), frames_dir=False)
    save_video(vid, out / "source", fps=cfg.get("fps", 8), frames_dir=False)
    print("done", c["seq"], edited.shape, flush=True)
