"""Gradient-scale probe: RMS of dL/dz for the DDS term, S-SSM and T-SSM separately.
Run at the source latents (step 0) and at a drifted latent (after k DDS-only steps)."""
import argparse
import _common  # noqa: F401
import torch
from dreammotion.features import KeyRecorder
from dreammotion.losses import dds_surrogate_loss, ssm_losses
from dreammotion.model import Zeroscope
from dreammotion.video_io import load_video

p = argparse.ArgumentParser()
p.add_argument("--video", default="outputs/smoke_t2v/dog.mp4")
p.add_argument("--src", default="a dog running on the beach, high quality")
p.add_argument("--tgt", default="a wolf running on the beach, high quality")
p.add_argument("--drift", default="outputs/smoke_edit/dog_wolf_lr0.1/z_tgt.pt", help="latents after DDS-only optimisation")
p.add_argument("--ts", type=int, nargs="+", default=[100, 300, 500, 700, 900])
p.add_argument("--skip_source", action="store_true")
a = p.parse_args()

m = Zeroscope()
z_src = m.encode_video(load_video(a.video, 8, 320, 576))
unc, c_src = m.encode_prompt(a.src); _, c_tgt = m.encode_prompt(a.tgt)
rec = KeyRecorder(m.unet, "up")
n = z_src.shape[2]
mask = torch.ones(1, 1, n, *z_src.shape[-2:], device="cuda")
g = torch.Generator("cuda").manual_seed(0)

def probe(z0, label):
    print(f"--- {label}")
    for ti in a.ts:
        t = torch.tensor([ti], device="cuda")
        noise = torch.randn(z_src.shape, generator=g, device="cuda")
        z = z0.clone().requires_grad_(True)
        zt_src, zt = m.add_noise(z_src, noise, t), m.add_noise(z, noise, t)
        rec.enabled = True
        eps_src = m.predict_eps(zt_src, t, unc, c_src, 9.0); ks = rec.pop()
        rec.enabled = False
        eps_tgt = m.predict_eps(zt, t, unc, c_tgt, 9.0)
        rec.enabled = True
        m.predict_eps_cond(zt, t, c_tgt, grad=True); kt = rec.pop(); rec.enabled = False
        l_dds, _ = dds_surrogate_loss(z, eps_tgt, eps_src, mask, t, m.alphas_cumprod)
        ls, lt = ssm_losses(kt, ks, n)
        g_dds = torch.autograd.grad(l_dds, z, retain_graph=True)[0]
        r = lambda x: x.pow(2).mean().sqrt().item()
        msg = f"t={ti:3d}  rms grad: dds {r(g_dds):.2e} |"
        for sc in [1.0, 1e3, 1e6]:
            g_s = torch.autograd.grad(sc * ls, z, retain_graph=True)[0] / sc
            g_t = torch.autograd.grad(sc * lt, z, retain_graph=True)[0] / sc
            msg += f" scale{sc:.0e}: s {r(g_s):.2e} t {r(g_t):.2e} |"
        print(msg + f"  loss: s {ls.item():.2e} t {lt.item():.2e}", flush=True)
        del kt, ks, l_dds, ls, lt, g_dds, g_s, g_t, z, zt
        torch.cuda.empty_cache()

if not a.skip_source:
    probe(z_src, "at source latents (step 0)")
try:
    zd = torch.load(a.drift).cuda()
    probe(zd, f"at drifted latents ({a.drift})")
except FileNotFoundError:
    pass
