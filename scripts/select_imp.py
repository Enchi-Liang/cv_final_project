"""Pick the improved recipe (IMP) on the validation split only (data/davis_val16.yaml), by the rule in the run plan:
among the SSM settings whose CLIP-T is at most 0.01 below v16_dds_lr04, take the one best on LPIPS-to-source and
trajectory error (both lower is better; if they disagree, lowest rank sum, ties -> lower LPIPS).
IMP_DDS = the same recipe with lambda_s=0 lambda_t=0. Writes logs/imp.env and prints a markdown table.
"""
import csv, statistics as st
from pathlib import Path

R = Path("results")
VSSM = "lr=0.4 lambda_s=1e4 lambda_t=1e5 ssm_mask_grad=true"
SSM_TAGS = {"v16_full_c02": f"{VSSM} ssm_t_max=0.5 ssm_grad_clip=0.2",
            "v16_full_c05": f"{VSSM} ssm_t_max=0.5 ssm_grad_clip=0.5",
            "v16_full_c05_allt": f"{VSSM} ssm_t_max=1.0 ssm_grad_clip=0.5"}
ALL = ["v16_dds_lr04", "v16_dds_lr08", "v16_dds_lr16", *SSM_TAGS]


def mean(fn, key):
    rows = list(csv.DictReader(open(fn)))
    v = [float(r[key]) for r in rows if r[key] == r[key] and r[key] not in ("", "nan")]
    return st.mean(v), len(rows)


m = {}
for t in ALL:
    d = {}
    for k in ["clip_t", "clip_f", "frame_lpips", "lpips_to_src"]:
        d[k], d["n"] = mean(R / f"{t}.csv", k)
    pm = R / f"paper_{t}.csv"
    if pm.exists():
        for k in list(csv.DictReader(open(pm)))[0].keys():
            if k in ("text_align", "frame_con", "lpips_src"):
                d[k], _ = mean(pm, k)
    for k in ["motion_fidelity", "track_err_px"]:
        d[k], _ = mean(R / f"motion_{t}.csv", k)
    m[t] = d

cols = ["n", "clip_t", "clip_f", "frame_lpips", "lpips_to_src", "motion_fidelity", "track_err_px"]
print("| tag | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for t in ALL:
    print(f"| {t} | " + " | ".join(f"{m[t][c]:.4f}" if c != "n" else str(m[t][c]) for c in cols) + " |")

ref = m["v16_dds_lr04"]["clip_t"]
ok = [t for t in SSM_TAGS if m[t]["clip_t"] >= ref - 0.01]
print(f"\nCLIP-T floor = {ref:.4f} - 0.01; eligible: {ok}")
if not ok:
    raise SystemExit("no SSM setting meets the CLIP-T constraint")
rl = {t: i for i, t in enumerate(sorted(ok, key=lambda t: m[t]["lpips_to_src"]))}
rt = {t: i for i, t in enumerate(sorted(ok, key=lambda t: m[t]["track_err_px"]))}
best = min(ok, key=lambda t: (rl[t] + rt[t], m[t]["lpips_to_src"]))
imp = SSM_TAGS[best]
imp_dds = " ".join(kv for kv in imp.split() if not kv.startswith(("lambda_s=", "lambda_t="))) + " lambda_s=0 lambda_t=0"
print(f"chosen: {best}\nIMP='{imp}'\nIMP_DDS='{imp_dds}'")
Path("logs").mkdir(exist_ok=True)
Path("logs/imp.env").write_text(f"IMP_TAG='{best}'\nIMP='{imp}'\nIMP_DDS='{imp_dds}'\n")
