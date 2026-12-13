"""Pick the strong-edit setting from the val16 pilot (scripts/strong_job.sh sv_* jobs). Writes logs/strong.env.

Goal: a setting under which V-DDS alone visibly damages the object's motion, while the edit still works.
Rule: among the pilot tags whose CLIP-T is at least the masked reference (v16_dds_lr04) minus 0.02, take the one with
the largest object-region track error (results/motionobj_<tag>.csv). If none qualifies, take the largest CLIP-T.
"""
import csv, statistics as st, sys
from pathlib import Path

R = Path("results")
REF = "v16_dds_lr04"
PILOTS = {  # tag -> run_edit --set arguments without the SSM weights
    "sv_dds_nomask": "lr=0.4",
    "sv_dds_nomask_lr16": "lr=1.6",
    "sv_dds_nomask_g15": "lr=1.6 guidance_scale=15",
}


def mean(fn, k):
    v = [float(r[k]) for r in csv.DictReader(open(fn)) if r[k] not in ("", "nan")]
    return st.mean(v) if v else float("nan")


def stats(t):
    d = dict(clip_t=mean(R / f"{t}.csv", "clip_t"), lpips_src=mean(R / f"{t}.csv", "lpips_to_src"))
    for k in ("mf_obj", "track_err_obj", "mf_bg"):
        d[k] = mean(R / f"motionobj_{t}.csv", k)
    d["mf_dmt"] = mean(R / f"motion_{t}.csv", "mf_dmt")
    return d


rows = {t: stats(t) for t in [REF, *PILOTS] if (R / f"{t}.csv").exists() and (R / f"motionobj_{t}.csv").exists()}
if REF not in rows or not set(PILOTS) & set(rows):
    sys.exit(f"missing pilot results: have {sorted(rows)}")
print("| tag | CLIP-T | LPIPS-src | MF (DMT) | MF obj | track err obj (px) | MF bg |\n|---|---|---|---|---|---|---|")
for t, d in rows.items():
    print(f"| {t} | {d['clip_t']:.4f} | {d['lpips_src']:.4f} | {d['mf_dmt']:.4f} | {d['mf_obj']:.4f} | {d['track_err_obj']:.2f} | {d['mf_bg']:.4f} |")
ok = [t for t in PILOTS if t in rows and rows[t]["clip_t"] >= rows[REF]["clip_t"] - 0.02]
pick = max(ok, key=lambda t: rows[t]["track_err_obj"]) if ok else max((t for t in PILOTS if t in rows), key=lambda t: rows[t]["clip_t"])
Path("logs/strong.env").write_text(f"STRONG_TAG='{pick}'\nSTRONG='{PILOTS[pick]}'\n")
print(f"chosen: {pick} ({PILOTS[pick]}); qualifying: {ok}")
