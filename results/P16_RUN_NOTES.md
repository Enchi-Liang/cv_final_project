# 16-frame reproduction runs (p16): setup, status, preliminary results

Status (2026-12-13 23:20): **all proposal experiments (seed 0, 7 methods x 26 pairs) are done.** Still running:
seeds 1-2 of V-DDS only / Full / V-DDS + S-SSM, IMP (seed 0 only), and the strong-edit analysis; CSVs in `results/`
are updated when they finish.

## Setup
- Zeroscope v2 576w, `configs/paper16.yaml`: 16 frames @ 320x576, 200 SGD steps, lr 0.4, CFG 9.
- Data: 26 DAVIS 2017 pairs (`data/davis_pairs16.yaml`), Grounding DINO box masks (`data/davis_masks16`).
  The proposal lists DAVIS + WebVid; the group decided (2026-12-14) to use DAVIS only, no WebVid clips.
- Validation sweep: 4 DAVIS clips (`data/davis_val16.yaml`), used only to choose IMP.
- GPU: shared RTX PRO 6000 (96 GB). Jobs run in parallel through `scripts/p16_job.sh`, which has a concurrency gate
  (4 jobs normally, up to 6 when other users leave the GPU idle) and retries on CUDA OOM.

## Runs
| tag | what | settings (`--set`) |
|---|---|---|
| p16_dds_s{0,1,2} | V-DDS only | lr=0.4 lambda_s=0 lambda_t=0 |
| p16_sssm_s{0,1,2} | V-DDS + S-SSM | lr=0.4 lambda_s=1e4 lambda_t=0 ssm_t_max=0.5 ssm_mask_grad=true ssm_grad_clip=0.2 |
| p16_full_s{0,1,2} | Full DreamMotion | lr=0.4 lambda_s=1e4 lambda_t=1e5 ssm_t_max=0.5 ssm_mask_grad=true ssm_grad_clip=0.2 |
| p16_vsd01_s0 | VSD extension | lr=0.1 guidance_scale=9 lambda_s=0 lambda_t=0 distill=vsd |
| p16_sdi_s0 | SDI extension | lr=0.4 lambda_s=0 lambda_t=0 noise_mode=inverted |
| p16_imp_s0 | IMP = best val16 SSM recipe (`v16_full_c05_allt`, chosen by `scripts/select_imp.py`) | lr=0.4 lambda_s=1e4 lambda_t=1e5 ssm_mask_grad=true ssm_t_max=1.0 ssm_grad_clip=0.5 |
| p16_impdds_s{0,1,2} | IMP without SSM | **copied from p16_dds_sK**: with lambda_s=lambda_t=0 `optimize.py` skips the SSM branch, so the other ssm_* options have no effect and the run is identical |
| p16_tokenflow | TokenFlow (SD 2.1 PnP) baseline | `scripts/run_tokenflow.py --batch_size 8` |
| p16_ddim_swap | DDIM inversion + word swap baseline | |

Metrics: `results/<tag>.csv` (CLIP-T/F, Frame-LPIPS, LPIPS to source), `paper_<tag>.csv` (paper metrics),
`motion_<tag>.csv` (CoTracker3 motion fidelity `mf_dmt` = DMT official formula, track error).
`results/v16_*.csv` were re-run in this round (old versions kept locally, not committed).

## Results: proposal experiments (seed 0, 26 pairs)
| method | Text-Align ↑ | Frame-Con ↑ | Motion-Fidelity ↑ | LPIPS to src ↓ | track err px ↓ |
|---|---|---|---|---|---|
| source (no edit) | 0.199 | 0.971 | 1 | 0 | – |
| V-DDS only | 0.256 | 0.963 | 0.971 | 0.159 | 2.26 |
| V-DDS + S-SSM | 0.255 | 0.963 | 0.972 | 0.154 | 2.20 |
| Full | 0.255 | 0.962 | 0.971 | 0.154 | 2.12 |
| VSD | 0.249 | 0.957 | 0.970 | 0.149 | 2.63 |
| SDI | 0.227 | 0.959 | 0.957 | 0.285 | 5.90 |
| DDIM swap | 0.269 | 0.971 | 0.772 | 0.552 | 37.3 |
| TokenFlow | 0.276 | 0.964 | 0.970 | 0.350 | 2.48 |

Text-Align is not on the paper's scale (different CLIP score definition); compare methods within this table only.

Paper (Table 1): TokenFlow 0.7813 / 0.9576 / 0.9184 / 0.3427, DreamMotion 0.8209 / 0.9726 / 0.9259 / 0.3042.
Our TokenFlow Frame-LPIPS (0.350) is close to the paper's 0.343; DreamMotion keeps much more of the source
(0.154 vs 0.350) at the same motion fidelity.

Per-clip optimisation time and peak memory (4-5 jobs sharing the GPU, so times are ~2-3x a solo run):
V-DDS 363 s / 5.3 GB, +S-SSM 733 s / 11.2 GB, Full 736 s / 11.2 GB, VSD 809 s / 13.8 GB, SDI 400 s / 5.3 GB.
Solo reference: Full on bear 290 s, 11.2 GB.

Observations so far:
- Reproduced: the pipeline edits (23/26 clips gain > 0.03 CLIP-T), keeps motion far better than DDIM swap, and SSM
  lowers LPIPS-to-source in 25/26 clips vs V-DDS only (sign test p ≈ 8e-7).
- Not reproduced: the paper's large motion-fidelity gain from SSM (0.843 → 0.926). Here V-DDS alone is already at
  0.971: masked, mild edits (LPIPS ≈ 0.15 vs ≈ 0.30 in the paper) do not break the motion, and the 55x55 whole-frame
  metric is dominated by the unedited background (background-only score ≈ 0.9998 on bear).

## Strong-edit analysis (not the paper setting; runs alongside queue 2 at low priority)
`scripts/strong_queue.sh`: val16 pilot of V-DDS without mask at 3 strengths → `scripts/select_strong.py` picks the
one that most increases object track error while still editing → 26 pairs, no mask: V-DDS vs Full vs IMP.
`scripts/motion_metrics_obj.py` adds object-region metrics (`motionobj_<tag>.csv`: mf_obj, track_err_obj, mf_bg).

## TokenFlow local changes (data/TokenFlow is not part of this repo)
Upstream omerbt/TokenFlow @ 5dd6a696. `patches/tokenflow_local.patch` (apply inside data/TokenFlow):
SD 2.1 base from `sd2-community/stable-diffusion-2-1-base` (the stabilityai repo returns 401; no fp16 branch, so
`revision="fp16"` removed), and read/write video through `tv_io_shim.py` (copy `patches/tokenflow_tv_io_shim.py`
to `data/TokenFlow/tv_io_shim.py`) because torchvision 0.26 removed `write_video`.

## How to run
```bash
scripts/overnight.sh          # frames, masks, queue 1, IMP selection, queue 2
scripts/strong_queue.sh       # strong-edit analysis (waits for overnight.sh to finish)
scripts/p16_job.sh <job>      # a single job
```

## Videos
GitHub Release `p16-videos-20261213` on this fork: `p16_videos_20261213.zip` with the input clips, every method's
edited clip and a labelled comparison grid per clip (`compare/<seq>.mp4`). Rebuild with `scripts/make_share.py`.
