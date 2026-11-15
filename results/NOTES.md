# Experiment log (DreamMotion reproduction)

Setup: Zeroscope v2 576w, 8 frames @ 320x576 (DAVIS stride 2), SGD lr 0.4, 200 steps, CFG 9, t~U(0.05,0.95),
Grounding DINO box masks on the DDS gradient. RTX 5080 16 GB.

## 2026-11-13 — V-DDS only (lambda_s = lambda_t = 0), 14 DAVIS clips  (`results/dm_dds_only.csv`)
| | CLIP-T ↑ | CLIP-F ↑ | Frame-LPIPS ↓ |
|---|---|---|---|
| source video | 0.2302 | 0.9672 | 0.1481 |
| V-DDS (ours) | 0.2993 | 0.9605 | 0.1471 |

90 s / clip, 4.4 GB. Qualitative (`outputs/dm_dds_only/grid.png`): strong on bear→polar bear, blackswan→white swan,
car→red sports car, horse→zebra, goat→tiger, boat→viking ship, kite-surf→astronaut. Over-saturation / purple glow on
camel→horse, rhino→triceratops, cows→bison (classic SDS/DDS saturation; candidate for the VSD extension).

## S-SSM / T-SSM lambda sweep on DAVIS `dog` → wolf  (`outputs/sweep_dog`, `outputs/sweep2_dog`)
Gradient scale probe (`scripts/grad_probe.py`, drifted latents): DDS ≈ 1e-1, S-SSM ≈ 1e-6…7e-5, T-SSM ≈ 1e-8…3e-6
(decreasing with t). fp16 backward underflows these without loss scaling (T-SSM grad was exactly 0).

| run | CLIP-T | CLIP-F | Frame-LPIPS | LPIPS(edit, src) | note |
|---|---|---|---|---|---|
| source | 0.2715 | 0.9369 | 0.3024 | 0 | |
| ls0 lt0 (DDS only) | 0.3296 | 0.9431 | 0.3040 | 0.123 | good |
| ls0 lt1e4 | 0.3318 | 0.9427 | 0.3074 | 0.126 | ≈ no effect |
| ls1e3 lt0 | 0.3298 | 0.9310 | 0.3309 | 0.167 | slightly worse |
| ls3e3 lt3e4 | 0.3015 | 0.8958 | 0.4053 | 0.375 | artifacts start |
| ls1e4 lt0 / ls0 lt1e5 / ls1e4 lt1e5 | ≤0.30 | ≤0.88 | ≥0.44 | ≥0.24 | high-freq artifacts, also outside the mask |
| ls1e5 … / lt1e6 … | ≤0.20 | ≤0.89 | ≥0.46 | ≥0.76 | destroyed |
| coarse layers only (L0-2 / L0-5), ls1e4 lt1e5 | 0.29-0.30 | 0.89 | 0.45 | 0.61-0.64 | still artifacts |
| no mask, DDS only | 0.3303 | 0.9373 | 0.3034 | 0.207 | DDS alone barely deviates on this clip |

Reading: at every weight where the SSM gradient is comparable to the DDS gradient (ratio ≳ 0.3), SGD with lr 0.4 turns
the feature-matching gradient into adversarial high-frequency noise; at ratios ≲ 0.1 it does nothing. The paper
does not specify weights, layers, masking or precision for the SSM terms. Sweep 3 tests stabilisers: SSM only for
t < 0.5T / 0.3T, SSM gradient masked to the box, SSM gradient RMS clipped to 0.2-0.5 x DDS RMS.

## Sweep 3 — stabilised SSM (`outputs/sweep3`, lambda_s=1e4, lambda_t=1e5)
Stabilisers: SSM only for t < 0.5T (or 0.3T), SSM gradient masked to the box, SSM grad RMS clipped to k x DDS grad RMS.

| clip | run | CLIP-T | CLIP-F | Frame-LPIPS | LPIPS(edit,src) |
|---|---|---|---|---|---|
| dog | DDS only | 0.3296 | 0.9431 | 0.3040 | 0.1225 |
| dog | t<0.5T, masked, clip 0.2 | 0.3247 | 0.9334 | 0.3085 | 0.1133 |
| dog | t<0.5T, masked, clip 0.5 | 0.3249 | 0.9151 | 0.3105 | 0.1132 |
| dog | t<0.3T, masked, clip 0.5, layers 0-5 | 0.3258 | 0.9366 | 0.3043 | 0.1182 |
| dog | all t, unmasked, clip 0.2 | 0.3203 | 0.9300 | 0.3218 | 0.1411 |
| mallard-fly | DDS only | 0.2250 | 0.9273 | 0.1165 | 0.1250 |
| mallard-fly | t<0.5T, masked, clip 0.2 | 0.2085 | 0.9268 | 0.1178 | 0.1108 |
| mallard-fly | t<0.3T, masked, clip 0.5, layers 0-5 | 0.2192 | 0.9202 | 0.1172 | 0.1163 |

With the stabilisers the SSM terms no longer destroy the video (grid: `outputs/sweep3/grid.png`), and they pull the
edit slightly closer to the source (LPIPS-to-source −5…−10 %) at a small cost in CLIP-T (−1…−7 %) and no gain in
CLIP-F. On these clips masked V-DDS alone already preserves structure, so the SSM benefit the paper reports is not
reproduced as a clear win; it behaves as a mild structure regulariser. Honest statement for the report.

## DAVIS, 14 clips — method comparison so far (`scripts/summarize.py`)
| method | CLIP-T ↑ | CLIP-F ↑ | Frame-LPIPS ↓ | LPIPS to source ↓ |
|---|---|---|---|---|
| source video (no edit) | 0.2292 | 0.9659 | 0.1479 | 0 |
| DDIM inversion + word swap (Zeroscope) | 0.3324 | 0.9675 | 0.1184 | 0.5451 |
| V-DDS, masked (ours, DreamMotion w/o SSM) | 0.2993 | 0.9605 | 0.1471 | 0.1784 |

DDIM word-swap scores higher on CLIP-T / CLIP-F only because it regenerates the whole scene (grid:
`outputs/ddim_swap/grid.png`: new backgrounds, no rider/fence in horsejump, etc.) — LPIPS to source 0.55 vs 0.18.
This is exactly the structure/motion-preservation argument of the paper; the paper's motion-fidelity metric (DMT
tracking) would make the same point. TokenFlow baseline: in progress.

## 2026-11-13 — FINAL TABLE, 14 DAVIS clips, 8 frames @ 320x576 (`scripts/summarize.py`)
| method | CLIP-T ↑ | CLIP-F ↑ | Frame-LPIPS ↓ | LPIPS to source ↓ |
|---|---|---|---|---|
| source video (no edit) | 0.2292 ± 0.0435 | 0.9659 ± 0.0118 | 0.1479 ± 0.0742 | 0 |
| DDIM inversion + word swap (Zeroscope) | 0.3324 ± 0.0189 | 0.9675 ± 0.0155 | 0.1184 ± 0.0722 | 0.5451 ± 0.1247 |
| TokenFlow (SD 2.1, PnP) | 0.3394 ± 0.0223 | 0.9670 ± 0.0176 | 0.1327 ± 0.0626 | 0.3733 ± 0.0875 |
| DreamMotion w/o SSM (V-DDS, masked) | 0.2993 ± 0.0496 | 0.9605 ± 0.0166 | 0.1471 ± 0.0768 | 0.1784 ± 0.0818 |
| DreamMotion full (stabilised SSM: t<0.5T, masked, clip 0.2) | 0.2990 ± 0.0507 | 0.9609 ± 0.0175 | 0.1484 ± 0.0779 | **0.1689 ± 0.0778** |

Reading
* Our reproduction is the only method that keeps the source (LPIPS-to-source 0.17 vs 0.37 TokenFlow vs 0.55 DDIM-swap);
  its CLIP-F / Frame-LPIPS match the untouched source video, i.e. the edit adds no flicker.
* TokenFlow and DDIM-swap get higher CLIP-T because they re-render the whole frame (global colour shifts, new
  backgrounds); this is the trade-off the paper's motion-fidelity metric is designed to expose. We lack that metric.
* SSM (stabilised) improves structure preservation by 5 % with no change in the other metrics — consistent in direction
  with the paper, far smaller in magnitude. The raw formulation (no t-restriction / masking / clipping) does not work
  with SGD lr 0.4 in our implementation.
* Paper's reported numbers are not directly comparable (different clip set, 26 pairs, 16 frames on A100).
Still to do: motion-fidelity metric (DMT tracking) or an optical-flow warp-error proxy; multi-seed runs; VSD / SDI extension.

## Extension 1 — VSD / Delta-VSD distillation term (`dreammotion/vsd.py`, `distill: vsd|dvsd`)
LoRA (rank 4, all attention projections incl. temporal, fp32 weights, AdamW 1e-4) injected into the Zeroscope UNet3D with
peft (`inject_adapter_in_model`; UNet3D lacks diffusers' PeftAdapterMixin). Per step: pretrained CFG eps (adapters off),
LoRA cond-only eps (adapters on), then one denoising-loss step on the LoRA with the same (z_t, eps, t).
* vsd  : grad = eps_theta(z_tgt,t; y_tgt) − eps_lora(z_tgt,t; y_tgt)                      (ProlificDreamer, masked)
* dvsd : grad = [eps_theta − eps_lora](z_tgt; y_tgt) − [eps_theta − eps_lora](z_src; y_src)  (DDS-style calibration;
         LoRA alternates between the target and the source pair)
Memory: LoRA backward needs block checkpointing (8.75 GB with, OOM without). ~1.4 s/step.
Runs: camel, rhino, cows, flamingo (DDS over-saturation cases) + dog (control), SSM off. Results: see table below.

## Motion fidelity (`dreammotion/motion.py`, `scripts/motion_metrics.py`)
DMT-style score with CoTracker3 (pinned local clone, 20x20 grid): mean per-step displacement cosine similarity,
bidirectional best match, over tracklets that move > 0.5 px/frame; plus mean trajectory error (px) of corresponding
grid tracks (same queries on source and edited video).

## 2026-11-14 — Motion fidelity added; VSD / Delta-VSD first results
Full table (`scripts/summarize.py`), 14 clips unless noted:
| method | CLIP-T ↑ | CLIP-F ↑ | Frame-LPIPS ↓ | LPIPS to src ↓ | Motion fidelity ↑ | Track err px ↓ |
|---|---|---|---|---|---|---|
| source | 0.229 | 0.966 | 0.148 | 0 | 1 | 0 |
| DDIM word swap | 0.332 | 0.968 | 0.118 | 0.545 | 0.839 | 14.9 |
| TokenFlow | 0.339 | 0.967 | 0.133 | 0.373 | 0.979 | 3.98 |
| DreamMotion w/o SSM | 0.299 | 0.961 | 0.147 | 0.178 | 0.985 | 2.60 |
| DreamMotion full (stab. SSM) | 0.299 | 0.961 | 0.148 | **0.169** | 0.982 | **2.22** |

Motion fidelity now reproduces the paper's argument numerically: score distillation keeps motion (0.98-0.99, ~2 px)
where DDIM word-swap loses it (0.84, 15 px). TokenFlow is close on motion but 2x worse on appearance fidelity.

VSD / Delta-VSD (5 clips: camel, rhino, cows, flamingo, dog; same clips for DDS):
| distill | CLIP-T | CLIP-F | Frame-LPIPS | LPIPS to src | MF | trk px |
|---|---|---|---|---|---|---|
| DDS | 0.299 | 0.966 | 0.165 | 0.238 | 0.993 | 1.06 |
| VSD (lr 0.4, CFG 9) | 0.294 | 0.939 | 0.198 | 0.323 | 0.982 | 1.93 |
| Delta-VSD (lr 0.4, CFG 9) | 0.244 | 0.915 | 0.215 | 0.396 | 0.985 | 2.08 |
Qualitative (`outputs/compare_dds_vsd_dvsd.png`): VSD is *more* saturated than DDS with bright halos at the mask
border; Delta-VSD is destroyed (high-contrast halo everywhere). Hypothesis: the VSD gradient
eps_cfg − eps_lora ≈ (w−1)(eps_c − eps_u) is ~w times larger than the DDS difference, so lr 0.4 / CFG 9 (tuned
for DDS) over-steps; ProlificDreamer itself uses small CFG and a small latent lr. Sweep running: lr 0.1 and CFG 3.

### VSD lr / CFG sweep (camel, dog; `outputs/vsd_sweep/grid.png`)
| clip | run | CLIP-T | CLIP-F | Frame-LPIPS | LPIPS to src |
|---|---|---|---|---|---|
| camel | DDS lr0.4 CFG9 (ref) | 0.209 | 0.977 | 0.135 | 0.282 |
| camel | VSD lr0.4 CFG9 | 0.238 | 0.968 | 0.168 | 0.346 |
| camel | **VSD lr0.1 CFG9** | **0.246** | 0.972 | 0.156 | **0.203** |
| camel | VSD lr0.4 CFG3 | 0.245 | 0.970 | 0.157 | 0.240 |
| camel | VSD lr0.1 CFG3 | 0.250 | 0.965 | 0.139 | 0.106 (edit too weak) |
| camel | DDS lr0.4 CFG3 | 0.226 | 0.966 | 0.135 | 0.128 (edit too weak) |
| dog | DDS lr0.4 CFG9 (ref) | 0.330 | 0.943 | 0.304 | 0.123 |
| dog | VSD lr0.1 CFG9 | 0.317 | 0.915 | 0.311 | 0.168 |
| dog | VSD lr0.4 CFG3 | 0.331 | 0.926 | 0.314 | 0.178 |
| dog | VSD lr0.1 CFG3 | 0.342 | 0.932 | 0.303 | 0.109 |
| dog | DDS lr0.4 CFG3 | 0.339 | 0.929 | 0.301 | 0.061 (edit too weak) |

Reading: on camel (the DDS over-saturation case) **VSD at lr 0.1 / CFG 9 removes the purple glow and gives a natural
brown horse**, with higher CLIP-T and lower deviation than DDS. On dog (where DDS is already good) VSD lr 0.1 adds a
faint halo at the mask border and loses a little CLIP-F. CFG 3 makes every method too weak at 200 steps.
=> candidate recipe for the extension: VSD, lr 0.1, CFG 9. Running on all 14 clips next (tag dm_vsd01).

## 2026-11-14 — Extensions on all 14 clips (final)
| method | CLIP-T ↑ | CLIP-F ↑ | Frame-LPIPS ↓ | LPIPS to src ↓ | Motion fidelity ↑ | Track err px ↓ |
|---|---|---|---|---|---|---|
| DDS (DreamMotion w/o SSM) | 0.299 | 0.961 | 0.147 | 0.178 | 0.985 | 2.60 |
| DreamMotion full (stab. SSM) | 0.299 | 0.961 | 0.148 | 0.169 | 0.982 | 2.22 |
| **VSD, lr 0.1, CFG 9** | **0.301** | 0.953 | 0.158 | **0.161** | 0.980 | 2.67 |
| SDI-style inverted noise | 0.268 | 0.942 | 0.156 | 0.269 | 0.971 | 3.53 |

* VSD (lr 0.1): best appearance preservation of all methods and equal CLIP-T, at a small cost in temporal
  consistency (CLIP-F −0.008). Per clip it wins where DDS over-saturates (camel, rhino, elephant, bear, blackswan,
  mallard: CLIP-T +0.01…+0.04, LPIPS-to-src −0.03…−0.08) and loses where DDS is already clean (dog, goat,
  horsejump: CLIP-F −0.03…−0.04, mild flicker / halo). Complementary to DDS rather than a replacement.
* SDI-style noise (cached DDIM inversion of the source, one noise per t) is worse on every metric: DDS relies on
  averaging over fresh noise shared by both branches; a fixed per-t noise removes that averaging and biases the
  gradient. Negative result; kept in the report.
* kite-surf track error (16-23 px for every method incl. the source-vs-source tracking on water) is a CoTracker
  failure on the sea surface, not an editing artifact; it dominates the ± of the track-error column.

## 2026-11-15 — Validation sweep (data/davis_val16.yaml, 16 frames, seed 0) — IN PROGRESS
Run by `scripts/val16_sweep.sh`. Partial snapshot; numbers are not final.
* Done: `v16_dds_lr04`, `v16_dds_lr08`, `v16_dds_lr16` (lr 0.4 best), `v16_full_c02`.
* Pending: `v16_full_c05`, `v16_full_c05_allt`, then `paper_metrics.py` / `motion_metrics.py` over all six tags.
