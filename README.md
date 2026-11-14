# Final Project — DreamMotion re-implementation (ECCV 2024, no public code)

Zero-shot text-driven video editing by score distillation on **Zeroscope v2 576w**:
video DDS + spatial / temporal self-similarity matching (S-SSM / T-SSM). See `PROPOSAL_PLAN.md` for
the full plan, timeline and division of work.

## Setup
```bash
# Lab4's venv pins transformers==4.30 (incompatible with current diffusers) -> separate venv here
UV=/home/ruser/lab4_artifacts/.uvboot/bin/uv
$UV venv --python 3.10 --seed .venv
$UV pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
$UV pip install --python .venv/bin/python "diffusers>=0.33" "transformers>=4.46" accelerate "imageio[ffmpeg]" \
    opencv-python-headless open_clip_torch lpips tqdm einops safetensors huggingface_hub matplotlib pyyaml
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```
Zeroscope weights are pulled from the HF hub on first use (`cerspense/zeroscope_v2_576w`, 3.5 GB).

## Layout
```
dreammotion/        package
  model.py          Zeroscope wrapper: VAE encode/decode, prompt encoding, CFG eps, cond-only grad pass
  features.py       hooks recording decoder self-attention keys (attn1.to_k) for SSM
  losses.py         video DDS surrogate loss (official-DDS normalisation), S-SSM, T-SSM
  optimize.py       EditConfig + optimisation loop (SGD on latents)
  metrics.py        CLIP-T, CLIP-F, Frame-LPIPS
  video_io.py       frame/mp4/gif IO, masks
scripts/
  smoke_t2v.py      plain text-to-video sanity check
  run_edit.py       edit one video      (--video --src --tgt --out [--mask] [--set k=v ...])
  mem_probe.py      peak-memory probe over frames / resolution / checkpointing
  eval_metrics.py   CLIP-T / CLIP-F / Frame-LPIPS on edited videos
  motion_metrics.py motion fidelity / track error for finished runs (needs data/co-tracker-dl, see below)
  summarize.py      markdown table over results/*.csv
  run_davis.py      batch over data/davis_pairs.yaml (dreammotion | ddim_swap | tokenflow)
  run_tokenflow.py  TokenFlow baseline driver (own venv in data/TokenFlow)
configs/default.yaml  paper hyper-parameters (SGD lr 0.4, 200 steps, t~U(.05,.95), CFG 9)
outputs/            results (git-ignored)
```

## Quick start
```bash
.venv/bin/python scripts/smoke_t2v.py                      # generates outputs/smoke_t2v/dog.mp4
.venv/bin/python scripts/run_edit.py --video outputs/smoke_t2v/dog.mp4 \
   --src "a dog running on the beach, high quality" --tgt "a wolf running on the beach, high quality" \
   --out outputs/dog_wolf --set lr=0.1
.venv/bin/python scripts/eval_metrics.py --video outputs/dog_wolf/edited.mp4 --prompt "a wolf running on the beach"
```

## Status (2026-11-14)
| item | state |
|---|---|
| Zeroscope T2V on RTX 5080 | 8 f @ 320x576, 30 steps: 7.8 s, 6.3 GB |
| V-DDS edit (masked), 200 steps | 8 f: 90 s, 4.4 GB; with SSM backward: 185-300 s, 6.5-9.2 GB |
| DAVIS set | 14 clips (`data/davis_pairs.yaml`), Grounding DINO box masks (`data/davis_masks`) |
| V-DDS on DAVIS | done: CLIP-T 0.299 / CLIP-F 0.961 / Frame-LPIPS 0.147 / LPIPS-to-source 0.178 (`results/dm_dds_only.csv`) |
| DDIM word-swap baseline | done: 0.332 / 0.968 / 0.118 / **0.545** — regenerates the scene, does not preserve the source |
| S-SSM / T-SSM | raw weights either do nothing or produce adversarial noise; stabilised variant (t<0.5T, masked, clip 0.2) on 14 clips: 0.299 / 0.961 / 0.148 / **0.169** (`results/dm_full.csv`). See `results/NOTES.md` |
| TokenFlow baseline | done on 14 clips: 0.339 / 0.967 / 0.133 / 0.373 (`results/tokenflow.csv`) |
| metrics | CLIP-T, CLIP-F, Frame-LPIPS, LPIPS(edit, source), motion fidelity + track error (CoTracker3, `scripts/motion_metrics.py`) |
| VSD / Delta-VSD (`distill: vsd|dvsd`) | implemented (peft LoRA on UNet3D); naive form is worse than DDS (saturation, halos). Sweep over lr / CFG in progress |
| SDI-style inverted noise (`noise_mode: inverted`) | implemented (cached 50-step DDIM inversion of the source); 14-clip run in progress |

## External code
* `data/TokenFlow` — clone of omerbt/TokenFlow with a small imageio shim for the removed torchvision video IO.
* `data/co-tracker-dl/co-tracker` — pinned clone of facebookresearch/co-tracker + `checkpoints/scaled_offline.pth`
  (CoTracker3). Imported by `dreammotion/motion.py` instead of torch.hub.

## Implementation notes
* diffusers' `encode_prompt` returns `(cond, uncond)` — the first version had them swapped, which
  silently made both prompts empty and produced drift (dog -> airplane). Fixed in `model.py`.
* The SSM pass backprops through the UNet. Running it on the **cond branch only** (batch 1) halves
  peak memory vs. the CFG batch (14.5 GB -> 7.3 GB at 8 frames). Block-level checkpointing is wired but
  gave no further saving at 8 frames.
* SSM gradients go through the fp16 UNet: without loss scaling they underflow to zero (T-SSM grad was exactly 0);
  with a fixed 1e6 scale and large lambdas they overflow to NaN. `optimize.py` uses dynamic loss scaling.
* `--set k=v` overrides are parsed with int/float first: PyYAML reads `1e3` and `1.0e6` as strings.
* DDS normalisation follows the official notebook: `w(t)=1`, `sum(z*grad)/(h*w)`, `x2000`, SGD.
  `dds_weighting: sds` switches to `(1-alpha_t)` weighting for ablation.
