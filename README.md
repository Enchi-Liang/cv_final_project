# DreamMotion 復現：以時空自相似 Score Distillation 做 Zero-Shot 影片編輯

> ## 📌 最新進度（2026-12-13，branch `p16-runs`）
>
> **Proposal 要求的實驗（seed 0）已全部完成**：16 幀、26 組 DAVIS text–video pairs，7 個方法都用同一份資料
> （`data/davis_pairs16.yaml`），四項指標也都用同一支腳本算（`scripts/paper_metrics.py`、`scripts/motion_metrics.py`）。
>
> - 📊 完整表格、設定與分析：[`results/P16_RUN_NOTES.md`](results/P16_RUN_NOTES.md)
> - 🎬 結果影片（105 MB）：[Release `p16-videos-20261213`](https://github.com/Enchi-Liang/cv_final_project/releases/tag/p16-videos-20261213)，
>   解壓後先看 `compare/`，每段一支對比影片：原片加 7 個方法。
>
> | 方法 | Text-Align ↑ | Frame-Con ↑ | Motion-Fidelity ↑ | Frame-LPIPS ↓ | 軌跡誤差 px ↓ |
> |---|---|---|---|---|---|
> | 原影片（參考） | 0.199 | 0.971 | 1 | 0 | – |
> | V-DDS only | 0.256 | 0.963 | 0.971 | 0.159 | 2.26 |
> | V-DDS + S-SSM | 0.255 | 0.963 | 0.972 | 0.154 | 2.20 |
> | **Full（DreamMotion）** | 0.255 | 0.962 | 0.971 | 0.154 | 2.12 |
> | VSD（延伸） | 0.249 | 0.957 | 0.970 | 0.149 | 2.63 |
> | SDI（延伸） | 0.227 | 0.959 | 0.957 | 0.285 | 5.90 |
> | TokenFlow | 0.276 | 0.964 | 0.970 | 0.350 | 2.48 |
> | DDIM swap | 0.269 | 0.971 | 0.772 | 0.552 | 37.3 |
>
> Text-Align 的 CLIP 分數定義跟論文不同，絕對值不能直接比較，只能比較我們自己各方法之間的高低。
> Frame-LPIPS 指的是編輯結果和原影片之間的 LPIPS。
>
> **重點**
> 1. **有重現**：DreamMotion 保留原片的能力遠勝 TokenFlow（LPIPS 0.154 vs 0.350），也遠勝 DDIM swap，而且動作保真度
>    不輸。我們的 TokenFlow 跑出 0.350，論文是 0.343，代表 baseline 和指標定義都對得上。
> 2. **只部分重現**：SSM 的效果方向正確（26 段裡有 24 段 LPIPS 下降，p ≈ 1e-5），但幅度很小。論文中 V-DDS → Full
>    的動作保真度是 0.843 → 0.926，我們 V-DDS 單獨就已經 0.971，呈現天花板效應。可能原因：有 mask、編輯幅度小
>    （LPIPS 0.15，論文約 0.30），而且指標被沒有編輯到的背景主導。
> 3. **延伸實驗**：VSD 和原片最接近，但有雜訊；SDI 明顯比 DDS 差。
>
> **還在跑**（預計 2026-12-14 中午前後完成）：Full / V-DDS / V-DDS + S-SSM 的 seed 1–2（之後會給 mean ± std）、
> IMP（放寬 SSM 穩定化限制，只跑 seed 0），以及**強編輯分析**：拿掉 mask 並加大編輯幅度，測試 SSM 能不能把被破壞的
> 動作救回來，用來解釋第 2 點。這兩項是額外分析，不是 proposal 要求的。
>
> **待組內決定**：Proposal 寫的是 DAVIS + WebVid，但目前 26 組全部來自 DAVIS，WebVid 要補還是在報告中註明？
>
> 以下 Abstract 之後的內容是舊版草稿（8 幀、14 段），寫報告時要換成上面的 16 幀結果。

> 期末專題類別：**[復現]** 為主、**[量變]** 延伸｜原論文：DreamMotion（Jeong et al., ECCV 2024，無公開程式碼）
> 格式依課程要求（`docs/lecture_0.pdf`）：Title / Abstract / Introduction / Related Work / Method / Experiments / Conclusion / References

## Abstract
DreamMotion 把影片 latent 當作可優化變數，用影片版 Delta Denoising Score（V-DDS）注入目標外觀，再以 UNet decoder
self-attention 特徵的空間／時間自相似損失（S-SSM / T-SSM）保留原影片的結構與動作。原論文沒有公開程式碼，我們在
Zeroscope v2 576w 上從零實作，並在 14 支 DAVIS 影片上與 TokenFlow、DDIM inversion + word swap 比較。我們的復現在
「與原片 LPIPS」（0.17，TokenFlow 0.37、DDIM swap 0.55）與動作保真度（0.98、軌跡誤差 2.2 px）上最好。SSM 的原始形式
在單純實作下不穩定；加上三個穩定化條件後能改善結構保留約 5%，方向與論文一致，但幅度小很多。延伸部分把 DDS 換成
VSD 與 SDI 式反演噪聲：VSD 在 DDS 過飽和的案例上有改善，整體平均上兩者都沒有贏過 DDS。

## 1. Introduction
- **問題**：zero-shot 文字驅動影片編輯，要改外觀（dog → wolf），但保留原影片的結構與動作，而且不能訓練或微調模型。
- **動機**：inversion 類方法（DDIM swap、TokenFlow）常會把整個畫面重新渲染；score distillation 直接優化原影片的 latent，
  比較容易保留原片內容。
- **貢獻**
  1. 從零復現 DreamMotion（V-DDS + S-SSM + T-SSM），可以在單張 16 GB GPU 上跑。
  2. 找出論文沒寫清楚的實作細節（fp16 梯度 underflow、SSM 梯度的 adversarial 行為），並提出穩定化方法。
  3. 在同一套資料與指標下比較 DDS / VSD / Delta-VSD / SDI 四種 distillation。

## 2. Related Work
- **Score distillation**：SDS（DreamFusion）、DDS（Hertz et al., ICCV 2023）、VSD（ProlificDreamer）、SDI（反演噪聲取代隨機噪聲）。
- **SDS 類影片編輯**：CSD-Edit（NeurIPS 2023）、DreamMotion（ECCV 2024）、Adaptive Sliding Score Distillation。
- **Inversion / 特徵傳播類影片編輯**：TokenFlow（ICLR 2024）、Tune-A-Video、DDIM inversion + prompt swap。
- **影片擴散模型**：Zeroscope v2 576w（latent T2V，本專題的 backbone）。

## 3. Method
把要編輯的影片 latent `z` 初始化為原影片的編碼。每一步抽同一組 `(ε, t)`，計算：

| 項目 | 定義 | 實作 |
|---|---|---|
| V-DDS | `∇ = [ε_θ(z_t^tgt; y_tgt) − ε_θ(z_t^src; y_src)] ⊙ m` | `dreammotion/losses.py`；`m` 是 Grounding DINO 框 mask；正規化方式同官方 DDS notebook |
| S-SSM | 每幀 decoder `attn1.to_k` 的空間 cosine 自相似矩陣，原片與編輯結果做 MSE | `dreammotion/features.py`、`losses.py` |
| T-SSM | 每幀空間平均後的跨幀 cosine 自相似矩陣，做 MSE | 同上 |

**穩定化 SSM（我們加的）**：SSM 只在 t < 0.5T 計算、梯度限制在 mask 內、梯度 RMS 裁到 DDS 的 0.2 倍；
用動態 loss scaling 避免 fp16 underflow／overflow；SSM 反傳只走 cond 分支，峰值記憶體從 14.5 GB 降到 7.3 GB。

**延伸（[量變]）**
- **VSD / Delta-VSD**（`dreammotion/vsd.py`，`distill: vsd|dvsd`）：在 UNet3D 注入 rank-4 LoRA，梯度改成 `ε_θ − ε_LoRA`。
- **SDI 式反演噪聲**（`noise_mode: inverted`）：用原影片的 50 步 DDIM 反演噪聲（先算好快取）取代隨機 ε。

超參數同論文：SGD lr 0.4、200 步、CFG 9、t ~ U(0.05, 0.95)（`configs/default.yaml`）。

## 4. Experiments
**設定**：DAVIS 2017 共 14 支（`data/davis_pairs.yaml`），每支 8 幀、320×576，各配一個外觀替換 prompt；硬體 RTX 5080 16 GB。
**指標**：CLIP-T（文字對齊）、CLIP-F（相鄰幀一致）、Frame-LPIPS、與原片 LPIPS（外觀保留）、
Motion fidelity 與軌跡誤差（CoTracker3，依 DMT 的定義）。

### 4.1 主要結果（14 支，`scripts/summarize.py`）
| 方法 | CLIP-T ↑ | CLIP-F ↑ | Frame-LPIPS ↓ | 與原片 LPIPS ↓ | Motion fidelity ↑ | 軌跡誤差 px ↓ |
|---|---|---|---|---|---|---|
| 原片（未編輯） | 0.229 | 0.966 | 0.148 | 0 | 1 | 0 |
| DDIM inversion + word swap | 0.332 | 0.968 | 0.118 | 0.545 | 0.839 | 14.9 |
| TokenFlow | **0.339** | 0.967 | 0.133 | 0.373 | 0.979 | 3.98 |
| Ours：V-DDS（無 SSM） | 0.299 | 0.961 | 0.147 | 0.178 | **0.985** | 2.60 |
| Ours：完整（穩定化 SSM） | 0.299 | 0.961 | 0.148 | **0.169** | 0.982 | **2.22** |

- 我們的方法是唯一能同時保留外觀與動作的。TokenFlow / DDIM swap 的 CLIP-T 較高，是因為它們把整個畫面重新渲染（背景換掉、人物消失）。
- 定性比較：`outputs/compare_src_ours_tokenflow.png`（左：原片、中：我們、右：TokenFlow）。

### 4.2 消融：SSM（dog / mallard-fly，`results/NOTES.md`）
- 原始 SSM：權重小時沒有效果；SSM 梯度達到 DDS 的 0.3 倍以上，就會變成高頻雜訊，連 mask 外也會壞。
- 穩定化 SSM：與原片 LPIPS 降低 5–10%，CLIP-T 掉 1–7%，CLIP-F 沒有提升。

### 4.3 延伸：Distillation 變體
| distill | 支數 | CLIP-T ↑ | CLIP-F ↑ | 與原片 LPIPS ↓ | 結論 |
|---|---|---|---|---|---|
| DDS（同 5 支） | 5 | 0.299 | 0.966 | 0.238 | 基準 |
| VSD（lr 0.4） | 5 | 0.294 | 0.939 | 0.323 | 更飽和、mask 邊緣有光暈 |
| Delta-VSD（lr 0.4） | 5 | 0.244 | 0.915 | 0.396 | 編輯方向被抵消、崩壞 |
| SDI 反演噪聲 | 14 | 0.268 | 0.942 | 0.269 | 全集平均比 DDS 差 |

- VSD 降到 lr 0.1 後，在 camel（DDS 過飽和的案例）上紫色光暈消失，CLIP-T 0.21 → 0.25、與原片 LPIPS 0.28 → 0.20；
  但在 dog 上略為退步（`outputs/vsd_sweep/`）。14 支全集的評估還在跑（`outputs/dm_vsd01`）。
- SDI 的 motion 指標目前只算了 1 支，所以表中沒有列出。

## 5. Conclusion
- 在單張 16 GB GPU 上成功復現 DreamMotion，score distillation 比 inversion 類方法更能保留外觀與動作。
- 論文主張的 SSM 效果只復現到「方向一致、幅度小」；而且必須加上我們提出的穩定化條件才能用。
- VSD 只在 DDS 過飽和的案例上有幫助；SDI 反演噪聲在這個任務上沒有帶來增益。
- **限制**：每支只有一個 prompt、單一 seed、8 幀；跟論文的設定不同（26 組、16 幀、A100），所以數字無法直接比較。
- **後續**：補風格類 prompt、3 個 seed、VSD lr 0.1 全集結果，以及 Demo。

## 6. References
1. H. Jeong, J. Chang, G. Y. Park, J. C. Ye. *DreamMotion: Space-Time Self-Similar Score Distillation for Zero-Shot Video Editing.* ECCV 2024.
2. A. Hertz, K. Aberman, D. Cohen-Or. *Delta Denoising Score.* ICCV 2023.
3. B. Poole et al. *DreamFusion: Text-to-3D using 2D Diffusion.* ICLR 2023.
4. Z. Wang et al. *ProlificDreamer: High-Fidelity and Diverse Text-to-3D Generation with Variational Score Distillation.* NeurIPS 2023.
5. A. Lukoianov et al. *Score Distillation via Reparametrized DDIM.* NeurIPS 2024.（SDI）
6. M. Geyer, O. Bar-Tal, S. Bagon, T. Dekel. *TokenFlow: Consistent Diffusion Features for Consistent Video Editing.* ICLR 2024.
7. S. Kim et al. *Collaborative Score Distillation for Consistent Visual Editing.* NeurIPS 2023.
8. D. Yatim et al. *Space-Time Diffusion Features for Zero-Shot Text-Driven Motion Transfer.* CVPR 2024.（DMT，motion fidelity 指標）
9. N. Karaev et al. *CoTracker3.* 2024.
10. Zeroscope v2 576w, `cerspense/zeroscope_v2_576w`（Hugging Face）。

---

## 附錄：環境與執行
```bash
UV=/home/ruser/lab4_artifacts/.uvboot/bin/uv   # Lab4 venv 的 transformers 4.30 與新版 diffusers 衝突，另建 venv
$UV venv --python 3.10 --seed .venv
$UV pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
$UV pip install --python .venv/bin/python "diffusers>=0.33" "transformers>=4.46" accelerate "imageio[ffmpeg]" \
    opencv-python-headless open_clip_torch lpips tqdm einops safetensors huggingface_hub matplotlib pyyaml
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python scripts/smoke_t2v.py                                   # 產生 outputs/smoke_t2v/dog.mp4
.venv/bin/python scripts/run_edit.py --video outputs/smoke_t2v/dog.mp4 \
   --src "a dog running on the beach, high quality" --tgt "a wolf running on the beach, high quality" \
   --out outputs/dog_wolf --set lr=0.1
.venv/bin/python scripts/eval_metrics.py --video outputs/dog_wolf/edited.mp4 --prompt "a wolf running on the beach"
.venv/bin/python scripts/run_davis.py ...                                # DAVIS 批次：dreammotion | ddim_swap | tokenflow
.venv/bin/python scripts/summarize.py                                    # 彙整 results/*.csv
```

| 路徑 | 內容 |
|---|---|
| `dreammotion/` | `model.py` Zeroscope 包裝、`features.py` attention hook、`losses.py` V-DDS / SSM、`optimize.py` 優化迴圈、`vsd.py`、`metrics.py`、`motion.py` |
| `scripts/` | 單支編輯、DAVIS 批次、baseline、指標、掃描腳本 |
| `results/` | 各方法 CSV、`NOTES.md`（完整實驗紀錄）、`REPORT.md`（進度報告） |
| `docs/` | 課程講義（期末報告格式要求） |
| `report/` | CVPR 格式四頁期末報告（`main.tex`、`main.bib`、`figs/`、`make_figs.py`；`latexmk -pdf main.tex` 編譯） |
| 外部程式碼 | `data/TokenFlow`（加了 imageio shim）、`data/co-tracker-dl/co-tracker`（CoTracker3，固定版本） |
