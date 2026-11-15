# 期末專題規劃：復現 DreamMotion（ECCV 2024）並以 Lab3 的 VSD / SDI 延伸

> 類型：**[復現]** 為主，**[量變]** 為輔
> 組別：4 人｜主要算力：RTX 5080 16 GB ×1（若組員另有 GPU 可平行跑實驗）
> 今日：2026-11-12｜假設期末 Demo 約在 2027-01 中旬（請以課程公告為準）

---

## 1. 一句話

> 復現 **DreamMotion: Space-Time Self-Similar Score Distillation for Zero-Shot Video Editing**（Jeong, Chang, Park, Ye; ECCV 2024; arXiv 2403.12002），這篇**沒有公開程式碼**；
> 再把 Lab3 學到的 **VSD / SDI** 換進它的 score distillation 項，比較哪一種 distillation 對影片編輯最穩。

## 2. 為什麼選這個

| 考量 | 說明 |
|---|---|
| 符合「復現」定義 | ECCV 2024 頂會、近五年、Project page 與 arXiv 都沒有程式碼（2026-11-12 查證）。 |
| 直接接在課程/Lab 上 | 方法核心是 SDS → DDS 的影片版（Lab3 的 SDS/VSD/SDI 已做過），再加兩個 self-similarity loss。 |
| 同時碰到課程舉的兩個「質變」例子 | 影像 → 影片、training-based 編輯 → zero-shot。 |
| 工作量可切成 4 份 | V-DDS / S-SSM+T-SSM / 評估與 baseline / Demo+報告，各自獨立可驗證。 |
| 評分四項都有著力點 | 創意（VSD/SDI 延伸）、實用（zero-shot 影片編輯 Demo）、完整（復現 + 量化比較）、簡報（GIF 對比很直觀）。 |
| 單張 16 GB 可跑 | 原論文 Zeroscope 8–16 幀在 A100 約 2–4 分鐘；我們用 8 幀 + fp16 + 梯度檢查點，詳見 §6。 |

## 3. 原論文方法摘要（實作層級）

Backbone：**Zeroscope v2 576w**（latent T2V，非級聯；已在 HF 上）。級聯版 Show-1 只在有餘裕時做。

把要編輯的影片 latent `z`（從原影片初始化）當作可優化變數，每一步同一組 `(ε, t)` 算三個 loss：

1. **L_V-DDS**（影片版 Delta Denoising Score）
   `∇ = w(t) · [ ε_θ(z_t^tgt ; y_tgt) − ε_θ(z_t^src ; y_src) ] ⊙ m`
   `m` 為每幀二值 mask（Grounding DINO 偵測框），只更新要編輯的區域。
2. **L_S-SSM**（空間自相似）
   取 UNet decoder 自注意力層的 key 特徵 `K`，對每幀算 `SS_ij = cos(K_i, K_j)`（空間 pair），對原影片與目標影片的 SS 做 MSE。
3. **L_T-SSM**（時間自相似）
   每幀對空間取平均得 `M_n`（N×C），`TS_ij = cos(M_i, M_j)`，對原/目標的 TS 做 MSE。

超參數（論文附錄）：SGD, lr 0.4, 200 步, `t ~ U(0.05, 0.95)`, CFG w = 9.0；loss 權重論文未給，需自行掃。

評估：26 組 DAVIS + WebVid 文字-影片對；CLIP-T（文字對齊）、CLIP-F（相鄰幀一致）、Frame-LPIPS、Motion fidelity（DMT 的 tracking 分數）、user study。

## 4. 我們要做的事

### 4.1 復現（必做）
- [x] Zeroscope 推論 pipeline + 從原影片編碼 latent 並初始化。（11/12 完成，見 README）
- [x] V-DDS unmasked 版：dog→wolf 可行，8 幀 200 步 180 秒、7.3 GB。
- [x] V-DDS mask 版（Grounding DINO box mask，`scripts/make_masks.py`）。
- [x] Hook 出 decoder self-attention 的 key 特徵；S-SSM、T-SSM 已實作。
- [x] S-SSM / T-SSM 權重掃描（三輪，見 `results/NOTES.md`）：原始形式無效或崩壞；穩定化版本結構保留 +5%。
- [x] 14 支 DAVIS × 1 prompt 的定性結果（`outputs/compare_src_ours_tokenflow.png`）。
- [ ] 每支第二個 prompt（風格類）。
- [x] 量化指標：CLIP-T、CLIP-F、Frame-LPIPS、LPIPS-to-source（`scripts/summarize.py`）。
- [x] Motion fidelity（DMT 定義，CoTracker3）＋ 對應軌跡誤差（`scripts/motion_metrics.py`）。
- [x] 消融：無 SSM / 只 S / 只 T / 全部 / 層選擇 / 穩定化（dog、mallard-fly 片段）。
- [ ] 消融補多 seed。
- [x] Baseline：TokenFlow 與 DDIM inversion + word swap，都跑完 14 支。

### 4.2 延伸（創意分，做到哪算哪）
- [x] **VSD-Motion**：已實作（`distill: vsd|dvsd`）。初步結果比 DDS 差（更飽和、mask 邊緣光暈）；原因是 LoRA 擬合當前 latent 後退化成無校正的 SDS。lr 0.1 / CFG 9 在 14 支上外觀保留最佳、CLIP-T 持平、CLIP-F 略降；對 DDS 過飽和案例有效。
- [x] **SDI-Motion**：已實作並評估 14 支，全面退步（負面結果，原因已分析）。
- [ ] 三者在同一組影片/指標下比較 → 成為報告 Experiments 的核心表。

### 4.3 不做
- Show-1 級聯版（除非 12 月中前復現已完成）。
- User study 超過組內 + 幾位同學的規模。

## 5. 實驗設計

| 項目 | 設定 |
|---|---|
| 資料 | DAVIS 2017 挑 10–15 支（bear, blackswan, car-turn, dog, …）+ 5 支 WebVid 片段；每支 8 幀、576×320（Zeroscope 原生）或 448×256 省記憶體 |
| Prompt | 每支 2 個：外觀替換（dog → wolf）、風格（→ watercolor） |
| 指標 | CLIP-T、CLIP-F、Frame-LPIPS、（選）Motion fidelity、每支影片耗時 |
| Baseline | TokenFlow、DDIM-inv + word swap、（選）Tune-A-Video |
| 消融 | SSM 組合、mask 有無、lr / 步數 / t 範圍、DDS vs VSD vs SDI |
| 統計 | 每組至少 3 個 seed，報平均 ± 標準差（Lab4 有做過，沿用） |

## 6. 算力與記憶體估算（RTX 5080 16 GB）

- Zeroscope UNet3D fp16 ≈ 3.4 GB 權重；VAE/text encoder 可放 CPU offload。
- V-DDS **不需反傳 UNet**（SDS 類 loss 的梯度直接是 ε 差），8 幀前向兩次即可。
- S-SSM / T-SSM **需要反傳到 latent 穿過 UNet decoder**，這是記憶體主要來源：
  - 先用 8 幀、448×256（latent 32×56）、`torch.utils.checkpoint` 開在 UNet block 上；
  - 若仍 OOM：只讓 SSM 走 decoder 後半（hook 處之後 detach 前半）、或每步隨機抽 4 幀算 SSM。
- 實測（11/12）：8 幀 320×576 每步 1.0 秒、峰值 7.3 GB；16 幀 每步 1.8 秒、11.1 GB。單支 8 幀影片 200 步 = 3 分鐘；30 支 × 5 設定 × 3 seed ≈ 40–75 GPU 小時，一張卡兩週內可跑完，建議組員若有卡就分攤。
- 環境：Lab4 venv 的 transformers 4.30 與新版 diffusers 衝突，已另建 `Final/.venv`（torch 2.11+cu128、diffusers 0.41）。

## 7. 分工（4 人）

| 人 | 負責 | 驗收點 |
|---|---|---|
| A（pipeline） | Zeroscope 載入、latent 初始化、V-DDS + mask、優化迴圈、OOM 處理 | 第 2 週末：能把 DAVIS dog 改成 wolf（有 flicker 沒關係） |
| B（SSM） | attention hook、S-SSM、T-SSM、loss 權重掃描、消融 | 第 4 週末：加 SSM 後 CLIP-F / LPIPS 明顯改善 |
| C（評估 + baseline） | 資料集整理、Grounding DINO mask、CLIP-T/CLIP-F/LPIPS 腳本、TokenFlow 與 DDIM word-swap baseline | 第 3 週末：指標腳本在 baseline 上跑通 |
| D（延伸 + Demo + 報告） | VSD-Motion / SDI-Motion（從 Lab3 移植）、Gradio Demo、CVPR 模板、Proposal/期末投影片 | 第 5 週末：VSD 版可跑；第 7 週：報告初稿 |

每人都要寫自己負責那段的 Method / Experiments。

## 8. 時程（以週為單位，請依實際 deadline 平移）

| 週 | 日期 | 里程碑 |
|---|---|---|
| W1 | 11/12–11/18 | 讀 DreamMotion、DDS、TokenFlow；跑通 Zeroscope 推論；做 Proposal 投影片 |
| W2 | 11/19–11/25 | **Proposal 簡報**；V-DDS 無 mask 版；評估腳本 |
| W3 | 11/26–12/02 | mask 版 V-DDS；attention hook；baseline 跑通 |
| W4 | 12/03–12/09 | S-SSM / T-SSM；記憶體調校；第一版定性結果 |
| W5 | 12/10–12/16 | 消融與權重掃描；VSD-Motion |
| W6 | 12/17–12/23 | SDI-Motion；全量實驗（多 seed） |
| W7 | 12/24–12/30 | 補實驗、Demo、報告初稿（CVPR 4 頁） |
| W8 | 12/31–01/06 | 報告定稿、期末投影片、Demo 彩排 |
| 緩衝 | 01/07– | 期末 Oral & Demo |

## 9. 風險與備案

| 風險 | 機率 | 備案 |
|---|---|---|
| SSM 反傳 UNet OOM | 中 | 降到 4–8 幀/256 解析度、checkpointing、SSM 改用 VAE 解碼後的 DINO 特徵（不穿 UNet，但偏離原論文需在報告說明） |
| Zeroscope 編輯品質不佳 | 中 | 換 AnimateDiff（SD1.5 + motion module，更省）或 ModelScope T2V |
| 論文 loss 權重未給、復現不出 | 中 | 以消融掃描 + 報告如實呈現差距；復現類專題本就接受「無法完全對齊」 |
| 時間不夠做延伸 | 中 | 延伸只做 VSD 或 SDI 其一，另一個寫成 future work |
| DAVIS/WebVid 片段取得 | 低 | DAVIS 公開；WebVid 用 Pexels 免費片段替代 |

## 10. 備選方向（若組內投票不選上面這個）

**B. [復現] Diffusion Self-Guidance（Epstein et al., NeurIPS 2023）**
Google 論文，Project page 只有 Colab demo、無官方 repo。用 SD1.4/2.1（已在本機快取）的 attention map 與 activation 當 guidance，做物件搬移、縮放、外觀替換。更省算力（單張 512 影像），Demo 直觀；延伸可接到影片。創意分略低於 A。

**C. [量變] Lab4 少步生成改良**
在 Lab4 的 AFHQ Rectified Flow / InstaFlow 上換 MeanFlow 或 Shortcut Models 的 self-consistency 目標，比較 FID–NFE 曲線。最安全、可量化，但離作業太近、創意分最低；且 Lab4 的 1-RF 一步 FID 已到 1.6，改善空間難展示。

## 11. 必讀清單

1. DreamMotion — arXiv 2403.12002（ECCV 2024）＋ supp。
2. Delta Denoising Score (DDS) — Hertz et al., ICCV 2023（有官方碼，V-DDS 的基礎）。
3. Collaborative Score Distillation (CSD-Edit) — Kim et al., NeurIPS 2023（最接近的 SDS 影片編輯前作，Related Work 必引）。
4. Adaptive Sliding Score Distillation — arXiv 2406.04888（同方向、也無公開碼，可當 Related Work）。
5. TokenFlow — Geyer et al., ICLR 2024（主要 baseline，有碼）。
6. Zeroscope v2 576w — HF `cerspense/zeroscope_v2_576w`。
7. Lab3 的 VSD（ProlificDreamer）與 SDI 論文，延伸用。
