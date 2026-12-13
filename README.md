# DreamMotion 復現：以時空自相似 Score Distillation 做 Zero-Shot 影片編輯

> 期末專題類別：**[復現]**。原論文：DreamMotion（Jeong et al., ECCV 2024，沒有公開程式碼），我們在 Zeroscope v2 576w 上從零實作。
> 最後更新：2026-12-13。舊版 README（8 幀、14 段的報告草稿）已移到 [`archive/README_8frame_draft.md`](archive/README_8frame_draft.md)。

![原影片 / 原論文 / 我們的結果：DAVIS blackswan](assets/compare_blackswan.gif)

**同一段 DAVIS 影片（blackswan）的比較**
- 上排：原論文的原片，以及 DreamMotion 論文的結果（目標「pink swan」）。
- 下排：我們的原片，以及我們的 Full 結果（目標「white swan」）。
- 我們把天鵝換掉了，水面、石岸和游泳的動作都留了下來。

閱讀時請注意：
- 論文這個例子用的是 **Show-1 cascaded** 模型，我們用的是 Zeroscope，目標文字也不一樣，所以這只是定性的參考，不是同條件的比較。
- 兩邊截取的時段和裁切範圍也不同。
- 靜態版：[`assets/compare_blackswan.png`](assets/compare_blackswan.png)，產生方式見 `scripts/make_paper_compare.py`。
- 論文的圖取自作者的[專案頁](https://hyeonho99.github.io/dreammotion/)；論文出處：Jeong et al., *DreamMotion*, ECCV 2024
  （[arXiv 2403.12002](https://arxiv.org/abs/2403.12002)，CC BY 4.0）。

## 📌 目前進度

**Proposal 要求的實驗（seed 0）已全部完成**：16 幀、26 組 DAVIS text–video pairs，7 個方法都用同一份資料
（[`data/davis_pairs16.yaml`](data/davis_pairs16.yaml)），四項指標也都用同一支腳本計算
（`scripts/paper_metrics.py`、`scripts/motion_metrics.py`）。

- 📊 **完整表格、設定、分析**：[`results/P16_RUN_NOTES.md`](results/P16_RUN_NOTES.md)
- 🎬 **結果影片**（105 MB）：[Release `p16-videos-20261213`](https://github.com/Enchi-Liang/cv_final_project/releases/tag/p16-videos-20261213)
  解壓後先看 `compare/`，每段影片一支對比影片，包含原片和 7 個方法。

## 📊 主要結果（16 幀、26 組 DAVIS、seed 0）

| 方法 | Text-Align ↑ | Frame-Con ↑ | Motion-Fidelity ↑ | Frame-LPIPS ↓ | 軌跡誤差 px ↓ |
|---|---|---|---|---|---|
| 原影片（參考） | 0.199 | 0.971 | 1 | 0 | – |
| V-DDS only | 0.256 | 0.963 | 0.971 | 0.159 | 2.26 |
| V-DDS + S-SSM | 0.255 | 0.963 | 0.972 | 0.154 | 2.20 |
| **Full（DreamMotion）** | 0.255 | 0.962 | 0.971 | 0.154 | 2.12 |
| VSD（延伸） | 0.249 | 0.957 | 0.970 | 0.149 | 2.63 |
| SDI（延伸） | 0.227 | 0.959 | 0.957 | 0.285 | 5.90 |
| TokenFlow | 0.276 | 0.964 | 0.970 | 0.350 | 2.48 |
| DDIM swap | 0.269 | 0.971 | 0.772 | 0.552 | 37.3 |

- **Text-Align**：CLIP 分數的定義跟論文不同，絕對值不能直接比，只能比較我們各方法之間的高低。
- **Frame-LPIPS**：編輯結果和原影片之間的 LPIPS。
- **Motion-Fidelity**：DMT 官方公式（CoTracker3）。
- **軌跡誤差**：同一批追蹤點在原片和編輯結果之間的平均位移差。

## 🔑 重點

1. **有重現**：DreamMotion 比 TokenFlow 更能保留原片（LPIPS 0.154 vs 0.350），也遠勝 DDIM swap，而且動作保真度不輸。
   我們的 TokenFlow 是 0.350，論文是 0.343，代表 baseline 和指標定義都對得上。
2. **只部分重現**：SSM 的效果方向是對的，26 段裡有 25 段的 LPIPS 下降（符號檢定 p ≈ 8e-7），但幅度很小。論文中
   V-DDS → Full 的動作保真度是 0.843 → 0.926，我們的 V-DDS 單獨就已經 0.971，出現天花板效應。可能的原因有三個：
   - 有 mask；
   - 編輯幅度小（LPIPS 0.15，論文約 0.30）；
   - 全畫面的指標被沒編輯到的背景主導（只算背景約 0.9998）。
3. **延伸實驗**：VSD 最接近原片，但邊緣有雜訊；SDI 明顯比 DDS 差。

## ⏳ 還在跑（預計 2026-12-14 中午前後完成）

- Full / V-DDS only / V-DDS + S-SSM 的 seed 1–2，完成後會給 mean ± std。
- **IMP**（額外分析）：放寬我們加的 SSM 穩定化限制，只跑 seed 0，看 SSM 的效果是不是被這些限制壓住了。
- **強編輯分析**（額外分析，不是論文設定）：拿掉 mask、加大編輯幅度，讓 V-DDS 自己破壞動作，再看 SSM 能不能救回來，
  搭配只算物體區域的動作指標（`scripts/motion_metrics_obj.py`），用來解釋第 2 點。

## ✅ 組內決定

- **資料只用 DAVIS（2026-12-14 組內確認）**：Proposal 原本寫 DAVIS + WebVid，最後決定 26 組全部使用 DAVIS，不補 WebVid；這點會在報告的 Protocol 和 Caveats 中註明。

## 方法概要

把要編輯的影片 latent 初始化成原影片的編碼，再用三個損失項優化：

| 項目 | 作用 | 實作 |
|---|---|---|
| V-DDS | 注入目標外觀：`[ε(z_tgt; y_tgt) − ε(z_src; y_src)] ⊙ mask` | `dreammotion/losses.py`，mask 是 Grounding DINO 的框 |
| S-SSM | 保留每一幀的空間結構（decoder self-attention key 的自相似矩陣） | `dreammotion/features.py`、`losses.py` |
| T-SSM | 保留跨幀的動作（跨幀自相似矩陣） | 同上 |

**我們加的穩定化**：照論文直接加 SSM，畫面會出現高頻雜訊。所以我們讓 SSM 只在 t < 0.5T 時計算、梯度限制在 mask 內，
並把梯度 RMS 裁到 DDS 的 0.2 倍。細節見 [`archive/README_8frame_draft.md`](archive/README_8frame_draft.md) 的 Method 一節
和 `results/NOTES.md`。

## Repo 結構

| 路徑 | 內容 |
|---|---|
| `dreammotion/` | 模型包裝、attention hook、V-DDS / SSM 損失、優化迴圈、VSD、指標 |
| `scripts/run_edit.py`、`run_davis.py` | 編輯單支影片、跑整批 DAVIS（dreammotion / ddim_swap / tokenflow） |
| `scripts/p16_job.sh`、`overnight.sh` | 16 幀實驗的排程，內建共用 GPU 的顯存限制和失敗重試 |
| `scripts/strong_queue.sh`、`strong_job.sh` | 強編輯分析的排程 |
| `scripts/paper_metrics.py`、`motion_metrics.py`、`motion_metrics_obj.py` | 論文四項指標、動作保真度、物體區域動作指標 |
| `scripts/make_share.py` | 把結果影片打包成 zip，附每段的對比影片 |
| `configs/paper16.yaml` | 16 幀設定（576×320、200 步、lr 0.4、CFG 9） |
| `results/` | 各方法的 CSV、[`P16_RUN_NOTES.md`](results/P16_RUN_NOTES.md)（16 幀）、`NOTES.md`（舊實驗紀錄） |
| `report/` | CVPR 格式的期末報告（目前內容還是 8 幀舊版） |
| `patches/` | TokenFlow 的本地修改（`data/TokenFlow` 不在 repo 裡） |
| `archive/` | 舊版 README |

## 怎麼跑

環境安裝的指令在 [`archive/README_8frame_draft.md`](archive/README_8frame_draft.md) 最後的附錄。16 幀實驗的指令：

```bash
scripts/overnight.sh       # 下載 DAVIS、抽 frame、做 mask → 佇列 1（proposal 實驗）→ 選 IMP → 佇列 2（多 seed）
scripts/strong_queue.sh    # +S-SSM seed 1–2 與強編輯分析（優先權比佇列 2 低）
scripts/p16_job.sh <job>   # 單獨跑一個工作，例如 p16_full_s0
```
