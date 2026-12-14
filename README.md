# DreamMotion 復現：以時空自相似 Score Distillation 做 Zero-Shot 影片編輯

> 期末專題類別：**[復現]**。原論文：DreamMotion（Jeong et al., ECCV 2024，沒有公開程式碼），我們在 Zeroscope v2 576w 上從零實作。
> 最後更新：2026-12-14。舊版 README（8 幀、14 段的報告草稿）已移到 [`archive/README_8frame_draft.md`](archive/README_8frame_draft.md)。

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

**所有實驗都已完成（2026-12-14）**：16 幀、26 組 DAVIS text–video pairs，所有方法用同一份資料
（[`data/davis_pairs16.yaml`](data/davis_pairs16.yaml)），指標也都用同一套腳本計算
（`scripts/paper_metrics.py`、`scripts/motion_metrics.py`、`scripts/motion_metrics_obj.py`）。

- 📄 **報告（4 頁 CVPR 格式）**：[`report/main.pdf`](report/main.pdf)，原始檔 `report/main.tex`（要用 XeLaTeX 編譯）
- 📊 **完整表格、設定、分析**：[`results/P16_RUN_NOTES.md`](results/P16_RUN_NOTES.md)
- 🎬 **結果影片**（153 MB）：[Release `p16-videos-20261214`](https://github.com/Enchi-Liang/cv_final_project/releases/tag/p16-videos-20261214)，
  解壓後先看 `compare/`，每段影片一支對比影片，包含原片和全部 11 個方法（含 IMP 和強編輯）。

## 📊 主要結果（16 幀、26 組 DAVIS）

V-DDS only、+S-SSM、Full 是 3 個 seed 的平均 ± 標準差，其他方法只跑 seed 0。

| 方法 | Text-Align ↑ | Frame-Con ↑ | Motion-Fidelity ↑ | Frame-LPIPS ↓ | 軌跡誤差 px ↓ |
|---|---|---|---|---|---|
| 原影片（參考） | 0.199 | 0.971 | 1 | 0 | – |
| V-DDS only | 0.256 ± 0.001 | 0.963 | 0.971 | 0.163 ± 0.004 | 2.47 ± 0.42 |
| V-DDS + S-SSM | 0.255 ± 0.000 | 0.963 | 0.972 | 0.158 ± 0.004 | 2.42 ± 0.39 |
| **Full（DreamMotion）** | 0.255 ± 0.001 | 0.963 | 0.971 | 0.158 ± 0.004 | 2.54 ± 0.37 |
| IMP（放寬版 SSM） | 0.255 | 0.962 | 0.972 | 0.148 | 2.36 |
| VSD（延伸） | 0.249 | 0.957 | 0.970 | 0.149 | 2.63 |
| SDI（延伸） | 0.227 | 0.959 | 0.956 | 0.285 | 5.90 |
| TokenFlow | 0.276 | 0.964 | 0.970 | 0.350 | 2.48 |
| DDIM swap | 0.269 | 0.971 | 0.772 | 0.552 | 37.3 |

- **Text-Align**：CLIP 分數的定義跟論文不同，絕對值不能直接比，只能比較我們各方法之間的高低。
- **Frame-LPIPS**：編輯結果和原影片之間的 LPIPS。
- **Motion-Fidelity**：DMT 官方公式（CoTracker3）。
- **軌跡誤差**：同一批追蹤點在原片和編輯結果之間的平均位移差。

## 🔑 重點

1. **有重現**：DreamMotion 比 TokenFlow 更能保留原片（LPIPS 0.158 vs 0.350），也遠勝 DDIM swap，而且動作保真度不輸。
   我們的 TokenFlow 是 0.350，論文是 0.343，代表 baseline 和指標定義都對得上。
2. **只部分重現**：SSM 的效果方向是對的，3 個 seed 平均後 26 段全部 LPIPS 下降（符號檢定 p ≈ 3e-8），但只降約 3%；
   動作指標沒有顯著改善（軌跡誤差 17/26 段下降，p = 0.17）。論文中 V-DDS → Full 的動作保真度是 0.843 → 0.926，
   我們的 V-DDS 單獨就已經 0.971。
3. **為什麼重現不出大的 SSM 效果（強編輯分析）**：拿掉 mask 後，V-DDS 的編輯強度跟論文相當（LPIPS 0.351，論文 0.325），
   但動作保真度仍是 0.966，沒有像論文那樣掉到 0.843。這時 SSM 的幫助變明顯：IMP 讓 LPIPS 降到 0.294、
   物體區域軌跡誤差從 10.8 降到 9.1 px（約 16%，22/26 段，p ≈ 5e-4），但動作保真度不變。
   結論：在我們的實作裡 V-DDS 本身不會破壞動作，所以 SSM 沒有東西可以「救」；它的作用比較像保留結構的正則項，編輯越強越有用。
4. **延伸實驗**：VSD（lr 0.1）最接近原片，也修掉了 DDS 的過飽和；SDI 每項指標都比 DDS 差。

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
