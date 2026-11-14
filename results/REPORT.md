# 期末專題進度報告：復現 DreamMotion（ECCV 2024）並以 Score Distillation 變體延伸

更新：2026-11-14｜類別：**[復現]** 為主、**[量變]** 延伸｜程式碼：`Final/`（`results/NOTES.md` 有完整實驗紀錄）

## 1. 題目與類別
DreamMotion（Jeong et al., ECCV 2024）以 score distillation 做 zero-shot 文字影片編輯：把影片 latent 當可優化變數，用影片版 DDS 注入目標外觀，再以 decoder self-attention key 的空間與時間自相似性損失（S-SSM / T-SSM）保住結構與動作。論文**沒有公開程式碼**，我們在 Zeroscope v2 576w 上從零實作，屬於課程的 **[復現]** 類別。延伸部分把 DDS 換成 Lab3 學過的 VSD 與 SDI 式反演噪聲，比較哪種 distillation 更適合編輯，屬於 **[量變]**。

## 2. 設定
- Backbone：Zeroscope v2 576w（latent T2V）。資料：DAVIS 2017 共 14 支，每支 8 幀、320×576，每支一個外觀替換 prompt（dog→wolf、horse→zebra…）。
- 論文超參數：SGD lr 0.4、200 步、CFG 9、t～U(0.05, 0.95)、Grounding DINO 框 mask 作用於 DDS 梯度。
- 硬體：RTX 5080 16 GB。V-DDS 每支 90 秒 / 4.4 GB；含 SSM 反傳 3 到 5 分鐘 / 6.5 到 9.2 GB。
- 指標：CLIP-T（文字對齊）、CLIP-F（相鄰幀一致）、Frame-LPIPS、與原片 LPIPS（外觀保留）、Motion fidelity 與軌跡誤差（CoTracker3，依 DMT 定義）。
- Baseline：TokenFlow（ICLR 2024，官方碼）、DDIM inversion + word swap（同 Zeroscope）。

## 3. 主要結果（14 支 DAVIS）
| 方法 | CLIP-T ↑ | CLIP-F ↑ | Frame-LPIPS ↓ | 與原片 LPIPS ↓ | Motion fidelity ↑ | 軌跡誤差 px ↓ |
|---|---|---|---|---|---|---|
| 原片（未編輯） | 0.229 | 0.966 | 0.148 | 0 | 1 | 0 |
| DDIM inversion + word swap | 0.332 | 0.968 | 0.118 | 0.545 | 0.839 | 14.9 |
| TokenFlow | 0.339 | 0.967 | 0.133 | 0.373 | 0.979 | 3.98 |
| DreamMotion 無 SSM（V-DDS） | 0.299 | 0.961 | 0.147 | 0.178 | 0.985 | 2.60 |
| DreamMotion 完整（穩定化 SSM） | 0.299 | 0.961 | 0.148 | **0.169** | 0.982 | **2.22** |

- 我們的復現是唯一同時保留外觀與動作的方法：與原片 LPIPS 0.17（TokenFlow 0.37、DDIM swap 0.55），動作保真 0.98 以上。
- TokenFlow 與 DDIM swap 的 CLIP 分數較高，是因為整個畫面重新渲染（背景換掉、騎士與欄杆消失），論文主張的「結構與動作保留」在我們的指標上成立。
- 定性圖：`outputs/compare_src_ours_tokenflow.png`（左原片、中我們、右 TokenFlow）。

## 4. 有沒有達到預期？分項回答
| 項目 | 預期 | 結果 | 判定 |
|---|---|---|---|
| V-DDS 編輯 | 能在真實影片上做外觀替換並保留動作 | 14 支中 10 支乾淨成功，動作保真 0.985 | **達到** |
| S-SSM / T-SSM | 明顯改善結構保留與閃爍 | 原始形式在任何權重下不是無效就是崩成高頻雜訊；加三個穩定化條件後結構保留改善 5%，其他指標持平 | **部分達到**：方向一致，幅度遠小於論文 |
| 勝過 baseline | 保留動作優於 inversion 類方法 | motion fidelity 0.98 對 0.84，軌跡誤差 2 px 對 15 px | **達到** |
| 與論文數字比 | 不可直接比（論文 26 組、16 幀、A100） | 無法判定 | 不適用 |
| VSD 延伸 | 消除 DDS 的過飽和 | camel 案例：紫色暈光消失、CLIP-T 0.21→0.25、偏離 0.28→0.20；dog 案例略退步 | **局部達到**，全集跑完才能定論 |
| SDI 反演噪聲延伸 | 降低梯度變異、提升一致性 | 已實作，14 支評估進行中 | 待定 |

## 5. 復現過程中的發現（報告 Method 的素材）
1. **論文未定義的設計空間**：SSM 用哪些解析度的層、損失權重、梯度是否 mask、混合精度，論文都沒寫。我們掃了 3 輪共 25 組設定。
2. **fp16 梯度 underflow**：SSM 損失約 1e-3 到 1e-5，反傳穿過 fp16 UNet 後梯度歸零（T-SSM 梯度精確為 0）。需要 loss scaling；固定大 scale 在大權重下又溢位，最後用動態縮放。
3. **SSM 梯度的 adversarial 行為**：當 SSM 梯度量級達 DDS 的 0.3 倍以上，SGD lr 0.4 會把特徵匹配梯度推成高頻雜訊。只在低噪聲 t 計算、梯度限制在 mask 內、RMS 裁到 DDS 的 0.2 倍，三者並用才穩定。
4. **VSD 失效的機制**：LoRA 擬合當前 latent 後，VSD 梯度退化成沒有原影片校正的 SDS，回到過飽和；Delta-VSD 讓 LoRA 同時學原影片與目標，把編輯方向也抵消掉。降 lr 到 0.1 後 VSD 才在飽和案例上勝出。

## 6. 限制與後續
- 每支只有一個 prompt、單一 seed；需補風格類 prompt 與 3 個 seed。
- SSM 的增益小，報告中會如實呈現為「方向一致但未復現論文幅度」。
- 待完成：SDI 與 VSD（lr 0.1）的 14 支全集、CVPR 四頁報告、Demo。
