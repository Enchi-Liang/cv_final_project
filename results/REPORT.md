# 期末專題進度報告：復現 DreamMotion（ECCV 2024）並以 Score Distillation 變體延伸

更新：2026-11-14（含 SDI / VSD 全集結果）｜類別：**[復現]** 為主、**[量變]** 延伸｜程式碼：`Final/`（`results/NOTES.md` 有完整實驗紀錄）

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
| DreamMotion 完整（穩定化 SSM） | 0.299 | 0.961 | 0.148 | 0.169 | 0.982 | **2.22** |
| 延伸：VSD（lr 0.1，CFG 9） | 0.301 | 0.953 | 0.158 | **0.161** | 0.980 | 2.67 |
| 延伸：SDI 式反演噪聲 | 0.268 | 0.942 | 0.156 | 0.269 | 0.971 | 3.53 |

- 我們的復現是唯一同時保留外觀與動作的方法：與原片 LPIPS 0.17（TokenFlow 0.37、DDIM swap 0.55），動作保真 0.98 以上。
- TokenFlow 與 DDIM swap 的 CLIP 分數較高，是因為整個畫面重新渲染（背景換掉、騎士與欄杆消失），論文主張的「結構與動作保留」在我們的指標上成立。
- **VSD 延伸**：外觀保留是所有方法中最好的（與原片 LPIPS 0.161），文字對齊持平，幀間一致略降 0.008。逐支來看，它在 DDS 過飽和的片段勝出（camel、rhino、elephant、bear、blackswan、mallard：CLIP-T +0.01 到 +0.04、偏離 −0.03 到 −0.08），在 DDS 本來就乾淨的片段略輸（dog、goat、horsejump：CLIP-F −0.03 到 −0.04，輕微閃爍）。定位是 DDS 的互補而非取代。
- **SDI 延伸**：六項指標全面退步，在 camel、rhino、elephant 這類強編輯上崩成黑白色塊。原因是 DDS 依賴兩個分支共用「每步新抽的噪聲」做平均，改成每個 t 固定一組反演噪聲後失去平均，梯度偏差放大。列為負面結果。
- 定性圖：`outputs/compare_src_ours_tokenflow.png`（左原片、中我們、右 TokenFlow）；`outputs/compare_dds_vsd01_sdi.png`（原片、DDS、VSD、SDI）。

## 4. 有沒有達到預期？分項回答
| 項目 | 預期 | 結果 | 判定 |
|---|---|---|---|
| V-DDS 編輯 | 能在真實影片上做外觀替換並保留動作 | 14 支中 10 支乾淨成功，動作保真 0.985 | **達到** |
| S-SSM / T-SSM | 明顯改善結構保留與閃爍 | 原始形式在任何權重下不是無效就是崩成高頻雜訊；加三個穩定化條件後結構保留改善 5%，其他指標持平 | **部分達到**：方向一致，幅度遠小於論文 |
| 勝過 baseline | 保留動作優於 inversion 類方法 | motion fidelity 0.98 對 0.84，軌跡誤差 2 px 對 15 px | **達到** |
| 與論文數字比 | 不可直接比（論文 26 組、16 幀、A100） | 無法判定 | 不適用 |
| VSD 延伸 | 消除 DDS 的過飽和 | 14 支全集：外觀保留最佳（0.161 對 DDS 0.178）、CLIP-T 持平、CLIP-F −0.008；過飽和的 6 支明顯改善，乾淨的 3 支略退步 | **達到（有條件）**：解決了目標問題，代價是輕微閃爍 |
| SDI 反演噪聲延伸 | 降低梯度變異、提升一致性 | 14 支全集六項指標全退步，強編輯崩壞 | **未達到**：負面結果，機制已解釋 |

## 5. 復現過程中的發現（報告 Method 的素材）
1. **論文未定義的設計空間**：SSM 用哪些解析度的層、損失權重、梯度是否 mask、混合精度，論文都沒寫。我們掃了 3 輪共 25 組設定。
2. **fp16 梯度 underflow**：SSM 損失約 1e-3 到 1e-5，反傳穿過 fp16 UNet 後梯度歸零（T-SSM 梯度精確為 0）。需要 loss scaling；固定大 scale 在大權重下又溢位，最後用動態縮放。
3. **SSM 梯度的 adversarial 行為**：當 SSM 梯度量級達 DDS 的 0.3 倍以上，SGD lr 0.4 會把特徵匹配梯度推成高頻雜訊。只在低噪聲 t 計算、梯度限制在 mask 內、RMS 裁到 DDS 的 0.2 倍，三者並用才穩定。
4. **SDI 式噪聲為何失效**：DDS 的校正來自兩分支共用同一組隨機噪聲並在 200 步中對噪聲取平均；固定每個 t 的反演噪聲後，同一 t 反覆用同一組噪聲，平均效果消失，梯度的系統性偏差被放大到破壞畫面。
5. **VSD 失效與修復的機制**：LoRA 擬合當前 latent 後，VSD 梯度退化成沒有原影片校正的 SDS，回到過飽和；Delta-VSD 讓 LoRA 同時學原影片與目標，把編輯方向也抵消掉。降 lr 到 0.1 後 VSD 才在飽和案例上勝出，並成為全集外觀保留最好的設定。

## 6. 限制與後續
- 每支只有一個 prompt、單一 seed；需補風格類 prompt 與 3 個 seed。
- SSM 的增益小，報告中會如實呈現為「方向一致但未復現論文幅度」。
- kite-surf 的軌跡誤差（所有方法 16 到 23 px）是 CoTracker 在海面上追蹤失敗，不是編輯問題；它主導了該欄的標準差。
- 待完成：VSD 與 DDS 的混合（依片段或依 t 切換）、CVPR 四頁報告、Demo。
