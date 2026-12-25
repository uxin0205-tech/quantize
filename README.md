# YOLO S16 與 MambaPose M04 整數量化

**第 06 組完整串接的原版 Pose AP 為 70.941。** 68 組整數配置中，最高為 **70.735**。若同時考慮影片、球類成績和檔案大小，建議先採用 **`balanced-w6467`**，兩份模型合計 **22.813 MB**，Pose AP **70.663**，比雙 W8 節省 **26.74%**。

[20 頁完整報告](results/study.pdf) · [46 張工作表](results/experiments.xlsx) · [圖表與證據包](results/quantization.zip) · [來源索引](results/sources.csv) · [各篇下載](results/README.md)

## 研究過程

| 篇章 | 研究問題 | 可直接查閱的資料 |
|---|---|---|
| [01　YOLO](results/01-YOLO/README.md) | 從自由分組、四區 PTQ 到融合區量化，哪些方法能兼顧人框、球與球棒？ | [17 組設定](results/01-YOLO/data.csv) · [10 種融合區方法](results/01-YOLO/fusion.csv) · [各任務排名](results/01-YOLO/targets.csv) |
| [02　MambaPose](results/02-MambaPose/README.md) | 如何分開處理 SS2D、Transformer 和讀出層？3 位元 QAT 恢復了哪些關節的精度？ | [42 組設定](results/02-MambaPose/data.csv) · [三種子訓練](results/02-MambaPose/seeds.csv) · [關節診斷](results/02-MambaPose/joints.csv) |
| [03　合併討論](results/03-System/README.md) | 換偵測器後還能保留量化收益嗎？相同容量下如何選型？ | [69 筆正式評分](results/03-System/data.csv) · [容量選型](results/03-System/budgets.csv) · [模型與雜湊](results/03-System/models.csv) |
| [04　創新驗證](results/04-Innovation/README.md) | 分布碼表、跨組修正、選格與座標各有多少貢獻？哪些結果仍有不確定性？ | [配對比較](results/04-Innovation/data.csv) · [四組對照](results/04-Innovation/controls.csv) · [同格座標計畫](results/04-Innovation/plan.csv) |

最初分別量測權重與輸入分布，依群組配置位元。後續固定每個模型最多四區，完成 YOLO 94 組、MambaPose 95 組開發配置，再比較分布碼表、敏感層與倍率訓練。第 06 組四輪依序新增 20、23、12、13 組整數串接評分。前 6 批共 358 筆工作，包含校準、封裝、驗證、重抽與沿用，不能視為獨立訓練次數。

## 串接結果怎麼讀

評分固定於 [system 6080a77 的版本與來源設定](final06/protocol.py)，使用 COCO val2017 的 5,000 張影像。先由 YOLO 以 0.25 門檻偵測人框，再由 MambaPose 逐人估姿，採 B1、Joint4、OKS 0.50 至 0.95。原版有 10,880 個人框，精簡版 YOLO 有 10,750 個。**這裡的 Pose AP 包含偵測框的影響**。早期 W8 的 71.927 AP 採 104,125 個固定外部框，另列於 MambaPose 篇。

| 選型 | 組合 ID | YOLO 位元 | M04 位元 | Pose AP | 與原版差 | 合計 MB |
|---|---|---|---|---:|---:|---:|
| 原版 | `reference` | — | — | 70.941 | 0.000 | — |
| 容量基準 | `w8-w8` | 8/8/8/8 | 8/8/8/8 | 70.626 | −0.315 | 31.138 |
| 整數最高 | `w8-w6467` | 8/8/8/8 | 6/4/6/7 | 70.735 | −0.206 | 27.361 |
| 影片平衡版 | `balanced-w6467` | 7/4/7/7 | 6/4/6/7 | 70.663 | −0.278 | 22.813 |
| 精簡版 | `compact-w6467` | 6/4/6/6 | 6/4/6/7 | 70.561 | −0.381 | 21.100 |
| 19 MB 內、球類已測 | `compact-mvector` | 6/4/6/6 | 4/4/4/8 | 70.319 | −0.622 | 18.723 |
| 3 位元訓練實例 | `compact-qa_x` | 6/4/6/6 | 3/3/3/8 | 69.362 | −1.580 | 17.099 |
| 最小實測 | `yfour-mchoice` | 4/4/4/4 | 4/4/4/8 | 69.153 | −1.788 | 16.140 |

YOLO 依序為骨幹、融合、人框、球與球棒。M04 依序為骨幹、SS2D、Transformer、讀出。表中位元描述權重。容量是兩個 QMS 檔案的實際位元組總和，1 MB 等於 1,000,000 bytes，不含執行時工作記憶體。整數推論保留必要的 INT16 狀態及查表。各組受檢核心的浮點指令數均為 0，訓練和離線評分另計。

![不同模型容量上限下，已實測的最高串接 Pose AP](results/03-System/budget-frontier.png)

60 組有同一 YOLO 的 BBAT 球與球棒 AP、MLB 球 F1。19 MB 內若只看姿態，`ygate-mvector` 為 70.320，與 `compact-mvector` 的未取整差距約 0.002 AP，前者還缺球類實測。影片僅有一段 294 幀，移動球另取 33 幀目視檢查，平衡版和精簡版都曾漏球。

## 創新候選與已知限制

- **分布碼表與跨組誤差修正**　在同樣 4 位元的 YOLO 融合區，T4 比等距 W4 高 2.779 串接 AP。T4 與 L4 僅差 0.037，配對區間含 0。人框及球 AP 由 L4 領先，球棒 AP 由 H4 領先，MLB 球 F1 由 F4 領先。現有結果尚不足以把增益完全歸因於單一機制。
- **低位元倍率訓練**　M04 固定 T3／M3／T3／W8，三個種子的向量訓練平均從 68.134 恢復到 69.174 AP，增益 1.040。額外加入候選座標距離加權後，平均差為 −0.049 AP，四項主對照的 98.75% 區間都包含 0。[逐種子增益](results/04-Innovation/gains.csv)
- **座標誤差診斷**　固定同一關節做輸出替換，向量訓練後只換 W8 座標比只換選格多改善 0.799 AP。這是診斷實驗。選格一致時手腕相對 W8 偏移最大，對人工標註的 PCK 降幅則以腳踝最大。
- **無損查表壓縮**　分段 INT16 基準搭配可精確還原的 INT8 差值，已登記的常駐表由 212,418 降至 145,355 bytes，減少 31.57%。QMS 大小未變，保留作獨立對照，未啟用為部署預設。

### 尚缺的實驗

截至 2026-12-25 13:27 台北時間，前一輪 42 項工作全部完成。[追加佇列的 86 項工作](results/04-Innovation/queue.csv) 仍在等候既有 GPU 排程結束。這批同格座標 QAT 共 8 種方法 × 3 個種子，**訓練 0／24，正式串接 0／24**。本版只收錄設計與先前模型的診斷，後續以相同人框、相同種子的向量基準判讀。

論文仍需補入獨立多人與棒球資料、ygate 球類成績、端到端延遲及峰值顯存。既有 LSQ4 只凍結權重擬合尺度 24 步，完整 LSQ 聯合訓練需要另做等預算對照。COCO val2017 已反覆參與選型，現有區間主要反映影像抽樣變異。學術首創性也需另做文獻比對。

## 查詢與核對

下載 [ZIP](results/quantization.zip) 後解壓縮，開啟 `index.html`，可依容量、球類評分完整度、關鍵字及排序查詢。圖表提供 PNG 與 SVG。工作簿保留歷史配置、逐輪訓練、配對統計、工作明細及來源。封存檔的 `evidence/` 內有 353 份資料，歷史紀錄的家目錄前綴已改成 `~/`。

取得完整 Git 專案後，可用 Python 3.11 以上在根目錄核對檔案、模型紀錄、分數與排程快照，僅使用標準函式庫。

```bash
python3 -B verify_results.py
```

公開版附上研究程式、評分證據和模型索引。原始影像、訓練快取、權重及重播張量保留在原工作區。要由逐圖結果重算 AP，需要原工作區與上游依賴，詳見[資料與重建步驟](results/README.md)。

| 程式入口 | 用途 |
|---|---|
| [PTQ](ptq.py) · [分區](region_layout.py) · [資料校準](adaptive/) | 早期自由位元、固定分區、權重和特徵實驗 |
| [模型方法](final06/method_plan.py) · [系統評分](final06/system_eval.py) · [配對統計](final06/system_stats.py) | 第 06 組量化、串接和統計 |
| [前輪訓練](final06/site_train.py) · [座標損失](final06/coordinate_loss.py) · [追加排程](final06/coordinate_queue.py) | 低位元 QAT 與下一輪實驗。原工作區可用 `python3 -B -m final06.coordinate_queue status` 查詢即時狀態 |
| [重算核對](final06/study_audit.py) · [報告產生器](final06/study.py) | 由原工作區重播 AP、重抽與產生四篇報告 |
