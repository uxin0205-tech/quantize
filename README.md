# YOLO × MambaPose 整數量化

<!-- study27 files -->
[**5 頁結論與圖表**](03-Combined/summary.pdf) · [離線互動報告](index.html) · [33 組 QAT 對照表](03-Combined/data/QAT.csv) · [完整研究資料包](03-Combined/data/study.zip)
<!-- end study27 files -->

從 [**01　YOLO**](01-YOLO/) 找人，交給 [**02　MambaPose**](02-MambaPose/) 預測關節，最後看 [**03　兩者串接**](03-Combined/) 的精度、速度與容量。每一類先列結論，再放圖表、實驗步驟和程式入口。

**目前的部署基準為平衡版。** YOLO 採 7/4/7/7，MambaPose 採 6/4/6/7。兩份權重共 22.813 MB，比雙 W8 小 26.74%。串接 Pose AP 為 **70.663**，比原版 70.941 低 0.278。第一階段的整數版最高為 70.735。

[兩個模型的 4 位元方法對照圖](03-Combined/figures/methods.svg)把原有 W4、LSQ4、SD4、特徵加權與分布碼表排在一起。固定另一個模型後，在同一欄內比較。

**只剩 18 至 19 MB，先壓哪邊？** [容量分配圖](03-Combined/figures/allocation.svg)從同一套精簡版出發。將 YOLO 全改成 T4 得 69.690。保留精簡版 YOLO、將 MambaPose 前三區改成 B4 得 70.136，還少用 47,810 B。把第一階段 19 個對照一起納入後，差值區間仍含零。[如何解讀這個取捨](03-Combined/README.md#相近容量下先壓哪個模型)

**1227 校正資料更正。** 已修正 YOLO 校正時的人物多邊形讀取，逐筆核對去重後的 2,032 個人框，並完成[14 步補測](03-Combined/data/1227/calibration-jobs.csv)。原權重和重校正後的 Pose AP 分別為平衡版 70.663、70.550，精簡版 70.561、70.529。四個人框及姿態 AP 的[差值區間](01-YOLO/figures/recalibration.svg)都含零。歷史成績仍與當時的權重綁定。

**查表研究。** [指定版怎麼讀](03-Combined/figures/lookup.svg)可以直接試算，執行 `python3 quantize.py lookup logistic 150` 即可。指定版維持 145,443 B。用 [1、2、4 埠電路](03-Combined/figures/ports.svg)測量，等效 BRAM 節省 29.89%。另做 [77 組儲存對照](03-Combined/figures/sharing.svg)，容許翻轉時可縮到 45,382 B，再容許[算術右移](03-Combined/figures/shift.svg)可縮到 41,958 B。這些檔案逐值還原 105,143 格，尚未量測整機功耗。

| 想找什麼 | 先讀 | 直接看程式 |
|---|---|---|
| YOLO 融合區怎麼量化？人框、球與球棒各有何取捨？ | [量化方法與人框 QAT](01-YOLO/README.md) | [偵測與裁切](01-YOLO/code/) |
| SS2D 和 Transformer 要分開處理嗎？座標監督有幫助嗎？ | [分區量化與座標 QAT](02-MambaPose/README.md) | [狀態、訓練與選格](02-MambaPose/code/) |
| 整個系統該用哪一組？查表省多少？ | [串接評分與部署](03-Combined/README.md) | [串接、查表與評分](03-Combined/code/) |

<!-- study27 results -->
![68 組串接模型的姿態精度、權重大小與吞吐量](03-Combined/figures/comparison.png)

## 1227 後續研究進行中

YOLO 已完成 [15 次完整串接與 16 次球類測試](01-YOLO/README.md)。人物加權三次平均 **70.779**，只學權重 **70.723**，聯合訓練 **70.659**。人物加權的 71.244 是單次成績，三個種子之間變動較大，且 MLB 棒球 F1 比聯合訓練少 3.166 點。既有部署基準維持不變。

先固定 [215 個步驟](03-Combined/data/1227/jobs.csv)和[各項主要比較](03-Combined/data/1227/plan.json)，依序評估下列問題。前一階段的 PDF 與離線報告保留當時的版本。新增訓練、封裝與評分分開計步，215 步中有 42 次正式 QAT。

| 分類 | 研究問題 | 目前可讀的資料 |
|---|---|---|
| YOLO | 只調步階、只調權重、兩者一起學，或額外按人物位置加權，哪一種比較好？ | 4 項[主要比較](01-YOLO/figures/primary.svg)的區間都涵蓋零。5 種方法相對原 LSQ4 都回升約 3 點，[在寬鬆的定位門檻下改善較多](01-YOLO/figures/oks-bands.svg)。 |
| MambaPose | SS2D 和 Transformer 需要不同的更新幅度嗎？遮擋時，人體尺度監督有用嗎？ | [OCHuman 22 次評分](02-MambaPose/README.md)與[5,712 對同人關節](02-MambaPose/figures/paired-sides.svg)已完成。精簡版三次平均差 −0.007，95% 區間 [−0.057, +0.080]。5 種模式通過短測，[9 種同位元對照](02-MambaPose/code/08-grid-qat/)已啟動訓練階段。 |
| 兩者串接 | 同時換兩個模型的效果能相加嗎？差值查表需要多少 FPGA 資源？ | [模型交叉實驗](03-Combined/code/02-comparisons/combination.py)已規劃。[查表電路](03-Combined/code/03-lookup-tables/fpga/)已完成多埠、時序、壓縮與記憶體配置的對照。 |

本機執行 `python3 quantize.py status` 可讀目前處理到哪一步。GitHub 上的[進度紀錄](03-Combined/data/1227/status.json)反映上傳當時的狀態。
<!-- end study27 results -->

## 1227 第一階段結果

主佇列共 164 步，執行 116 步、沿用 48 步。另完成 20 步追加驗證。重算 [124 筆串接 Pose AP](03-Combined/data/AP.csv)，涵蓋原版、模型比較、訓練與控制組。以下差值均為 AP 點數。

| 研究問題 | 觀察 | 怎麼判讀 |
|---|---|---|
| YOLO 人框如何訓練？ | 9 組既有 QAT 中，裁切加權比等權高 0.050。另做 108 組分折訓練及 12 組全訓練資料擬合。 | 拿掉種子 1223，增益降至 −0.0004。新增的 15 組投影只評估人框。 |
| MambaPose 如何降低定位誤差？ | 8 種監督各訓練 3 次，人體尺度平均 69.249，向量基準 69.174。 | 8 個校正區間皆含零。人體尺度是待驗證的候選方法。 |
| 同時修改兩個模型有效嗎？ | 12 次交叉評分，兩項監督同時更換提高 0.060，交互作用 −0.045。 | 仍無法確認兩個方法會互相增強。 |
| INT16 基準加 INT8 差值省多少？ | 25 張表中 9 張適合壓縮。含標頭從 212,418 B 減到 145,443 B。 | 查表省 31.53%，10,639 個人框與 180,863 組關節輸出一致。原始權重大小不變，GPU 未加速。 |

測試方法和信賴區間見[論文方法](03-Combined/methods.md)及[創新與消融](03-Combined/innovation/)。後續研究沿用相同的 06 組模型與評分方式。

## 怎麼看完整報告

下載 [單檔報告 index.html](index.html) 後用瀏覽器開啟。可離線篩選模型、展開每次訓練、看論文方法與配對區間。在 GitHub 上直接閱讀三個分類的 README 也能看到圖表。

以 system `6080a77`、5,000 張 COCO val2017、人物門檻 0.25、B1、Joint4 為共同基準。早期固定外部人框得到的 71.927 使用不同輸入，不能與串接 AP 混排。

## 使用模型與查進度

- **本機部署**只看 `03-Combined/deployment/current/`。兩個模型、差值查表與讀取範例都在同一處。詳見[部署說明](03-Combined/deployment/README.md)。
- **1227 完成紀錄**見[主佇列](03-Combined/data/progress.csv)、[追加驗證](03-Combined/data/followup.csv)與[記錄時間](03-Combined/data/snapshot.json)。原始資料集、虛擬環境與訓練快取留在本機。
- **本機核對**可執行 `python3 quantize.py status` 與 `python3 quantize.py verify`，不需要 GPU。[程式入口與重建步驟](03-Combined/code/README.md)說明各目錄的使用方式。
