# YOLO × MambaPose 整數量化

從 [**01　YOLO**](01-YOLO/) 找人，交給 [**02　MambaPose**](02-MambaPose/) 預測關節，最後看 [**03　兩者串接**](03-Combined/) 的精度、速度與容量。每一類先列結論，再放圖表、實驗步驟和程式入口。

**建議使用平衡版。** YOLO 採 7/4/7/7，MambaPose 採 6/4/6/7。兩份權重共 22.813 MB，比雙 W8 小 26.74%。串接 Pose AP 為 **70.663**，比原版 70.941 低 0.278。若只追求最高 AP，整數版最高為 70.735。

| 想找什麼 | 先讀 | 直接看程式 |
|---|---|---|
| YOLO 融合區怎麼量化？人框、球與球棒各有何取捨？ | [量化方法與人框 QAT](01-YOLO/README.md) | [偵測與裁切](01-YOLO/code/) |
| SS2D 和 Transformer 要分開處理嗎？座標監督有幫助嗎？ | [分區量化與座標 QAT](02-MambaPose/README.md) | [狀態、訓練與選格](02-MambaPose/code/) |
| 整個系統該用哪一組？查表省多少？ | [68 組評分與部署](03-Combined/README.md) | [串接、查表與評分](03-Combined/code/) |

![68 組串接模型的姿態精度、權重大小與吞吐量](03-Combined/figures/comparison.png)

## 只看結果

下載 [單檔報告 index.html](index.html) 後用瀏覽器開啟。可離線篩選 68 組模型、展開每次訓練、看論文方法與配對區間。在 GitHub 上直接閱讀三個分類的 README 也能看到圖表。

以 system `6080a77`、5,000 張 COCO val2017、人物門檻 0.25、B1、Joint4 為共同基準。早期固定外部人框得到的 71.927 使用不同輸入，不能與串接 AP 混排。

## 使用模型與查進度

- **本機部署**只看 `03-Combined/deployment/current/`。兩個模型、差值查表與讀取範例都在同一處。詳見[部署說明](03-Combined/deployment/README.md)。
- **1226 版進度**見[逐項狀態](03-Combined/data/progress.csv)與[記錄時間](03-Combined/data/snapshot.json)。尚未完成的實驗不算成績。原本的資料集、模型、虛擬環境與訓練快取留在本機。
- **本機最新狀態**可執行 `python3 quantize.py status`，或開啟 `03-Combined/live.html`。本機報告會隨背景工作更新，GitHub 保留提交當下的版本。
- **論文寫作**可從[方法、分區、配對檢定與限制](03-Combined/methods.md)和[創新消融](03-Combined/innovation/)開始。
