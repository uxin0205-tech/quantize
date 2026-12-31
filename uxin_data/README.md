# YOLO 與 MambaPose 四區量化實驗

## MambaPose

**[YOLO 與 MambaPose 量化前後對照](mamba_comparison/README.md)** 並列 FP32、All INT8、YOLO 混合位元搭配 MambaPose INT8，以及兩個模型都採混合位元的 Pose AP、Ball AP、Bat AP 與權重大小。[PNG](mamba_comparison/comparison.png) · [SVG](mamba_comparison/comparison.svg) · [Excel](mamba_comparison/comparison.xlsx) · [CSV](mamba_comparison/comparison.csv)

搭配 **YOLO C6 PTQ**，依序選用 [Backbone N5](mamba_backbone/README.md)、[SS2D N6](mamba_ss2d/README.md)、[Transformer H5](mamba_transformer/README.md) 和 [Readout N7](mamba_readout/README.md)。使用 COCO val2017 全部 5,000 張影像，Pose AP 為 **70.7408**，AP50 為 87.8177，AP75 為 78.7310。

[四區折線圖合輯](mamba_figures.zip) 收錄 Pose AP、AP50、AP75 共 12 張圖，每張都有 PNG 和 SVG。折線只比較 N、P、LSQ、H、W，各區的數值表和 CSV 保留完整實驗結果。

[四區設定](mamba_readout/selected.json) · [整數模型索引](mamba_readout/models/n5_n6_h5_n7/index.json) · [逐層比較](mamba_readout/README.md#分層比較)

**[MambaPose 與 YOLO 的 QAT 串接比較](mamba_qat/README.md)** 使用 7 份 C6 與 55 份 N5 / N6 / H5 / N7，共 385 個配對。按訓練方式平均，雙 PTQ 的 Pose AP 最高，單一配對最高為 71.0120。[離線篩選](mamba_qat/index.html) · [Python 圖](mamba_qat/figures.pdf) · [Excel](mamba_qat/tables.xlsx) · [單張推論](mamba_qat/models/README.md)

## Activation

**[YOLO 與 MambaPose 分開選 activation 位元](activation/widths/README.md)**。每個模型從 A8 到 A4 交叉比較，簡化版雙 A7 為 70.2863 AP，較同設定雙 A8 少 0.1806 點。支援每 8 個 A7 碼值打包成 7 bytes 時，估計可少寫 10.15% 的特徵資料。[互動矩陣](activation/widths/index.html) · [Python 圖](activation/widths/figures.pdf) · [PNG 和 SVG](activation/widths/figures.zip) · [數值 Excel](activation/widths/tables.xlsx)

**[固定兩份 PTQ 權重，測試 A8 至 A4](activation/README.md)**。YOLO 與 MambaPose 的量化矩陣輸入和層間特徵使用同位元時，A8 的 Pose AP 為 70.2876，A7 為 69.5957，A6 為 68.0959。另列出只調整其中一端、不同步階範圍、縮小通道分組和四處保留 A8 的結果。

[互動比較](activation/index.html) · [Python 圖](activation/figures.pdf) · [數值表](activation/tables.pdf) · [Excel](activation/tables.xlsx) · [逐層設定](activation/tables/activation_map.csv)

[SS2D 輸入、輸出與激活函數對照](activation/ss2d_act/README.md) 固定同一批人框，比較保留 INT32 的位置、局部 A8 及四區交互影響。[A7 配對差值圖](activation/ss2d_act/figures/a7.png) · [各位元比較](activation/ss2d_act/pose.csv)

## YOLO

**[YOLO 量化前後比較](yolo_coco/index.html)** 收錄 FP32 和 102 組量化模型。Person AP 使用 COCO val2017 的 5,000 張原圖。Ball AP 與 Bat AP 都使用 BBAT search-val 的 600 張棒球影像。三項 AP 都是 YOLO 的偵測框 AP，沒有水平翻轉。

[20 張圖 PDF](yolo_coco/figures.pdf) · [PNG 和 SVG 合輯](yolo_figures.zip) · [數值表 PDF](yolo_coco/tables.pdf) · [Excel 對照表](yolo_coco/comparison.xlsx) · [完整數據 CSV](yolo_coco/results.csv) · [分區權重差異](yolo_coco/weights_by_region.csv)

與 FP32 相比，C6 / H5 / C7 / H6 的人框 AP 降低 0.091 點，棒球 AP 降低 0.498 點，球棒 AP 降低 0.273 點。權重檔從 80.064 MB 縮小到 12.721 MB，卷積權重相對 L2 誤差為 2.715%。詳見 [評分方式與權重比較](yolo_coco/README.md)。

四區折線圖以英文標出偵測指標，括號列出固定的前段設定。例如 [Ball AP (fixed Backbone C6)](yolo_neck/figures/neck_ball_ap.png) 表示 Backbone 固定為 C6，橫軸是 Neck 的權重位元數。各方法以實線連接 7b 到 4b，3b 星號代表 Tri+。縱軸雙斜線只縮短沒有測量點的區間。FP32 和 W8 請看數值表。

| 順序 | 只改這一區 | 比較時固定的前段 | 本輪採用 |
|---|---|---|---|
| 1 | [Backbone](yolo_backbone/) | 無 | C6 |
| 2 | [Neck](yolo_neck/) | C6 | H5 |
| 3 | [Person Head](yolo_personhead/) | C6 / H5 | C7 |
| 4 | [Ball & Bat Head](yolo_bbathead/) | C6 / H5 / C7 | H6 作為比較基準 |

每階段先固定已選的區域，再比較下一區。上表的 C 是原先的 P。四區指權重配置，卷積激活使用動態分組 A8。人框、球和球棒均為 YOLO 的偵測 AP，與串接 MambaPose 後的 Pose AP 分開計算。

前 16 張圖涵蓋四區、[Z1FP 校正](yolo_bbathead/z1fp/) 和 [Neck QAT 偵測比較](yolo_qat/coco_ap.pdf)。後 4 張是 [QAT 補充實驗](yolo_qat/ap.pdf)。其中正式驗證與配對區間的棒球、球棒使用 BBAT formal-val 的 683 張影像，與四區使用的 BBAT 開發集分開。只有標為 Pose AP 的欄位串接 MambaPose。

YOLO 與 MambaPose 的 [INT16 查表](int16/) 合計 210,286 B。[早期 Z1FP 與查表工作簿](Z1FP_LUT.xlsx) 保留當時的其他權重配置及差值壓縮實驗。
