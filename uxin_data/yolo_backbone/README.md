# YOLO S16 Backbone 量化實驗

只改 Backbone，其餘三區固定 W8。

[圖表 PDF](backbone_ap.pdf) · [數值表](ap_table.pdf) · [CSV](results.csv) · [完整對照表](../yolo_coco/comparison.xlsx) · [全部實驗](../yolo_coco/)

[在瀏覽器檢視 Backbone 圖表](index.html) · [數值表 PNG](ap_table.png) · [數值表 SVG](ap_table.svg)

| 圖表 | PNG | SVG |
|---|---|---|
| Person AP | [PNG](figures/person_ap.png) | [SVG](figures/person_ap.svg) |
| Ball AP | [PNG](figures/ball_ap.png) | [SVG](figures/ball_ap.svg) |
| Bat AP | [PNG](figures/bat_ap.png) | [SVG](figures/bat_ap.svg) |

相同位元數的點垂直對齊。縱軸雙斜線只縮短沒有測量點的區間，請按各段刻度讀取 AP。數值表另列 FP32 與 W8。

## 本區 W8 與原先選定的設定

配置依序為 Backbone、Neck、Person Head、Ball & Bat Head。**FP32 是未量化原始模型，W8 已經量化。** 括號是各列減去本次 FP32 的 AP 點數，使用完整精度相減。各區 CSV 的 `vs_control_*` 另外比較相同前段設定下，本區從 W8 換成該方法的影響。

| 權重配置 | Person AP | Ball AP | Bat AP | 檔案 MB | 縮小 | 權重相對 L2 |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 57.757 | 68.604 | 79.907 | 80.064 | 0.00% | 0.000% |
| W8 / W8 / W8 / W8 | 57.317 (-0.440) | 68.487 (-0.116) | 79.512 (-0.395) | 18.385 | 77.04% | 0.568% |
| C6 / W8 / W8 / W8 | 57.261 (-0.496) | 68.192 (-0.412) | 80.128 (+0.221) | 16.222 | 79.74% | 2.372% |

[各方法的量化方式與權重誤差](../yolo_coco/README.md#量化方法)

## 本次驗證

**人框用 COCO，棒球和球棒用 BBAT。** 所有模型只看原圖，關閉水平翻轉。下表採 YOLO S16 偵測框的 AP，IoU 0.50 到 0.95 每隔 0.05 計算一次再取平均，滿分 100。每張圖每類最多取 100 個框，沒有該類標註的影像也會計入誤檢。

| 指標 | 資料集 | 影像 | 標註 | 信心門檻 |
|---|---|---:|---:|---:|
| Person AP | COCO val2017 | 5,000 | 11,004 人框（含 crowd） | 0.25 |
| Ball AP | BBAT search-val | 600 | 362 顆棒球 | 0.001 |
| Bat AP | BBAT search-val | 600 | 489 支球棒 | 0.001 |

四區、Z1FP 和 QAT 的偵測比較共用以上設定。人框評量止於 YOLO，不含關節推論。棒球與球棒取偵測頭前 300 個候選，還原至原圖座標，再依類別做 IoU 0.5 的 NMS。BBAT search-val 是比較量化方法的開發集。QAT 另用 BBAT formal-val 的 683 張影像做正式驗證，兩批數據分開呈現。

完整的推論和繪圖程式在 [yolo_coco/code](../yolo_coco/code/)。本目錄原有的校正、選型和開發集紀錄保留作為權重及 BBAT 原圖數值的核對依據。重繪本版圖表請使用新程式。
