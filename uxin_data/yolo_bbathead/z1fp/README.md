# YOLO S16 Z1FP 量化實驗

比較同一組 C 或 H 在 Z1FP 校正前後的 AP。區間按 BBAT 的 232 個來源群組配對重抽 2,000 次。

[圖表 PDF](ap.pdf) · [數值表](tables.pdf) · [CSV](results.csv) · [完整對照表](../../yolo_coco/comparison.xlsx) · [全部實驗](../../yolo_coco/)

| 圖表 | PNG | SVG |
|---|---|---|
| Ball & Bat AP | [PNG](figures/original.png) | [SVG](figures/original.svg) |
| Person AP | [PNG](figures/person.png) | [SVG](figures/person.svg) |
| 95% intervals | [PNG](figures/intervals.png) | [SVG](figures/intervals.svg) |

[Z1FP 校正前後 AP 差及 95% 區間](../../yolo_coco/z1fp_intervals.csv)

[各方法的量化方式與權重誤差](../../yolo_coco/README.md#量化方法)

## 本次驗證

**人框用 COCO，棒球和球棒用 BBAT。** 所有模型只看原圖，關閉水平翻轉。下表採 YOLO S16 偵測框的 AP，IoU 0.50 到 0.95 每隔 0.05 計算一次再取平均，滿分 100。每張圖每類最多取 100 個框，沒有該類標註的影像也會計入誤檢。

| 指標 | 資料集 | 影像 | 標註 | 信心門檻 |
|---|---|---:|---:|---:|
| Person AP | COCO val2017 | 5,000 | 11,004 人框（含 crowd） | 0.25 |
| Ball AP | BBAT search-val | 600 | 362 顆棒球 | 0.001 |
| Bat AP | BBAT search-val | 600 | 489 支球棒 | 0.001 |

四區、Z1FP 和 QAT 的偵測比較共用以上設定。人框評量止於 YOLO，不含關節推論。棒球與球棒取偵測頭前 300 個候選，還原至原圖座標，再依類別做 IoU 0.5 的 NMS。BBAT search-val 是比較量化方法的開發集。QAT 另用 BBAT formal-val 的 683 張影像做正式驗證，兩批數據分開呈現。

完整的推論和繪圖程式在 [yolo_coco/code](../../yolo_coco/code/)。本目錄原有的校正、選型和開發集紀錄保留作為權重及 BBAT 原圖數值的核對依據。重繪本版圖表請使用新程式。
