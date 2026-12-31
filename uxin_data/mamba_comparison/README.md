# YOLO 與 MambaPose 量化前後對照

固定 YOLO C6 / H5 / C7 / H6 後，只把 MambaPose 從四區 W8 換成 N5 / N6 / H5 / N7，**Pose AP 提高 0.1747 點，姿態權重檔縮小 33.58%**。兩組使用相同的 11,008 個人框。球與球棒由 YOLO 直接輸出，因此最後兩列的 Ball AP 和 Bat AP 相同。

| 量化設定 | Pose AP | Ball AP | Bat AP | Weight (MB) |
|---|---:|---:|---:|---:|
| FP32 | 70.9413 | 68.6037 | 79.9069 | 132.161 |
| All INT8 | 70.6259 | 68.4875 | 79.5119 | 31.138 |
| YOLO 混合位元 + MambaPose INT8 | 70.5661 | 68.1057 | 79.6340 | 25.474 |
| **YOLO 與 MambaPose 都採混合位元** | **70.7408** | **68.1057** | **79.6340** | **21.191** |

[PNG](comparison.png) · [SVG](comparison.svg) · [PDF](comparison.pdf) · [Excel 與相對 FP32 的差值](comparison.xlsx) · [完整精度 CSV](comparison.csv)

最後一列相較 FP32，Pose AP 低 0.2005 點、Ball AP 低 0.4980 點、Bat AP 低 0.2729 點，權重容量約減少 83.97%。所有差值按原始精度計算。這些是該驗證集的觀察值。

## 模型設定

- **All INT8** 採兩個模型的四區 W8 基準。INT8 指分區權重位元數，查表和累加等操作仍可使用較寬的整數。
- **YOLO 混合位元** 使用 [C6 PTQ](../yolo_qat/models/index.csv)，Backbone、Neck、Person Head、Ball & Bat Head 依序為 C6 / H5 / C7 / H6。
- **MambaPose 混合位元** 使用[已選定的 PTQ 設定](../mamba_readout/selected.json)，Backbone、SS2D、Transformer、Readout 依序為 N5 / N6 / H5 / N7。本表未加入 QAT 或額外的特徵量化實驗。

## 評分資料

**Pose AP** 使用 COCO val2017 的 5,000 張原圖。YOLO 在信心門檻 0.25 產生人框，MambaPose 預測 17 個關節，按 OKS 0.50–0.95 評分。四列的人框數依序為 10,880、10,663、11,008、11,008。FP32 沿用原串接實測。後續 YOLO 單獨複測時，有 1 個人框的分數跨過門檻，產生 10,881 框，這批框未用於本表的 FP32 姿態分數。

**Ball AP、Bat AP** 使用 BBAT search-val 的 600 張原圖，信心下限為 0.001，按框的 IoU 0.50–0.95 評分。所有評估都採 no-flip。資料來自 [YOLO 對照表](../yolo_coco/summary.csv) 和 [BBAT 複核表](../yolo_coco/sports_check.csv)。

## 權重大小

Weight 是兩模型合計的十進位 MB。FP32 以 YOLO 的 19,891,680 個參數和完整 MambaPose 的 13,148,541 個參數各乘 4 bytes 估算。量化後採兩份實際 QMS 檔案大小，包含檔案內的表格與中繼資料。下表另列解碼後的權重資料大小，方便區分位元配置與封裝造成的差異。兩者都不代表推論時占用的顯存。

| 量化設定 | YOLO (MB) | MambaPose (MB) | 合計 (MB) | 未封裝權重合計 (MB) |
|---|---:|---:|---:|---:|
| FP32 | 79.567 | 52.594 | 132.161 | 132.161 |
| All INT8 | 18.385 | 12.753 | 31.138 | 33.619 |
| YOLO 混合位元 + MambaPose INT8 | 12.721 | 12.753 | 25.474 | 27.923 |
| YOLO 與 MambaPose 都採混合位元 | 12.721 | 8.471 | 21.191 | 23.444 |

合計先以 bytes 相加再四捨五入。[逐檔大小](weights.csv) · [模型與評分來源](sources.csv)

## 重建

在保有原始評分與權重檔的專案根目錄執行 `python3 -B uxin_data/mamba_comparison/compare.py`。[程式](compare.py) 核對[原系統與雙 W8](../../03-Combined/data/AP.csv)、[固定 YOLO 的 W8 基準](../mamba_backbone/provenance.json)、[最終 PTQ 設定](../mamba_readout/results.csv) 及[串接紀錄](../mamba_qat/results.csv)，解碼 QMS 比對權重後，以 Matplotlib 重建圖表。這次整理使用已有的實測結果，未重新執行模型推論。
