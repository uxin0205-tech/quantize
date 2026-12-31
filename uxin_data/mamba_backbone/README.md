# MambaPose Backbone 量化比較

**固定 YOLO C6 PTQ，只改 MambaPose Backbone。** MambaPose 的 SS2D、Transformer 和 Readout 都固定為 W8。下一階段以本輪的 N5 為起點，比較 [SS2D](../mamba_ss2d/README.md)。

[離線圖表](index.html) · [三張折線圖 PDF](backbone_ap.pdf) · [數值表 PDF](ap_table.pdf) · [數值表 PNG](ap_table.png) · [完整精度 CSV](results.csv)

## 結果

以 Pose AP 排名，**N6 最高，N5 只低 0.006 點**。若降至 4b，H4 在同位元的三項指標都最高。以本批影像測得的 MambaPose 全 W8 基準為 70.566 AP。

| 位元數 | 該組 Pose AP 最高的方法 | Pose AP | 相對全 W8 |
|---|---|---:|---:|
| 7b | H7 | 70.716 | +0.150 |
| 6b | N6 | 70.722 | +0.156 |
| 5b | N5 | 70.716 | +0.150 |
| 4b | H4 | 70.376 | −0.190 |

下一階段固定 **Backbone N5**，其 Pose AP 為 70.7159，AP50 為 87.8348，AP75 為 77.9053。與同為 5b 的 H5 相比，N5 的 Pose AP 高 0.0484 點，AP50 低 0.0124 點，AP75 高 0.0151 點。分差均以完整精度計算。這是同一驗證集上的排名，小幅領先未必能在其他影像上重現。

## 比較方式

折線圖只比較 N、P、LSQ、H、W。沿同一個位元數比較五個標記的高度，三張圖的 AP 都以 100 分為滿分。縱軸的雙斜線表示省略區間，各段刻度不同。獨立數值表和 CSV 另保留 B 的結果。

| 指標 | 評分方式 | 圖檔 |
|---|---|---|
| Pose AP | 關節相似度 OKS 從 0.50 到 0.95，每隔 0.05 取一次 AP 再平均 | [PNG](figures/pose_ap.png) · [SVG](figures/pose_ap.svg) |
| Pose AP50 | OKS 門檻 0.50，容許較大的關節位置誤差 | [PNG](figures/pose_ap50.png) · [SVG](figures/pose_ap50.svg) |
| Pose AP75 | OKS 門檻 0.75，對關節位置要求較嚴格 | [PNG](figures/pose_ap75.png) · [SVG](figures/pose_ap75.svg) |

## 固定的 YOLO 偵測結果

使用[已量化的 c6ptq 模型](../yolo_qat/models/runtime/models/c6ptq.qms)，四區依序為 C6 / H5 / C7 / H6。[模型索引](../yolo_qat/models/index.csv)將這份權重標為 PTQ。將權重檔的 SHA-256 與偵測紀錄核對，再以人框清單的 SHA-256 確認裁切來源。所有實驗共用 11,008 個人框、信心分數、192 × 256 RGB 裁切和座標轉換。

下表的 [偵測框 AP](detector.csv) 以 IoU 評分。人框使用 COCO val2017 的 5,000 張原圖，球與球棒使用 BBAT search-val 的 600 張原圖，皆未水平翻轉。只有人框送進 MambaPose，因此固定 YOLO 時，球與球棒的 AP 也固定。[四種串接設定](../mamba_comparison/README.md) 另列最終姿態 AP。先前以 COCO 評估三個類別的結果保留在[原始表](detector_coco.csv)。

| 偵測類別 | 信心下限 | AP | AP50 | AP75 |
|---|---:|---:|---:|---:|
| Person | 0.25 | 57.666 | 76.153 | 63.108 |
| Ball | 0.001 | 68.106 | 94.923 | 80.685 |
| Bat | 0.001 | 79.634 | 99.520 | 90.992 |

## 量化方法

橫軸表示 Backbone 的 17 個矩陣中每個權重的編碼位元數，共 7,490,160 個權重。各方法使用對應的步階和偏置校正，保留動態分組 A8、INT16 查表與 Joint4 讀出。沒有進行 QAT。

| 方法 | Backbone 的量化方式 |
|---|---|
| N | 學習非等距碼表，合併原圖與增強裁切的輸入統計，逐組調整整數碼與步階。 |
| P | 學習非等距碼表，只用未增強的裁切校正，允許不同組互相補償誤差。此處 P 沿用 MambaPose 的定義。 |
| LSQ | 固定權重，用輸入能量加權的重建誤差擬合等距步階 24 步，每組保留較佳的整數投影。 |
| H | 用等距碼值及原圖與增強裁切的輸入統計，先在組內調整，再做跨組誤差補償。 |
| W | 各組獨立決定等距步階，取最接近的整數碼。 |
| B | 以組內輸入通道的相關性擬合步階 24 步，再做跨組誤差補償。 |

額外加測 B，因為在[先前使用標註框的單區測試](../../02-MambaPose/data/region-tests.csv)中，B4 在其餘三區固定 W8 時排名第一。這次用 C6 PTQ 預測人框檢查實際串接的表現。

W、LSQ 使用 128 個訓練人物裁切的校正設定。N、P、H、B 的校正以 384 個訓練人物裁切為基礎。方法間差距也包含校正資料與目標函數的影響。

## 重建與核對

這輪沿用與偵測器無關的 24 組 MambaPose 校正權重。LSQ6、LSQ7、B6、B7 的補做權重存在本機，先前已用同一份程式重建 LSQ5、B5 並核對全部 17 個矩陣和 16 個偏置。更換偵測器後，用 C6 的人框重新做推論與評分。

每批運算 32 個人框。每組都用首、中、末三個人框核對逐人推論結果。另用 6/4/6/7 部署權重交叉核對全部 11,008 個人框，批次和逐人結果完全相同。每組的影像 ID 均符合完整 COCO val2017，從配對紀錄重算的三項 AP 與報表一致。四個掃描模組都沒有觀察到狀態飽和。

只重畫圖表時，在專案根目錄執行以下指令。保留同目錄的 CSV、來源紀錄和程式即可。

```bash
python3 -B uxin_data/mamba_backbone/code/plot.py
```

完整重建使用本機 `.work/quantize` 的量化程式、原始模型、COCO 資料集與 [YOLO 評估](../yolo_qat/code/pipeline.py)產生的 `c6ptq` 裁切及 `c6ptq-w6467` 逐人推論。權重與每個人框的關節預測位於 `.work/mamba_backbone/`。[核對紀錄](provenance.json)包含權重和資料摘要。

```bash
set -e
pose=.work/mambapose/.venv/bin/python
code=uxin_data/mamba_backbone/code
"$pose" -B -u "$code/fit.py"
"$pose" -B -u "$code/predict.py"
CUDA_VISIBLE_DEVICES="" "$pose" -B -u "$code/report.py"
python3 -B "$code/plot.py"
```
