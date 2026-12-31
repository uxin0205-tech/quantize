# YOLO 四區量化模型

這裡有 1 份 PTQ 與 6 份 QAT，共用一套整數推論程式。每份模型都採用 C6 / H5 / C7 / H6，四區權重依序為 6、5、7、6 bit。只有 H5 的整數碼和對應乘數在訓練中更新。完整檔名、容量與 SHA-256 都在 [index.csv](index.csv)。

| 配置 | PTQ | QAT 原學習率 | QAT 學習率 × 1/20 |
|---|---|---|---|
| C6 / H5 / C7 / H6 | `c6ptq` | `c6q1221`、`c6q1222`、`c6q1223` | `c6d20s1221`、`c6d20s1222`、`c6d20s1223` |

每一欄末尾的數字是訓練種子。統計表的三次平均沒有對應的單一模型。原學習率與降低學習率的兩組實驗都直接從同一個 PTQ 起點開始。

## 使用模型

本機的 `runtime/models/` 存放 QMS 權重，`rom/` 存放直接查表的 INT16 資料。移動時請保留 `runtime/`、`rom/` 兩個相鄰的資料夾。這兩個目錄是本機二進位產物，可用 [封裝程式](../code/package_qat.py) 從已核驗的實驗輸出重建。本輪沒有更改系統預設使用的模型。

在專案根目錄執行以下指令可驗證單一模型，範例以 C6、1/20 學習率、種子 1221 示範。

```bash
.work/yolo/.venv/bin/python -B uxin_data/yolo_qat/models/runtime/stream_infer.py \
  --profile c6d20s1221 --verify
```

要測試自己的單張影像，可用已調整成高 384、寬 672 的 RGB 影像或 CHW 排列的 uint8 NPY，並指定尚未存在的輸出檔案。

```bash
.work/yolo/.venv/bin/python -B uxin_data/yolo_qat/models/runtime/stream_infer.py \
  --profile c6d20s1221 --input frame.npy --out predictions.npz --audit
```

輸出的 `detect` 是人框，`pose` 是球、球棒及球棒端點。人體 17 個關節由後續的 MambaPose 計算。這個單張測試入口固定影像形狀，正式 COCO 驗證使用 [pipeline.py](../code/pipeline.py) 保留系統的 28 種輸入形狀。
