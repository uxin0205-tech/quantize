# MambaPose 整數模型與串接

[模型索引](index.csv) 列出 55 份 QMS 的名稱、更新區域、權重檔位置、容量和 SHA-256。每份模型的起點都是 **Backbone N5 / SS2D N6 / Transformer H5 / Readout N7**。本目錄預設載入 `ptq`。系統和其他研究目錄的預設模型維持原設定。

另有 [3 份依檢核損失選取輪次的補充模型](../early/README.md)，同樣能用下方的單圖入口載入。

## 一張圖同時跑 YOLO 和 MambaPose

在專案根目錄執行。輸入原始彩色影像，程式使用驗證時的縮放與補邊方式。請為輸出指定新檔名。

```bash
.work/mambapose/.venv/bin/python -B uxin_data/mamba_qat/code/run_pair.py \
  --input frame.jpg --detector c6ptq --pose ptq --output frame.json
```

`people` 包含每個人框和 COCO 順序的 17 個關節，`ball` 是球，`bat` 包含球棒與兩個端點。框用原圖的 `[x1, y1, x2, y2]`，關節與端點用 `[x, y, score]`。輸出保留每個人框對應的關節，尚未進行 COCO 評分的姿態 OKS NMS。若沒有通過門檻的人框，人物清單為空，姿態模型不會執行。

單張推論採用人框門檻 0.25。球與球棒沿用部署版的整數門檻 9012 / 32768 與 4916 / 32768。驗證 AP 採用各資料集原本的候選分數範圍，不能用這份單張輸出重算完整的球與球棒 AP。

本機若有完整的 COCO 驗證資料，可改用影像編號。這個模式會逐項核對偵測框、人物裁切和還原至原圖的關節座標與分數。輸出同時記錄兩份權重和輸入影像的 SHA-256。

```bash
.work/mambapose/.venv/bin/python -B uxin_data/mamba_qat/code/run_pair.py \
  --coco-id 231747 --detector c6d20s1221 --pose tj1222 --output checked.json
```

## 型號怎麼讀

| 更新區域 | Fixed Code | Weight Only | Joint |
|---|---|---|---|
| Backbone | bf | bw | bj |
| SS2D | sf | sw | sj |
| Transformer | tf | tw | tj |
| Readout | rf | rw | rj |
| 前三區 | bstf | bstw | bstj |
| 四區 | bstrf | bstrw | bstrj |

在代號後加上種子 `1221`、`1222` 或 `1223` 即為姿態模型名稱。例如 `tj1222` 是只更新 Transformer 整數碼與分組乘數的第二個種子。保留原始 PTQ 時直接用 `ptq`。

偵測器另見 [YOLO 索引](../../yolo_qat/models/index.csv)。`c6ptq` 是 PTQ，`c6q1221` 至 `c6q1223` 採用原學習率，`c6d20s1221` 至 `c6d20s1223` 採用 1/20 學習率。兩邊可以自由選種子。訓練方法的平均值沒有對應的單一模型，實際型號以[各配對成績](../results.csv)為準。

## 單獨執行 MambaPose

```bash
.work/mambapose/.venv/bin/python -B uxin_data/mamba_qat/models/runtime/stream_infer.py \
  --profile ptq --verify

.work/mambapose/.venv/bin/python -B uxin_data/mamba_qat/models/runtime/stream_infer.py \
  --profile ptq --input person.npy --out joints.npz --audit
```

單獨執行需先備妥形狀為 `(3, 256, 192)` 的 RGB uint8 人物裁切。輸出 `xy` 除以 128 可得裁切內座標，`score` 除以 32768 可得分數，`selected` 是選定的候選格。轉回原圖需保留人物框裁切時的中心與縮放參數。

`runtime/` 和同層的 `rom/` 是本機生成的部署包，搬移時請一起保留。合計 QMS 大小只加計一份 YOLO 與一份姿態權重。共用查表、執行程式、顯存和工作區快取分開計算。二進位檔未納入 Git，可依[重建說明](../code/README.md)產生。
