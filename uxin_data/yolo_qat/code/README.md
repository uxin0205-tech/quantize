# 重建 YOLO QAT

本輪程式和可讀結果都在 `uxin_data/yolo_qat/`。載入模型時唯讀使用前三輪的 C6、H5、C7 與第四輪未加 Z1FP 的 H6。整數模型、訓練紀錄、圖表均可從上層目錄取得。大型特徵快取、每張影像的預測和 GPU 工作狀態集中在專案既有的 `.work/yolo_qat/`。

## 只重畫圖表

從專案根目錄執行。只需要此資料夾的 CSV、Python、NumPy、Matplotlib 和中文字型 Droid Sans Fallback。這兩個程式不會啟動 GPU。

```bash
python3 -B uxin_data/yolo_qat/code/charts.py
python3 -B uxin_data/yolo_qat/code/tables.py
```

## 本輪範圍

訓練、封裝、評量與製圖的執行清單都只含 C6。C6 權重和訓練步驟保留原始識別碼。先前完成的訓練已有不可變的紀錄，`config.py` 和 `rates.py` 會先核對其 SHA-256，再取出本輪所需的資料。單看 C6 仍會依同一個檢核誤差準則選出 1/20。若重新建立乾淨的實驗，只會產生 C6 的紀錄。

## 從原始實驗重建

需有實驗機上的 `.work/quantize`、`.work/yolo`、`.work/mambapose`、`.work/system`、第四區候選模型與原始資料集。腳本會核對模型、資料切分和輸出摘要。缺少來源時會停止。已有同一設定的完整結果會先核對再沿用。

舊版 COCO 運動物件的核對程式另讀 [封存的原始偵測結果](../audit/coco_detections.csv) 及其 `.work/yolo_coco/` 預測檔，生成方式見 [偵測評量](../../yolo_coco/code/README.md)。本輪只讀取 7 份 C6 預測。合併前核對權重雜湊、框數、人框 AP、AP50、AP75，再用 xtcocotools 對兩類物件逐一重算上述三個 AP。這份歷史對照僅供追溯。現在的球與球棒圖表都使用 BBAT。`coco_ap.pdf` 與 `coco_results.csv` 沿用既有路徑，請以 [四區評量程式](../../yolo_coco/code/README.md) 重建。

| 順序 | 程式 | 執行內容 |
|---|---|---|
| 1 | `config.py`、`capture.py` | 比較歷史 8 種方法，確認 C6 的起點與教師，檢查影像重疊，分別擷取特徵。 |
| 2 | `train.py` | 沿用過去的人物加權聯合更新，將訓練範圍對應至 H5。C6 以 3 個種子各訓練一次。 |
| 3 | `rates.py`、`evidence.py` | 以誤差檢核補測學習率，核對每個 epoch、權重碼和整數乘數。 |
| 4 | `assess.py`、`package_qat.py` | 封裝並重載模型，只評量原圖。共用相同的推論程式和 INT16 表。 |
| 5 | `sports.py`、`pipeline.py` | 評量 BBAT 和 MLB，再由各模型的人框產生 COCO 裁切與 MambaPose 分數。 |
| 6 | `resample_qat.py`、`person_check.py`、`collect_qat.py` | 從預測重算 AP，做配對抽樣，比較 384 張與 5,000 張的評分，核對來源後產生 CSV。 |

GPU 階段沿用原專案的 `gpu.lock`、8 GiB 配額及讓位機制。訓練只保留完整的單次結果。正式評量中斷時，可沿用已完成的輸入形狀和姿態分批結果。請避免同時執行多個實驗佇列。

C6 PTQ 完成 5,000 張偵測後，可以另外用 CPU 執行 `CUDA_VISIBLE_DEVICES="" .work/yolo/.venv/bin/python -B uxin_data/yolo_qat/code/pipeline.py certify 6`。它以專案的 `verified_sass` 重新反組譯該模型實際執行的核心，核對每一筆指令紀錄。後續偵測只在編譯產物雜湊及檢查工具一致時才沿用紀錄。每個模型的影像推論都獨立執行。

```bash
set -e
study=uxin_data/yolo_qat/code
yolo=.work/yolo/.venv/bin/python
pose=.work/mambapose/.venv/bin/python
"$yolo" -B -u "$study/config.py"
"$yolo" -B -u "$study/capture.py" audit
for file in capture train rates evidence assess package_qat sports pipeline
do
    "$yolo" -B -u "$study/$file.py"
done
CUDA_VISIBLE_DEVICES="" "$yolo" -B -u "$study/resample_qat.py" bbat
CUDA_VISIBLE_DEVICES="" "$pose" -B -u "$study/resample_qat.py" coco
CUDA_VISIBLE_DEVICES="" "$pose" -B -u "$study/resample_qat.py" coco_sports
CUDA_VISIBLE_DEVICES="" "$pose" -B -u "$study/resample_qat.py" subsets
CUDA_VISIBLE_DEVICES="" "$yolo" -B -u "$study/person_check.py"
"$yolo" -B -u "$study/collect_qat.py"
python3 -B "$study/charts.py"
python3 -B "$study/tables.py"
```
