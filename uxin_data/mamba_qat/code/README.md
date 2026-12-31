# 重建 MambaPose QAT

以下指令從專案根目錄執行。報表與模型放在 `uxin_data/mamba_qat/`，訓練和評分暫存放在 `.work/mamba_qat/`。各步驟使用同一份實驗設定。已完成的工作可沿用，重新產表時會檢查輸入與權重摘要。

## 從 CSV 更新圖表

圖表以 Python 和 Matplotlib 製作。HTML 內嵌所有圖和表，可離線開啟。Excel 使用專案既有的工作表工具和 YOLO 的學習率紀錄。

```bash
export MPLCONFIGDIR="$PWD/.work/mamba_qat/matplotlib"
python3 -B uxin_data/mamba_qat/code/figures.py
python3 -B uxin_data/mamba_qat/code/tables_qat.py
python3 -B uxin_data/mamba_qat/code/workbook_qat.py
python3 -B uxin_data/mamba_qat/code/page.py
```

## 重新執行實驗

需要這台研究機的 GPU、專案 Python 環境、`.work/quantize` 內的量化與評測程式、MambaPose W8 教師快取、原有 COCO 資料、[已選用的四區 PTQ](../../mamba_readout/selected.json)及 [7 份 C6 權重](../../yolo_qat/models/index.csv)。若原本的 YOLO 偵測與裁切快取不存在，先依 [YOLO QAT 步驟](../../yolo_qat/code/README.md)重建。所有命令都保留 Python 的斷言檢查。

```bash
PY=.work/mambapose/.venv/bin/python
CODE=uxin_data/mamba_qat/code
"$PY" -B -u "$CODE/train.py" probe
"$PY" -B -u "$CODE/experiment.py" ptq t s b r bst bstr
"$PY" -B -u "$CODE/pack_pose.py"
"$PY" -B -u "$CODE/verify_qms.py"
python3 -B "$CODE/collect_results.py"
OPENBLAS_NUM_THREADS=1 python3 -B "$CODE/sports_subset.py"
```

完成主要比較後，先跑下方的[補充檢查](#補充檢查選取輪次的影響)，再執行上方四個製圖、製表指令與下方的完整串接檢查。工作排程取得專案共用的 GPU 鎖，每個 GPU 階段結束就釋放。程式的進度記錄在 `.work/mamba_qat/logs/` 和分階段的 `status.json`。

### 檢查完整串接和報表

下列四次推論以同一張棒球原圖對照雙 PTQ 和最高分配對，另測兩側 QAT 的不同種子和沒有人框的影像。輸出與批次評估核對後，才會寫入新的 JSON。已有檔案時保留原始紀錄。

```bash
CHECK=.work/mamba_qat/single_check
if test ! -f "$CHECK/base.json"; then
  "$PY" -B "$CODE/run_pair.py" --coco-id 43816 --detector c6ptq --pose ptq --output "$CHECK/base.json"
fi
if test ! -f "$CHECK/best.json"; then
  "$PY" -B "$CODE/run_pair.py" --coco-id 43816 --detector c6q1222 --pose bw1222 --output "$CHECK/best.json"
fi
if test ! -f "$CHECK/qat.json"; then
  "$PY" -B "$CODE/run_pair.py" --coco-id 231747 --detector c6d20s1221 --pose tj1222 --output "$CHECK/qat.json"
fi
if test ! -f "$CHECK/empty.json"; then
  "$PY" -B "$CODE/run_pair.py" --coco-id 285 --detector c6ptq --pose ptq --output "$CHECK/empty.json"
fi
python3 -B "$CODE/verify_release.py"
```

`verify_release.py` 檢查完整的種子配對、表格平均、部署權重、單張影像與模型驗證紀錄，更新 [provenance.json](../provenance.json)。若改過報表，請在最後執行一次以同步檔案摘要。

- `ptq` 只評估原模型。其餘範圍由 `t`、`s`、`b`、`r`、`bst`、`bstr` 指定，各自從同一份 PTQ 開始。只補跑一個範圍可使用 `experiment.py s` 這類指令。
- `train.py` 執行短試跑、選學習率、正式訓練和匯出。每個正式模型從原始 PTQ 重新初始化。開始時會比較前向輸出和每個可訓練矩陣的梯度，結束時重讀匯出模型，確認整數預測可重現。
- `evaluate.py` 按 YOLO 型號核對權重、人框、RGB 與座標轉換，再為每個姿態模型執行推論。`measure.py` 在 CPU 上使用原專案的 COCO 評分方法和配對重抽樣。每一種 YOLO 的裁切在 55 個姿態模型間共用。
- `experiment.py` 依序為各範圍執行固定標註框驗證、QMS 編碼與 COCO 串接評分。若只要補做固定標註框或無損編碼，可單獨執行 `confirm.py` 或 `pack_pose.py encode`。`pack_pose.py` 不帶參數時建立共用推論包。`verify_qms.py` 檢查部署版範例、核心指令和實際裁切的單人輸出。
- `collect_results.py` 驗證權重與各門檻的 AP 後再產生表格。`sports_subset.py` 根據 COCO 影像的標註類別篩選場景，不改模型。
- 只需查看部分完成的結果時，可依次執行 `collect_results.py --preview t s` 和 `sports_subset.py --preview`，製圖製表也要加 `--preview`。預覽寫到 `.work/mamba_qat/preview/`，不會覆蓋正式報表。指定區域需已完整計分、固定框檢核及編碼。

## 三種 QAT 更新方式

| 方法 | 整數碼 | 分組乘數 |
|---|---|---|
| Fixed Code | 固定 | 訓練 |
| Weight Only | 訓練 | 固定 |
| Joint | 訓練 | 訓練 |

`mixed.py` 依每層原有的量化格式做前向運算，保留位元數、碼表、位移、分組和啟用值量化方式。N5、N6 和 N7 用原非等距碼表及相鄰碼距，H5 沿用原整數範圍。可學步階限制在原值的 0.75 至 1.25 倍之間。反向以直通估計器傳遞梯度。未選區域只傳遞梯度，匯出的權重與 PTQ 相同。

訓練目標是讓輸出接近同架構的 W8 教師，以 q、v 向量的正規化均方誤差為主。更新 Readout 時，另對候選格機率、直接回歸、偏移與信心值加入局部監督。後三項皆使用教師選定的格子，各項正規化誤差權重為 0.25。這能讓 Readout 後端的矩陣也收到梯度。跨範圍比較時以 Pose AP 為準，包含 Readout 的總損失額外涵蓋這四項。

| 種子 | 訓練裁切 | 檢核裁切 | 從原檢核集剔除 |
|---|---:|---:|---:|
| 1221 | 1,558 | 423 | 67 |
| 1222 | 1,557 | 429 | 62 |
| 1223 | 1,565 | 433 | 50 |

每個種子先取 2,048 個 COCO train2017 裁切，按影像分組。檢核集排除任一種子用於訓練的原圖及 PTQ 校正用圖。種子間可共用部分訓練影像。固定標註框的 586 張原圖與這批裁切、校正影像、正式驗證影像均無重疊。

每個區域與方法用種子 1221 試三組初始學習率。權重與步階依次是 0.0002 / 0.00005、0.001 / 0.00025、0.003 / 0.00075，固定項設為 0。依 48 次更新後的檢核損失挑選，再套用到三個正式種子。

正式訓練採 Adam、每批 32 個裁切、梯度範數上限 1，執行 8 輪、每輪 49 次更新。每輪初始學習率乘以 `1 - 0.85 * epoch / 8`，其中 `epoch` 由 0 起算。所有模型一律使用第 392 步的權重。COCO val2017 的 5,000 張影像只用於評估，本輪沒有用它們挑學習率或停止輪次。

## 補充檢查選取輪次的影響

前三區一起做 Joint 時，最後一輪的檢核損失有明顯波動。為了檢查選取輪次的影響，額外保留 3 份按檢核損失選取的模型，固定 YOLO C6 PTQ。正式組及補充組各自保存，報告未把補充組納入 18 組主要比較。

```bash
"$PY" -B -u "$CODE/checkpoint.py" train
"$PY" -B -u "$CODE/checkpoint.py" verify
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -B -u "$CODE/checkpoint.py" report
```

這一步在完成前三區正式組後執行。程式從原始檢核紀錄找出第 1 至 8 輪中損失最低的一輪，沿用相同的初始模型、資料、批次順序和 8 輪學習率排程。重跑時逐輪比對檢核損失、向量誤差和換格比例，完全相同才匯出。過程記錄見 `.work/mamba_qat/early/`，模型和結果見 [early](../early/)。全部結果就緒後再執行 `verify_release.py`。
