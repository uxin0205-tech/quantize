# 重現 activation 評估

要用這次推薦的簡化版，請看[簡化版的重現指令](../widths/METHODS.md#重現方式)，單張推論使用 `--scope simple`。下文說明原先的各組對照和簡化版共用的輸入流程。

以下指令從 `quantize` 專案根目錄執行，沿用本機既有的兩個虛擬環境、整數推論引擎、COCO 快取、BBAT 與 MLB 標註。這些資料在 `.work/`，本目錄不另外複製資料集。要讀表或看圖可直接開啟 [離線報表](../index.html)。

## 檢查單一影像

```bash
.work/mambapose/.venv/bin/python -B uxin_data/activation/code/replay_image.py \
  --scope compact --bits 7 --coco-id 43816 --output /tmp/activation-a7-43816.json
```

使用 `--input /path/to/image.jpg` 可換成自己的影像。以 `--pose-bits 8` 可只讓 MambaPose 使用 A8。輸出檔必須使用新檔名。COCO 模式會核對人框、球和球棒的整數預測列、人物 RGB、關節選格、整數座標、分數及轉回原圖後的關節座標。單張範例回傳的是人物 NMS 前的結果，未附人工標註。

`--scope` 可選 `compact`（主表）、`grouped`、`protected`、`scaled`、`uniform` 或 `input`。含義見[實驗方法](../METHODS.md)。使用 `grouped` 搭配 `--max-group 8`、`4` 或 `2` 可重現縮小分組的對照。這三組只在同位元時保存了完整的 COCO 核對資料。單張範例使用場上偵測的信心門檻，完整 AP 曲線則從更低的候選分數開始計算。

## 重現完整評估

每個 GPU 階段都使用專案原有的 GPU 鎖和資源檢查。各批次寫入 `.work/activation/`，可續跑，不會重做已完成的預測。以下以循序執行表示，也可以在 GPU 階段建立狀態檔後，另開終端讓姿態評分加上 `--follow`，逐組處理已保存的預測。

```bash
A=uxin_data/activation/code
Y=.work/yolo/.venv/bin/python
M=.work/mambapose/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.work/activation/mpl"

for scope in input uniform
do
  "$Y" -B "$A/probe.py" "$scope"
  "$Y" -B "$A/sweep_det.py" "$scope"
  "$Y" -B "$A/baseball_eval.py" "$scope"
  CUDA_VISIBLE_DEVICES='' "$Y" -B "$A/detect_scores.py" "${scope}8" "${scope}7" "${scope}6" "${scope}5" "${scope}4"
  CUDA_VISIBLE_DEVICES='' "$M" -B "$A/person_crops.py" "${scope}8" "${scope}7" "${scope}6" "${scope}5" "${scope}4"
  "$M" -B "$A/sweep_pose.py" "$scope"
  CUDA_VISIBLE_DEVICES='' "$M" -B "$A/pose_scores.py" "$scope"
done

CUDA_VISIBLE_DEVICES='' "$Y" -B "$A/detection_ci.py"
CUDA_VISIBLE_DEVICES='' "$Y" -B "$A/sports_ci.py"
"$M" -B "$A/calibrate.py"
"$M" -B "$A/screen_groups.py"
"$M" -B "$A/screen_paths.py"
for scope in scaled protected
do
  "$M" -B "$A/sweep_extra.py" "$scope"
  CUDA_VISIBLE_DEVICES='' "$M" -B "$A/sweep_extra.py" "$scope" --score
done
"$M" -B "$A/sweep_groups.py"
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/sweep_groups.py" --score
"$M" -B "$A/channel_groups.py"
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/channel_groups.py" --score
"$M" -B "$A/range_control.py"
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/range_control.py" --score
"$M" -B "$A/compact_steps.py" --cross
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/compact_steps.py" --cross --score
```

`compact_steps.py` 的 `--cross` 會完整評估 25 個配對與 5 組固定原始人框。省略時只跑 5 組同位元。

`calibrate.py` 是逐處檢查的入口。它呼叫 `screen_pose.py` 的訓練集流程，同時檢查最後兩個 Transformer 區塊共用矩陣收到兩種位元的情形。`screen_groups.py` 與 `screen_paths.py` 分別使用另外兩批影像，不會讀取 COCO 驗證分數決定配置。

## 更新表格和圖

```bash
A=uxin_data/activation/code
export MPLCONFIGDIR="$PWD/.work/activation/mpl"
python3 -B "$A/report_data.py"
python3 -B "$A/activation_plots.py"
python3 -B "$A/activation_tables.py"
python3 -B "$A/activation_book.py"
python3 -B "$A/activation_page.py"
python3 -B "$A/verify_release.py" --write
```

使用 `verify_release.py` 而不加 `--write` 可核對現存檔案與 [provenance.json](../provenance.json)。評分表使用百分制，所有 CSV 均保留完整浮點值，圖與摘要表顯示的數字經過四捨五入。
