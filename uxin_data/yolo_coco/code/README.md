# YOLO 的 COCO 人框與 BBAT 棒球、球棒驗證

## 只重畫圖片

從專案根目錄執行下列指令。只需要 Python 3.10 以上、NumPy、Matplotlib 和 `uxin_data` 內的程式及 CSV。繪圖不會讀取模型或使用 GPU。

```bash
python3 -B uxin_data/yolo_coco/code/charts.py
```

這會更新四個區域、Z1FP、QAT 的 PNG 和 SVG，以及各區圖表 PDF、`figures.pdf` 和 `yolo_figures.zip`。要另存預覽，請在指令最後加上 `--output .work/yolo_coco/bbat/preview`。調整格式時，`charts.py` 的 `RANGES` 依序指定縱軸各段的上下限、主刻度與高度。只會壓縮沒有測量點的區間。

## 從已完成的模型重建

下列完整流程使用本機 `.work/quantize` 的整數推論、既有權重與兩個 Python 環境。原始預測及各組核對紀錄保存在 `.work/yolo_coco/`。

1. `study.py` 從四區實驗的原始證據、Z1FP 和 QAT 模型索引建立清單，驗證權重 SHA-256，還原 102 份單一人類輸出的整數模型。FP32 使用原始 `actshape_p5_s16.pt`，不使用 W8 代替。三元配置沿用 Tri+。
2. `inputs` 逐張讀取 `instances_val2017.json` 指向的 JPEG，檢查尺寸、影像 ID 與相機輸入幾何，依形狀快取 5,000 張 RGB 原圖。校正與訓練不會讀取本次分數。
3. `validate.py` 經專案 GPU 排程執行。一個批次內只有各區張量雜湊完全一致時才共用前段結果。每個模型以第一張原圖交叉核對單張推論。FP32 使用單張 FP32 推論，關閉 TF32。已完成的模型可由各自的驗證紀錄接續。
4. `score.py` 先確認全數 5,000 個 ID，再還原座標，保留 COCO 原始評量，出版表格只取類別 1 的人框分數。可在推論另行執行時加入 `--watch`，讓評分依序處理新完成的模型。
5. `crosscheck.py` 使用 xtcocotools 獨立重算未量化 AP。全 W8 及兩組 PTQ 對照，另與已保存的單張整數人框比對。`weight_diffs.py` 取出部署實際使用的分組倍率和位移，還原並比較對齊的卷積矩陣。
6. `bbat.py` 依照原專案的批次順序讀入 BBAT search-val 的 600 張棒球影像，核對影像及標註雜湊、順序、232 個來源群組、362 顆棒球與 489 支球棒。每批 8 張原圖，關閉翻轉。只有 Backbone、Neck 和球與球棒頭的張量指紋完全相同，才共用該分支的輸出。量化模型以單張整數推論核對第一張，再逐組比對相同權重的歷史 BBAT 原圖紀錄。原始輸出保存在 `.work/yolo_coco/bbat/outputs/`。
7. `sport_check.py` 將 FP32、W8、主配置、Neck 的 H7 和 Tri+、球與球棒頭的 W8 和 Tri+ 共 7 組預測交給 xtcocotools，獨立核對 BBAT 的 AP、AP50、AP75 與框數。人框與棒球分兩批處理。
8. `paired.py` 核對 Z1FP 原圖輸出、順序及 16 組配對抽樣檔。它們由 `yolo_bbathead/z1fp/code/paired_z.py` 產生，對 232 個來源群組配對重抽 2,000 次，種子為 1229。按原配置扣除校正前的分數。
9. `publish.py` 產生逐區 CSV、Matplotlib 圖表、離線網頁及試算表。前 16 張圖是偵測實驗。附錄的 QAT 正式驗證和配對區間使用 BBAT formal-val 的 683 張影像，開發圖使用 BBAT search-val 的 600 張影像，訓練圖顯示 NMSE。

```bash
.work/yolo/.venv/bin/python -B -u uxin_data/yolo_coco/code/study.py plan inputs models
.work/yolo/.venv/bin/python -B -u uxin_data/yolo_coco/code/weight_diffs.py
.work/yolo/.venv/bin/python -B -u uxin_data/yolo_coco/code/validate.py
.work/yolo/.venv/bin/python -B -u uxin_data/yolo_coco/code/score.py
.work/yolo/.venv/bin/python -B -u uxin_data/yolo_coco/code/crosscheck.py
.work/yolo/.venv/bin/python -B -u uxin_data/yolo_coco/code/bbat.py
.work/yolo/.venv/bin/python -B -u uxin_data/yolo_coco/code/sport_check.py
.work/yolo/.venv/bin/python -B -u uxin_data/yolo_coco/code/publish.py --install
```

需要一併重建圖、表和離線網頁時，已有完整推論與核對資料就能執行最後一行。省略 `--install` 時只在 `.work/yolo_coco/bbat/edition/` 建立預覽。正式檔案沿用各區原有路徑。這批評估建立時的 QAT 兩組 Backbone 清單保存在 `.work/yolo_qat/excluded/two-backbones/models`，主報告的 QAT 圖只顯示現在保留的 C6。改用 BBAT 前的完整報告備份在 `.work/yolo_coco/bbat/previous/`。

## 欄位

- `person_dataset` 和 `person_images` 只對應人框。`ball_bat_dataset` 和 `ball_bat_images` 只對應棒球與球棒。兩份預測的雜湊分開保留。

- `key` 是原始實驗識別碼。公開方法 C 使用原始 `vp` 權重庫。早期的 `c4` 等識別碼代表其他實驗。
- `delta_person_AP`、`delta_ball_AP` 和 `delta_bat_AP` 以該列 AP 減本次 FP32。`vs_control_*` 使用該列的 `control_key` 為對照，分別是本區 W8、同方法未加 Z1FP 或同 Backbone 的 PTQ。
- `file_bytes` 是檔案實際大小，`delta_file_bytes` 是本檔與 FP32 原始檔的位元組差值。`conv_bytes` 限定對齊的卷積矩陣，量化資料包含編碼與倍率，尚未做 QMS 壓縮。
- `weights_by_region.csv` 逐區列出相同位置的權重誤差。其 `grid_bytes` 與總表的 `conv_bytes` 同口徑。`zero_pct` 僅統計恰好等於零的數值。
