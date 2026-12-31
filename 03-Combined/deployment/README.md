# 整數部署與 INT16 直接查表

本機入口為 `03-Combined/deployment/current/`，使用 INT16 直接查表。以下指令皆從此目錄開始。權重與 ROM 保留在本機，公開的程式和核對資料可見 [INT16 查表說明](../../uxin_data/int16/)。

| 位置 | 內容 |
|---|---|
| `06-s16/` | YOLO 的人框、球與球棒整數推論 |
| `06-m04/` | MambaPose 的關節定位整數推論 |
| `rom/` | 兩個 INT16 ROM、位址說明和 CPU 解碼器 |

為了單獨驗證查表變更，部署權重沿用 YOLO S16 的 `balanced`（7/4/7/7）與 MambaPose M04 的 `w6467`（6/4/6/7）。[球與球棒頭的 C、H 及 Z1FP 實驗](../../uxin_data/yolo_bbathead/z1fp/)使用相同的 YOLO ROM，候選權重與這兩個既有部署檔分開保存。

## 在 CPU 核對 ROM

```bash
python3 -B rom/rom_read.py
python3 -B rom/rom_read.py --lookup s16 logistic 150
python3 -B rom/rom_read.py --lookup s16 10.m.0.attn.normalizer.exp.endpoint_table 20
```

兩個小端序 ROM 合計 210,286 B，共 105,143 格。每格固定 2 B。YOLO 的 `logistic[150]` 在 300 B 處直接存 16,984。兩張指數端點表為了精確表示 32,768，使用相反符號儲存，讀取後先擴寬再取負。載入模型時按表核對，執行期間不讀取 INT8 差值。

兩個模型目錄都需要與 `rom/` 位在同一層。先前的差值版保留在 `.work/quantize/deploy/06-delta/`。[當時的說明](06-delta.md) 保留原始內容供核對，文中的 `current/` 指當時的差值版。公開指令 `python3 quantize.py lookup logistic 150` 和早期研究報告仍用於重現該次壓縮實驗。

## 逐模型測試

從 `06-s16` 或 `06-m04` 目錄執行，選用對應的 Python 環境。請先在專案中確認 GPU 使用權。驗證機器指令時需要可用的 CUDA 反組譯工具。

```bash
sha256sum --quiet --check SHA256SUMS
DISABLE_PTXAS_OPT=1 python -B stream_infer.py --verify --machine
DISABLE_PTXAS_OPT=1 python -B stream_infer.py --input input.npy --out prediction.npz --audit
```

最後一行需自行提供 RGB、UINT8、NCHW 的輸入，且輸出檔須尚未存在。命令列每次網路執行處理一個樣本。影像前處理與完整 COCO 評分沿用 system 版本 `6080a77`。

- S16 命令列影像為 3 × 384 × 672。使用 system 的 `rect640_rgb`。輸出 `detect` 與 `pose` 前四欄為 xyxy，單位 1/16 像素。信心值單位 1/32768。人框門檻 0.25。原始框仍要依 system 幾何映回影像，並經人物裁切。
- M04 每個人框為 3 × 256 × 192。Joint4 依 4、4、4、4、1 個關節分組。輸出 `xy` 為裁切圖的 1/128 像素，`score` 單位 1/32768，`selected` 為選格索引。使用裁切的中心和尺度還原原圖座標。

歷史差值版的完整串接比較使用專案模組 `research06.delta_eval`。本輪 INT16 直接查表逐一核對兩個模型，沒有重新評量整套系統的 Pose AP。上述命令只測試個別網路，未包含 COCO 影像、模型訓練資料與外部評分環境。
