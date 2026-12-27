# 第 06 組平衡版整數推論與差值查表

**只需使用本機的 `03-Combined/deployment/current/`。** 以下指令都以該目錄為起點。GitHub 公開版提供程式與核對結果，權重及 ROM 檔案留在本機。

| 位置 | 內容 |
|---|---|
| `06-s16/` | YOLO 人框、球與球棒的整數推論 |
| `06-m04/` | MambaPose 關節定位的整數推論 |
| `rom/` | 兩份差值表、位址說明與 CPU 解碼器 |

舊的 `release`、`release_regions`、`release_adaptive` 與 `release_final06` 依次保存早期基準、四區、進階校準、06 組原始封裝。已移到本機 `.work/quantize/`，供重現舊實驗使用。

YOLO S16 使用 `balanced`，四區權重依序是 7/4/7/7 位元。MambaPose M04 使用 `w6467`，四區依序是 6/4/6/7 位元。每個目錄只放一份權重。這兩個推論程式使用原專案的 YOLO 與 MambaPose 環境，依賴 CUDA、PyTorch 和 Triton。請在 GPU 空閒時逐一執行。

## 先在 CPU 驗證差值表

如果只下載了 GitHub 程式，在專案根目錄執行 `python3 quantize.py lookup logistic 150`。可將 150 改成 64 至 255 中任一個索引，直接查閱公開的 3 組資料。每格獨立讀取同組基準和自己的差值。[圖解](../figures/lookup.svg)使用相同的部署格式。

本機的完整部署資料可在 `current/` 下驗證全部索引。

```bash
python3 -B rom/rom_read.py
python3 -B rom/rom_read.py --lookup s16 logistic 150
```

解碼器只用 Python 標準庫，檢查兩個 ROM 檔、25 張表與還原後的 SHA-256。第二行展示實際的第 150 號索引。每 64 項一組，組號為 2。取出 17022，加上有號差值 −38，得到 16984。

兩個小端序 ROM 檔共 145,443 B，已計入候選表各 8 B 的標頭。標頭依序存 2 B 起點、2 B 項數、1 B 位移及 3 B 保留欄位。位移為零時直接保存原始 INT16。使用分塊時，先存所有 INT16 基準，再存各項有號 INT8 差值。讀取時先擴寬再相加。其他固定格式表直接逐位元組保存。表名與位址對照 `rom/layout.json` 供外部分析，不計入 ROM。GPU 推論從模型建立同樣的表，不依賴外部 ROM。QMS 檔案總長度沒有因此減少。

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

完整串接比較使用專案模組 `research06.delta_eval`。上述命令只測試個別網路，未包含 COCO 影像、模型訓練資料與外部評分環境。
