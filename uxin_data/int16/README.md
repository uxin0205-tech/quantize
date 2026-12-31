# YOLO 和 MambaPose 的 INT16 查表

本輪採用每格一個有號 INT16 的直接查表。每個索引固定讀取 2 B，無需找分組基準或讀取 INT8 差值。這項選擇只影響算子和索引的查表方式，卷積仍使用動態分組 A8。

[每張表的格數、起始位址與數值範圍](tables.csv) · [整數部署核對](verification.json) · [球與球棒頭實驗](../yolo_bbathead/z1fp/)

| 模型 | 實體表 | 項數 | 原始混合寬度 | 本輪全 INT16 | 先前基準加差值 |
|---|---:|---:|---:|---:|---:|
| YOLO S16 | 10 | 50,220 | 102,572 B | 100,440 B | 70,837 B |
| MambaPose M04 | 15 | 54,923 | 109,846 B | 109,846 B | 74,606 B |
| 合計 | 25 | 105,143 | 212,418 B | **210,286 B** | 145,443 B |

本輪比先前差值版多 64,843 B。表內只計 ROM 連續資料，不含外部位址說明、程式、模型 QMS 或 GPU 暫存空間。不能由這個數字直接推算整機 BRAM、延遲或功耗。舊測試的硬體數字對應當時的電路。

## 讀取方式

位址為表的起始位址加上索引的兩倍。以 YOLO 的 `logistic[150]` 為例，直接讀取位址 300 B 的 INT16 得到 16,984。

- 原來的 17 張 INT16 表直接存入。YOLO 其餘 8 張 Attention 表原本展開為 INT32。將每格收至 2 B，合計少 2,132 B。
- 第 10 和 22 層的 Attention 指數端點表各有 21 個正數，最大值 32,768。為避免正數超出有號 INT16 的上限，兩張表整張存負值。讀取單格後先擴寬到 INT32 再取負，例如 −32,768 會回到 32,768。此處仍需要恢復符號的運算。其餘 23 張表均直接取值。
- MambaPose 有 26 個使用位置共用 14 張表，另有一張掃描節點表。同一實體表只保留一份。

## 核對與重建

本機 `03-Combined/deployment/current/` 已切換到直接查表版。兩個模型合計 105,143 格均能逐值還原。另將 GPU 實際載入的表逐一對照 ROM，並與原模型的固定輸出比對。

| 模型 | 實際輸入比對一致 | 檢查的自訂 GPU 核心 | 其中含浮點指令 |
|---|---:|---:|---:|
| YOLO S16 | 12 / 12 | 110 | 0 |
| MambaPose M04 | 12 / 12 | 69 | 0 |

核對範圍為這兩套部署權重的自訂核心及實際輸入。這次沒有重跑完整串接的 Pose AP。

在專案根目錄執行下列指令。模型、原始 ROM 與 CUDA 環境僅在本機提供。原有 `06-delta` 封裝留作重現先前的實驗。

```bash
python3 -B uxin_data/int16/code/direct16.py --lookup s16 logistic 150
python3 -B uxin_data/int16/code/direct16.py --lookup s16 10.m.0.attn.normalizer.exp.endpoint_table 20
```

從原模型重建時按下列順序操作。先生成直接查表和部署程式，再於同一把 GPU 鎖下分別驗證，最後才切換本機 `current`。兩個確認程式都會核對已知輸出、表格寬度與實際載入的表格位元組。

```bash
.work/yolo/.venv/bin/python -B uxin_data/int16/code/package_int16.py build
.work/yolo/.venv/bin/python -B uxin_data/int16/code/package_int16.py s16
.work/mambapose/.venv/bin/python -B uxin_data/int16/code/package_int16.py m04
python3 -B uxin_data/int16/code/table_index.py
.work/yolo/.venv/bin/python -B uxin_data/int16/code/package_int16.py activate
```

部署核對保留原本的 YOLO `balanced`、MambaPose `w6467` 權重，讓差異只來自查表。這次 `C6 / H5 / C7` 的球與球棒頭候選另存於實驗區，仍由使用者選擇。先前的 [Excel](../Z1FP_LUT.xlsx) 保留舊配置與差值版數據。
