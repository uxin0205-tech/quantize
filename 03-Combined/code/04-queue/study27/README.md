# 1227 後續實驗與重現順序

[回到程式目錄](../../README.md) · [研究設計與來源摘要](../../../data/1227/plan.json) · [每一步的狀態](../../../data/1227/jobs.csv)

`catalog.py` 列出每個步驟及預期輸出，只讀取進度和驗證結果。各階段由前景程序依序執行，每次處理一個工作。研究清單共有 215 步，涵蓋 15 次 YOLO 和 27 次 MambaPose 正式訓練。其餘步驟包括短測、挑學習率、封裝、偵測、裁切及評分。CPU 的重抽統計和 FPGA 電路驗證另計。

| 工作 | 步數 | 驗證重點 |
|---|---:|---|
| YOLO | 30 | 5 個方法 × 3 個種子，每組訓練及封裝 |
| COCO 串接 | 45 | 15 組各自重新偵測、裁切及估計姿態 |
| 球與球棒 | 16 | 先重現 LSQ4，再驗證 15 組融合區權重 |
| OCHuman | 28 | 3 組偵測及裁切，22 組姿態，包括標註框診斷 |
| MambaPose 短測 | 1 | 5 個模式的整數輸出、梯度及記憶體 |
| MambaPose | 55 | 1 次學習率比較，9 個方法 × 3 個種子，各自訓練及封裝 |
| 固定人框 | 27 | 相同精簡版 YOLO 輸入，各重跑一次完整 COCO 驗證 |
| 兩者串接 | 13 | 2 組交叉實驗，共 20 個不同配對，7 個有既有分數 |

## 執行前

只查進度可在專案根目錄執行 `python3 quantize.py status`。執行下列實驗另外需要前一階段的 06 組權重庫、訓練樣本快取、COCO、BBAT、MLB、指定 OCHuman 鏡像、system 工作樹及兩個虛擬環境。資料集及模型保留在本機，公開版提供程式、對照表、設定、資料摘要及結果，不含資料集或權重。新工作區可先依[建立工作區](../../README.md)執行 `python3 quantize.py prepare`。

以下指令都在 `.work/quantize/` 內依序執行。先核對 `nvidia-smi`，使用本機單張 GPU 的設定。`control.py` 僅於 2 次間隔 10 秒的查詢均通過時啟動 GPU 工作。每次執行設定 8,192 MiB 的 PyTorch 配置器上限，另有 CUDA 及驅動程式開銷。執行中每隔 20 秒檢查，若發現其他計算工作或可用顯存低於 16 GiB，會停止自己的子程序。這是共用主機的保護措施，仍可能有短暫競爭。

## 1　YOLO 與資料核對

```bash
python3 -B -m study27.plan
python3 -B -m study27.control yolo neck capture
python3 -B -m study27.control yolo neck tune
python3 -B -m study27.batch train
CUDA_VISIBLE_DEVICES="" ../yolo/.venv/bin/python -B -m study27.inspect_fit
CUDA_VISIBLE_DEVICES="" ../yolo/.venv/bin/python -B -m study27.transitions yolo
python3 -B -m study27.transition_plot yolo
CUDA_VISIBLE_DEVICES="" ../yolo/.venv/bin/python -B -c 'from study27.baseball import audit; audit()'
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m study27.holdout
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m study27.external crop gt
python3 -B -m study27.catalog --register
python3 -B -m study27.batch score
../yolo/.venv/bin/python -B -m study27.baseball
```

清單雜湊鎖定各項比較。若已有同名工作，先看每步是否完成及輸入是否改動。重跑同一階段會核對已完成步驟並保留通過驗證的輸出。輸入或程式版本不相符會停止，避免拿不同版本的成績拼在一起。

**YOLO 指令核對的重現方式。** 全新執行時沒有既有指令索引，偵測器會逐份反組譯。全部偵測結束後再建立參考索引、做正反例檢查，並以 `--all-direct` 核對沒有沿用反組譯結果的日誌。原實驗在前三個偵測器直接驗證後，才開始沿用已核對的指令。重讀原實驗的紀錄請省略 `--all-direct`。

索引只接受完全相同的二進位內容、函式、檢查器及工具版本。每次推論仍重跑所有影像，檢查 TTIR 和 PTX，核對各個核心的整數矩陣指令，遇到新的二進位內容會直接反組譯。這項改動只縮短 CPU 核對流程。實驗時間包含資料讀取、推論和稽核，不能當成模型延遲。

### YOLO 校正補測

這組 [14 個步驟](../../../data/1227/calibration.json)從原本的 215 步分開記錄。保留原始 v1 清單和參數庫，所有補測另存。先讀[補測設計與標註影響範圍](../../../../01-YOLO/code/06-calibration/)。只在第一節的完整 COCO 串接結束後啟動補測 GPU 佇列。

```bash
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m study27.labels
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m study27.attention
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m study27.calibrate --register
python3 -B -m study27.calibrate
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m study27.cal_results
```

## 2　外部驗證、MambaPose 與串接

下列指令列出各階段入口。若使用後面的單次佇列，請在 `pose_queue train` 後先做 MambaPose 權重核對，將固定人框評分、交叉評分與收尾一併交給 `study27.finish score`。這兩條路徑使用相同的評分程式，只需執行其中一條。

```bash
python3 -B -m study27.outer
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m study27.check_pose_grid
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m study27.inspect_pose --initial
python3 -B -m study27.control mambapose pose_fit probe
python3 -B -m study27.pose_queue train
python3 -B -m study27.pose_queue score
python3 -B -m study27.combination
python3 -B -m study27.catalog --final
```

## 3　統計及圖表

使用原本的 COCO 和 OKS 評分，按影像進行 10,000 次配對重抽。每次都重新計算 AP，再取三個固定種子的差值平均。每一個種子沿用相同抽樣。若只想檢查進行中的評分，可在 `study27.estimate yolo` 或 `study27.estimate mamba` 加入 `--partial`，此時不輸出完整差值結論。

```bash
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
../yolo/.venv/bin/python -B -m final06.verified_sass
../yolo/.venv/bin/python -B -m study27.instruction_check --test
../yolo/.venv/bin/python -B -m study27.instruction_check --all-direct
../yolo/.venv/bin/python -B -m study27.kernel_set
../mambapose/.venv/bin/python -B -m study27.integer_files
../mambapose/.venv/bin/python -B -m study27.estimate yolo
../mambapose/.venv/bin/python -B -m study27.person_results
../mambapose/.venv/bin/python -B -m study27.person_results --baseball
../mambapose/.venv/bin/python -B -m study27.coverage yolo
../mambapose/.venv/bin/python -B -m study27.thresholds yolo
../mambapose/.venv/bin/python -B -m study27.bands yolo
../mambapose/.venv/bin/python -B -m study27.external_results
../mambapose/.venv/bin/python -B -m study27.paired_sides
../mambapose/.venv/bin/python -B -m study27.inspect_pose
../mambapose/.venv/bin/python -B -m study27.estimate mamba
../mambapose/.venv/bin/python -B -m study27.coverage mamba
../mambapose/.venv/bin/python -B -m study27.thresholds mamba
../mambapose/.venv/bin/python -B -m study27.bands mamba
../mambapose/.venv/bin/python -B -m study27.starts
../mambapose/.venv/bin/python -B -m study27.paired_results
../mambapose/.venv/bin/python -B -m study27.rom_binding reference
../mambapose/.venv/bin/python -B -m study27.rom_binding yolo
../mambapose/.venv/bin/python -B -m study27.rom_binding mamba
../mambapose/.venv/bin/python -B -m study27.transitions mamba
python3 -B -m study27.transition_plot mamba
../mambapose/.venv/bin/python -B -m study27.share --final
../mambapose/.venv/bin/python -B -m study27.replay
../mambapose/.venv/bin/python -B -m study27.materials
../mambapose/.venv/bin/python -B -m study27.comparison
../mambapose/.venv/bin/python -B -m study27.bands full
python3 -B -m study27.statistics_report
python3 -B -m study27.charts
python3 -B -m study27.workbook
python3 -B -m study27.archive
python3 -B -m study27.book
python3 -B -m study27.web
python3 -B -m study27.summary
python3 -B -m study27.bundle
```

核對指令需要當時的 Triton 快取。程式會逐一重讀不同的 `.cubin`，比對當時的 SASS 摘要與指令統計。這涵蓋有留下紀錄的自訂 Triton 核心。未涵蓋無法展開的供應商函式、訓練、影像處理及評分。模型檔的位元配置、推論時的型別及機器指令分開核對，三者的範圍不同。

**重算評分**　`study27.replay` 在 CPU 逐段檢查整數輸出與模型識別碼，依原裁切的中心和尺寸還原關節位置，再於暫存目錄執行原評分器。每份都核對所有關節、逐圖比對陣列和完整分數。原系統 70.941 以當時的原始預測重算。實驗期間可用 `--partial --dataset COCO` 或 `--partial --dataset OCHuman` 分開核對已完成的評分，或用 `--one n27p1222-w6467` 核對單一 COCO 組合。此步驟會重跑去重與評分，不重跑整個模型。

另以 [同一人的左右關節](../../../../02-MambaPose/code/05-evaluation/ochuman/SIDES.md)做事後配對。此處只用已驗證的 OCHuman 人工標註框輸出，無需新增訓練。

另以[補訓前後的差距](../../02-comparisons/STARTS.md)檢查等距與分布兩種起點，保留逐次抽樣的 AP 以便重算。

**相近容量的配置比較。** `study27.comparison` 也會執行[容量分配分析](../../02-comparisons/allocation.py)，比較同一個 18 至 19 MB 範圍內壓縮兩個模型的取捨。對照為 `yfour-w6467`，各個姿態組固定精簡版 YOLO。只重建第一階段的 19 個對照時，可在獨立的工作目錄先執行 `study27.integer_files --partial` 核對實際封裝，再執行 `study27.allocation --initial`。新 9 組亦完成時，使用完整的 `study27.comparison` 即可。兩階段的輸出使用相同檔名。

**逐人檢查**　[達標門檻分析](../../02-comparisons/THRESHOLDS.md)拆開新增或流失的人和兩邊都有配對的人。每個模型的 42 個對照都要在 OKS 0.75 重現原逐人分析，另外檢查其他 9 個定位門檻。此處計算姿態去重前的達標人數，正式 AP 沿用完整評分。

配對瀏覽器將原系統、固定原版人框及整數串接分開。探索比較以同一批影像重抽 10,000 次，分別產生 Pose AP 和 F1 的兩兩 95% 百分位區間。另以每次重抽後「各模型分數減去各自原始分數」的最大值減最小值，取這個範圍的第 95 百分位，提供各指標所有模型差的共同誤差半寬。這項全組檢視比逐對區間保守，僅作探索診斷。事前指定的主要比較仍使用各研究計畫中的校正區間。種子平均是三份獨立評分的平均，沒有合併模型輸出。

## 4　將剩餘評分與本機報告接成單次工作

完整工作區已完成 YOLO、補測、外部驗證、MambaPose 的訓練及封裝時，可使用 [finish.py](finish.py) 接手。先完成前述 YOLO 與 OCHuman 分析，以及 `inspect_pose`、`rom_binding mamba`、`transitions mamba`、`transition_plot mamba` 四項核對。從 Git 工作區建立的 `.work/quantize/` 內執行。

```bash
python3 -B -m study27.finish plan
python3 -B -u -m study27.finish score
```

第一行只列出順序。第二行先做 27 次固定精簡版人框評分，再做 13 次交叉評分。它會核對已完成工作的雜湊及分段輸出，無須重新訓練。若 GPU 因他人使用或記憶體餘量不足而讓出，會回到原本的空卡條件重新等候。其他錯誤會停止這次工作。

最後將 GPU 隱藏，逐項重算配對統計、整理稽核、產生圖表並組合完整資料包。只需重建收尾部分時，使用 `python3 -B -u -m study27.finish report`。這個入口先核對所有 215 步已完成。兩種入口都只建立本機成果，不會自行提交或推送 Git。

從根目錄使用 `python3 quantize.py status` 查看工作進度。收尾資料在 `.work/quantize/runs/final06/study27/`。

| 檔案 | 用途 |
|---|---|
| `closing.json` | 目前階段、已完成的指令與結果檔摘要 |
| `share/index.html` | 可離線開啟的互動報告 |
| `share/03-Combined/` | PDF、Excel 及 `data/study.zip` |
| `publication.json` | 通過核對的獨立副本目錄與變更檔案清單 |

[產生三份閱讀入口](../../05-report/study27/summary.py)和[組裝獨立副本](../../05-report/study27/bundle.py)使用既有研究表格。獨立副本會檢查程式清單、文件連結、PDF 頁數、離線資源和 `python3 quantize.py verify`，不複製模型、資料集或執行快取。

**訓練種子的敏感度。** 配對影像區間固定三個種子等權。另做事後檢查，從三個實測種子等機率、有放回選三次，列舉 27 種順序，對同一次影像抽樣套用每個順序。對照兩側共用種子和影像。這能檢查結論對三次實測的相對比重有多敏感，無法代表未來重訓的真實分布。正式推論仍用原來的配對區間。

統計程式使用含有 NumPy 的 Python。PDF 需要 Pango、Cairo、librsvg 及繁體中文字型，離線網頁使用 BeautifulSoup。產生資料包前請先完成查表硬體章節的獨立驗證。第一階段的原資料包保留在 `runs/final06/thesis/review/audit/study.zip`。後續整併的輸出位於 `runs/final06/study27/share/`，使用不同目錄，以便核對原始實驗紀錄。

查表電路的執行順序另見 [FPGA 驗證](../../03-lookup-tables/fpga/README.md)。完成對應查表量測及模型核對後，`python3 -B -m study27.share` 可將方法、進度與已核對的摘要輸出至 `runs/final06/study27/share/`。
