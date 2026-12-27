# 共用程式與執行方式

[回到兩者串接](../README.md) · [全部程式路徑對照](paths.csv) · [主入口](../../quantize.py)

| 從哪裡開始 | 用途 |
|---|---|
| [01-pipeline](01-pipeline/) | `system_eval.py` 核對 system 與 COCO 評分，`extension_pose.py` 換偵測器，`extension_stream.py` 測影片。 |
| [02-comparisons](02-comparisons/) | `method_sweep.py` 研究四區量化，`ablation_analysis.py` 做相同影像的配對重抽。 |
| [03-lookup-tables](03-lookup-tables/) | `selected.py` 產生部署版，`rom.py` 封裝與驗證，`rom_read.py` 在 CPU 逐表還原。 |
| [04-queue](04-queue/) | `plan.py` 列出本輪 164 項工作，`resume.py` 沿用已通過的輸出，`worker.py` 負責逐項執行。早期排程只作重現研究之用。 |
| [05-report](05-report/) | `report.py` 建立離線報告，`snapshot.py` 輸出成績表，`figures.py` 以 Matplotlib 重畫三張主圖。 |
| [shared](shared/) | 先前共用方法按校準、分區、串接、執行與早期基準分組。 |

## 1227 後續研究入口

| 研究目的 | 程式與方法 |
|---|---|
| YOLO 融合區 W4 | [訓練與封裝](../../01-YOLO/code/05-fusion-qat/)與[逐模型檢核數據](../../01-YOLO/data/fusion-fit.csv) |
| MambaPose 量化格寬 | [兩種起點和九組控制](../../02-MambaPose/code/08-grid-qat/) |
| 遮擋資料的驗證 | [OCHuman 實驗設計、資料檢查與評分](../../02-MambaPose/code/05-evaluation/ochuman/) |
| 查表的記憶體與邏輯開銷 | [FPGA 實驗設計、RTL、佈局繞線與驗證](03-lookup-tables/fpga/) |
| 串接統計與進度 | [補充診斷](02-comparisons/DIAGNOSTICS.md)、[配對估計](02-comparisons/paired_results.py)、[215 步重現順序](04-queue/study27/) |

## 只看結果

開啟根目錄的 `index.html` 即可。以下指令在專案根目錄執行，只需 Python 3.10 以上，無須 GPU 或額外套件。

```bash
python3 quantize.py status
python3 quantize.py verify
```

第一行優先讀取本機進度。沒有訓練目錄時，顯示 1227 上傳當時的狀態。第二行核對程式和原始報告素材的內容與路徑，不執行模型。

## 要重現訓練或評分

程式按研究目的分開存放。既有權重驗證會核對程式內容與相對路徑，所以執行時用 `python3 quantize.py prepare` 依 [paths.csv](paths.csv) 還原模組到 `.work/quantize/`。工作區已有不同版本的檔案時會保留並指出差異。若要測試新的修改，可先在另一份乾淨的程式目錄準備工作區。

`run` 後面接原模組名稱，使用呼叫它的 Python 環境。例如下列指令顯示參數，不會啟動訓練。

```bash
../yolo/.venv/bin/python -B quantize.py run research06.yolo --help
../mambapose/.venv/bin/python -B quantize.py run final06.coordinate_train --help
```

要重算本機實驗，還需具備相同版本的 system 6080a77、YOLO 與 MambaPose 虛擬環境、COCO 與棒球資料、原始模型及前置結果。執行時使用 `.work/system`、`.work/yolo`、`.work/mambapose`，後兩者會在找到相鄰專案時建立本機連結。上游版本、模型雜湊和目錄定義見 [protocol.py](04-queue/protocol.py)。這些本機輸入不隨公開倉庫發佈。不要在已運行的佇列旁啟動第二份。

## 重建報告與圖表

[追加工作](04-queue/followup.py) 保存原本 20 步的排程與當時截止時間。已完成的批次只讀取結果。[verify_studies.py](05-report/verify_studies.py) 從原始配對檔核對分數，[deployment_path.py](02-comparisons/deployment_path.py) 比較替換順序，[close_report.py](05-report/close_report.py) 產生包含向量圖表的頁面及資料包。

若只需要重建 PDF，將 [study_pdf.py](05-report/study_pdf.py) 及 [study.zip](../data/study.zip) 複製到同一個空目錄，執行 `python3 -B study_pdf.py`。需要系統安裝 Cairo、Pango、librsvg 及 Noto Sans CJK TC，無須訓練環境。

擁有完整的實驗資料和中間產物時，在專案根目錄依照下列順序執行。

```bash
../mambapose/.venv/bin/python -B quantize.py run verify_studies
../mambapose/.venv/bin/python -B quantize.py run close_report
python3 -B quantize.py run study_pdf
../mambapose/.venv/bin/python -B quantize.py run close_report
python3 03-Combined/code/05-report/snapshot.py
python3 03-Combined/code/05-report/figures.py
```

兩次建立頁面分別用於匯出最新資料包，以及嵌入從該資料包重建的 PDF。最後兩行更新 GitHub 的頁面、圖表和發布資料。程式與輸入素材用 [paths.csv](paths.csv) 核對版本，更新後請同步核對雜湊。
