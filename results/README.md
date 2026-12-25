# YOLO 與 MambaPose 整數量化研究全紀錄

[離線查詢頁](index.html) · [完整 PDF](study.pdf) · [Excel 工作簿](experiments.xlsx) · [來源索引](sources.csv) · [報告與證據包](quantization.zip)

共 20 頁，按研究問題分篇。工作簿 46 張表，353 份來源。前 6 批共 358 筆工作含沿用。2026-12-25 13:27 更新時，追加的 86 項同格座標工作仍待執行。

| 主題 | 頁數 | 取得資料 | 重點 |
|---|---:|---|---|
| [01　YOLO](01-YOLO/README.md) | 4 | [PDF](01-YOLO/report.pdf) · [CSV](01-YOLO/data.csv) | 固定 M04，17 組偵測設定。T4 在融合區十種方法中取得最高串接 AP，球與球棒則由不同方法領先。 |
| [02　MambaPose](02-MambaPose/README.md) | 6 | [PDF](02-MambaPose/report.pdf) · [CSV](02-MambaPose/data.csv) | 固定精簡版 YOLO，42 組姿態設定。3 位元向量訓練平均提高 1.040 AP，另列早期固定框和低位元探索。 |
| [03　合併討論](03-System/README.md) | 4 | [PDF](03-System/report.pdf) · [CSV](03-System/data.csv) | 原版 70.941，整數最高 70.735。影片平衡版為 70.663，兩份模型共 22.813 MB，較雙 W8 省 26.74%。 |
| [04　創新驗證](04-Innovation/README.md) | 5 | [PDF](04-Innovation/report.pdf) · [CSV](04-Innovation/data.csv) | 換用 W8 座標比只換格子多改善 0.799 AP。回歸距離加權沒有額外勝過向量訓練的證據，暫不擴到 4 位元。 |

## 先確認比較條件

1. 開發篩選用標註人框，M04 開發集 1,461 人、確認集 1,654 人。早期正式單模型結果用 104,125 個固定外部框，W8 為 71.927 AP。兩者各自比較。

2. 第 06 組使用 system 6080a77。COCO val2017 共 5,000 張，原版 10,880 個人框的 Pose AP 為 70.941。整數串接用各自 S16 的實際人框。固定精簡版時使用 10,750 個框。

3. 兩張固定另一側的表格都含 compact-w6467。全表按組合 ID 去重，第一至四輪分別新增 20、23、12、13 組，含保留的查表對照。68 組另加一筆原版。早期 302 筆為歷史引用，包含沿用結果。

## 資料和重現

原始工作共 6 批 358 筆，含訓練、包裝、驗證、重抽與沿用。第四輪首次因整數驗證環境變數漏設而中斷，補上 DISABLE_PTXAS_OPT=1 後沿用原倍率與訓練資料。修復後 12 份封裝與 15 份正式評分都已完成。

工作簿依序收錄 YOLO、MambaPose、合併討論、創新驗證及執行紀錄。系統模型檔表列 61 個設定的權重路徑與 SHA256。相同檔案可有不同的查表執行設定。audit.json 提供核對值與新增的事後統計。

解壓縮後開啟 `index.html` 即可離線查詢。ZIP 中的 `evidence/` 按專案相對路徑保留表格、計畫及紀錄。來源索引的 SHA256 對應本機原件，公開 SHA256 對應將家目錄前綴換成 `~/` 的公開檔。從 GitHub 取得整個專案後，在根目錄執行 `python3 -B verify_results.py` 可核對封存檔和各組分數。

重算 AP 和重建報告需要原工作區、上游程式、模型、資料集和重播張量。原始紀錄中的路徑亦以該工作區為準。備齊後依序執行下列指令。

```bash
CUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m final06.study_audit
python3 -B -m final06.study
```
