# C6 的驗證紀錄

先看 [實驗結論](../README.md) 或 [7 份模型結果](../results.csv)。此處保留可追溯至每個模型的數值、計算方式與檔案雜湊。所有評估均為 no-flip。

## 怎麼讀數據

[原 COCO 評量表](coco_detections.csv) 保留既有紀錄的檔案雜湊與核對用途。更新後，所有主圖和 PDF 都只用 BBAT 的棒球和球棒框。[四區偵測圖對照表](../coco_results.csv) 使用 BBAT search-val 的 600 張。下表的正式 QAT 欄位則來自 `results.csv`，使用 BBAT formal-val 的 683 張。

| 欄位 | 量測內容 | 資料 |
|---|---|---|
| `person_AP` | 人框，信心門檻 0.25 | COCO val2017，5,000 張 |
| `coco_ball_AP`、`coco_bat_AP` | 運動用球與棒球棒，類別 37、39 | 同一批 COCO 影像 |
| `pose_AP` | 以各自人框送入同一份 MambaPose 取得 17 個關節 | 同一批 COCO 影像 |
| `ball_AP`、`bat_AP` | 棒球與球棒 | BBAT，683 張 |
| `ball_F1`、`bat_F1`、`endpoints` | 棒球、球棒及球棒端點命中率 | BBAT，683 張 |
| `mlb_AP`、`mlb_F1` | 另一批棒球測試圖 | MLB，408 張 |
| `dev_*` | 各項開發分數及綜合損失 | COCO train2017 抽樣 384 張、BBAT 600 張、MLB 256 張 |

框 AP 用 IoU，姿態 AP 用 OKS，兩者都對 0.50 至 0.95 每隔 0.05 的十個門檻取平均，單位為 AP 點。COCO 運動用球與 BBAT 棒球的標註範圍不同，應各自比較同欄的 PTQ 與 QAT。

## 核對結果

| 檔案 | 用途 |
|---|---|
| [summary.csv](summary.csv) | 3 種設定的平均值、種子間樣本標準差與相對 PTQ 的變化。PTQ 只有一份，標準差留空。 |
| [confirmation.csv](confirmation.csv) | 單看未參與學習率篩選的 1222、1223。使用同一批驗證影像。 |
| [comparisons.csv](comparisons.csv) | 每列以左側設定減去基準。包含兩種 QAT 各減 PTQ、降低學習率減原學習率、COCO 人框與姿態各減原始系統。 |
| [details.csv](details.csv) | 人框數、Pose NMS 後框數、不同物件大小、漏檢和誤檢。球和球棒欄對應 BBAT。 |
| [person_check.csv](person_check.csv) | 每份權重在兩批影像的人框結果，以及用兩個評分程式對同一批預測交叉核對。 |
| [person_subsets.csv](person_subsets.csv) | 固定 C6 PTQ 預測，從 5,000 張中每次抽 384 張，觀察小樣本波動。 |
| [person_thresholds.csv](person_thresholds.csv) | 固定原始系統預測，改人框信心門檻。只用於說明門檻效應。 |
| [rates.csv](rates.csv)、[epochs.csv](epochs.csv)、[layers.csv](layers.csv) | 8 次訓練的學習率、逐輪檢核誤差與逐層改碼數。兩次僅作學習率篩選。 |
| [training.json](training.json)、[validation.json](validation.json) | 訓練來源、切分核對、設定、模型和評分證據的 SHA-256。 |

## 如何判讀區間

每次重抽都讓 PTQ 與所有 QAT 使用同一批抽樣單位。先逐模型重算整批 AP，再取三份 QAT 的平均並減去基準。COCO 抽影像 10,000 次，種子 1213。BBAT 抽 258 個來源群組 2,000 次，種子 1229。兩者都採有放回抽樣，避免把同一來源的一串棒球畫面視作互相獨立。

`low95`、`high95` 是每個差值的 95% 百分位區間。對兩種 QAT 各減 PTQ 的比較，另保留原先每項 AP 四個比較的 Bonferroni 校正，單項區間為 98.75%。研究範圍縮到 C6 後仍用同一個較保守的門檻。這些區間只反映驗證抽樣的不確定性，重新訓練的波動另看三個種子的分數與標準差。
