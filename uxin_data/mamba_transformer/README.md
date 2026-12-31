# MambaPose Transformer 量化比較

固定 **YOLO C6 PTQ、Backbone N5、SS2D N6、Readout W8**。每組只改 Transformer，六種方法各測 7b、6b、5b、4b。前兩階段的結果見 [Backbone](../mamba_backbone/README.md) 和 [SS2D](../mamba_ss2d/README.md)。

[離線圖表](index.html) · [三張折線圖 PDF](transformer_ap.pdf) · [獨立數值表 PDF](ap_table.pdf) · [數值表 PNG](ap_table.png) · [完整精度 CSV](results.csv) · [相對 W8 的差值與模型大小](comparison.csv)

## 結果

**已選用 Transformer H5。** 整體 Pose AP 最高的是 Q7。考量分數與模型大小，H5 的 Pose AP 為 70.6718，較 Transformer W8 低 0.0225 點，匯出檔少了 839.6 KiB。下一階段固定 Backbone N5、SS2D N6 和 Transformer H5，比較 [Readout](../mamba_readout/README.md)。

| 位元數 | Transformer | Pose AP | AP50 | AP75 | Δ AP | 模型大小 (MiB) |
|---|---|---:|---:|---:|---:|---:|
| 8b | W8 | 70.6943 | 87.8138 | 77.9562 | — | 9.595 |
| 7b | Q7 | 70.7535 | 87.8195 | 78.6917 | +0.0593 | 9.324 |
| 6b | N6 | 70.7095 | 87.8265 | 77.9608 | +0.0152 | 9.050 |
| 5b | H5 | 70.6718 | 87.8292 | 77.9404 | -0.0225 | 8.775 |
| 4b | H4 | 70.4742 | 87.8018 | 77.8319 | -0.2201 | 8.501 |

表中依整體 Pose AP 選出每個位元數的最佳設定，AP50 和 AP75 取自同一組。

從 N6 降至 H5，模型減少 281.4 KiB，Pose AP 下降 0.0377 點。從 H5 降至 H4，模型再減少 280.0 KiB，Pose AP 下降 0.1976 點。兩次節省的空間接近，後一次的降幅較大。若只看這批影像的 Pose AP，H5 是 5b 組的首選，Q5 則低 0.0124 點。

**Q7 的 AP75 為何特別高**　Q7 比 W8 多 0.7355 點 AP75。在 OKS 0.75 下，Q7 命中 5,146 / 6,352 個有效標註，W8 為 5,143 / 6,352。最大召回率從 80.9666% 變成 81.0139%，跨過 COCO 的 81% 取樣點。單是這個取樣點就貢獻 0.7434 點 AP75。Q 在 7b 的整體 Pose AP 領先，6b 到 4b 則分別排第六、第二和第三。

各位元數第一名相對 W8 的 Pose AP 差值，配對重抽的 95% 區間都包含 0。H5 的區間為 [−0.1666, +0.1421]。這些結果描述本次驗證集的取捨，不能據此判定某方法在其他影像上一定領先。

## 圖表與基準

| 指標 | 評估方式 | 圖檔 |
|---|---|---|
| Pose AP | 關節相似度 OKS 從 0.50 至 0.95，每隔 0.05 取一次 AP 再平均 | [PNG](figures/pose_ap.png) · [SVG](figures/pose_ap.svg) |
| Pose AP50 | OKS 門檻為 0.50 | [PNG](figures/pose_ap50.png) · [SVG](figures/pose_ap50.svg) |
| Pose AP75 | OKS 門檻為 0.75，對關節位置要求較嚴 | [PNG](figures/pose_ap75.png) · [SVG](figures/pose_ap75.svg) |

折線圖只比較 N、P、LSQ、H、W，橫軸從 7b 到 4b。縱軸的雙斜線表示省略區間，跨段差距請看數值表。獨立數值表和 CSV 另保留 Q 的結果。表格以綠底標出同一位元數下六種方法的最高值。

表中的 Δ AP 是該組 Pose AP 減去 **N5 / N6 / W8 / W8** 的 Pose AP，四個位置依序為 Backbone、SS2D、Transformer、Readout。這個基準對應[前一輪的 N6 列](../mamba_ss2d/results.csv)。分差與排名都用完整精度計算。

[比較表](comparison.csv)另列出 Δ AP 的配對 bootstrap 95% 區間。種子為 1213，每次從 5,000 張原圖有放回地抽 5,000 張，所有設定用同一批抽樣影像重新計分。共重抽 10,000 次，取差值的第 2.5 和 97.5 百分位數。這些區間沒有校正多重比較，也不包含重新訓練或更換校正資料的變異。

模型大小按實際匯出的 MambaPose 檔案計算，包含權重、查表和模型描述，未計入 YOLO。Transformer 共有 2,293,760 個矩陣權重，每降低 1 bit，單計權重編碼可少用 280 KiB。實際檔案大小也受碼表和其他資料影響。

## 實驗設定

採用 [YOLO C6 PTQ 模型](../yolo_qat/models/runtime/models/c6ptq.qms) 在 COCO val2017 全部 5,000 張影像的偵測結果。YOLO 四區依序是 C6 / H5 / C7 / H6，人物信心門檻為 0.25。各組共用 11,008 個 192 × 256 人物裁切和相同的座標轉換，沒有左右翻轉。[Person、Ball 和 Bat 的偵測 AP](../mamba_backbone/detector.csv) 在本階段固定。

Transformer 的 15 個權重矩陣含圖像嵌入 1 個、注意力 QKV 投影 4 個、注意力輸出投影 4 個和前饋網路 6 個。位元數指矩陣權重的編碼寬度，同區的 11 組偏置依各方法一併校正。其他區域的整數權重、動態分組 A8、INT16 查表和 Joint4 讀出保持相同。

| 方法 | 校正方式 |
|---|---|
| N | 合併一般和增強裁切的輸入統計，以非等距碼表逐組調整整數碼與步階。 |
| P | 以未增強裁切校正非等距碼表，允許不同組互相補償誤差。 |
| LSQ | 凍結權重，學習等距步階 24 步。依原始校正流程，13 個矩陣的重建誤差用輸入能量加權，最後兩層的 QKV 投影用等權重。 |
| H | 合併一般和增強裁切的輸入統計，以等距碼值做跨組補償。 |
| W | 各組獨立決定等距步階，將權重四捨五入至最接近的整數碼。 |
| Q | 依 Query、Key、Value 對注意力輸出的影響分別校正非等距量化，並進行跨組補償。 |

**為何加測 Q**　Query 和 Key 會影響各位置的注意力分配，Value 則決定傳遞的內容。專案的 Q 方法會對這三種作用分別估計量化誤差。四個 QKV 投影採用 65% 的角色相關統計和 35% 的一般統計。其他矩陣採用 75% 的注意力加權統計和 25% 的一般統計。各層的權重位元數相同。

W、LSQ 使用 128 個訓練人物裁切，來自 127 張原圖。N、P、H、Q 以 384 個訓練人物裁切為基礎，來自 380 張原圖。一般和增強版使用同一批標註。已核對影像 ID，這兩批訓練資料都與驗證集分開。因此方法間的差距也包含校正資料和目標函數的影響。

## 重建與核對

22 組沿用專案已有的量化權重。先用相同訓練裁切重現 LSQ5，逐項核對 15 個矩陣和 11 組偏置後，再補做 LSQ6 和 LSQ7。六種方法都在此次固定配置下重新推論、評分。

Transformer W8 重跑後，11,008 個人框的關節座標、信心分數、候選點索引全部與上一輪 SS2D N6 相同。每組都抽查第一、中間和最後一個人框，核對逐人與批次推論，並以 5,000 個影像 ID 的配對紀錄重算三項 AP。詳細資料見[核對紀錄](provenance.json)。

從專案根目錄執行下列指令可利用報告資料重畫圖表。需要 Python、NumPy、Matplotlib 及前兩階段的程式。

```bash
python3 -B uxin_data/mamba_transformer/code/plot_transformer.py
```

重建實驗需要既有專案的量化環境、訓練裁切和 COCO 驗證集，以及前兩階段的模型與核對紀錄。程式會核對並沿用已完成的結果。LSQ 權重位於 `.work/mamba_transformer/bank/`，整數輸出、配對紀錄和重抽結果位於 `.work/mamba_transformer/c6ptq_n5_n6/`。

```bash
set -e
pose=.work/mambapose/.venv/bin/python
code=uxin_data/mamba_transformer/code
"$pose" -B -u "$code/run_transformer.py"
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 "$pose" -B -u "$code/report_transformer.py"
python3 -B "$code/plot_transformer.py"
```
