# MambaPose Readout 量化比較

[YOLO 與 MambaPose 量化前後對照](../mamba_comparison/README.md) 彙整 FP32、All INT8、僅 YOLO 採混合位元及雙模型混合位元四種設定。

固定 **YOLO C6 PTQ、Backbone N5、SS2D N6、Transformer H5**。只改 Readout，N、P、LSQ、H、W 和加測的 F 各跑 7b、6b、5b、4b，共 24 組，另測 W8 基準。

[離線圖表](index.html) · [三張折線圖 PDF](readout_ap.pdf) · [數值表 PDF](ap_table.pdf) · [數值表 PNG](ap_table.png) · [完整精度 CSV](results.csv) · [AP 差值、模型大小與關節定位](comparison.csv)

## 結果

**已選用 Readout N7。** 四區固定為 **Backbone N5 / SS2D N6 / Transformer H5 / Readout N7**。N7 在這 24 組中 Pose AP 最高，達 70.7408。相較於只把 Readout 設為 W8，Pose AP 高 0.0690 點，模型小 8.33 KiB。

[選用設定](selected.json) · [模型索引](models/n5_n6_h5_n7/index.json) · [YOLO C6 PTQ 偵測器](../yolo_qat/models/runtime/models/c6ptq.qms)

後續的 [MambaPose 與 YOLO QAT 比較](../mamba_qat/README.md)以這份 N7 為起點，分別評估各區補訓、前三區一起補訓與四區一起補訓。

| 位元數 | Readout | Pose AP | AP50 | AP75 | Δ AP | 模型大小 (MiB) |
|---|---|---:|---:|---:|---:|---:|
| 8b | W8 | 70.6718 | 87.8292 | 77.9404 | — | 8.775 |
| 7b | N7 | 70.7408 | 87.8177 | 78.7310 | +0.0690 | 8.767 |
| 6b | H6 | 70.6635 | 87.8207 | 77.9212 | -0.0083 | 8.755 |
| 5b | P5 | 70.5883 | 87.8361 | 77.9351 | -0.0834 | 8.746 |
| 4b | P4 | 70.4925 | 87.8344 | 77.8850 | -0.1792 | 8.736 |

表中依整體 Pose AP 選出每個位元數的最佳設定，AP50 和 AP75 取自同一組。

**位元數與大小**　N7 比 H6 多用 11.73 KiB，Pose AP 高 0.0773 點。選用 N5 / N6 / H5 / N7 後，MambaPose 匯出檔為 8.767 MiB，比四區全 W8 小 32.74%，本批影像的 Pose AP 高 0.1747 點。

**如何解讀 N7 的 AP75**　當 OKS 門檻為 0.75，N7 命中 5,146 / 6,352 個有效標註，W8 命中 5,140 / 6,352 個。最大召回率由 80.9194% 變為 81.0139%，剛好跨過 COCO 的 81% 取樣點。N7 比 W8 高 0.7907 點 AP75，其中 0.7753 點由這個取樣點貢獻。

**加測 F 的結果**　F 在 7b、6b、5b、4b 的 Pose AP 分別排第四、第二、第四、第二。F4 和 W8 有 4.10% 的候選格選擇不同，在 4b 組中最低。P4 為 5.05%，但 P4 比 F4 多命中 24 個標註關節，Pose AP 高 0.1328 點。保留較多原本的候選位置未必能提高整體 AP。

**差異的可靠度**　四個位元數第一名相對 W8 的配對 95% 區間都包含 0。N7 的差值區間為 [−0.1547, +0.1006]，這批影像的微小分差仍有抽樣不確定性。4b 中的差異較明顯，P4 比 W4 高 2.5743 點，兩者的配對 95% 區間為 [+2.4212, +2.9524]。

## 圖表與基準

| 指標 | 評估方式 | 圖檔 |
|---|---|---|
| Pose AP | 關節相似度 OKS 從 0.50 至 0.95，每隔 0.05 取一次 AP 再平均 | [PNG](figures/pose_ap.png) · [SVG](figures/pose_ap.svg) |
| Pose AP50 | OKS 門檻為 0.50 | [PNG](figures/pose_ap50.png) · [SVG](figures/pose_ap50.svg) |
| Pose AP75 | OKS 門檻為 0.75，對關節位置要求較嚴 | [PNG](figures/pose_ap75.png) · [SVG](figures/pose_ap75.svg) |

折線圖只比較 N、P、LSQ、H、W，橫軸從 7b 到 4b。縱軸的雙斜線表示省略區間，跨段差距請看數值表。獨立數值表和 CSV 另保留 F 的結果。表格以綠底標出同一位元數下六種方法的最高值。

表中的 Δ AP 是該組 Pose AP 減去 **N5 / N6 / H5 / W8** 的 Pose AP，四個位置依序為 Backbone、SS2D、Transformer、Readout。這個基準對應[前一輪的 H5 列](../mamba_transformer/results.csv)。分差與排名都用完整精度計算。

[比較表](comparison.csv)另列出 Δ AP 的配對 bootstrap 95% 區間。種子為 1213，每次從 5,000 張原圖有放回地抽 5,000 張，所有設定用同一批抽樣影像重新計分。共重抽 10,000 次，取差值的第 2.5 和 97.5 百分位數。這些區間沒有校正多重比較，也不包含重新訓練或更換校正資料的變異。

模型大小按實際匯出的 MambaPose 檔案計算，包含權重、查表和模型描述，未計入 YOLO。Readout 共有 83,308 個矩陣權重。每降低 1 bit，權重編碼約少用 10.17 KiB。實際節省量也受分組、碼表和檔案描述的大小影響。

## 分層比較

每列使用同一批人框，沿用上一列的配置，再改動下一區。Transformer 那一列是本次 Readout 的 W8 基準，最後一列是選定的四區組合。

| 階段 | Backbone | SS2D | Transformer | Readout | Pose AP | AP50 | AP75 | 模型大小 (MiB) |
|---|---|---|---|---|---:|---:|---:|---:|
| 全 W8 | W8 | W8 | W8 | W8 | 70.5661 | 87.8276 | 77.9140 | 13.035 |
| [Backbone](../mamba_backbone/README.md) | N5 | W8 | W8 | W8 | 70.7159 | 87.8348 | 77.9053 | 10.358 |
| [SS2D](../mamba_ss2d/README.md) | N5 | N6 | W8 | W8 | 70.6943 | 87.8138 | 77.9562 | 9.595 |
| [Transformer](../mamba_transformer/README.md) | N5 | N6 | H5 | W8 | 70.6718 | 87.8292 | 77.9404 | 8.775 |
| **Readout** | N5 | N6 | H5 | **N7** | **70.7408** | 87.8177 | 78.7310 | 8.767 |

## 實驗設定

採用 [YOLO C6 PTQ 模型](../yolo_qat/models/runtime/models/c6ptq.qms) 在 COCO val2017 全部 5,000 張影像的偵測結果。YOLO 四區依序是 C6 / H5 / C7 / H6，人物信心門檻為 0.25。各組共用 11,008 個 192 × 256 人物裁切和相同的座標轉換，沒有左右翻轉。[Person、Ball 和 Bat 的偵測 AP](../mamba_backbone/detector.csv) 在本階段固定。

Readout 包含 10 個矩陣和 10 組偏置。位元數指矩陣權重的編碼寬度，偏置依各方法一併校正。其餘三區的整數權重、動態分組 A8、INT16 查表和 Joint4 的讀出流程保持相同。

| 方法 | 校正方式 |
|---|---|
| N | 合併一般和增強裁切的輸入統計，以非等距碼表逐組調整整數碼與步階。 |
| P | 以未增強裁切校正非等距碼表，允許不同組互相補償誤差。 |
| LSQ | 凍結權重，依輸入能量加權重建誤差，學習等距步階 24 步。 |
| H | 合併一般和增強裁切的輸入統計，以等距碼值做跨組補償。 |
| W | 各組獨立決定等距步階，將權重四捨五入至最接近的整數碼。 |
| F | 提高前兩名分數接近的關節與候選位置的校正權重，搭配非等距碼表和跨組補償。 |

**為何加測 F**　Readout 會為每個關節從 48 個候選格中挑出一個，再估計座標。如果前兩名分數很接近，少量量化誤差就可能改變選擇。F 以 75% 的加權統計和 25% 的一般統計校正。各層依輸入種類，分別考慮視覺注意力、關節前兩名的分數比，以及前兩名所在的候選格。

[比較表](comparison.csv) 的 `cell_change_percent` 是相對 W8 選到不同候選格的比例，分母是 11,008 個人框 × 17 個關節，共 187,136 次選擇。改選另一格也可能更接近標註，正確率需另外計算。

`PCK_all` 以 68,215 個有標註的關節為分母，依專案評估流程先配對人物，再檢查關節的預測距離是否在人物標註面積平方根的 10% 以內。漏掉的人物按未命中計算。W8 命中 56,237 個，`correct_joints_minus_W8` 是每組較 W8 多命中的關節數。

W、LSQ 使用 128 個訓練人物裁切，來自 127 張原圖。N、P、H、F 以 384 個訓練人物裁切為基礎，來自 380 張原圖。一般和增強版使用同一批標註。已核對影像 ID，這兩批訓練資料都與驗證集分開。不同方法間的差距也包含校正資料和目標函數的影響。

## 重建與核對

選定的整數模型保存在 `models/n5_n6_h5_n7/`。載入時須保留同一目錄內的 `index.json`、`weights.bin`、`tables.npz` 和 `sites.json`。匯出程式依 `selected.json` 讀取設定，核對偵測器、各區權重和實驗紀錄。若目錄已存在，會逐檔比對，保留原檔。

22 組沿用專案已有的量化權重。先用相同訓練裁切重現 LSQ5，逐項核對 10 個矩陣和 10 組偏置後，再補做 LSQ6 和 LSQ7。六種方法都在此次固定配置下重新推論、評分。

Readout W8 重跑後，11,008 個人框的關節座標、信心分數、候選點索引全部與上一輪 Transformer H5 相同。每組都抽查第一、中間和最後一個人框，核對逐人與批次推論，並以 5,000 個影像 ID 的配對紀錄重算三項 AP。詳細資料見[核對紀錄](provenance.json)。

從專案根目錄執行下列指令可利用報告資料重畫圖表。需要 Python、NumPy、Matplotlib 及前三階段的程式。

```bash
python3 -B uxin_data/mamba_readout/code/plot_readout.py
```

重建實驗需要既有專案的量化環境、訓練裁切和 COCO 驗證集，以及前三階段的模型與核對紀錄。程式會核對並沿用已完成的結果。LSQ 權重位於 `.work/mamba_readout/bank/`，整數輸出、配對紀錄和重抽結果位於 `.work/mamba_readout/c6ptq_n5_n6_h5/`。

```bash
set -e
pose=.work/mambapose/.venv/bin/python
code=uxin_data/mamba_readout/code
"$pose" -B -u "$code/run_readout.py"
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 "$pose" -B -u "$code/report_readout.py"
CUDA_VISIBLE_DEVICES="" "$pose" -B "$code/export_selected.py"
python3 -B "$code/plot_readout.py"
```
