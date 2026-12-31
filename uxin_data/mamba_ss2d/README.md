# MambaPose SS2D 量化比較

**固定 MambaPose Backbone N5，只改 SS2D。** Transformer 與 Readout 固定為 W8。偵測器沿用 YOLO C6 PTQ，四區為 C6 / H5 / C7 / H6。下一階段固定 **Backbone N5、SS2D N6**，比較 [Transformer](../mamba_transformer/README.md)。

[離線圖表](index.html) · [三張折線圖 PDF](ss2d_ap.pdf) · [數值表 PDF](ap_table.pdf) · [數值表 PNG](ap_table.png) · [完整精度 CSV](results.csv) · [Backbone N5 與 H5 的差值](backbone_delta.csv) · [上一階段 Backbone](../mamba_backbone/README.md)

## 結果

**固定 Backbone N5 時，SS2D N7 的 Pose AP 最高。若兼顧位元數，建議選 N6。** N6 比 N7 少用 1 bit，Pose AP 只低 0.0189 點。若限制在 5b 或 4b，兩組都是 P 最高。

| 位元數 | SS2D | Pose AP | AP50 | AP75 | Δ AP 相對 SS2D W8 |
|---|---|---:|---:|---:|---:|
| 8b 基準 | W8 | 70.7159 | 87.8348 | 77.9053 | 0.0000 |
| 7b | N7 | 70.7132 | 87.8526 | 77.9523 | -0.0027 |
| 6b | N6 | 70.6943 | 87.8138 | 77.9562 | -0.0217 |
| 5b | P5 | 70.6071 | 87.8509 | 77.9230 | -0.1089 |
| 4b | P4 | 70.4844 | 87.8151 | 77.9643 | -0.2316 |

表中每個位元數選出 Pose AP 最高的設定，AP50 和 AP75 取自同一設定。差值以完整精度計算。

換成 N5 後，24 組有 13 組的 Pose AP 上升、11 組下降。固定 SS2D 比較 N5 與 H5，各組差值的 95% 區間都包含 0，無法判定 N5 在其他樣本上也會穩定領先。

6b 的排名有變化。上一輪 Backbone H5 搭配 M6 最高，為 70.6734。換成 Backbone N5，M6 得到 70.5846，N6 則為 70.6943。同樣搭配 Backbone N5 時，N6 比 M6 高 0.1096 點，兩者的配對差值 95% 區間為 [−0.0804, +0.2286]。

P7 的 AP75 比 N7 高 0.7615 點。當 OKS 門檻為 0.75，P7 命中 5,146 / 6,352 個標註，N7 命中 5,143 / 6,352 個。兩者的最大召回率剛好落在 81% 兩側。COCO 評分採用 101 個召回率取樣點，光是 81% 這一點就貢獻 0.7433 點的 AP75 差距。比較整體效果時，建議一併看 Pose AP。

## 圖表與基準

| 指標 | 門檻 | 圖檔 |
|---|---|---|
| Pose AP | OKS 0.50 到 0.95 的平均 | [PNG](figures/pose_ap.png) · [SVG](figures/pose_ap.svg) |
| Pose AP50 | OKS 0.50 | [PNG](figures/pose_ap50.png) · [SVG](figures/pose_ap50.svg) |
| Pose AP75 | OKS 0.75 | [PNG](figures/pose_ap75.png) · [SVG](figures/pose_ap75.svg) |

折線圖只比較 N、P、LSQ、H、W，橫軸從 7b 到 4b。縱軸的雙斜線表示省略區間，跨段差距請看數值表。獨立數值表和 CSV 另保留 M 的結果。表格以綠底標出同一位元數下六種方法的最高值，排名使用未四捨五入的結果。

數值表中的 Δ AP 是該組 Pose AP 減去 **N5 / W8 / W8 / W8** 的 Pose AP。四個位置依序代表 Backbone、SS2D、Transformer、Readout。這個基準對應[前一階段的 N5 列](../mamba_backbone/results.csv)。

## 如何比較 N5 與 H5

[差值表](backbone_delta.csv)的每列固定相同 SS2D 方法和位元數，僅改變 MambaPose Backbone。第一列是 SS2D W8。表中的 `N5_minus_H5_AP` 是新一輪減上一輪的 Pose AP，正值代表 N5 較高。`N5_AP_minus_N5_W8_AP` 則固定 Backbone N5，以 SS2D W8 為基準。

兩輪的模型配置與人框來源經雜湊核對。95% 區間採用專案的配對 bootstrap，種子 1213。每次從 5,000 張原圖有放回地抽 5,000 張，兩種設定使用相同的抽樣影像，依原始配對結果重算 AP，共 10,000 次。表中列出差值的第 2.5 與第 97.5 百分位數。這些區間分別計算，沒有校正多重比較，也不涵蓋重訓模型的變異。

## 比較條件

沿用 COCO val2017 全部 5,000 張原圖，未做左右翻轉。每組輸入皆來自[同一份 YOLO C6 PTQ](../yolo_qat/models/runtime/models/c6ptq.qms) 的 11,008 個人框，人物信心門檻為 0.25。[Person、Ball 與 Bat 的偵測分數](../mamba_backbone/detector.csv)在此階段固定。

只替換 SS2D 的 21 個權重矩陣，共 3,210,240 個權重。位元數指每個權重的編碼寬度。其他區域的整數權重、動態分組 A8、INT16 查表和 Joint4 讀出都維持相同設定。

| 方法 | SS2D 的量化方式 |
|---|---|
| N | 以原圖和增強裁切校正非等距碼表，逐組調整整數碼與步階。 |
| P | 用未增強裁切校正非等距碼表，各組可以互相補償誤差。 |
| LSQ | 固定權重，用輸入能量加權的重建誤差擬合等距步階 24 步。 |
| H | 使用等距碼值，合併原圖和增強裁切的輸入統計並做跨組補償。 |
| W | 各組獨立決定等距步階，以最接近的整數碼表示權重。 |
| M | 在非等距碼表與跨組補償的基礎上，依 SS2D 的掃描順序校正投影矩陣。 |

額外加測 M，因為 SS2D 會把先前位置的狀態傳到後面。某一位置的投影誤差可能影響後續輸出。M 用訓練資料估計這項影響，在四個掃描模組各調整 `x_proj_weight` 和 `dt_projs_weight`，共 8 個矩陣。其餘 13 個矩陣沿用相同位元數的 T 校正權重。掃描敏感度在校正目標中的權重為 95%。

W、LSQ 的校正使用 128 個訓練人物裁切。N、P、H 和 M 以 384 個訓練人物裁切為基礎。M 的掃描統計包含原圖與增強兩種版本，共 768 筆。各方法沿用各自的校正流程，差距也包含校正資料與目標函數的影響。

## 重建與核對

本輪沿用相同的 24 組 SS2D 校正權重，包括先前補做的 LSQ6、LSQ7 與 M7。更換 Backbone 後，基準及所有設定都由 N5 重新推論。H5 與 N5 的原始輸出分開保存。

先用 SS2D W8 重跑一次前一階段的 N5，核對 11,008 個人框的關節位置、候選點與信心分數，所有輸出與前一階段相同。此次基準為 Pose AP 70.7159、AP50 87.8348、AP75 77.9053。

24 組都完成 COCO 原圖評估，逐組核對 5,000 個影像 ID，三項 AP 與配對紀錄重算結果一致。每組另外抽查首、中、末三個人框，確認逐人運算與批次結果一致。四個掃描模組都沒有觀察到狀態飽和。

在專案根目錄執行以下指令。重畫圖表需要 Python、NumPy、Matplotlib 與兩階段的程式，圖表資料來自本目錄的 CSV 和核對紀錄。

```bash
python3 -B uxin_data/mamba_ss2d/code/plot_ss2d.py
```

完整重建需要[前一階段](../mamba_backbone/README.md)的模型、訓練裁切統計、驗證集與本機量化環境。程式沿用已通過核對的模型，缺少前一階段評分時會先完成 Backbone，再跑 SS2D。共用校正權重放在 `.work/mamba_ss2d/bank/`。N5 的整數輸出與逐張評分位於 `.work/mamba_ss2d/c6ptq_n5/`。模型和資料摘要請見[核對紀錄](provenance.json)。

```bash
set -e
pose=.work/mambapose/.venv/bin/python
code=uxin_data/mamba_ss2d/code
"$pose" -B -u uxin_data/mamba_backbone/code/fit.py
"$pose" -B -u "$code/run_ss2d.py"
CUDA_VISIBLE_DEVICES="" "$pose" -B -u "$code/report_ss2d.py"
# 若有上一輪的 H5 配對紀錄，產生差值表
if [ -f .work/mamba_ss2d/c6ptq_h5/report/provenance.json ]; then
    CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 "$pose" -B -u "$code/compare.py"
fi
python3 -B "$code/plot_ss2d.py"
```
