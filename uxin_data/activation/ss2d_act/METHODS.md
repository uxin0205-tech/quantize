# 量化位置與重現方式

[回到結果](README.md) · [原本的位元實驗](../METHODS.md) · [原始模型與快取準備](../code/README.md)

## 一次改動哪些值

兩端都載入上次選定的 PTQ 模型。YOLO 使用 C6 / H5 / C7 / H6，MambaPose 使用 N5 / N6 / H5 / N7。載入時核對 QMS、內部權重和整數查表。所有對照都停用翻轉，使用 COCO val2017 的 5,000 張原圖，人框門檻為 0.25，姿態輸入裁成寬 192、高 256。沒有訓練或重新校正權重。

同一位元內，主實驗共用一份 YOLO 人框、座標轉換與 RGB 裁切。A8、A7、A6、A5、A4 各自的人框數會變動，跨位元的 AP 也含偵測器差異。分辨兩端時請讀同一位元內的差值，或參考[原有的交叉表](../tables/pose_matrix.csv)。

基準沿用原表的 `compact` 設定。以 A7 為例，MambaPose 的 63 個矩陣輸入位置和 152 個層間特徵位置皆用 A7 碼值。分組、步階、權重、累加器、正規化內部運算、注意力計分、SS2D 的 INT16 遞迴狀態，以及末端機率和座標解碼都維持原設定。若多次呼叫共用同一個位置名稱，只計一處。AP 是 COCO keypoint AP，以百分制表示。

測試某處保留 INT32 時，直接把該處計算出的整數交給後續運算。若下一步是矩陣乘法，仍在入口套用相同位元及通道分組。原本能沿用前一層碼值時，就省掉這次入口轉換。因此測到的是**省略這一次層間捨入**的效果。對照 `matrix` 省略全部層間捨入，保留矩陣輸入的當輪位元和原主表的延伸步階，低位元下不應與舊版一般 INT16 步階的 `input` 列互換。

## SS2D 和激活函數的位置

| 表內名稱 | 位置 | 定義 |
|---|---:|---|
| `ssin` | 4 | 各區塊在 `in_proj` 前的 LayerNorm 輸出。最早的 `op.deploy` 沒有掃描，不計入。 |
| `ssout` | 4 | `out_proj` 輸出，尚未加回殘差。 |
| `ssio` | 8 | 同時保留上述兩組。 |
| `scanact` | 4 | SS2D 內的 `op.act`，SiLU 後同時送給投影和掃描。 |
| `otheract` | 12 | 1 處 patch embedding、5 處 MLP、3 處 Transformer 與 3 處 readout 的激活輸出。 |
| `act` | 16 | 上述全部激活函數輸出，含 SiLU、GELU、ReLU。 |
| `both` | 24 | `ssio` 加 `act`。外部邊界和內部 SiLU 各計一次。 |
| `inner` | 39 | SS2D 除了外部邊界與 SiLU 的其他特徵，含卷積、步長與各方向的掃描結果。 |
| `ssall` | 51 | SS2D 的 47 個儲存位置，加 4 個輸入。包括內部 SiLU。 |
| `pre` | 16 | 激活函數之前的特徵。 |
| `resid` | 19 | 各區殘差相加後的結果。 |
| `scanout` | 4 | 掃描結果合併後、輸出正規化之前，第一塊取 `phase_mixer`，其餘取 `scan`。 |
| `scanio` | 8 | `scanact` 與 `scanout`。 |
| `afteradd` | 4 | SS2D 加回殘差後的特徵。 |
| `matrix` | 152 | 所有列入本研究的 MambaPose 層間特徵保留 INT32。 |

`onlyio`、`onlyact`、`onlyboth` 從 `matrix` 出發，只在指定位置恢復低位元儲存。閱讀反向對照時，以 [contrasts.csv](contrasts.csv) 的 `reference` 為準。[pose.csv](pose.csv) 的 `delta` 一律以同位元的 `base` 為基準。[sites.csv](sites.csv) 的 1 代表該處保留 INT32，0 代表該處採用指定碼值位元。

## 其他對照

**四區交叉測試**　在 A7 和 A6，分別讓 Backbone、SS2D、Transformer、Readout 的層間特徵使用當輪位元或 INT32。把 4 個 `ssin` 歸到 SS2D，四區分別有 46、51、43、12 處，互不重疊。每個位元都取得全部 16 組組合，包含前面已完成的 3 組。計算 4 區依 24 種順序恢復 INT32 時，每一區帶來的平均 AP 變化。這個平均值就是該區在這 4 個分組下的 Shapley 值。每一次重抽也用同一個算法，並驗證 4 區總和等於 `matrix` 減 `base`。只改一區的效果另列在 `first_AP`。

**局部位元**　SiLU 輸出分兩路，投影繼續用原位元，掃描另取較高位元的碼值。兩路均從同一個 INT32 來源直接編碼。比較 SiLU 至掃描、輸出投影至殘差相加各自用 A8，兩路同時用 A8，及兩路只增加 1 bit。另測掃描合併後、整個掃描輸入與合併後、SS2D 殘差相加後使用 A8。原本就是 A8 的 3 列用於重現核對。此項在看到 A4 結果後增測。

**Transformer 分組**　在 A7 的四區結果出來後，另將 Transformer 內的特徵分成 4 個 QKV 投影輸出、3 個 MLP 激活前輸出、2 個連續正規化的中間結果，以及原本採細分組的 18 個位置。前 9 處原本每 16 通道共用一個 INT16 步階，合計 288,768 個特徵值。分別改為每 8、4 或 2 通道共用一步階，仍維持所有碼值在該輪位元。A7 另測各子組、局部 A8 和 INT32。這些選項取自同一個驗證集上的結果，不能當成獨立確認。表內的 `vs_pose8_delta` 固定該列 YOLO 人框，只把 MambaPose 換成原主表 A8 作為比較基準。

**末端正規化**　根據前一組結果，把連續正規化之間的兩個輸出再拆開。依執行順序，第一處是 `pose_interaction.core.within_norm_2` 輸出，第二處是 `pose_interaction.core.within_norm` 輸出。下一個運算都是 LayerNorm。內部運算維持高精度，每處輸出為 17 × 256 個值。A7 單獨測第一處、第二處或兩處同時改動。其他位元只比較兩處一起保留 INT32 或一起改用每 4 通道一組。沿用前一組中兩個完全相同的 A7 條件。

**YOLO**　獨立測試 SiLU 輸出的精度。保留量化碼給 Conv 使用，同時把原計算的 INT32 值交給讀取該輸出的其他分支。沿用原版的 28 種 COCO 輸入形狀，重新偵測並建立人框。另用 BBAT 驗證集 683 張與 MLB 測試集 408 張核對球與球棒的框 AP。MLB 僅作既定模型的報告。修改 MambaPose 不會改動 YOLO 偵測結果。只有 [combined.csv](combined.csv) 使用改過的 YOLO 人框進行姿態評估。

## 數字怎麼讀

- 姿態差值在同一組 5,000 個影像 ID 上配對重抽 10,000 次，seed 為 1213。偵測 AP 重抽 2,000 次，seed 為 1229。BBAT 使用 258 個來源群組，COCO 與 MLB 按影像抽樣。
- 95% 區間取配對差值的第 2.5 與 97.5 百分位。涵蓋 0 表示尚無明確方向。AP 有離散的召回率取樣門檻，個別點估計可能落在百分位區間外。這些區間沒有校正多重比較，分區和局部位元結果屬於探索，尚未經獨立姿態資料集驗證。
- 逐筆相同需同時滿足全部人框、17 個關節的整數座標、選格和分數相等。位移用 NMS 前的裁切座標，將整數座標差除以 128 再取歐氏距離。全體數字包含低信心預測，另列固定基準信心至少 0.5 的子集。位移只反映預測改變，對標註的準確度請看 AP 或 PCK。
- 成本以每處寫入一次為假設，累計單一人框經過所有層的特徵值及步階。INT32 直接計 32 bit。局部提高位元列出替換原值和額外保存掃描版本的兩種估算。未含暫存器、對齊、重讀和緩衝區重用，無法據此推算峰值顯存或加速比。GPU 實驗使用整數容器，尚未實作硬體低位元打包。

## 重現指令

在專案根目錄執行。需要原實驗的兩個環境與 `.work/activation` 快取。每個 GPU 階段都使用專案鎖，已完成的推論會核對設定和雜湊後沿用。CPU 評分可在該階段狀態檔建立後加上 `--follow` 同步處理。

```bash
A=uxin_data/activation/code
M=.work/mambapose/.venv/bin/python
Y=.work/yolo/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.work/activation/mpl"
for scope in fx fxcontext
do
  "$M" -B "$A/fx_pose.py" "$scope"
  CUDA_VISIBLE_DEVICES='' "$M" -B "$A/fx_pose.py" "$scope" --score
done
for script in fx_regions fx_lite fx_focus fx_norm
do
  "$M" -B "$A/$script.py"
  CUDA_VISIBLE_DEVICES='' "$M" -B "$A/$script.py" --score
done
"$Y" -B "$A/fx_det.py"
CUDA_VISIBLE_DEVICES='' "$Y" -B "$A/fx_det.py" --score
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/person_crops.py" fxdet7 fxdet6 fxdet8 fxdet5 fxdet4
CUDA_VISIBLE_DEVICES='' "$Y" -B "$A/fx_intervals.py" coco
CUDA_VISIBLE_DEVICES='' "$Y" -B "$A/fx_intervals.py" sports
"$M" -B "$A/fx_pose.py" fxdet
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/fx_pose.py" fxdet --score

python3 -B "$A/fx_tables.py"
python3 -B "$A/fx_tables.py" --branches
python3 -B "$A/fx_tables.py" --focus
python3 -B "$A/fx_tables.py" --norm
python3 -B "$A/fx_decompose.py"
python3 -B "$A/fx_system.py"
python3 -B "$A/fx_figures.py"
python3 -B "$A/fx_book.py"
python3 -B "$A/fx_verify.py"
```
