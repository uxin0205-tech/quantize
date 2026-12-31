# A8 至 A4 的配對實驗與重現方式

[實驗結果](README.md) · [互動選擇表](index.html) · [初版的資料、權重與評分方法](../METHODS.md) · [執行環境](../code/README.md)

## 固定條件

使用 [YOLO C6 PTQ](../../yolo_qat/models/runtime/models/c6ptq.qms) 和 [MambaPose PTQ](../../mamba_qat/models/runtime/models/ptq.qms)，權重、乘數、偏置、INT16 查表及所有後處理保持一致。啟動時會核對兩個 QMS、還原後的權重、查表和標註摘要。模型內部代號 `vp6` 在報告稱為 C6。

每個 YOLO 位元都使用前一輪實際推論的整數結果和 RGB 裁切。COCO val2017 5,000 張原圖，不翻轉，人物框門檻 0.25。YOLO 位元不同時重新取用對應的人框。固定 YOLO 後，所有 MambaPose 版本都用相同的人物、座標轉換及裁切。[偵測紀錄](detector_audit.csv) 含 `uniform` 和只量化卷積輸入的 `input` 兩組，姿態主表一律接 `uniform`。

[偵測表](detectors.csv) 的 `person_AP`、`ball_AP`、`bat_AP` 來自 COCO 的人、運動用球和棒球棒。`bbat_ball_AP` 和 `bbat_bat_AP` 來自 BBAT 全部 683 張驗證圖，是本次比較的棒球指標。另附 MLB 408 張測試圖的球 AP，沒有用它來選位元。姿態採 COCO OKS AP，另列 AP50、AP75、[逐關節 PCK](simple_joints.csv) 和[有球或球棒畫面中的所有人物](simple_sports.csv)。

## 哪些欄位隨著位元改變？

| 項目 | 簡化版 |
|---|---|
| Weight | 固定兩份 PTQ |
| Conv / Linear Input | 各模型所選的 A8 至 A4 |
| 層間特徵、激活函數輸出、殘差儲存 | 與該模型碼字同位元 |
| SS2D 輸入、輸出和方向特徵 | 與 MambaPose 碼字同位元 |
| 步階儲存 | 一般 INT16，3 處下採樣與 7 處 SS2D 固定 INT32 |
| 乘加累積、偏置、正規化內部和注意力運算 | 沿用既有高精度整數運算 |
| SS2D 遞迴狀態 | INT16 |
| 原圖、座標、解碼及評分 | 保持原流程 |

在每個位置或 token 依通道分組。令 `L = 2^(b-1) − 1`，每組計算 `s = max(1, ceil(max(abs(x)) / L))`，依步階格式限制範圍。將 `x / s` 就近取整，正好一半時取偶數，再限制到 `[−L, L]`。特徵已經符合下一個矩陣的格式時直接沿用，只有格式不同時才重編碼。

YOLO 每 8 通道一組。MambaPose 沿用原先能整除通道數的分組，保留 18 處 Transformer 每 2 通道共用步階，另把 `model.model.base.head.tokenpose.pose_interaction.core.within_norm` 的輸出改為每 4 通道共用。三版均使用同樣的分組，各自跑完 5 × 5 配對。A8 至 A4 的碼字位元與步階的位元是兩個不同欄位。

| 表 | 記錄名稱前綴 | 步階格式 |
|---|---|---|
| [簡化版](simple.csv) | `slite`，YOLO A7 沿用 `w4n` | 一般 INT16，固定 10 處 INT32 |
| [一般版](literal.csv) | `w4s` | 另把 Transformer 的 18 處步階擴成 INT32，共 28 處 |
| [延伸版](selection.csv) | `w4x` | 同樣 28 處，其餘 INT16 在超過 32,767 時用負值表示 32 倍單位，細節見初版方法 |

簡化版的 10 個例外按位置固定。保留 INT32 步階的位置、每組通道數、碼字和沿用狀態見 [A7 全部 530 個位置](layout_a7.csv)。[步階消融](wide_steps.csv) 中 `sback`、`sscan`、`splain` 各自移除前 3 處、後 7 處和全部 10 處寬步階。`w4b` 把 18 處分組改回每 16 通道一組。`stwo` 則以簡化版為基礎，改成末端每 2 通道一組。

## 計數與配對差值

- 完整 COCO 比較涵蓋 144 個不重複的串接結果。新增 94 組，共推論 998,924 個人物裁切。其餘 50 組為先前的 `compact` 和 `grouped` 兩種末端 16 通道對照。各表有共用結果，不能把列數直接相加。[主要紀錄](pose_audit.csv) · [固定步階紀錄](static_audit.csv) · [配對差值](paired.csv)
- Pose AP 以影像為單位做 10,000 次配對重抽，種子 1213。偵測 AP 做 2,000 次，種子 1229，COCO 和 MLB 按影像，BBAT 按 258 個來源群組。取差值分布的第 2.5、97.5 百分位。差值單位是 AP 點。這些探索性區間沒有校正多重比較，包含 0 不代表已證明等效。
- [CrowdPose 驗證](crowdpose.csv) 獨立使用 2,000 張圖的 7,074 個標註人框，15 種配置各推論一次。核對原始裁切、排序和參考模型分數後，比較兩套資料共用的左右肩、肘、腕、髖、膝、踝，共 64,061 個有效關節。以人框較長邊的 10% 或 5% 為命中半徑，按影像配對重抽 10,000 次，種子 1220。[核對紀錄](crowdpose_audit.csv)

## 如何估算寫入量

每個新編碼的 activation 假設寫入一次。YOLO 記錄 163 個特徵位置和 152 個矩陣輸入，扣掉 150 個直接沿用的位置，剩 165 處。MambaPose 為 152 + 63 − 57 = 158 處。各位置按實際呼叫次數統計碼值，不重複計入沿用的輸入。

每組有 `g` 個 `b` 位元碼值，步階為 `s_bits` 位元。逐組對齊的寫入量為 `ceil(g × b / 8) + s_bits / 8` bytes。緊密打包時省去向上取整，INT8 容器則改為 `g + s_bits / 8` bytes。用雙 A8 的 11,021 個人框除以 5,000 張圖，固定每張 2.2042 人，避免因漏偵測而高估節省量。

每張圖的 MB 估計為 `(YOLO 每張 bytes + 2.2042 × MambaPose 每人 bytes) / 1,000,000`。這是中間特徵累計寫入量，沒有納入讀回次數、片上融合、匯流排對齊、峰值 RAM、耗電或延遲。模型內部使用 INT8 容器模擬指定碼值，部署若沿用 INT8 容器就不會自動縮小。

[A7 打包參考程式](../code/width_pack.py) 將每 8 個有號碼值的低 7 位放入一個 56 bit 字，首值占最低 7 位，解碼時還原符號。16 通道組使用兩個字，較小組仍用逐值一個 byte。CPU 用 10,000 個字和參考整數結果核對。GPU 在 28 個輸入尺寸各取一張，必須先解包才繼續運算。逐值核對碼值、保留的 73 筆人物候選和 58 筆球類候選，另將 73 個人物裁切的整數姿態輸出逐一與原檔比較。[打包測試紀錄](packing.json)

## 重現方式

從專案根目錄執行，使用本機原有模型、資料、整數引擎及 GPU 排程。單張測試可以直接執行以下指令，輸出路徑需為新檔案。換成 `--input /path/to/file.jpg` 可處理自己的影像。加入 `--pose-bits 8` 就能只改 MambaPose。指定 COCO ID 時會核對同一組批次預測。

```bash
A=uxin_data/activation/code
M=.work/mambapose/.venv/bin/python
"$M" -B "$A/replay_image.py" --scope simple --bits 7 --coco-id 43816 --output /tmp/pose-simple-a7-43816.json
```

[初版流程](../code/README.md)已建立的 `uniform` 和 `input` 偵測、評分、人物裁切、`compact` 和 `grouped` 交叉表是本次輸入。GPU 階段可以沿用既有完整檔案。若只是讀圖表，無需執行這些指令。

```bash
set -e
A=uxin_data/activation/code
M=.work/mambapose/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.work/activation/mpl"
for stage in widths widthhw
do
  "$M" -B "$A/width_sweep.py" "$stage"
  CUDA_VISIBLE_DEVICES='' "$M" -B "$A/width_sweep.py" "$stage" --score
done
"$M" -B "$A/width_static.py"
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/width_static.py" --score
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/width_crowd.py" --prepare
"$M" -B "$A/width_crowd.py"
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/width_crowd.py" --score
CUDA_VISIBLE_DEVICES='' "$M" -B "$A/width_pack.py" --test
"$M" -B "$A/width_pack.py"
python3 -B "$A/width_tables.py"
python3 -B "$A/width_plots.py"
python3 -B "$A/width_book.py"
python3 -B "$A/width_page.py"
python3 -B "$A/width_verify.py" --bundle
python3 -B "$A/verify_release.py" --write
```

若要核對既有發布檔案，直接執行最後兩個程式，省略 `--bundle` 及 `--write`。[核對程式](../code/width_verify.py)會從各次結果重算比較表、核對來源摘要、圖檔、ZIP、Excel 和離線頁面。[完整檔案摘要](../provenance.json)內的 `runs` 和 `people` 是初版實驗計數，本輪另以兩份紀錄表列出。
