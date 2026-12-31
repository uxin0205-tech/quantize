# YOLO 逐區量化怎麼重現

想看數字可直接開啟 [逐區報告](../../stepwise.md) 或 [離線比較頁](../../stepwise.html)。本目錄保留實驗程式，舊有的搜尋和 QAT 程式維持原狀。

## 從全 W8 開始

先測骨幹。骨幹選好後固定它，再測融合區、人框頭、球類頭。三條路線各從全 W8 出發，後面的區域一律先保持 W8。相同權重和相同影像視角的測量可以共用，每一步都保存起點和完整排名。

| 想查什麼 | 先看哪裡 |
|---|---|
| 為什麼選這個方法 | [design.py](design.py) 定義候選、指標與平手規則。[screen.py](screen.py) 實際逐區替換。[plan.py](plan.py) 重新計算排名並鎖定正式比較。 |
| 容量怎麼取捨 | [trade.py](trade.py) 列出容量和八項退步限制。[budget.py](budget.py) 重測前段、交叉組合兩個頭，封裝各份權重，再跑一次完整入圍者。 |
| 權重怎麼做 | [calibration.py](calibration.py) 從同一份模型建立 47 組壓縮權重。[diagnostics.py](diagnostics.py) 用 CPU 重讀每個矩陣，獨立核對誤差。 |
| 2 bit 能不能用 | [matched.py](matched.py) 固定每步起點和最終配置，交叉測試三元或四階、有無跨組補償。[codec.py](codec.py) 限定 YOLO 的 2 bit 解碼格式。 |
| 怎麼計算容量 | [capacity.py](capacity.py) 裁去其餘人框類別、實際打包並逐位元組還原整份權重。 |
| 哪些特徵真的存成 INT8 | [storage8.py](storage8.py) 實作特徵儲存。[boundary.py](boundary.py) 固定權重，另測跨層、中間特徵和注意力雙符號。 |
| 資料有沒有重複 | [splits.py](splits.py) 以解碼後像素比較九個子集。[sensitivity.py](sensitivity.py) 核對重複影像的標註，保留原分數再補做去重測試。 |
| 串接後怎麼評 | [validate.py](validate.py) 打包、取框、裁切、執行姿態模型和球類評分。[replay.py](replay.py) 僅捕捉固定形狀的計算，先逐位元組比較全 W8 的 5,000 張人框輸出。 |
| 信賴區間與證據 | [outcomes.py](outcomes.py) 以影像為單位配對重抽樣。[verify.py](verify.py) 用標準函式庫重算公開資料中的排名與區間。 |
| 原本 QAT 也有算嗎 | [prior.py](prior.py) 核對五種融合區訓練的 15 份原始紀錄，單獨比較三次平均和每個種子是否達標。 |

## 容量實驗和方法比較如何分工

三條逐區路線用來比較量化方法。自由路線每區都看 47 個候選，兩條固定位元路線則只在同位元內比較。前一區的第一名會改變下一區看到的輸入，所以不同路線的單區損失不能直接相加。

容量實驗會再放回一些較省的骨幹和融合區方法。下游任務各自以同視角的全 W8 為基準。先對各任務分別計算原圖與翻轉圖的正向退步，再以 65% 和 35% 加權。每組以八項中最大的加權退步代表風險。

| 限制什麼 | 如何選 |
|---|---|
| 最大退步 0.5、1、2、3 點 | 在限制內找最小的實際 YOLO 部署檔。同樣大小先看最大退步，再看綜合損失。 |
| YOLO 容量為 W8 的 2/3、3/4 以內 | 比較符合限制的配置，先看最大退步，再看位元組數與綜合損失。 |

相同骨幹和融合區的兩個頭沒有互相輸入。用同一組影像測出的分支成績可以交叉組合，完整權重則每組獨立打包。入圍後停用特徵快取，重跑整個模型，核對原圖和翻轉圖的八項成績，才會進入正式串接。1 點限制的入圍配置用作 activation 比較的固定權重。

開發選型與正式比較使用不同資料。報告另外讓讀者從已驗證的配置中查找符合各種條件的最小檔案。預設範例要求 Pose AP 比 70.941 最多退 0.5 點，八項正式指標各比全 W8 最多退 1.5 點。這是部署取捨的假設，與開發集門檻分開。

## 閱讀或核對公開結果

在儲存庫根目錄執行以下指令。核對公開結果不需要 GPU、私人模型或資料集。

```bash
python3 -B quantize.py stepwise
python3 -B quantize.py verify
```

## 使用原始實驗環境重跑

這段只適用於具備原始資料及模型的研究機。依照[環境說明](../../../03-Combined/code/README.md)還原目錄。準備相同的 system、YOLO 和 MambaPose 虛擬環境、既有全 W8 部署包、修正多邊形標註後的校正統計、原始開發集和正式評分紀錄。程式會比對來源、校正影像與程式雜湊。公開資料包只提供評分證據。

以下順序使用既有目錄繼續實驗。正式比較會先鎖定三條路線，再做兩位元、去重及 activation 對照。已完成的工作會核對紀錄後沿用。要從零重新測量，請使用獨立工作目錄並保留原研究資料。

```bash
python3 -B quantize.py prepare
cd .work/quantize
../yolo/.venv/bin/python -B -m stepwise.runner yolo calibration
CUDA_VISIBLE_DEVICES='' ../yolo/.venv/bin/python -B -m stepwise.splits
CUDA_VISIBLE_DEVICES='' ../yolo/.venv/bin/python -B -m stepwise.diagnostics
../yolo/.venv/bin/python -B -m stepwise.runner yolo screen
../yolo/.venv/bin/python -B -m stepwise.queue
CUDA_VISIBLE_DEVICES='' ../yolo/.venv/bin/python -B -m stepwise.capacity
CUDA_VISIBLE_DEVICES='' ../mambapose/.venv/bin/python -B -m stepwise.outcomes
python3 -B -m stepwise.publish
```

[runner.py](runner.py) 使用和先前實驗相同的 GPU 鎖。開始前連續兩次檢查閒置狀態，每次只啟動一個工作，限制 PyTorch 配置器至 8 GiB。執行中若出現其他 GPU 計算程序，會終止自己的子程序並保留已完成紀錄。檢查間隔內仍可能短暫共用 GPU。重新執行同一個指令可從已驗證的輸出接續。

[queue.py](queue.py) 在前景循序處理 GPU 工作。兩位元補測、W8 核對和去重評估期間，另以低優先權 CPU 程序量測容量，不使用 GPU。使用 `--eager` 可直接跑原有的逐張偵測流程。完整進度在 `runs/final06/stepwise/jobs/`。系統的人框、裁切與姿態證據沿用 `runs/final06/system/` 的評分位置，以 `seq` 開頭的名稱隔開本次工作。

## 讀數字時請區分三件事

1. 開發集損失愈低愈好，正式 AP 愈高愈好。不能拿開發人框 AP 直接和串接 Pose AP 相減。
2. 2 bit 三元權重只使用三個不同的數值。四階的第四個碼值需要用資料學習。兩者都會占用尺度、偏置和封裝欄位，實際容量請看部署權重檔。
3. 原動態 A8 描述卷積乘法的輸入。中間特徵、尺度、注意力運算與累加器另有格式。資料表中的模型大小不包含運算時的特徵記憶體。
