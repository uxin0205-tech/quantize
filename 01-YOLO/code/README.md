# YOLO 程式怎麼讀

[回到 YOLO](../README.md) · [執行環境與路徑](../../03-Combined/code/README.md)

| 研究步驟 | 建議先看 | 可回答的問題 |
|---|---|---|
| 1. 原始整數網路 | [s16_integer.py](01-baseline/s16_integer.py) | 骨幹與輸出頭的整數運算如何實作？ |
| 2. 分區壓縮 | [s16_search.py](02-quantization/s16_search.py)、[s16_study.py](02-quantization/s16_study.py) | 怎樣找出四區配置？ |
| 3. 人框 QAT | [yolo.py](03-crop-qat/yolo.py) | `capture` 取特徵，`fit_layer` 比較等權、正確尺度與錯配，`train` 更新權重與倍率。 |
| 4. 串接驗證 | [system_detect.py](04-evaluation/system_detect.py)、[analysis.py](04-evaluation/analysis.py) | 如何在相同 5,000 張圖片上重算人框與姿態分數？ |
| 5. 誤差診斷 | [geometry.py](04-evaluation/geometry.py)、[roi_paths.py](04-evaluation/roi_paths.py) | 邊界變化經裁切與座標映回後造成多少影響？ |
| 6. 融合區 QAT | [設計](05-fusion-qat/)、[聯合訓練](05-fusion-qat/joint.py) | 只調步階、只調權重或聯合訓練時，如何比較人物加權？ |
| 7. 人框校正 | [標註檢查](06-calibration/labels.py)、[重測](06-calibration/) | 多邊形標註如何轉成人框？修正前後如何比較？ |
| 8. 從全 W8 逐步選型 | [重現說明](07-stepwise/)、[逐區比較](07-stepwise/screen.py)、[兩位元對照](07-stepwise/matched.py) | T、等距、LSQ、三元等方法在相同起點下效果如何？ |

本機以 YOLO 虛擬環境讀取偵測器。完整串接的姿態評分使用 MambaPose 環境。分組校準與碼表搜尋程式放在[共用方法](../../03-Combined/code/02-comparisons/)。

## 1227 追加驗證

[四折留出](03-crop-qat/check_crop.py) 使用快取特徵比較加權方式。[人框投影](03-crop-qat/projection_study.py) 比較編碼與輸出倍率的更新方式。[人工框核對](04-evaluation/label_geometry.py) 比較 25 組都命中的標註。 [模組還原與執行方式](../../03-Combined/code/README.md)
