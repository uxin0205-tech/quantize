# MambaPose 程式怎麼讀

[回到 MambaPose](../README.md) · [執行環境與路徑](../../03-Combined/code/README.md)

| 研究步驟 | 建議先看 | 可回答的問題 |
|---|---|---|
| 1. 原始整數網路 | [m04_integer.py](01-baseline/m04_integer.py)、[m04_tables.py](01-baseline/m04_tables.py) | 如何建立整數推論與非線性表？ |
| 2. 分區校準 | [m04_search.py](02-quantization/m04_search.py)、[m04_lsq.py](03-vector-qat/m04_lsq.py) | 哪些分區需要更高位元？如何擬合倍率？ |
| 3. 向量基準 | [m04_qat.py](03-vector-qat/m04_qat.py)、[site_train.py](03-vector-qat/site_train.py) | 如何訓練學生模型及比較選格？ |
| 4. 座標 QAT | [coordinate_plan.py](04-coordinate-qat/coordinate_plan.py)、[coordinate_loss.py](04-coordinate-qat/coordinate_loss.py)、[coordinate_train.py](04-coordinate-qat/coordinate_train.py) | 如何建立 8 種對照與 3 個種子？ |
| 5. 正式評分 | [system_pose.py](05-evaluation/system_pose.py)、[coordinate_results.py](04-coordinate-qat/coordinate_results.py) | 如何回到 B1、Joint4 整數推論，再計算配對區間？ |

固定精簡版 YOLO 可比較姿態訓練方法。更換平衡版偵測器時，請參照[移轉驗證](../../03-Combined/code/01-pipeline/extension_pose.py)。

## 其他壓縮試驗

這兩區保留前期研究的程式，不需用來啟動建議部署版。

- [低位元權重與封裝](06-compression/) 包含 2 位元、分組倍率、選表、方向位元、成對編碼及固定容量測試。先從各目錄的 `*_study.py` 看設計，`*_report.py` 看指標。
- [啟用值](07-activations/) 包含範圍校準、位元壓縮與推論驗證。對照[權重、輸入與跨層特徵](../history/README.md)理解所節省的是哪一部分。

## 1227 追加驗證

[OKS 門檻分析](05-evaluation/pose_bands.py) 使用既有配對紀錄，在 CPU 拆開 10 個 OKS 門檻。分析保留每個訓練種子的結果。 [模組還原與執行方式](../../03-Combined/code/README.md)
