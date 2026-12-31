# YOLO × MambaPose 如何做四區整數量化

## 從哪裡開始

**[最新實驗總覽](uxin_data/README.md)** 收錄 YOLO C6 / H5 / C7 / H6 與 MambaPose N5 / N6 / H5 / N7 的分區選擇、QAT 和 activation 比較。查看新結果時，請使用下表的入口。

| 目的 | 入口 |
|---|---|
| 選擇兩個模型各自的 A8 至 A4 | [互動選擇表](uxin_data/activation/widths/index.html) · [判讀和硬體取捨](uxin_data/activation/widths/README.md) · [折線圖](uxin_data/activation/widths/figures.pdf) · [數值表](uxin_data/activation/widths/tables.xlsx) |
| 比較權重和訓練方式 | [YOLO](uxin_data/yolo_coco/README.md) · [MambaPose](uxin_data/mamba_readout/README.md) · [PTQ 與 QAT 串接](uxin_data/mamba_qat/README.md) |
| 重跑單張影像或整套評估 | [簡化版 activation](uxin_data/activation/widths/METHODS.md#重現方式) · [整數模型與串接](uxin_data/mamba_qat/models/README.md) |

本機的 `.work/README.md` 列出工作目錄、已清理的中間檔和舊裁切的還原方式。`.work/quantize` 及 `.work/system` 內有推論和計分程式，整個資料夾需保留。`.cache` 另存早期報告和環境快照。

## 早期四區研究

下方報告使用當時的權重組合和評估流程。根目錄的 `index.html`、`01-YOLO`、`02-MambaPose` 和 `03-Combined` 都屬於這一輪。

<!-- study27 files -->
[**四區圖解與研究結果 PDF**](03-Combined/summary.pdf) · [離線互動報告](index.html) · [Excel 實驗表](03-Combined/study.xlsx) · [75 次 QAT](03-Combined/data/QAT.csv) · [完整研究資料包](03-Combined/data/study.zip)
<!-- end study27 files -->

[**01　YOLO 怎麼選骨幹、融合區與兩個輸出頭**](01-YOLO/)　→　[**02　MambaPose 怎麼分開測 SS2D 與 Transformer**](02-MambaPose/)　→　[**03　兩個模型接起來值不值得**](03-Combined/)

<!-- guide intro -->
## YOLO 和 MambaPose 實際做了哪些量化？

從同一套姿態系統出發，把 YOLO 和 MambaPose 各分成四區，測試不同的權重位元與量化方法，再用 5,000 張 COCO 影像測完整串接。這一輪採用的組合是 **YOLO 7/4/7/7 加 MambaPose 6/4/6/7**，Pose AP 為 **70.663**，比原系統 70.941 低 0.278 點。兩份權重共 22.813 MB，比雙 W8 小 26.74%。

![兩個模型的四區、各區方法和人框到 17 個關節的路徑](03-Combined/figures/how-it-works.svg)

### 哪些是原本就有的？

沿用原系統的模型、資料流程和評分程式。從原有的 yolo_quantize 載入等距、二次冪和可學步階量化器，讓兩個模型都能用 W4、LSQ4、SD4、LSSD4 做對照。

### 實驗中多做了什麼？

逐區比較碼值如何分配、哪些輸入值得優先保護、不同組的誤差能否相互補償。再把候選放回整個模型，做容量篩選、第二次驗證和量化感知訓練。最後分別檢查人框、球類、關節、權重容量與查表成本。

### 這次重讀紀錄又補了什麼？

核對 YOLO 的 449 筆和 MambaPose 的 1,180 筆開發配置，從整數檔重算 216 個矩陣的分布與局部誤差。再用 16 組單區實驗檢查能否靠誤差選到第一名，並重做串接的影像配對比較。這些是對既有實驗的分析，配置筆數包含共用權重的紀錄。

> 實際搜尋保留多個候選再組合。下文逐區解說時，每一欄都標出固定條件。只有完整配置通過的測試，才能算該組合的成績。
<!-- /guide -->

<!-- guide basics -->
## 同樣是 4 位元，方法差在哪裡？

每個權重只能用 16 種代碼表示。先用代碼找出數值，再乘上該組共用的步階。例如用整數單位表示，目標是 37，步階是 10，最近的等距碼是 4，還原為 40。若步階改成 9，同一個碼就還原為 36。

![等距、二次冪和依區域學得的 4 位元碼表](03-Combined/figures/code-values.svg)

| 方法 | 改什麼 | 實際操作 |
|---|---|---|
| W4 | 固定等距格 | 選分組步階，取最近整數，限制在 −8 到 7 |
| LSQ4 | 學步階 | 原權重固定，擬合步階 24 步，保留較佳整數投影 |
| SD4 | 改碼值 | 零和正負二次冪，最遠到 ±64，零有兩個代碼 |
| LSSD4 | 改碼值並學步階 | 沿用 SD4，再擬合分組步階 24 步 |
| J4、H4 | 考慮輸入特徵 | 等距格，H4 再用其他組的誤差修正當前組 |
| N4、T4 | 學非等距碼表 | 每區共用一張碼表，T4 再做跨組修正 |

**PTQ** 用現有模型與校正資料決定量化參數。**QAT** 在前向就模擬部署會遇到的取整，讓模型在這個限制下繼續學習。表中的 LSQ4 只短程擬合尺度，後文另列放開權重和步階的訓練。

> 字母是本研究的簡寫。F4 在 YOLO 表示固定步階的特徵校正，在 MambaPose 則用重點位置加權的非等距碼表。位元數相同，操作仍可不同。
<!-- /guide -->

<!-- guide scores -->
## 三種分數，各回答一個問題

**最終看 Pose AP。** 每張影像先由 YOLO 找出人物，再裁成 192 × 256，交給 MambaPose 預測 17 個關節，映回原圖評分。發現人、裁切正確與關節位置都會影響結果。

| 要回答的問題 | 固定的輸入 | 判斷方式 |
|---|---|---|
| YOLO 換一區，哪個任務受影響？ | 棒球、人物與 MLB 開發資料 | 綜合損失越低越好，人框 AP 越高越好 |
| 同一個人框內，哪個姿態模型準？ | 567 張圖、1,461 個標註框 | 標註框 AP 越高越好 |
| 兩個模型放在一起如何？ | COCO val2017 全部 5,000 張 | 用 YOLO 預測框算完整 Pose AP |

![分辨人框、標註框姿態、串接姿態三類數字](03-Combined/figures/scoring.svg)

### 怎麼知道是某一區造成的？

先固定其餘三區，再只換一區。如果比較的是 MambaPose，還要固定 YOLO 給出的同一批人框。換 YOLO 時則固定姿態模型，讓每個偵測器各自產生人框，漏掉的人也會影響最後分數。

### 怎麼決定留哪個？

先在指定容量內選候選，再做第二次檢查。YOLO 另外看水平翻轉，MambaPose 另外看 586 張影像、1,654 個標註框。最後才看 5,000 張的完整串接、三次訓練的差異和其他任務的代價。

### 四個數字沒告訴你的事

四個數字只代表矩陣權重位元。特徵主要用動態 INT8，SS2D 狀態、部分函數表和座標用 INT16，累加與定點縮放依需要用更寬的整數。訓練時的梯度、離線分析和評分另計。已稽核的整數推論核心不保留浮點權重。

> 固定標註框可隔離定位能力。早期固定外部人框的 71.927 和開發階段約 79 的 AP，都不能拿來與 70.941 排名。
<!-- /guide -->

## 依序看三個實驗

| 章節 | 先看這個例子 | 接著核對 |
|---|---|---|
| [01　YOLO](01-YOLO/) | 骨幹原圖選 C7，為什麼翻轉後改選 T7？ | [四區排名](01-YOLO/figures/one-region.svg) · [10 種融合區方法](01-YOLO/history/fusion.csv) |
| [02　MambaPose](02-MambaPose/) | 三個單區第一名合在一起，為什麼輸給三區 T4？ | [固定條件](02-MambaPose/data/region-tests.csv) · [SS2D 的兩批資料](02-MambaPose/figures/selection.svg) |
| [03　一起評估](03-Combined/) | 換同一個姿態模型，為什麼兩個 YOLO 的結果方向相反？ | [配對圖](03-Combined/figures/paired-path.svg) · [查表怎麼省 31.53%](03-Combined/figures/lookup.svg) |

**想自己試換一區**，下載 [index.html](index.html) 後在瀏覽器開啟。進入 YOLO 或 MambaPose，選一區看候選，再把其中一個設為新起點。表中只顯示實際測過的配置。也可以在 [Excel 總覽](03-Combined/study.xlsx)點「分區和方法」看八個區域，再到「初篩」或「決選」固定三欄。用「選法驗證」回看權重誤差能否預測任務排名。點每張表左上的標題就能回到總覽。

**想知道為什麼要測這些方法**，先看[同樣六個候選的排序](03-Combined/figures/screening.svg)，再看[候選最多擴至 21 個時的結果](02-MambaPose/figures/error-ranking.svg)。兩張圖共用既有紀錄，示範輸入特徵能幫什麼忙、哪些選擇仍要實測。

**看到好幾個 LSQ4 分數**，可看[同一個種子的九格串接圖](03-Combined/figures/paired-example.svg)。把 YOLO 放在每一列、MambaPose 放在每一欄，就能找到兩邊都還沒補訓，以及只換其中一邊的成績。

**想知道補訓值不值得**，先看[兩種量化起點的差距](03-Combined/figures/starting-points.svg)。MambaPose 的等距組和非等距組都練 392 步後，平均差距從 3.561 縮到 0.147 AP。再看[固定整數碼或讓它換碼](02-MambaPose/figures/primary.svg)，比較同樣步數下不同更新方式的差異。

## 後續實驗與完成狀態

<!-- study27 results -->
### 實驗結果總覽

已完成 [215 個步驟](03-Combined/data/1227/jobs.csv) 與另外 14 步校正補測。共 181 筆 COCO 姿態評分，含 178 筆整數串接、2 筆固定原版人框及原版對照。另有 22 筆 OCHuman 外部評分。兩套資料分開比較。

![完整 COCO 串接的容量與精度](03-Combined/figures/frontier.svg)

按方法彙整後，整數串接的最高 Pose AP 是 70.779，使用 融合區人物加權 搭配 6/4/6/7，兩個封裝共 20.756 MB。這是觀察到的排序，不能直接解讀成優於其他方法。

**YOLO**　權重與步階聯合訓練的串接 Pose AP 為 70.659，比原 LSQ4 的 67.487 改變 +3.172 點。和只學步階相比，差 +0.142 點，98.75% 區間 [−0.046, +0.504]，區間涵蓋零，方向仍不確定。人物加權相對移位對照差 +0.162 點，98.75% 區間 [−0.130, +0.380]，區間涵蓋零，方向仍不確定。 人物加權的單次 71.244 需要和三次結果及 MLB 球 F1 一起看。

**MambaPose**　非等距碼表固定整數碼、只調倍率，三次平均 Pose AP 為 70.255。讓權重按矩陣平均格寬移動並調倍率，相對鎖碼差 −0.158 點，99% 區間 [−0.500, −0.009]。兩區局部格寬比平均格寬多 0.057 點，比移位對照多 0.045 點，這兩個 99% 區間都涵蓋零。

**外部驗證**　固定精簡版 YOLO，在 OCHuman 的人體尺度監督減向量監督為 −0.007 點，95% 區間 [−0.057, +0.080]，區間涵蓋零，方向仍不確定。排除與驗證集重疊的影像 1194 後，平均差為 −0.006 點。

**兩者串接**　在相同的等距起點下，兩邊各自完成聯合訓練後一起替換，差 +6.379 點，97.5% 區間 [+5.660, +6.786]，區間全在零以上。相對精簡版，換成新融合區和兩區局部格寬，差 −0.341 點，97.5% 區間 [−0.745, −0.093]，區間全在零以下。

12 項主要比較中，2 項區間全為正、2 項全為負，8 項涵蓋零。各研究問題分開校正。涵蓋零不足以證明兩種方法等效。 [所有預定比較及逐種子差值](03-Combined/data/1227/contrasts.csv) · [獨立整理的創新與限制](03-Combined/innovation/)

表中已整合原有與後續實驗，相同起點僅計一次。
<!-- end study27 results -->

## 論文、資料與程式

[研究貢獻與反例](03-Combined/innovation/) · [評分及實驗方法](03-Combined/methods.md) · [完整串接成績](03-Combined/data/AP.csv) · [部署檔案說明](03-Combined/deployment/) · [程式入口與重建步驟](03-Combined/code/)

本機可用 `python3 quantize.py status` 查進度，`python3 quantize.py verify` 驗證資料。程式與權重身分記錄在[模型核對程式](03-Combined/code/04-queue/protocol.py)，原始影像、權重、環境及訓練快取留在本機。
