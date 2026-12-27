"""Build the illustrated research report directly from the archive. Linux Pango, Cairo, librsvg."""

import argparse
from pathlib import Path

from study_pdf import GREEN, GREY, INK, LEFT, RULE, WIDTH, Book, W, cr

from .overview import PDF, C, M, Y, decimal, judgment, load_report, options, signed


class Report(Book):
    def __init__(self, study, path):
        super().__init__(study, path)
        self.doc = study
        self.pages = (
            self.overview,
            self.method,
            self.fusion,
            self.people,
            self.repair,
            self.grid,
            self.cell,
            self.ochuman,
            self.pairs,
            self.lookup,
            self.hardware,
            self.shifts,
            self.placement,
            self.conclusion,
        )
        if study.preview:
            self.pages = (self.overview, self.method, self.lookup, self.prior)
            if study.has(C + "/dictionary.svg"):
                self.pages += (self.hardware,)
            if study.has(C + "/1227/shift-rtl.csv"):
                self.pages += (self.shifts,)
            if study.has(C + "/matched.svg"):
                self.pages += (self.placement,)
        cr.cairo_pdf_surface_set_metadata(
            self.surface, 0, "YOLO × MambaPose｜整數量化研究".encode()
        )
        if not study.preview:
            stamp = study.stamp.isoformat().encode()
            cr.cairo_pdf_surface_set_metadata(self.surface, 5, stamp)
            cr.cairo_pdf_surface_set_metadata(self.surface, 6, stamp)

    def begin(self, section, title, brief):
        self.page += 1
        self.names.append(title)
        self.rect(LEFT, 29, 4, 14, GREEN)
        note = "排版預覽" if self.doc.preview else self.doc.stamp.strftime("%Y.%m.%d")
        self.label(LEFT + 10, 28, f"{self.page:02d}   /   {section}", 9.6, GREEN, True)
        self.label(
            W - LEFT,
            28,
            f"SYSTEM  6080a77     /     {note}",
            8.7,
            GREY,
            True,
            align=True,
        )
        self.rect(LEFT, 52, WIDTH, 0.7, RULE)
        tw, _ = self.label(LEFT, 61, title, 20.7, INK, True)
        if tw > WIDTH:
            raise ValueError(title)
        self.y = 99
        self.paragraph(brief, 10.3, GREY, 8)

    def finish(self):
        if not 310 < self.y <= 795:
            raise ValueError((self.page, self.y))
        print("Page", self.page, self.names[-1], round(self.y, 1))
        self.rect(LEFT, 802, WIDTH, 0.8, RULE)
        self.label(LEFT, 809, "YOLO × MambaPose    /    整數量化研究", 8.6, GREY, True)
        self.label(
            W - LEFT,
            809,
            f"{self.page}    /    {len(self.pages)}",
            9.2,
            GREEN,
            True,
            align=True,
        )
        cr.cairo_show_page(self.ctx)

    def plot(self, area, name):
        self.chart(f"{area}/{name}.svg")

    def make(self):
        for page in self.pages:
            page()
        for i, txt in enumerate(self.names, 1):
            cr.cairo_pdf_surface_add_outline(
                self.surface, 0, txt.encode(), f"page={i}".encode(), 0
            )
        cr.cairo_destroy(self.ctx)
        cr.cairo_surface_finish(self.surface)
        if cr.cairo_surface_status(self.surface):
            raise ValueError("Could not save the PDF")
        cr.cairo_surface_destroy(self.surface)

    def overview(self):
        d = self.doc
        self.begin(
            "研究總覽",
            "YOLO 與 MambaPose 的整數量化",
            "YOLO 先找人，MambaPose 再逐人估計 17 個關節。固定 COCO val2017 全部 5,000 張、人物信心門檻 0.25、單張推論與 Joint4，原始串接 Pose AP 為 70.941。",
        )
        self.cards(
            [
                ("平衡版串接 Pose AP", "70.663", "與原版相差 −0.278 點"),
                ("平衡版雙模型容量", "22.813 MB", "相對雙 W8 減少 26.74%"),
                ("指定查表含標頭", "145,443 B", "相對原表減少 31.53%"),
            ]
        )
        self.plot(C, "frontier")
        self.notice(d.ranking())
        self.paragraph(d.peak(), 9.5, GREY, 8)
        self.heading("這份報告怎麼看")
        self.paragraph(
            "先讀第 2 頁的量化方法與共同條件。第 3 至 5 頁看 YOLO，第 6 至 8 頁看 MambaPose，第 9 頁看一起替換兩個模型的效果。第 10 至 13 頁檢查差值表與電路，第 14 頁整理論文能支持的結論。"
            if not d.preview
            else "這是內部排版預覽，採用第一階段實測資料。"
        )
        self.paragraph(
            f"本次彙整 {len(d.runs)} 筆 COCO 評分，其中 {len(d.int_trials)} 筆由整數 YOLO 找人後串接整數 MambaPose。固定原版人框的 2 筆控制組和 1 筆原系統分開處理。更早的 71.927 使用外部人框，未放進這份排名。",
            9.4,
            GREY,
        )
        self.finish()

    def method(self):
        d = self.doc
        self.begin(
            "共同條件與早期實驗",
            "先固定分區，才比較量化方式",
            "兩個模型各分四區。以實際串接結果選取比較對象，再固定另一個模型，換掉要研究的區域。以下配置是部署基準，後面的訓練組另列。",
        )
        self.heading("平衡版的八個區域")
        self.table(
            ["模型", "區域", "權重", "要保留的訊息或精度風險"],
            [
                ["YOLO", "骨幹", "W7", "跨資料來源共用的影像特徵"],
                ["YOLO", "多尺度融合", "W4", "不同解析度特徵合流時的取整誤差"],
                ["YOLO", "人框", "W7", "邊界位移經裁切後放大"],
                ["YOLO", "球與球棒", "W7", "小目標與細長物體的定位"],
                ["MambaPose", "骨幹", "W6", "低位元擾動往後傳遞"],
                ["MambaPose", "SS2D", "W4", "方向掃描與遞迴狀態的飽和"],
                ["MambaPose", "Transformer", "W6", "關節之間的注意力與候選排序"],
                ["MambaPose", "讀出", "W7", "格子選擇及格內座標精度"],
            ],
            [1.25, 1.4, 0.9, 3.8],
            row=18.6,
            sz=9.3,
        )
        self.paragraph(
            "權重位元表示每個矩陣元素的碼值或碼表索引。倍率、偏置及位移也需要空間。整數特徵使用分組或動態尺度，敏感位置可用 INT16，累加、縮放與座標計算按需要擴寬。訓練梯度與評分不受這項推論限制。"
        )
        self.heading("相同位元，換一種取整規則")
        rows = []
        for title, l, r in (
            ("等距 W4", "ynw4", "uniform4"),
            ("原 LSQ4", "ynlsq4", "lsq4"),
            ("SD4", "ynsd4", "msd4"),
            ("學習尺度 SD4", "ynlssd4", "mlssd4"),
            ("特徵感知 F4", "ynf4", "feature4"),
            ("分布與跨組修正 T4", "compact", "table4"),
        ):
            rows.append(
                [
                    title,
                    decimal(d.runs[l + "-w6467"]["AP"]),
                    decimal(d.runs["compact-" + r]["AP"]),
                ]
            )
        self.table(
            ["量化方式", "只換 YOLO 融合區的 Pose AP", "只換姿態前三區的 Pose AP"],
            rows,
            [2.2, 2.32, 2.32],
            6,
            row=19,
        )
        self.paragraph(
            "左欄固定 MambaPose 6/4/6/7，右欄固定精簡版 YOLO。兩欄都用串接 Pose AP，但控制變因不同。SD4 整體替換時，姿態為 57.629。只在 SS2D 採用 SD4 的既有配置為 69.088。",
            9.4,
            GREY,
        )
        self.notice(
            "舊 LSQ4 凍結權重，用特徵能量擬合分組倍率 24 步。後續研究從這份整數封裝開始，同步更新影子權重與步階，兩者的訓練預算不同。"
        )
        self.paragraph(
            "第一階段的人框投影與座標監督共 33 次正式 QAT。後續研究另做 15 次融合區與 27 次姿態訓練。逐次設定、種子和分數可在工作簿查閱。"
            if not d.preview
            else "第一階段共 33 次正式 QAT。",
            9.4,
            GREY,
        )
        self.finish()

    def fusion(self):
        self.begin(
            "01　YOLO   /   融合區",
            "權重與步階需要一起學嗎？",
            "保持 6/4/6/6 與原始骨幹、偏置和輸出頭。固定 192 張擬合圖、64 張檢核圖與教師，訓練融合區 42 個矩陣。每次 4 輪、404 次更新，使用最後一輪。",
        )
        self.plot(Y, "fusion")
        self.plot(Y, "primary")
        self.notice(self.doc.yolo_message())
        self.heading("只學步階也可能改變整數碼")
        self.paragraph(
            "步階決定每個整數碼代表的值，移動量化邊界可能換掉整數碼。只學權重則保留原步階。聯合訓練同時改動兩者，每次前向都採用可封裝倍率。"
        )
        self.paragraph(
            "短測以檢核特徵誤差固定學習率為權重 0.003、步階 0.00075。檢核圖用於選擇設定，不能視為獨立測試資料。",
            9.4,
            GREY,
        )
        self.finish()

    def people(self):
        d = self.doc
        self.begin(
            "01　YOLO   /   任務診斷",
            "找回人物與改善定位要分開計算",
            "人物加權把更多訓練比重放在教師信心高的位置。移位對照保留相同權重分布，將加權圖循環平移半個高度和寬度。兩組都不讀校正標註中的人物框。",
        )
        self.plot(Y, "coverage")
        self.plot(Y, "sport")
        y = json_person(d)
        self.notice(
            "相對原 LSQ4，五組在 OKS 0.50 至 0.70 回升 4.235 至 4.532 點，在 0.75 至 0.95 回升 1.825 至 2.054 點。這項事後分析使用去重後的正式 AP。"
        )
        self.heading("特徵誤差、人框與姿態")
        self.paragraph(
            f"15 次訓練中，檢核特徵誤差與人框 AP 的 Spearman 相關係數為 {signed(y[0][1])}，與串接 Pose AP 為 {signed(y[0][2])}。人框與姿態 AP 的相關係數為 {signed(y[1][2])}。這些數字只描述這 15 次訓練。"
        )
        self.paragraph(
            "相對聯合訓練，人物加權在 MLB 平均少 3 個誤報，卻多漏掉 13.3 顆球。三次的棒球 F1 都較低。這是同一測試集的觀察。",
            9.4,
            GREY,
        )
        self.finish()

    def repair(self):
        d = self.doc
        self.begin(
            "01　YOLO   /   獨立補測",
            "標註格式會改變校正結果嗎？",
            "原先的前景取樣把人物多邊形的前兩個頂點當成中心與長寬。新讀法使用所有頂點的外接框，與原始 COCO 訓練標註逐筆比對。",
        )
        self.plot(Y, "labels")
        self.heading("維持位元與評分方式，重新產生兩份 YOLO")
        self.table(
            ["對照", "指標", "舊權重", "重校正", "AP 差", "98.75% 區間"],
            list(d.calibration_rows()),
            [1.15, 1.2, 1, 1, 1, 1.9],
            row=20,
        )
        self.paragraph(
            "先用舊讀法重跑，9 份參數檔完全相同。再只修正讀法，T4 融合區有 15.24% 的權重換碼，人物區域的正規化重建誤差從 4.796% 降至 4.680%。四個 AP 差的區間都涵蓋零。局部重建較準，未必會反映在最終任務上。"
        )
        self.notice(
            "這 14 步是事後補測。正式 COCO 評分使用獨立標註，舊分數描述舊模型。上兩頁的 15 組融合區模型都沿用同一舊 T6 人框頭，沒有把它們重新訓練成重校正版。"
        )
        self.finish()

    def grid(self):
        self.begin(
            "02　MambaPose   /   權重訓練",
            "等距與非等距分別從相同整數碼開始",
            "固定精簡版 YOLO 的 10,750 個人框。前三區共 53 個矩陣，讀出固定 W8。每種方法訓練 8 輪、392 步，保留每次訓練而不挑種子。",
        )
        self.plot(M, "grid")
        self.plot(M, "primary")
        self.notice(self.doc.mamba_message())
        self.paragraph(
            "非等距起點的骨幹、SS2D、Transformer 分別採用 T4、M4、F4。兩種起點各以三組 48 步短測選一次學習率。另用標註框量測定位，與串接 AP 分列。",
            9.4,
            GREY,
        )
        self.finish()

    def cell(self):
        d = self.doc
        self.begin(
            "02　MambaPose   /   格寬機制",
            "格寬是更新幅度，推論不多一張表",
            "每個權重的更新單位取訓練前碼值和左右相鄰碼的平均距離，端點只取單邊。對照使用同一矩陣的平均格寬。骨幹在所有非等距組都使用平均格寬。",
        )
        self.plot(M, "grid-spacing")
        self.plot(M, "updates")
        effects = d.contrasts
        self.notice(
            f"探索性比較的 SS2D 平均效果為 {signed(effects['mamba', 'SS2D']['mean'])} 點，Transformer 為 {signed(effects['mamba', 'Transformer']['mean'])} 點。兩區交互作用為 {judgment(effects['mamba', 'interaction'])}。"
        )
        self.finish()

    def ochuman(self):
        self.begin(
            "02　MambaPose   /   外部驗證",
            "人體尺度監督遇到遮擋還有用嗎？",
            "回到前一階段 3/3/3/8 模型。在向量監督之外，另依人體尺度計算座標誤差。COCO 上三個種子平均多 0.075 AP，但 8 項校正後的區間都涵蓋零。",
        )
        self.plot(M, "ochuman")
        self.notice(self.doc.external_message())
        self.plot(M, "occlusion")
        self.heading("這一組回答什麼問題？")
        self.paragraph(
            "在人多且互相遮擋的影像，用同一批標註框才能直接比較可見和遮擋關節。PCK 使用單一距離門檻，AP 另外包含信心排序、漏檢與不同 OKS 門檻的變化。"
        )
        paired = self.doc.rows(M, "paired-sides")[0]
        self.heading("把同一人的左右關節配成一對")
        self.paragraph(
            f"若左腕可見、右腕被遮擋，就比較此人的兩隻手腕。共 {int(paired['people']):,} 人、{int(paired['pairs']):,} 對關節。"
            f"人體尺度監督相對向量監督，可見側 PCK 差 {signed(paired['visible_gain'])}、遮擋側差 {signed(paired['occluded_gain'])} 個百分點。"
            f"後者減前者為 {signed(paired['difference'])}，探索性 95% 區間 [{signed(paired['low95'])}, {signed(paired['high95'])}]。"
            "配對可固定人物與部位，左右動作仍可能不同。"
        )
        self.paragraph(
            "外部資料沿用本機鏡像的 test 命名，未用來調整本輪權重或門檻。既有研究曾接觸同一資料集，不能保證上游模型完全沒有接觸。",
            9.4,
            GREY,
        )
        self.finish()

    def pairs(self):
        self.begin(
            "03　兩者串接   /   交叉實驗",
            "分開學習，再一起串接",
            "在每個種子保留原始、只換偵測、只換姿態和兩者都換的結果。兩邊各自訓練。串接使用實際的偵測框，避免把孤立的姿態成績當作完整系統成績。",
        )
        self.plot(C, "pairs")
        self.plot(C, "interaction")
        self.notice(self.doc.combined_message())
        self.paragraph(
            "兩組同時替換的比較分別檢驗固定等距起點下的訓練收益、以及切換部署組合的總效果。後者包含模型容量差異，無法只歸因於某一種損失函數。",
            9.4,
            GREY,
        )
        self.finish()

    def lookup(self):
        self.begin(
            "03　兩者串接   /   指定查表",
            "多一次整數相加，能省多少記憶體？",
            "每組保存一個 INT16 基準與逐項 INT8 差值。差值必須落在 −128 至 127，無法無損縮小的表保持原整數格式。兩份 ROM 共 25 張表、105,143 個值。",
        )
        self.plot(C, "lookup")
        self.table(
            ["模型", "原始查表", "指定方式", "省下容量", "可選窄欄位版"],
            [
                ["YOLO", "102,572 B", "70,837 B", "31,735 B", "67,681 B"],
                ["MambaPose", "109,846 B", "74,606 B", "35,240 B", "74,606 B"],
                ["合計", "212,418 B", "145,443 B", "66,975 B", "142,287 B"],
            ],
            [1.3, 1, 1, 1, 1.2],
            3,
            row=18.5,
        )
        self.paragraph(
            "指定方案共壓縮 9 張表，另 16 張保留原值。含標頭省 31.53%。窄欄位版另外以 8 或 16 位元存放原先展開為 32 位元整數的 8 張 YOLO 固定小表。",
            9.4,
            GREY,
        )
        self.plot(C, "fpga")
        self.notice(
            "指定版重播的 10,639 個人框與 180,863 組關節均相同。查表變小不會縮短權重封裝，也未測得 GPU 加速。"
        )
        self.finish()

    def hardware(self):
        d = self.doc
        self.begin(
            "03　兩者串接   /   延伸研究",
            "跨模型共用差值，還需要多少邏輯？",
            "不同區段若共用同一組差值，便能只存基準和索引。允許反向讀取或逐位元反相時，更多區段能共用。這是另行比較的候選，指定版本仍為 145,443 B。",
        )
        entries = {r["mode"]: r for r in d.rows(C, "shapes") if r["width"] == "16"}
        methods = {
            "literal": "原值共用",
            "unshared": "不共用",
            "identical": "僅共用相同原值組",
            "table": "同表差值",
            "model": "同模型差值",
            "global": "跨模型差值",
            "global_xy": "跨模型並允許翻轉",
        }
        fields = ("map_bytes", "delta_bytes", "wide_bytes", "total_bytes")
        self.table(
            ["每組 16 格", "基準及索引 B", "差值 B", "原值 B", "檔案總計 B"],
            [
                [name, *[f"{int(entries[key][k]):,}" for k in fields]]
                for key, name in methods.items()
            ],
            [1.7, 1.2, 1, 1, 1.2],
            6,
            row=17,
            sz=9.1,
        )
        self.paragraph(
            "總計含 432 B 檔頭與目錄、4,438 B 小表。若同樣允許翻轉，限同模型共用要 47,478 B，跨模型共用多省 2,096 B。完整 77 組容量見資料包。",
            9.3,
            GREY,
            5,
        )
        self.plot(C, "dictionary")
        cases = d.rows(C, "shape-rtl")
        n = sum(r["met"] == "True" for r in cases)
        self.notice(
            f"含對照共 {len(cases)} 組配置，{n} 組達到 4 ns 目標。單埠直接共用差值只用 6 塊 BRAM，但索引放在邏輯 LUT，邏輯用量大增。讀圖時要一起比較這兩項。"
        )
        self.finish()

    def shifts(self):
        d = self.doc
        self.begin(
            "03　兩者串接   /   查表消融",
            "右移可以省下差值，電路的代價呢？",
            "給每組兩個位元記錄右移量。只在 16 個值都能準確重建時才共用。下圖用真實的整數示範，負數右移相當於除以 2 的次方後向下取整。",
        )
        self.plot(C, "shift")
        self.table(
            ["埠數", "操作", "BRAM", "LUT", "暫存器", "建立 ns", "保持 ns", "4 ns"],
            list(d.shift_table()),
            [0.64, 1.65, 1, 0.87, 1.06, 1.1, 1.1, 0.89],
            row=16.1,
            sz=8.6,
        )
        self.notice(d.shift_tradeoff())
        self.paragraph(
            "右移概念參考 CompressedLUT。這是固定候選與欄位的探索性實驗，未重現該文的完整流程。兩個無右移對照沿用前頁的實測。所有電路採用三拍查表核心。",
            9.2,
            GREY,
        )
        self.finish()

    def placement(self):
        d = self.doc
        self.begin(
            "03　兩者串接   /   硬體對照",
            "把基準和索引固定放進 BRAM",
            "在自動配置中，不同方法可能使用不同類型的記憶體。這組補測讓 6,400 個基準與索引都使用相同的硬體，保留三拍讀取，再比較編碼方法的成本。",
        )
        self.plot(C, "matched")
        self.table(
            ["埠數", "操作", "BRAM", "LUT", "暫存器", "建立 ns", "保持 ns", "4 ns"],
            list(d.shift_table(True)),
            [0.64, 1.65, 1, 0.87, 1.06, 1.1, 1.1, 0.89],
            row=16.1,
            sz=8.6,
        )
        self.notice(d.shift_tradeoff(True))
        self.paragraph(d.placement(), 9.2, GREY)
        self.finish()

    def conclusion(self):
        d = self.doc
        self.begin(
            "研究判讀   /   論文摘要", "把主要比較和事後診斷分開", d.summary_line()
        )
        self.table(
            ["範圍", "前者減後者", "AP 差", "區間", "下限與上限", "方向"],
            list(d.primary_table()),
            [1.08, 2.98, 0.76, 0.89, 1.71, 1.05],
            row=19.4,
            sz=8.6,
        )
        self.paragraph(
            "各題在計算相應結果前於專案內固定，比較數依題別為 4、5、1、2。每項依同一批影像配對重抽 10,000 次，重新計算 AP，再取三個種子的差值平均。校正只涵蓋同一研究問題的比較。",
            9.35,
            GREY,
        )
        self.heading("論文可使用的證據")
        self.paragraph(
            "量化過程保留權重、步階和兩者聯合學習的控制組。人物加權配移位對照，更新幅度配錯位格寬。兩區格寬只改變訓練方法，部署時維持原碼表。檢驗有無個別效果時，採用上表的直接比較。"
        )
        self.paragraph(
            "查表按實際封裝計算容量並逐值還原，另做延遲、多埠和跨模型共用的電路比較。檔案縮小、實作所需記憶體降低、推論變快是三種不同的測量。沒有量測完整開發板或整機能耗。"
        )
        diag = d.doc(C, "seed-sensitivity")
        self.heading("證據的邊界")
        self.paragraph(
            f"統計區間固定這三次訓練。另做事後敏感度檢查，列舉三個種子有放回重抽的 27 種順序。原本區間排除零的 {diag['fixed_excludes_zero']} 項中，有 {diag['remaining_under_sensitivity']} 項在改變權重後仍保持相同方向且未跨零。這不能當作新增訓練。"
        )
        self.paragraph(
            f"公開的 {len(d.rows(C, 'integer-models'))} 份不同模型摘要均有整數欄位紀錄。核對 {sum(d.doc(C, 'kernels')['unique_by_domain'].values()):,} 個不同的自訂 Triton 核心，沒有發現浮點指令。未涵蓋無法展開的供應商函式、前處理、訓練及評分。",
            9.4,
            GREY,
        )
        self.notice(
            "完整的 181 筆 COCO、22 筆 OCHuman 與 75 次正式 QAT 在工作簿。離線報告可以任選兩次評分，逐項區間與完整模型比較均另列。"
        )
        self.finish()

    def prior(self):
        self.begin(
            "排版檢視",
            "YOLO 融合區與 MambaPose 格寬",
            "本頁只預覽訓練和起點，正式報告待驗證完整後輸出。",
        )
        self.plot(Y, "fusion-fit")
        self.plot(M, "grid-spacing")
        self.finish()


def json_person(doc):
    import json

    return json.loads(doc.read(f"{Y}/audit/person.json"))["association"]["spearman"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = load_report(args)
    target = (args.preview / "summary.pdf") if doc.preview else args.output or PDF
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp.pdf")
    Report(doc, temp).make()
    temp.replace(target)


if __name__ == "__main__":
    main()
