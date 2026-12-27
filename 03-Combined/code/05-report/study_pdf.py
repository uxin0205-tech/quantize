"""Render the concise five-page report with the local system Python, Pango and Cairo."""

import csv
import ctypes as ct
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

# Use the system libraries directly. A Python gobject/cairo bridge is optional on Ubuntu.
P, I, D, S = ct.c_void_p, ct.c_int, ct.c_double, ct.c_char_p


def library(name, contracts):
    lib = ct.CDLL(name)
    for symbol, (out, *params) in contracts.items():
        f = getattr(lib, symbol)
        f.restype = out
        f.argtypes = params
    return lib


cr = library(
    "libcairo.so.2",
    {
        "cairo_pdf_surface_create": (P, S, D, D),
        "cairo_pdf_surface_set_metadata": (None, P, I, S),
        "cairo_pdf_surface_add_outline": (I, P, I, S, S, I),
        "cairo_create": (P, P),
        "cairo_move_to": (None, P, D, D),
        "cairo_show_page": (None, P),
        "cairo_set_source_rgb": (None, P, D, D, D),
        "cairo_rectangle": (None, P, D, D, D, D),
        "cairo_fill": (None, P),
        "cairo_surface_finish": (None, P),
        "cairo_surface_status": (I, P),
        "cairo_destroy": (None, P),
        "cairo_surface_destroy": (None, P),
    },
)
pg = library(
    "libpangocairo-1.0.so.0",
    {
        "pango_cairo_create_layout": (P, P),
        "pango_font_description_from_string": (P, S),
        "pango_font_description_set_absolute_size": (None, P, D),
        "pango_font_description_set_weight": (None, P, I),
        "pango_layout_set_font_description": (None, P, P),
        "pango_layout_set_text": (None, P, S, I),
        "pango_layout_set_spacing": (None, P, I),
        "pango_layout_set_width": (None, P, I),
        "pango_layout_set_wrap": (None, P, I),
        "pango_layout_get_size": (None, P, ct.POINTER(I), ct.POINTER(I)),
        "pango_cairo_show_layout": (None, P, P),
        "pango_font_description_free": (None, P),
        "g_object_unref": (None, P),
    },
)
svg = library(
    "librsvg-2.so.2",
    {
        "rsvg_handle_new_from_data": (P, S, ct.c_size_t, P),
        "rsvg_handle_get_intrinsic_size_in_pixels": (
            I,
            P,
            ct.POINTER(D),
            ct.POINTER(D),
        ),
        "rsvg_handle_render_document": (I, P, P, ct.POINTER(D), P),
    },
)

W, H = 595.276, 841.89
LEFT = 35
WIDTH = W - 2 * LEFT
INK = "#16364b"
GREEN = "#006c5e"
SOFT = "#eaf5f2"
RULE = "#cfdddf"
GREY = "#516878"
BROWN = "#9b431b"
HERE = Path(__file__).resolve().parent
ARCHIVE = next(
    (
        HERE / name
        for name in ("quantize-study.zip", "study.zip")
        if (HERE / name).is_file()
    ),
    HERE / "runs/final06/thesis/review/audit/study.zip",
)
AUDIT = ARCHIVE.parent
Y, M, C = "01-YOLO/", "02-MambaPose/", "03-Combined/"


def as_f(x):
    return f"{float(x):.3f}"


class Book:
    def __init__(self, z, out):
        self.z = z
        self.surface = cr.cairo_pdf_surface_create(str(out).encode(), W, H)
        cr.cairo_pdf_surface_set_metadata(
            self.surface, 0, "YOLO × MambaPose　整數量化實驗摘要".encode()
        )
        self.ctx = cr.cairo_create(self.surface)
        self.page = 0
        self.y = 0
        self.names = []

    def source(self, code):
        cr.cairo_set_source_rgb(
            self.ctx, *(int(code[k : k + 2], 16) / 255 for k in (1, 3, 5))
        )

    def rect(self, x, y, w, h, code):
        self.source(code)
        cr.cairo_rectangle(self.ctx, x, y, w, h)
        cr.cairo_fill(self.ctx)

    def label(self, x, y, msg, sz=10, ink=INK, bold=False, width=None, align=False):
        self.source(ink)
        box = pg.pango_cairo_create_layout(self.ctx)
        font = pg.pango_font_description_from_string(b"Noto Sans CJK TC")
        pg.pango_font_description_set_absolute_size(font, sz * 1024)
        pg.pango_font_description_set_weight(font, 700 if bold else 400)
        pg.pango_layout_set_font_description(box, font)
        pg.pango_layout_set_text(box, str(msg).encode(), -1)
        pg.pango_layout_set_spacing(box, 1536)
        if width:
            pg.pango_layout_set_width(box, int(width * 1024))
            pg.pango_layout_set_wrap(box, 2)
        w, h = I(), I()
        pg.pango_layout_get_size(box, ct.byref(w), ct.byref(h))
        sw, sh = w.value / 1024, h.value / 1024
        cr.cairo_move_to(self.ctx, x - sw if align else x, y)
        pg.pango_cairo_show_layout(self.ctx, box)
        pg.pango_font_description_free(font)
        pg.g_object_unref(box)
        return sw, sh

    def begin(self, section, title, brief):
        self.page += 1
        self.names.append(title)
        self.rect(LEFT, 29, 4, 14, GREEN)
        self.label(LEFT + 10, 28, f"{self.page:02d}   /   {section}", 9.6, GREEN, True)
        self.label(
            W - LEFT,
            28,
            "SYSTEM  6080a77     /     2026.12.27",
            8.7,
            GREY,
            True,
            align=True,
        )
        self.rect(LEFT, 52, WIDTH, 0.7, RULE)
        tw, _ = self.label(LEFT, 61, title, 21.5, INK, True)
        assert tw <= WIDTH, title
        self.y = 99
        self.paragraph(brief, 10.3, GREY, 8)

    def finish(self):
        print("Page", self.page, "last y", round(self.y, 1))
        if self.y > 795:
            raise ValueError((self.page, self.y))
        self.rect(LEFT, 802, WIDTH, 0.8, RULE)
        self.label(
            LEFT, 809, "YOLO × MambaPose    /    整數量化實驗摘要", 8.6, GREY, True
        )
        self.label(
            W - LEFT, 809, f"{self.page}    /    5", 9.2, GREEN, True, align=True
        )
        cr.cairo_show_page(self.ctx)

    def heading(self, t):
        self.y += 6
        self.label(LEFT, self.y, t, 13.3, GREEN, True)
        self.y += 25

    def paragraph(self, t, size=10.0, ink=INK, gap=7):
        _, h = self.label(LEFT, self.y, t, size, ink, width=WIDTH)
        self.y += h + gap

    def notice(self, txt):
        self.y += 5
        self.rect(LEFT, self.y, 3, 16, BROWN)
        _, h = self.label(LEFT + 10, self.y, txt, 10.0, BROWN, True, WIDTH - 12)
        self.y += h + 10

    def cards(self, items):
        self.y += 3
        step = (WIDTH + 8) / len(items)
        for i, (title, big, caption) in enumerate(items):
            x = LEFT + i * step
            self.rect(x, self.y, step - 8, 72, SOFT)
            for top, s, size, color, weight in (
                (7, title, 9.1, GREEN, True),
                (21, big, 17.8, INK, True),
                (50, caption, 8.3, GREY, False),
            ):
                w, _ = self.label(x + 10, self.y + top, s, size, color, weight)
                if w > step - 25:
                    raise ValueError((s, w, step))
        self.y += 82

    def table(self, header, data, sizes, focus=-1, row=20, sz=9.4):
        assert len(header) == len(sizes)
        widths = [WIDTH * f / sum(sizes) for f in sizes]
        for i, line in enumerate([header, *data]):
            x = LEFT
            color = (
                INK
                if not i
                else SOFT
                if i == focus
                else "#f2f6f8"
                if i % 2 == 0
                else "#ffffff"
            )
            self.rect(LEFT, self.y, WIDTH, row, color)
            for j, (entry, dx) in enumerate(zip(line, widths, strict=True)):
                ink = "#ffffff" if not i else GREEN if i == focus else INK
                tw, _ = self.label(
                    x + 6 if not j else x + dx - 6,
                    self.y + (row - 1.5 * sz) / 2,
                    entry,
                    sz,
                    ink,
                    i == 0 or i == focus,
                    align=bool(j),
                )
                if tw > dx - 9:
                    raise ValueError((entry, tw, dx))
                x += dx
            self.y += row
        self.rect(LEFT, self.y, WIDTH, 0.6, RULE)
        self.y += 8

    def chart(self, name):
        data = self.z.read(name)
        image = svg.rsvg_handle_new_from_data(data, len(data), None)
        w, h = D(), D()
        if not image or not svg.rsvg_handle_get_intrinsic_size_in_pixels(
            image, ct.byref(w), ct.byref(h)
        ):
            raise ValueError(name)
        rect = (D * 4)(LEFT, self.y, WIDTH, WIDTH * h.value / w.value)
        if not svg.rsvg_handle_render_document(image, self.ctx, rect, None):
            raise ValueError(name)
        pg.g_object_unref(image)
        self.y += rect[3] + 6

    def rows(self, name):
        return list(csv.DictReader(io.StringIO(self.z.read(name).decode("utf-8-sig"))))

    def data(self, name):
        return json.loads(self.z.read(name))

    def home(self):
        self.begin(
            "部署決策",
            "平衡版串接 Pose AP 為 70.663",
            "YOLO 先找出人物，MambaPose 再預測 17 個關節。全程使用同一版 system、COCO val2017 的 5,000 張影像、人物門檻 0.25、單張推論與 Joint4。",
        )
        self.cards(
            [
                ("串接 Pose AP", "70.663", "原始系統為 70.941"),
                ("雙模型權重", "22.813 MB", "相對雙 W8 省 26.74%"),
                ("差值查表含標頭", "145,443 B", "相對原始查表省 31.53%"),
            ]
        )
        models = {t["組合 ID"]: t for t in self.rows(C + "models/system-baseball.csv")}
        table = []
        for name, tag in [
            ("原始系統", "reference"),
            ("雙 W8", "w8-w8"),
            ("整數最高分", "w8-w6467"),
            ("平衡版", "balanced-w6467"),
            ("精簡版", "compact-w6467"),
        ]:
            z = models[tag]
            table.append(
                [
                    name,
                    z["YOLO 位元"] or "—",
                    z["M04 位元"] or "—",
                    as_f(z["Pose AP"]),
                    as_f(z["差原版"]),
                    as_f(z["QMS MB"]) if z["QMS MB"] else "—",
                ]
            )
        self.heading("從 68 個整數組合選擇部署配置")
        self.table(
            ["配置", "YOLO", "MambaPose", "Pose AP", "差原版", "權重 MB"],
            table,
            [1.15, 1.15, 1.35, 1.05, 1, 1],
            4,
        )
        self.paragraph(
            "四個數字代表四區權重位元數。YOLO 依序為骨幹、融合、人框和球類。MambaPose 依序為骨幹、SS2D、Transformer 和讀出。權重以十進位 MB 計，查表另列。",
            9.4,
            GREY,
        )
        self.chart(C + "deployment.svg")
        self.notice(
            "採用平衡版可節省權重容量。若優先考量本次實測的最高 AP，則選 YOLO 全 W8 搭配 MambaPose 6/4/6/7，權重多 4.548 MB。"
        )
        self.paragraph(
            "先換姿態模型，AP 由 70.941 降為 70.705。再換偵測器後為 70.663。兩步差值取決於替換順序，不能固定分攤損失。區間含零也不足以證明精度等效。",
            9.4,
            GREY,
        )
        self.finish()

    def yolo(self):
        self.begin(
            "YOLO",
            "更接近教師模型，人框偵測也會更準嗎？",
            "固定後段 MambaPose 6/4/6/7。先選融合區的 4 位元表示，再單獨訓練精簡版 YOLO 的三個人框投影層，保持分類分數和球類分支不變。",
        )
        self.heading("融合區的 4 位元對照")
        fusion = {r["融合區"]: r for r in self.rows(Y + "history/fusion.csv")}
        methods = ["W4", "LSQ4", "SD4", "LSSD4", "F4", "T4"]
        self.table(
            ["指標", *methods],
            [
                [k, *[as_f(fusion[m][k]) for m in methods]]
                for k in ("人框 AP", "Pose AP")
            ],
            [1.25, 1, 1, 1, 1, 1, 1],
            2,
        )
        self.paragraph(
            "W4 使用等距量化，SD4 使用有號二次冪，LSSD4 另擬合倍率。F4 依特徵加權，T4 使用分布碼表與跨組修正。LSQ4 僅凍結權重擬合 24 步尺度，無法代替完整 LSQ 聯合訓練。",
            9.4,
            GREY,
        )
        self.heading("固定 T6 碼表，分開更新權重編碼與輸出倍率")
        self.paragraph(
            "原本 9 組量化感知訓練（QAT）同時更新編碼與倍率。裁切加權相對等權為 +0.050 Pose AP，相對錯配為 +0.016。兩項 97.5% 配對區間均含零。不含種子 1223 時，前者僅剩 −0.0004。另以 256 張訓練圖做 4 折、3 種加權、3 種參數與 3 個種子的對照。"
        )
        folds = self.rows(Y + "folds/scores.csv")
        tests = self.rows(Y + "projection/scores.csv")
        study = [
            ("original", "fixed", "compact"),
            ("crop", "both", "roi"),
            ("crop", "codes", "codes"),
            ("crop", "steps", "steps"),
            ("equal", "codes", "equal"),
        ]
        px, ap = [], []
        for arm, mode, tag in study:
            held = [
                float(x["px"])
                for x in folds
                if (x["split"], x["stride"], x["arm"], x["mode"])
                == ("heldout", "all", arm, mode)
            ]
            ids = (
                [tag]
                if tag == "compact"
                else [
                    f"roi{s}c" if tag == "roi" else tag + str(s)
                    for s in (1221, 1222, 1223)
                ]
            )
            obs = [float(x["AP"]) for x in tests if x["id"] in ids]
            assert len(held) == 3 and len(obs) == len(ids)
            px.append(as_f(mean(held)))
            ap.append(as_f(mean(obs)))
        self.table(
            [
                "比較項目",
                "未補訓",
                "裁切改兩項",
                "裁切改編碼",
                "裁切改倍率",
                "等權改編碼",
            ],
            [["留出誤差 px", *px], ["人框 AP", *ap]],
            [1.2, 1, 1.2, 1.2, 1.2, 1.2],
            2,
            row=18,
            sz=9,
        )
        self.chart(Y + "bbox.svg")
        self.notice(
            "只改編碼時，裁切加權相對等權的人框 AP 下降 0.113，99% 配對區間為 [−0.241, −0.026]。相對未補訓的精簡版也下降 0.113，但區間為 [−0.313, +0.001]。兩組對照的平均分數相近，配對差異不同。"
        )
        self.paragraph(
            "裁切加權、只改編碼時，相對 W8 教師的留出誤差由 0.967 降至 0.930 像素。改用人工標註後，25 組都命中的 2,570 名大型人物，平均邊界誤差反而增加 0.070 個裁切像素。此結果只適用於共同命中的人物。"
        )
        self.paragraph(
            "追加檢查先逐框重現 10 組既有結果，再對 12 組重訓及 3 組按步幅組合的投影計算人框 AP。這 15 組未做後段姿態評分。",
            9.3,
            GREY,
        )
        self.finish()

    def mamba(self):
        self.begin(
            "MambaPose",
            "座標監督尚未穩定超過向量基準",
            "固定精簡版 YOLO 產生的 10,750 個人框。低位元研究組將前三區壓到 3 位元，讀出維持 8 位元。此頁的分數包含 YOLO 偵測造成的影響。",
        )
        self.cards(
            [
                ("訓練起點", "68.134", "3/3/3/8 位元"),
                ("向量監督", "69.174", "三種子平均增加 1.040 AP"),
                ("人體尺度監督", "69.249", "本輪平均最高，增加 0.075 AP"),
            ]
        )
        self.chart(M + "effects.svg")
        self.paragraph(
            "同格座標監督讓學生先選出格子，再和 W8 教師在同一格比較回歸座標。人體尺度監督進一步依人物大小調整座標誤差。強弱監督用於檢驗損失權重，關節敏感度則依訓練階段的偏移量加權。"
        )
        self.notice(
            "人體尺度監督在 3 個種子上都增加 AP，但校正區間仍含零。每次拿掉一個種子，增益為 +0.066 至 +0.091。按 OKS 門檻事後拆解，低門檻平均 +0.004，高門檻 +0.146，兩組增益差的校正區間也包含零。"
        )
        self.paragraph(
            "OKS 衡量預測關節與標註位置的相似度。0.50 至 0.70 為本次分析的低門檻組，0.75 至 0.95 為高門檻組。每組 5 個門檻，間隔 0.05。",
            9.4,
            GREY,
        )
        self.heading("4 位元對照使用不同的訓練設定")
        methods = ["W4", "LSQ4", "SD4", "LSSD4", "F4", "T4"]
        data = {r["前三區"]: r for r in self.rows(M + "history/methods.csv")}
        self.table(
            ["指標", *methods],
            [["Pose AP", *[as_f(data[m]["Pose AP"]) for m in methods]]],
            [1.25, 1, 1, 1, 1, 1, 1],
            1,
        )
        self.paragraph(
            "同一個偵測器，將前三區改為 4 位元並保留 W8 讀出。F4 和 T4 的 AP 相近。SS2D 需要控制遞迴狀態的飽和，Transformer 則依輸入通道分組校準。",
            9.4,
            GREY,
        )
        self.finish()

    def system(self):
        self.begin(
            "兩者串接",
            "合併後的精度與查表成本",
            "交叉實驗固定 YOLO 6/4/6/6 和 MambaPose 3/3/3/8，改變訓練方法。下半頁的部署驗證另用平衡版，兩部分的位元設定不同。",
        )
        cells = self.rows(C + "cross/scores.csv")
        rows = []
        for a, first in (("equal", "等權"), ("crop", "裁切尺度")):
            for b, second in (("vector", "向量"), ("xy", "同格座標")):
                points = [
                    float(t["AP"]) for t in cells if t["YOLO"] == a and t["M04"] == b
                ]
                assert len(points) == 3
                rows.append([first, second, *map(as_f, points), as_f(mean(points))])
        self.table(
            ["人框訓練", "姿態訓練", "1221", "1222", "1223", "平均 AP"],
            rows,
            [1.15, 1.3, 1, 1, 1, 1.1],
            4,
        )
        self.chart(C + "factorial.svg")
        self.paragraph(
            "同時修改兩個方法，平均增加 0.060 AP。交互作用衡量的是使用裁切加權之後，座標監督額外改變多少。三個種子都呈負值，但區間含零，仍無法確認兩者能互相增強或抵銷。"
        )
        self.heading("平衡版的查表節省與推論代價")
        records = []
        for tag, name, old, new, num in [
            ("s16", "YOLO", 102572, 70837, "1 / 10"),
            ("m04", "MambaPose", 109846, 74606, "8 / 15"),
        ]:
            time = self.data(C + "lut/" + tag + "-timing.json")["rounds"]
            ms = [
                median([median(t) for _, method, t in time if method == key])
                for key in ("raw", "delta")
            ]
            records.append([name, num, f"{old:,}", f"{new:,}", *map(as_f, ms)])
        records.append(["合計", "9 / 25", "212,418", "145,443", "—", "—"])
        self.table(
            ["模型", "差值表數", "原表 B", "差值版 B", "原始 ms", "差值版 ms"],
            records,
            [1.4, 1.1, 1, 1.1, 1, 1.1],
            3,
        )
        self.paragraph(
            "每塊保留一個 INT16 基準，每個位置存有號 INT8 差值，讀取時先擴寬再相加。其餘 16 張表維持原格式。含標頭共省 66,975 B。單模型延遲取 4 輪中位數，兩個模型都略增。",
            9.6,
            GREY,
        )
        self.notice(
            "全量重播的 10,639 個人框和 180,863 組關節輸出完全相同。兩套模型的受檢核心都未發現浮點指令，串接 Pose AP 保持 70.663。"
        )
        self.heading("一個實際的查表例子")
        self.paragraph(
            "YOLO 的 logistic 表每 64 項共用一個基準。索引 150 落在編號 2 的區塊，讀取基準 17,022 和差值 −38，相加得到 16,984。整塊原需 128 B，差值表示只需 2 + 64 = 66 B，另有整張表共用的標頭。"
        )
        self.finish()

    def evidence(self):
        self.begin(
            "研究貢獻與限制",
            "哪些結論可以寫進論文？",
            "同一批 COCO val2017 曾用於多次方法比較。這裡區分可以直接重現的觀察、有明確對照的新方法，以及還需要獨立資料驗證的假設。",
        )
        self.heading("一　從定位誤差設計量化訓練")
        self.paragraph(
            "先分開置換選格與格內座標。對低位元向量監督模型，只換座標的 AP 增益比只換選格多 0.799。這個混合輸出測試指出可以優先檢查回歸座標，不能把它視為實際訓練可獲得的增益。"
        )
        self.chart(M + "oks-thresholds.svg")
        self.heading("二　教師一致性與實際標註要分開驗證")
        self.paragraph(
            "YOLO 投影的案例顯示，縮小相對教師的四邊誤差，未必提高人工標註的人框 AP。保留等權與錯配控制、未調整精簡版，以及各自的配對區間，能分辨訓練本身與尺度加權帶來的差異。"
        )
        self.heading("三　無損查表的貢獻在可驗證的儲存效益")
        self.paragraph(
            "逐表核對 25 張表及 86,027 個候選索引，再用部署副本重跑完整串接。31.53% 是這兩份查表檔的節省率。兩份權重沒有因查表再縮小，單卡 GPU 也沒有因此加速。使用原查表的影片測速，雙 W8 為 3.306 FPS，平衡版為 2.165 FPS。"
        )
        self.notice(
            "保留平衡版部署，暫不增加同一驗證集上的補訓。後續若要主張可泛化，優先固定方法、加入獨立測試集，以及相同預算的完整 LSQ 聯合訓練。"
        )
        self.paragraph(
            "方法補充　各主要比較使用影像配對重抽 10,000 次。先對每個固定模型重算 AP，再對同一種子求差，最後取三種子平均。各比較族分別做 Bonferroni 校正。區間涵蓋影像變異，不涵蓋重新訓練變異。離線訓練與評分可用浮點數，整數模型允許較寬的累加與定點運算。",
            9.2,
            GREY,
        )
        self.paragraph(
            "資料核對　主佇列完成或沿用 164 步，追加驗證完成 20 步。共重算 124 筆 Pose AP。資料包的 03-Combined/checks/QAT.csv 列出沿用的 9 組 YOLO 訓練、新執行的 24 組 MambaPose 訓練與各自的評分來源。",
            9.2,
            GREY,
        )
        self.finish()

    def make(self):
        self.home()
        self.yolo()
        self.mamba()
        self.system()
        self.evidence()
        for i, title in enumerate(self.names, 1):
            cr.cairo_pdf_surface_add_outline(
                self.surface, 0, title.encode(), f"page={i}".encode(), 0
            )
        cr.cairo_destroy(self.ctx)
        cr.cairo_surface_finish(self.surface)
        if cr.cairo_surface_status(self.surface):
            raise ValueError("Failed to finish the report")
        cr.cairo_surface_destroy(self.surface)


def main():
    with ZipFile(ARCHIVE) as z:
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest, filename = line.split("  ")
            assert hashlib.sha256(z.read(filename)).hexdigest() == digest
        status = json.loads(z.read(C + "checks/checks.json"))
        assert (
            status["main"],
            status["followup"],
            status["extra_bbox"],
            status["delta"],
        ) == (164, 20, 15, True)
        draft = AUDIT / "summary.tmp.pdf"
        Book(z, draft).make()
        draft.replace(AUDIT / "summary.pdf")


if __name__ == "__main__":
    main()
