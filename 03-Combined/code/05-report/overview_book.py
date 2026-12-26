"""Write a self-contained, filtered Excel workbook without new runtime dependencies."""

from math import isfinite
from unicodedata import east_asian_width
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from .overview_tables import PICKS

INTRO = {
    "完整串接": "原版 1 筆及 43 組整數串接。省下的百分比以 W8＋W8 為基準，AP 差與 95% 區間以原版為基準。",
    "固定原框": "固定原版 S16 的 10,880 個人框，僅量化 M04。尺寸只列 M04，排除於整數串接排名。",
    "配對比較": "前者減後者。1,000 次影像配對重抽樣。含事後比較，區間未校正多重檢定。",
    "模型索引": "檔案位置相對於 quantize 專案根目錄。S16 和 M04 的分區順序見報告。SHA256 對應實際評測檔。",
    "球與球棒": "BBAT 驗證 683 張，球和球棒用 AP50–95。MLB 測試 408 張，球門檻 0.275。最後一欄非 QMS。",
    "逐區比較": "每次只更換一區。YOLO 的 loss 越低越好，人框 AP 和 MambaPose 開發 AP 越高越好。",
    "人框校準": "在 384 張留出影像上比較等權、門檻加權和空間錯位。較低值為原圖及翻轉中較低的人框 AP。",
    "倍率訓練": "固定權重位元，調整分組倍率。開發 AP 使用 1,461 個固定裁切。空白表示該設定無對應串接。",
    "訓練曲線": "各組包含第 0 輪及 8 輪訓練。選格變動以百分比表示。",
    "查表儲存": "單位為常駐查表張量的 bytes。INT16 分段中心搭配 INT8 差值，無法壓縮的表保留原格式。",
    "查表敏感度": "將該組表值映射成 256 階再還原。顯示開發集相對原表差值，與可精確還原的儲存實驗分開。",
    "固定外框": "舊版 M04 獨立評估使用同一批 104,125 個外部人框。AP 差基準為該表 W8 的 71.927。",
    "開發初篩": "第一輪的 14 組 YOLO 頸部候選與 M04 各區初篩。初篩使用各自的控制條件。",
    "影片偵測": "294 幀影片。計算與原系統輸出的一致性，缺少人工標註，僅供穩定性檢查。",
    "影片關節": "與原系統的關節座標距離，越小越接近。末列使用實際量化框，其餘固定原版人框。",
    "關節分數": "每組各有 17 個關節和 4 個彙總值。命中距離門檻為標註面積平方根的 0.1 倍。",
    "歷史成績": "既有研究的 302 筆引用。可能多次出現相同模型，請按評分方式比較。",
    "來源索引": "原始 65 份 CSV，共 14,410 列。含開發、正式分數、部署記憶體、測速、重抽和消融資料。",
    "佇列": "工作含訓練、評估、封裝及驗證。沿用指已產出結果。不同批次間有共用的工作。",
    "工作明細": "台北時間。沿用已有結果的工作沒有本批次的起訖時間。",
    "全部配對": "46 份評分的所有兩兩差值。reference 為官方，reference- 開頭為固定原框。其餘為完整串接。",
    "交互作用": "基準 W8＋W8。分別將 S16 換成 compact、M04 換成 w6467，交互作用為同時更換的改變扣除各自效果。",
}
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'


def letter(n):
    s = ""
    while n:
        n, i = divmod(n - 1, 26)
        s = chr(65 + i) + s
    return s


def styles():
    fonts = []
    for size, color, bold in [
        (11, "1B3443", False),
        (15, "FFFFFF", True),
        (11, "FFFFFF", True),
        (11, "07665D", True),
    ]:
        fonts.append(
            f'<font>{"<b/>" if bold else ""}<sz val="{size}"/><color rgb="FF{color}"/><name val="Microsoft JhengHei"/></font>'
        )
    fills = [
        '<fill><patternFill patternType="none"/></fill>',
        '<fill><patternFill patternType="gray125"/></fill>',
    ]
    for color in ["143347", "12665E", "E3F4EF", "F1F5F8", "FFF0D9"]:
        fills.append(
            f'<fill><patternFill patternType="solid"><fgColor rgb="FF{color}"/><bgColor indexed="64"/></patternFill></fill>'
        )
    formats = [(0, 0, 0), (1, 2, 0), (2, 3, 0), (0, 4, 0), (3, 4, 0)]
    for bg in (0, 5, 4):
        formats.extend((0, bg, fmt) for fmt in (0, 3, 164, 165, 166))
    xf = "".join(
        f'<xf numFmtId="{fmt}" fontId="{font}" fillId="{fill}" borderId="0" xfId="0" applyFont="1" applyFill="1" applyNumberFormat="1" applyAlignment="1"><alignment vertical="center" indent="1" wrapText="{1 if i == 3 else 0}"/></xf>'
        for i, (font, fill, fmt) in enumerate(formats)
    )
    return f'<styleSheet xmlns="{NS}"><numFmts count="3"><numFmt numFmtId="164" formatCode="0.000"/><numFmt numFmtId="165" formatCode="0.000000"/><numFmt numFmtId="166" formatCode="+0.000;-0.000;0.000"/></numFmts><fonts count="4">{"".join(fonts)}</fonts><fills count="{len(fills)}">{"".join(fills)}</fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="{len(formats)}">{xf}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'


def cell(col, row, v, fmt):
    pos = letter(col) + str(row)
    if v is None or v == "":
        return f'<c r="{pos}" s="{fmt}"/>'
    if isinstance(v, (int, float)) and isfinite(v):
        return f'<c r="{pos}" s="{fmt}"><v>{v}</v></c>'
    return f'<c r="{pos}" t="inlineStr" s="{fmt}"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>'


def width(s):
    return sum(2 if east_asian_width(c) in ("F", "W") else 1 for c in str(s))


def sheet(name, headers, rows, caption, links=None):
    n = len(headers)
    end = letter(n)
    last = len(rows) + 3
    raw = [
        f'<worksheet xmlns="{NS}"><sheetPr><tabColor rgb="FF12665E"/></sheetPr><dimension ref="A1:{end}{last}"/><sheetViews><sheetView workbookViewId="0" showGridLines="0"><pane xSplit="1" ySplit="3" topLeftCell="B4" activePane="bottomRight" state="frozen"/></sheetView></sheetViews><sheetFormatPr defaultRowHeight="20"/><cols>'
    ]
    for i, h in enumerate(headers, 1):
        length = max(
            [
                width(h) + 6,
                14,
                *[
                    width(row[i - 1]) + 4
                    for row in rows
                    if len(row) >= i and isinstance(row[i - 1], str)
                ],
            ]
        )
        if links:
            length = (24, 34, 17, 16, 14, 14, 14, 16)[i - 1]
        raw.append(
            f'<col min="{i}" max="{i}" width="{min(length, 56)}" customWidth="1"/>'
        )
    raw.append("</cols><sheetData>")
    for j, label, height, fmt in [
        (1, "06    /    " + name, 31, 1),
        (2, caption, 42, 3),
    ]:
        raw.append(
            f'<row r="{j}" ht="{height}" customHeight="1">{cell(1, j, label, fmt)}</row>'
        )
    raw.append(
        '<row r="3" ht="24" customHeight="1">'
        + "".join(cell(i, 3, v, 2) for i, v in enumerate(headers, 1))
        + "</row>"
    )
    merges = ["A1:" + end + "1", "A2:" + end + "2"]
    for j, values in enumerate(rows, 4):
        label = bool(links and j in links)
        h = 36 if label else 21
        raw.append(f'<row r="{j}" ht="{h}" customHeight="1">')
        if label:
            raw.extend([cell(1, j, values[0], 4), cell(2, j, values[1], 3)])
            merges.append(f"B{j}:{end}{j}")
        else:
            base = (
                15
                if name == "完整串接"
                and values[0] in {"balanced-w6467", "compact-mvector", "reference"}
                else 5 + 5 * (j % 2)
            )
            for i, (v, k) in enumerate(zip(values, headers, strict=True), 1):
                offset = 0
                if isinstance(v, int):
                    offset = 1
                elif isinstance(v, float):
                    offset = (
                        3
                        if k == "檢查損失"
                        else (4 if "差" in k or "下限" in k or "上限" in k else 2)
                    )
                raw.append(cell(i, j, v, base + offset))
        raw.append("</row>")
    raw.append("</sheetData>")
    if not links:
        raw.append(f'<autoFilter ref="A3:{end}{last}"/>')
    raw.append(
        f'<mergeCells count="{len(merges)}">'
        + "".join(f'<mergeCell ref="{x}"/>' for x in merges)
        + "</mergeCells>"
    )
    if links:
        raw.append(
            "<hyperlinks>"
            + "".join(
                f'<hyperlink ref="A{j}" location="&apos;{s}&apos;!A1" display="{s}"/>'
                for j, s in links.items()
            )
            + "</hyperlinks>"
        )
    raw.append(
        '<pageMargins left="0.3" right="0.3" top="0.5" bottom="0.5" header="0.2" footer="0.2"/><pageSetup orientation="landscape" fitToWidth="1" fitToHeight="0"/></worksheet>'
    )
    return "".join(raw)


def export(path, data, tables, *, picks=PICKS, intro=INTRO, caption=None):
    rows = []
    for desc, k in [("原始系統", "reference"), *picks]:
        r = data["runs"][k]
        rows.append(
            [
                desc,
                k,
                r["AP"],
                r["dAP"],
                r["F1"],
                r["bytes"] / 1e6 if r["bytes"] else None,
                r.get("saving"),
                r["boxes"],
            ]
        )
    links = {}
    for title, t in tables.items():
        links[len(rows) + 4] = title
        rows.append([title, f"{len(t['rows']):,} 筆    ·    {intro[title]}"])
    tabs = ["總覽", *tables]
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:

        def put(k, v):
            z.writestr(k, (HEAD + v).encode("utf-8"))

        types = "application/vnd.openxmlformats-officedocument.spreadsheetml"
        overrides = {
            "workbook.xml": "sheet",
            "styles.xml": "styles",
            **{
                f"worksheets/sheet{n}.xml": "worksheet" for n in range(1, len(tabs) + 1)
            },
        }
        put(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
            + "".join(
                f'<Override PartName="/xl/{k}" ContentType="{types}.{ext}+xml"/>'
                for k, ext in overrides.items()
            )
            + "</Types>",
        )
        put(
            "_rels/.rels",
            f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        put(
            "xl/workbook.xml",
            f'<workbook xmlns="{NS}" xmlns:r="{REL}"><bookViews><workbookView activeTab="0"/></bookViews><sheets>'
            + "".join(
                f'<sheet name="{s}" sheetId="{n}" r:id="rId{n}"/>'
                for n, s in enumerate(tabs, 1)
            )
            + "</sheets></workbook>",
        )
        put(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{PKG}">'
            + "".join(
                f'<Relationship Id="rId{n}" Type="{REL}/{ext}" Target="{k}"/>'
                for n, (k, ext) in enumerate(
                    [(k, v) for k, v in overrides.items() if v == "worksheet"]
                    + [("styles.xml", "styles")],
                    1,
                )
            )
            + "</Relationships>",
        )
        put("xl/styles.xml", styles())
        put(
            "xl/worksheets/sheet1.xml",
            sheet(
                "總覽",
                [
                    "建議用途",
                    "組合 ID",
                    "Pose AP",
                    "差原版",
                    "F1",
                    "QMS MB",
                    "省下 %",
                    "人框數",
                ],
                rows,
                caption or "COCO val2017  •  5,000 張  •  43 組整數串接。AP 與 F1 採百分制，大小以雙 W8 的 31.138 MB 為基準。下方工作表名稱可直接點選。",
                links,
            ),
        )
        for i, (name, tab) in enumerate(tables.items(), 2):
            put(
                f"xl/worksheets/sheet{i}.xml",
                sheet(name, tab["headers"], tab["rows"], intro[name]),
            )
