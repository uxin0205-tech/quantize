"""Build an offline Excel report from the same numeric rows as the plots."""

from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from assemble import DEST, POINTS, TITLES, qat_summary, regions
from final06.overview_book import HEAD, NS, PKG, REL, letter, sheet, styles
from study import AP, GROUPS, NAMES, WORK, read


def format_precision(data, headers):
    # Keep very small weight errors and seed-to-seed variation visible.
    cols = {
        letter(i)
        for i, h in enumerate(headers, 1)
        if h in {"MAE", "RMSE", "最大絕對誤差"} or h.endswith("標準差")
    }
    if not cols:
        return data
    ET.register_namespace("", NS)
    root = ET.fromstring(data)
    for row in root.find("{*}sheetData"):
        if int(row.get("r")) < 4:
            continue
        for cell in row:
            if (
                cell.get("r").rstrip("0123456789") in cols
                and cell.find("{*}v") is not None
            ):
                # Shared styles have five formats per background. Index 3
                # within each block is an unsigned six-decimal number.
                style = int(cell.get("s"))
                cell.set("s", str(style - style % 5 + 3))
    return ET.tostring(root, encoding="unicode")


def write_book(path, sections, *, heading="YOLO S16"):
    # The shared project helper formats numeric cells, filters and freeze panes.
    # Keep a separate workbook manifest for the detector-only study.
    types = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as file:

        def part(name, blob):
            file.writestr(name, (HEAD + blob).encode())

        parts = {"workbook.xml": "sheet", "styles.xml": "styles"}
        parts.update(
            {
                f"worksheets/sheet{j}.xml": "worksheet"
                for j in range(1, len(sections) + 1)
            }
        )
        part(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            + "".join(
                f'<Override PartName="/xl/{p}" ContentType="{types}.{t}.main+xml"/>'
                if t == "sheet"
                else f'<Override PartName="/xl/{p}" ContentType="{types}.{t}+xml"/>'
                for p, t in parts.items()
            )
            + "</Types>",
        )
        part(
            "_rels/.rels",
            f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        part(
            "xl/workbook.xml",
            f'<workbook xmlns="{NS}" xmlns:r="{REL}"><sheets>'
            + "".join(
                f'<sheet name="{escape(title)}" sheetId="{j}" r:id="rId{j}"/>'
                for j, title in enumerate(sections, 1)
            )
            + "</sheets></workbook>",
        )
        part(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{PKG}">'
            + "".join(
                f'<Relationship Id="rId{j}" Type="{REL}/{t}" Target="{p}"/>'
                for j, (p, t) in enumerate(
                    [
                        *[(p, t) for p, t in parts.items() if t == "worksheet"],
                        ("styles.xml", "styles"),
                    ],
                    1,
                )
            )
            + "</Relationships>",
        )
        part("xl/styles.xml", styles())
        for j, (title, (caption, headers, rows)) in enumerate(sections.items(), 1):
            data = sheet(title, headers, rows, caption).replace(
                "06    /    ", escape(heading) + "    /    "
            )
            part(f"xl/worksheets/sheet{j}.xml", format_precision(data, headers))


def make(models, groups, pairs):
    sections = {}
    proto = "人框用 COCO val2017 的 5,000 張原圖，棒球與球棒用 BBAT search-val 的 600 張原圖。皆為 no-flip，IoU 0.50–0.95。"
    compare = "差值為該列減 FP32，單位為 AP 點。MB 使用十進位。"
    cols = [
        "模型",
        "配置",
        "人框 AP",
        "人框差",
        "球 AP",
        "球差",
        "球棒 AP",
        "球棒差",
        "檔案 MB",
        "檔案減少 %",
        "權重相對 L2 %",
        "實驗 ID",
    ]

    def detail(tag, row):
        return [
            tag,
            row["configuration"],
            *[row[k + n + "_AP"] for n in AP for k in ("", "delta_")],
            row["file_MB"],
            row["file_reduction_pct"],
            row["rel_l2_pct"],
            row["key"],
        ]

    sections["量化前後"] = (
        proto + compare + "人框門檻 0.25，球與球棒 0.001。",
        cols,
        [detail(n, models[k]) for n, k in zip(TITLES, POINTS, strict=True)],
    )
    sections["全部模型"] = (
        proto + compare,
        cols,
        [detail("FP32" if k == "fp32" else "QMS", r) for k, r in models.items()],
    )
    for i, g in enumerate(GROUPS):
        extra = ["對照人框差", "對照球差", "對照球棒差", "對照檔案差 B", "對照 ID"]
        desc = (
            "對照為相同前段設定、本區 W8。"
            if i < 4
            else "對照為同一方法及位元數、未使用 Z1FP。"
            if i == 4
            else "對照為同一 Backbone 的 PTQ。每個 QAT 學習率有三個種子。"
        )
        items = [detail("FP32", models["fp32"]) + [None] * len(extra)]
        for r in groups[g]:
            tag = (
                r["method"] + str(r["bits"])
                if i < 4 and r["bits"] != 3
                else "Tri+ (3b)"
                if i < 4
                else r["run"]
            )
            items.append(
                detail(tag, r)
                + [r["vs_control_" + n + "_AP"] for n in AP]
                + [r["vs_control_file_bytes"], r["control_key"]]
            )
        sections[NAMES[i]] = (proto + compare + desc, [*cols, *extra], items)
    avg = qat_summary(groups["qat"])
    sections["QAT 平均"] = (
        proto
        + "QAT 為三種子的平均與樣本標準差。PTQ 為單一模型。對照差值以同一 Backbone 的 PTQ 為基準。",
        [
            "Backbone",
            "訓練設定",
            "模型數",
            *[
                n + f
                for n in ["人框", "球", "球棒"]
                for f in (" AP", "標準差", "差 FP32", "差 PTQ")
            ],
            "平均 MB",
        ],
        [
            [
                r["backbone"],
                {"PTQ": "PTQ", "inherited": "QAT 原學習率", "reduced": "QAT × 1/20"}[
                    r["method"]
                ],
                r["seeds"],
                *[
                    r[k]
                    for n in AP
                    for k in (
                        n + "_AP",
                        n + "_AP_sd",
                        "delta_" + n + "_AP",
                        "vs_ptq_" + n + "_AP",
                    )
                ],
                r["file_MB"],
            ]
            for r in avg
        ],
    )
    sections["檔案與權重"] = (
        "原始檔為 .pt，量化檔為 .qms。權重比較對齊 153 層卷積，含量化分組儲存開銷。數值誤差不含偏置、查表與 activation。",
        [
            "實驗 ID",
            "組合",
            "檔案 B",
            "檔案差 B",
            "檔案減少 %",
            "壓縮倍數",
            "卷積權重數",
            "卷積資料 B",
            "卷積減少 %",
            "MAE",
            "RMSE",
            "相對 L2 %",
            "最大絕對誤差",
            "數值不同個數",
            "零權重數",
            "零權重 %",
        ],
        [
            [
                r[k]
                for k in (
                    "key",
                    "configuration",
                    "file_bytes",
                    "delta_file_bytes",
                    "file_reduction_pct",
                    "compression_ratio",
                    "conv_weights",
                    "conv_bytes",
                    "conv_reduction_pct",
                    "mae",
                    "rmse",
                    "rel_l2_pct",
                    "max_error",
                    "nonidentical",
                    "zeros",
                    "zero_pct",
                )
            ]
            for r in models.values()
        ],
    )
    sections["四區權重"] = (
        "依區域分開計算。卷積儲存量含分組倍率，尚未進行 QMS 壓縮。四區卷積合計 19,774,528 個權重。",
        [
            "實驗 ID",
            "組合",
            "區域",
            "權重數",
            "FP32 權重 B",
            "本組權重 B",
            "權重減少 %",
            "MAE",
            "RMSE",
            "相對 L2 %",
            "最大絕對誤差",
            "數值不同個數",
            "零權重數",
            "零權重 %",
        ],
        [
            [
                r[k]
                for k in (
                    "key",
                    "configuration",
                    "region",
                    "weights",
                    "fp32_conv_bytes",
                    "grid_bytes",
                    "conv_reduction_pct",
                    "mae",
                    "rmse",
                    "rel_l2_pct",
                    "max_error",
                    "nonidentical",
                    "zeros",
                    "zero_pct",
                )
            ]
            for r in regions(read(WORK / "weights.json"))
        ],
    )
    sections["Z1FP 配對"] = (
        "BBAT search-val 的 600 張原圖按 232 個來源群組配對重抽 2,000 次。差值為 Z1FP 減校正前，列出百分位 95% 區間。",
        [
            "原配置",
            "類別",
            "校正前",
            "校正後",
            "AP 差",
            "95% 下限",
            "95% 上限",
            "影像數",
            "來源群組數",
            "重抽次數",
            "種子",
        ],
        [list(r.values()) for r in pairs],
    )
    sections["AP 明細"] = (
        proto,
        [
            "實驗 ID",
            "配置",
            *[
                n + key
                for n in ("人框", "球", "球棒")
                for key in (" AP", " AP50", " AP75", "框數")
            ],
        ],
        [
            [
                r["key"],
                r["configuration"],
                *[r[n + "_" + k] for n in AP for k in ("AP", "AP50", "AP75", "boxes")],
            ]
            for r in models.values()
        ],
    )
    write_book(DEST / "comparison.xlsx", sections)
