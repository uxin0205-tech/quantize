"""Offline report with a single shared set of CSV measurements and plot sources."""

import base64
import html

from assemble import DEST, FILES, POINTS, REPORT
from study import AP, GROUPS, NAMES

TASKS = ["人框", "球", "球棒"]
CODES = ["Person AP", "Ball AP", "Bat AP"]
DETAIL = [
    "只改 Backbone，其餘三區固定 W8。",
    "固定 Backbone C6，兩個偵測頭維持 W8。",
    "固定 Backbone C6、Neck H5。此區只改變人框輸出，球和球棒 AP 一致。",
    "固定 Backbone C6、Neck H5、Person Head C7。此區只改變球和球棒輸出，人框 AP 一致。",
    "比較同一組 C 或 H 在 Z1FP 校正前後的 AP。區間按 BBAT 的 232 個來源群組配對重抽 2,000 次。",
    "固定 Backbone C6、Person Head C7、Ball & Bat Head H6，只訓練 Neck H5。下表和第一張圖用 BBAT 600 張。正式驗證和配對區間另用 BBAT 683 張，Pose AP 包含 MambaPose。",
]
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f6f8fa;color:#173247;font:16px/1.65 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:32px 24px 70px}h1,h2{line-height:1.35;letter-spacing:-.025em}h1{font-size:32px;margin:.25em 0}
h2{font-size:21px;margin:0 0 6px}p{margin:8px 0;color:#395265}a{color:#00694f;text-underline-offset:4px}
header{padding:8px 0 18px}small{color:#28604f;font-weight:650;letter-spacing:.035em}
section,details{margin:18px 0;background:white;border:1px solid #dce4eb;border-radius:10px;padding:24px}
details{padding:0 22px}summary{cursor:pointer;padding:15px 0;font-weight:650;font-size:19px}
div.scroll{overflow:auto;margin:18px 0}.scroll table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #e3e9ed;padding:9px 10px}th{background:#203a51;color:white}
td:first-child,th:first-child{text-align:left;position:sticky;left:0}td{background:white}tr:nth-child(even) td{background:#f4f7fa}tr:first-child td{background:#e8eff6;font-weight:600}
td.positive{color:#007156}td.negative{color:#a53648}figure{margin:0 auto 24px;text-align:center}img{width:100%;height:auto;display:block;max-width:880px;margin:auto}nav{display:flex;gap:10px;flex-wrap:wrap}
nav a,.switch button{display:inline-block;padding:6px 16px;background:white;border:1px solid #c7d4dc;color:#1a4659;text-decoration:none;border-radius:5px;font-size:15px}
.switch{display:flex;gap:6px;flex-wrap:wrap;justify-content:center;margin:16px auto}.switch button{cursor:pointer}
.switch button[aria-pressed=true]{background:#173a50;border-color:#173a50;color:white}figcaption{font-size:14px;margin-bottom:10px}
@media(max-width:650px){main{padding:15px 10px}section,details{padding:12px}h1{font-size:25px}body{font-size:15px}summary{padding:3px 0}}
@media print{body{background:white}nav,.switch{display:none}figure[hidden]{display:block}section,details{break-before:page}figure{break-inside:avoid}}
"""


def delta(v):
    c = "positive" if v > 0 else "negative" if v < 0 else ""
    return f'<td class="{c}">{v:+.3f}</td>' if v else "<td>—</td>"


def table(rows):
    header = [
        "配置",
        "人框 AP",
        "差值",
        "球 AP",
        "差值",
        "球棒 AP",
        "差值",
        "檔案 MB",
        "縮小 %",
        "相對 L2 %",
    ]
    head = "".join(f"<th>{h}</th>" for h in header)
    parts = []
    for name, r in rows:
        fields = "".join(
            f"<td>{r[n + '_AP']:.3f}</td>" + delta(r["delta_" + n + "_AP"]) for n in AP
        )
        parts.append(
            f"<tr><td>{html.escape(name)}</td>{fields}<td>{r['file_MB']:.3f}</td><td>{r['file_reduction_pct']:.2f}</td><td>{r['rel_l2_pct']:.3f}</td></tr>"
        )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(parts)}</tbody></table></div>'


def charts(i):
    if i < 4:
        return [
            (("neck_" if i == 1 else "") + key + "_ap", label)
            for key, label in zip(AP, CODES, strict=True)
        ]
    if i == 4:
        return [
            ("original", "Ball & Bat AP"),
            ("person", "Person AP"),
            ("intervals", "95% intervals"),
        ]
    return [
        ("coco_ap", "Neck QAT · BBAT 600"),
        ("validation", "Validation · BBAT 683"),
        ("intervals", "Intervals · BBAT 683"),
        ("development", "Development · BBAT 600"),
        ("training", "Training NMSE"),
    ]


def panel(i, g, fp):
    root = REPORT / FILES[i]
    buttons = []
    graphs = []
    for j, (stem, title) in enumerate(charts(i)):
        svg = root / "figures" / (stem + ".svg")
        source = (
            "data:image/svg+xml;base64," + base64.b64encode(svg.read_bytes()).decode()
        )
        buttons.append(
            f'<button type="button" aria-pressed="{str(j == 0).lower()}" onclick="show(this,{j})">{title}</button>'
        )
        graph = f'<img alt="{html.escape(title)}" src="{source}">'
        caption = f'<figcaption><a download="{stem}.svg" href="{source}">SVG</a>　<a download="{stem}.png" href="data:image/png;base64,{base64.b64encode(svg.with_suffix(".png").read_bytes()).decode()}">PNG</a></figcaption>'
        graphs.append(
            "<figure" + (" hidden" if j else "") + ">" + graph + caption + "</figure>"
        )
    scores = [("FP32", fp)]
    if i < 4:
        g = sorted(g, key=lambda r: -r["bits"])
    for r in g:
        if i < 4:
            name = r["method"] + f" {r['bits']}b"
        elif i == 4:
            name = (
                r["method"][0]
                + str(r["bits"])
                + (" + Z1FP" if "+" in r["method"] else "")
            )
        else:
            name = r["run"]
        scores.append((name, r))
    return (
        f'<p>{DETAIL[i]}</p><div class="switch">{"".join(buttons)}</div>{"".join(graphs)}'
        + table(scores)
    )


def create(models, groups):
    intro = """<p><strong>Person AP</strong> 使用 COCO val2017 的 5,000 張原圖。<strong>Ball AP 與 Bat AP</strong> 使用 BBAT search-val 的 600 張棒球影像，共標註 362 顆棒球和 489 支球棒。</p>
<p>只評 YOLO 偵測框，IoU 0.50–0.95。人框信心門檻 0.25，棒球與球棒 0.001。所有模型均關閉水平翻轉。</p>"""
    guide = """<p>差值為各列減 FP32，單位是 AP 點。檔案用十進位 MB 表示。相對 L2 誤差只比較對齊的卷積權重。表格保留三位小數，差值由完整精度計算。</p>
<p>各方法的 7b 到 4b 連成實線，3b 星號代表 Tri+。縱軸雙斜線表示縮短沒有測量點的區間。FP32 與 W8 請看數值表。</p>"""
    for single in (False, True):
        title = "Backbone 量化比較" if single else "量化前後的 AP 與權重差異"
        body = f'<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style><main><header><small>YOLO S16　/　COCO val2017 + BBAT　/　No flip</small><h1>{title}</h1>{intro}</header>'
        if single:
            body += '<nav><a href="results.csv">CSV</a><a href="backbone_ap.pdf">圖表 PDF</a><a href="ap_table.pdf">數值表</a></nav>'
            body += (
                "<section>"
                + guide
                + panel(0, groups["backbone"], models["fp32"])
                + "</section>"
            )
        else:
            body += '<nav><a href="comparison.xlsx">Excel 對照表</a><a href="figures.pdf">圖表 PDF</a><a href="tables.pdf">數值表 PDF</a><a href="results.csv">全部 CSV</a><a href="weights_by_region.csv">分區權重差異</a><a href="../yolo_figures.zip">PNG 與 SVG</a></nav>'
            body += (
                "<section><h2>量化前後</h2><p>配置順序為 Backbone、Neck、Person Head、Ball &amp; Bat Head。W8 已經量化。</p>"
                + table([(models[k]["configuration"], models[k]) for k in POINTS])
                + guide
                + "</section>"
            )
            for i, g in enumerate(GROUPS):
                body += (
                    "<details"
                    + (" open" if i == 0 else "")
                    + "><summary>"
                    + html.escape(NAMES[i])
                    + "</summary>"
                    + panel(i, groups[g], models["fp32"])
                    + "</details>"
                )
        body += """</main><script>function show(el,n){const root=el.parentElement.parentElement;root.querySelectorAll('figure').forEach((v,i)=>v.hidden=i!==n);root.querySelectorAll('button').forEach((v,i)=>v.setAttribute('aria-pressed',String(n===i)))}</script></html>"""
        path = (REPORT / "yolo_backbone" if single else DEST) / "index.html"
        path.write_text(body, encoding="utf-8")
