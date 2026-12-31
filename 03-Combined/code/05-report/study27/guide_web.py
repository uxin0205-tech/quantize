"""Build the public primer and offline explorer from the same Markdown and tables."""

import argparse
import base64
import csv
import hashlib
import io
import json
from html import escape
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from bs4 import BeautifulSoup
from final06.protocol import ROOT

from .guide import NAMES, ORDER, PROJECT, SITES, chapters, method_label
from .guide_sheets import matched, training
from .share import C, M, Y

TITLES = {
    "home": "YOLO × MambaPose 整數量化",
    "yolo": "怎麼替四個區域選量化方法？",
    "mamba": "SS2D 和 Transformer 該怎麼分開測？",
    "system": "把兩個模型接起來，結果如何？",
}
JUMPS = {
    "home": ["我做了什麼", "量化入門", "讀懂分數"],
    "yolo": [
        "四區分布",
        "骨幹決選",
        "逐區回看",
        "同為 4 位元",
        "串接驗證",
        "步階與換碼",
        "補訓",
    ],
    "mamba": [
        "四區分布",
        "狀態與初篩",
        "輸入誤差",
        "容量決選",
        "逐區回看",
        "同為 4 位元",
        "預測框驗證",
        "座標與格寬",
        "逐輪檢核",
        "同預算對照",
    ],
    "system": [
        "一步步替換",
        "容量取捨",
        "九格串接",
        "選法驗證",
        "查表加法",
        "論文貢獻",
    ],
}
NEXT = {
    "home": ("yolo", "01　到 YOLO 看骨幹和融合區怎麼選"),
    "yolo": ("mamba", "02　到 MambaPose 看掃描和座標"),
    "mamba": ("system", "03　到兩者串接看整體取捨"),
    "system": ("thesis", "研究貢獻與反例"),
}
EXTRA = {
    "home": "原始對照與資料範圍",
    "yolo": "人框、裁切和球類紀錄",
    "mamba": "座標監督與關節診斷",
    "system": "68 組串接成績篩選",
}
START = {Y: "t7_t4_t7_p7", M: "f6_f4_f6_c7"}
SAMPLES = {
    Y: [
        ("骨幹與翻轉", "t7_t4_t7_p7", 0),
        ("6 種融合區", "t7_t4_t7_p7", 1),
        ("比較人框", "p6_t4_t6_p6", 2),
        ("球類頭校正", "p6_t4_t6_p6", 3),
    ],
    M: [
        ("先比骨幹", "f6_f4_f6_w8", 0),
        ("SS2D 決選", "f6_f4_f6_c7", 1),
        ("比較 Transformer", "f6_f4_f6_w8", 2),
        ("走到 N6", "f6_f4_n6_w8", 3),
        ("回到 F6 比讀出", "f6_f4_f6_w8", 3),
    ],
}


def data_uri(data, kind):
    return "data:" + kind + ";base64," + base64.b64encode(data).decode("ascii")


def rich(s):
    out = escape(s).split("**")
    if len(out) % 2 == 0:
        raise ValueError("Bad emphasis")
    return "".join(
        x if i % 2 == 0 else "<strong>" + x + "</strong>" for i, x in enumerate(out)
    )


def html_page(p, read):
    index = NAMES[p.tab].split().index(p.code) + 1
    html = [
        f'<div class="lesson" tabindex="-1" id="lesson-{p.code}">',
        f'<div class="lesson-count">{index:02d}　/　{JUMPS[p.tab][index - 1]}</div>',
        "<h2>" + escape(p.title) + "</h2>",
        '<p class="lesson-lead">' + rich(p.lead) + "</p>",
    ]
    for kind, x in p.body:
        if kind == "table":
            head, rows = x
            html.append(
                '<div class="wrap" tabindex="0" role="region" aria-label="'
                + escape(p.title)
                + '"><table><thead><tr>'
            )
            html.extend('<th scope="col">' + escape(h) + "</th>" for h in head)
            html.append("</tr></thead><tbody>")
            for r in rows:
                html.append(
                    "<tr>" + "".join("<td>" + rich(c) + "</td>" for c in r) + "</tr>"
                )
            html.append("</tbody></table></div>")
        elif kind == "image":
            alt, key = x
            src = data_uri(read(key), "image/svg+xml")
            html.append(
                f'<div role="group" class="study-figure" tabindex="0" aria-label="{escape(alt)}"><img src="{src}" alt="{escape(alt)}"></div>'
            )
        elif kind == "notice":
            html.append('<p class="takeaway">' + rich(x) + "</p>")
        elif kind == "heading":
            html.append("<h3>" + rich(x) + "</h3>")
        elif kind == "body":
            html.append("<p>" + rich(x) + "</p>")
        else:
            raise ValueError(kind)
    return "".join(html) + "</div>"


def controls(area, raw, method_raw):
    y = area == Y
    tab = "yolo" if y else "mamba"
    desc = (
        "原圖綜合損失越小越好。人框 AP、球類 AP 和 F1 越高越好。只有決選組才有加權損失。這裡沿用搜尋時的人框規則，請勿與後面的單類別人框成績混排。"
        if y
        else "表中是標註框 AP，越高越好。只有完成兩批確認且列入決選的組合才有平均 AP。第二批使用 1,654 個標註框。"
    )
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if len(rows) != (449 if y else 1180) or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Incomplete development candidates")

    ledger = list(csv.DictReader(io.StringIO(method_raw.decode("utf-8-sig"))))
    methods = {r["method"]: r for r in ledger}
    if len(methods) != len(ledger) or set(methods) != {
        k for r in rows for k in r["key"].split("_")
    }:
        raise ValueError("Unmatched method descriptions")
    regions = (
        ("backbone", "neck", "detect", "pose")
        if y
        else ("backbone", "ss2d", "transformer", "readout")
    )

    def number(t):
        return float(t) if t else None

    records = []
    for r in sorted(rows, key=lambda r: r["key"]):
        k = r["key"]
        if len(k.split("_")) != 4 or len(r["bits"].split("/")) != 4:
            raise ValueError(k)
        for method, bits, region in zip(
            k.split("_"), r["bits"].split("/"), regions, strict=True
        ):
            item = methods[method]
            if (
                r[region] != method
                or item["bits"] != bits
                or region not in item["regions"].split()
                or not item["explanation"]
            ):
                raise ValueError(("Invalid description", k, region))
        v = {
            "k": k,
            "b": r["bits"],
            "a": float(r["loss" if y else "AP"]),
            "c": number(r["mirror_loss" if y else "confirmation_AP"]),
            "s": number(r["decision"]),
            "n": int(r["model_bytes"]),
        }
        if y:
            v["extra"] = [
                float(r[t]) for t in ("person_AP", "ball_AP", "bat_AP", "mlb_F1")
            ]
        records.append(v)
    config = json.dumps(
        {
            "group": tab,
            "records": records,
            "start": START[area],
            "labels": {key: method_label(area, key) for key in sorted(methods)},
            "methods": {key: r["explanation"] for key, r in sorted(methods.items())},
        },
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    if "<" in config:
        raise ValueError("Invalid experimental label")
    buttons = "".join(
        f'<button type="button" data-key="{k}" data-zone="{i}">{name}</button>'
        for name, k, i in SAMPLES[area]
    )
    return f"""
    <div class="guide-lab" tabindex="-1" id="try-{tab}">
      <h2>動手試一次，只換一區會怎樣？</h2>
      <p>按下面的區域，其他三區會固定。按表內的方法改成新的起點，再換下一區。只顯示實際測過的組合。</p>
      <div class="guide-shortcuts">{buttons}</div>
      <label>從 {len(rows):,} 筆開發配置選起點<select aria-label="起始配置"></select></label>
      <div class="zone-set" role="group" aria-label="選擇要更換的區域"></div>
      <p class="guide-action"></p>
      <label class="guide-fix"><input type="checkbox">只看這一區位元數相同的候選</label>
      <p class="guide-result" aria-live="polite"></p>
      <div class="wrap" role="region" aria-label="其他三區相同的候選方法" tabindex="0">
       <table><thead><tr></tr></thead><tbody></tbody></table>
      </div>
      <p class="guide-guide" aria-live="polite"></p>
      <details class="guide-key"><summary>這些候選方法實際改了什麼？</summary><dl></dl></details>
      <p class="guide-path"></p>
      <div class="guide-shortcuts"><button class="guide-back" type="button">退回上一步</button><button class="guide-reset" type="button">重設</button></div>
      <p class="tip">{desc}</p>
      <p class="tip">破折號代表該欄未測或未列入決選。每一步都是從已存的測試中挑選，未啟動訓練。封裝大小只計搜尋時單一模型的檔案。</p>
      <script type="application/json" class="candidate-data">{config}</script>
    </div>"""


def parts(dom, markup):
    chunk = BeautifulSoup(markup, "html.parser")
    for tag in list(chunk.contents):
        dom.append(tag.extract())


def progress(rows, read):
    """Show partial individual scores with no unpaired averages or selection."""

    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    completed = sum(r["AP"] is not None for r in rows)
    html = [
        '<div class="lesson-progress lesson" tabindex="-1" id="pose-progress">',
        "<h2>9 種 4 位元補訓，接回 YOLO 後的成績如何？</h2>",
        '<p class="lesson-lead">27 次訓練與整數封裝都已完成。每次固定讀出 W8，更新前三區 392 步。表內的三個種子使用相同的 10,750 個 YOLO 人框，按 5,000 張 COCO 影像重算 Pose AP。這份報告已核對 <strong>'
        + str(completed)
        + " / 27</strong> 次串接。</p>",
        '<div class="wrap" tabindex="0" role="region" aria-label="補訓與串接評分"><table><thead><tr>',
        "".join(
            '<th scope="col">' + t + "</th>"
            for t in ("訓練設定", "1221", "1222", "1223", "串接平均", "標註框平均")
        ),
        "</tr></thead><tbody>",
    ]
    for i in range(0, len(rows), 3):
        group = rows[i : i + 3]
        values = [r["AP"] for r in group]
        avg = mean(values) if None not in values else None
        gt = mean(float(r["confirmation_AP"]) for r in group)
        html.append(
            "<tr><td>"
            + escape(group[0]["method"])
            + "</td>"
            + "".join("<td>" + fmt(v) + "</td>" for v in [*values, avg, gt])
            + "</tr>"
        )
    html += [
        "</tbody></table></div>",
        '<p class="takeaway">前三列從 LSQ4 的 66.653 開始，後六列從 T4 / M4 / F4 的 70.214 開始。破折號代表本份資料尚無完整評分。最右欄使用人工標註的 1,654 個人框，未經 YOLO，請分開判讀。</p>',
    ]

    def plot(key, alt):
        src = data_uri(read(f"{M}/{key}.svg"), "image/svg+xml")
        html.append(
            f'<div class="study-figure" tabindex="0"><img src="{src}" alt="{escape(alt)}"></div>'
        )

    if completed == 27:
        html.extend(
            [
                "<h3>同一起點、同一個訓練預算，方法之間差多少？</h3>",
                "<p>五個事先指定的主要比較都按相同影像配對重抽 10,000 次。區間包含零時，仍無法確認差異方向。接著分開看 SS2D、Transformer 及兩者交互作用，後三項屬探索。</p>",
            ]
        )
        plot("primary", "五個主要比較的 AP 差與影像配對區間")
        plot("factorial", "兩種模組的格寬效果與交互作用")
    html.append(
        "<p>「只學步階」移動了量化邊界，可能連整數碼也改變。「固定碼值」把原來的整數碼鎖住，只調整倍率。即使兩者都只更新步階，限制與起點也不同。</p>"
    )
    plot("updates", "每區碼值及步階變化的比例")
    return "".join(html) + "</div>"


def compare_models(rows):
    text = [
        '<div class="lesson-progress lesson" id="pair-progress" tabindex="-1">',
        "<h2>各自補訓之後，接在一起還有效嗎？</h2>",
        '<p class="lesson-lead">每列固定種子，先保留兩邊原來的模型，再只換 YOLO、只換姿態，最後都換。下表列的是 5,000 張的串接 Pose AP。兩個起點各自跨三列共用。</p>',
        '<div class="wrap" tabindex="0" role="region" aria-label="雙模型替換"><table><thead><tr>',
        "".join(
            '<th scope="col">' + t + "</th>"
            for t in ("對照", "種子", "起點", "只換 YOLO", "只換姿態", "都換")
        ),
        "</tr></thead><tbody>",
    ]
    for row in rows:
        text.append(
            "<tr><td>"
            + escape(row["family"])
            + "</td><td>"
            + str(row["seed"])
            + "</td>"
        )
        for k in ("baseline", "yolo", "mamba", "both"):
            x = row[k]
            text.append("<td>" + ("—" if x is None else f"{x:.3f}") + "</td>")
        text.append("</tr>")
    text.extend(
        [
            "</tbody></table></div>",
            "<p><strong>同位元</strong>從兩邊的 LSQ4 出發。替換的 YOLO 在融合區聯合學習權重和步階，MambaPose 則在前三區聯合學習。</p>",
            "<p><strong>部署取捨</strong>從 YOLO 6/4/6/6 與 MambaPose 6/4/6/7 出發。換上相同的補訓 YOLO，姿態端改用 4/4/4/8 的兩區局部格寬組。這裡位元與方法一起改變。</p>",
            '<p class="takeaway">破折號表示未完成。四格齊全後，將「都換」減掉兩個只換一邊的成績，再加回起點。差值能看出同時替換的效果是否偏離兩個單獨效果的總和。</p></div>',
        ]
    )
    return "".join(text)


def interim_status(dom, project):
    """Separate the latest queue from earlier counts in the offline snapshot."""
    root = project / C / "data/1227"
    status = json.loads((root / "status.json").read_bytes())
    jobs = (root / "jobs.csv").read_bytes()
    if hashlib.sha256(jobs).hexdigest() != status["jobs_sha256"]:
        raise ValueError("Queue snapshot changed")
    entries = list(csv.DictReader(io.StringIO(jobs.decode("utf-8-sig"))))
    done = [r for r in entries if r["status"] == "done"]
    if len(entries) != status["total"] or len(done) != status["counts"]["done"]:
        raise ValueError("Mismatched queue counts")
    header = dom.select_one("#queue h1")
    header.string = "補訓、封裝和串接各做到哪一步？"
    header.attrs["class"] = "lesson-title"
    stamp = status["updated"][5:16].replace("T", " ")
    panel = [
        '<div class="lesson-progress" id="latest-jobs">',
        f'<p class="lead">台北時間 {stamp} 匯出。下表是匯出時的進度，離線檔不會自行更新。</p>',
        f'<div class="row">後續實驗　{len(done)} / {len(entries)} 步已完成</div>',
        '<div class="wrap" tabindex="0" role="region" aria-label="後續實驗進度"><table><thead><tr><th>階段</th><th>完成</th><th>合計</th><th>實際內容</th></tr></thead><tbody>',
    ]
    for phase, title, work in (
        ("train", "YOLO 補訓", "15 次訓練與 15 份整數封裝"),
        ("score", "YOLO 串接", "偵測、裁切、姿態評分各 15 次"),
        ("baseball", "YOLO 球類", "檢查補訓對球和球棒的影響"),
        ("external", "遮擋驗證", "用 OCHuman 檢查跨資料的表現"),
        ("probe", "MambaPose 短測", "確認整數前向與梯度運算"),
        ("pose-train", "MambaPose 補訓", "學習率短測、27 次訓練及 27 份整數封裝"),
        ("pose-score", "固定 YOLO", "同一批 10,750 個人物框，每次 5,000 張"),
        ("combined", "雙模型替換", "兩組四格比較，另沿用 7 份既有評分"),
    ):
        count = sum(r["phase"] == phase for r in done)
        total = sum(r["phase"] == phase for r in entries)
        panel.append(
            f"<tr><td>{title}</td><td>{count}</td><td>{total}</td><td>{work}</td></tr>"
        )
    panel.extend(
        [
            "</tbody></table></div>",
            '<p>另有 14 步 YOLO 校正補測已完成，獨立計數。補訓成績在 <a href="#mamba">02　MambaPose</a>，兩邊換模型的結果在 <a href="#system">03　兩者串接</a>。</p></div>',
            "<h2>原始對照的工作與核對紀錄</h2>",
        ]
    )
    head = BeautifulSoup("".join(panel), "html.parser")
    for child in reversed(list(head.contents)):
        header.insert_after(child.extract())


def decorate(dom, doc=None, project=PROJECT):
    # Keep all previously published filters, matched trials and raw evidence reachable.
    done = doc is not None
    if dom.select_one("#region-controller"):
        raise ValueError("Use the unmodified report template")
    source = BeautifulSoup(
        Path(__file__).with_name("guide_interactive.html").read_text(encoding="utf-8"),
        "html.parser",
    )
    dom.head.append(source.style.extract())
    dom.title.string = "YOLO × MambaPose｜從四區量化到串接驗證"
    dom.select_one(".logo").string = "YOLO  ×  MambaPose"
    dom.select_one(
        ".footnote"
    ).string = "COCO 5,000 張　 單張推論　 Joint4　 人物門檻 0.25"
    dom.body.attrs["data-paper"] = "regions"

    def payload(key):
        if done:
            return doc.read(key)
        site, name = key.split("/")
        return (project / site / "figures" / name).read_bytes()

    def data(site, name="development"):
        return (
            doc.read(site + "/1227/" + name + ".csv")
            if done
            else (project / site / "data" / (name + ".csv")).read_bytes()
        )

    guide = chapters(project)
    fits = training(project) if not done else []
    pairs = matched(project) if not done else []
    for tab, site in SITES.items():
        sec = dom.select_one("#" + tab)
        if tab == "home":
            files = dom.new_tag("div", attrs={"class": "guide-downloads"})
            for a in list(sec.select("a[download]")):
                parent = a.parent
                files.append(a.extract())
                if not parent.get_text(strip=True) and not parent.find("a"):
                    parent.decompose()
        head = sec.find("h1")
        head.string = TITLES[tab]
        head.attrs["class"] = "lesson-title"
        old = []
        for node in list(head.next_siblings):
            node.extract()
            if node.name:
                old.append(node)
        if tab == "home":
            sec.append(files)
            parts(
                sec,
                '<div class="guide-route"><a href="#yolo">01　YOLO</a><a href="#mamba">02　MambaPose</a><a href="#system">03　兩者串接</a></div>',
            )
        shortcuts = []
        for k, name in zip(NAMES[tab].split(), JUMPS[tab], strict=True):
            shortcuts.append(
                f'<button type="button" data-guide-scroll="lesson-{k}">{name}</button>'
            )
        if tab in ("yolo", "mamba"):
            shortcuts.insert(
                0,
                f'<button type="button" class="jump-lab" data-guide-scroll="try-{tab}">試換一區</button>',
            )
        if tab == "mamba" and fits:
            shortcuts.append(
                '<button type="button" data-guide-scroll="pose-progress">已完成的補訓</button>'
            )
        if tab == "system" and pairs:
            shortcuts.append(
                '<button type="button" data-guide-scroll="pair-progress">補訓後一起換</button>'
            )
        caption = (
            EXTRA[tab]
            if not done
            else {
                "home": "彙整實驗",
                "yolo": "QAT 結果",
                "mamba": "QAT 結果",
                "system": "比較任兩組成績",
            }[tab]
        )
        shortcuts.append(
            f'<button type="button" data-guide-scroll="result-{tab}">{caption}</button>'
        )
        if tab != "home":
            parts(sec, '<div class="guide-route">' + "".join(shortcuts) + "</div>")
        for k in NAMES[tab].split():
            parts(sec, html_page(guide[k], payload))
            if k == "intro":
                sec.select_one("#lesson-intro .lesson-count").decompose()
                sec.select_one("#lesson-intro h2").decompose()
            if k in ("ywalk", "mwalk"):
                parts(sec, controls(site, data(site), data(site, "method-key")))
        if tab == "mamba" and fits:
            parts(sec, progress(fits, payload))
        if tab == "system" and pairs:
            parts(sec, compare_models(pairs))
        if tab == "home":
            parts(sec, '<div class="guide-route">' + shortcuts[-1] + "</div>")
        next_id, next_title = NEXT[tab]
        parts(
            sec,
            f'<div class="guide-more"><a href="#{next_id}">{next_title}　→</a></div>',
        )
        if done:
            ext = dom.new_tag(
                "div",
                attrs={"class": "guide-old", "id": "result-" + tab, "tabindex": "-1"},
            )
            label = dom.new_tag("h2")
            label.string = {
                "home": "整合後的實驗結果",
                "yolo": "人框、球類與同預算訓練",
                "mamba": "同位元訓練與外部評分",
                "system": "查詢完整串接成績",
            }[tab]
        else:
            ext = dom.new_tag(
                "details",
                attrs={"class": "guide-old", "id": "result-" + tab, "tabindex": "-1"},
            )
            label = dom.new_tag("summary")
            label.string = "展開" + EXTRA[tab]
        ext.append(label)
        for node in old:
            ext.append(node)
        sec.append(ext)
    dom.body.append(source.find("script", id="region-controller").extract())
    if (
        len(dom.select(".lesson[id^=lesson-]")) != len(ORDER)
        or len(dom.select(".guide-lab")) != 2
    ):
        raise ValueError("Missing guide pages")
    return dom


def extended_zip(original, project, workbook):
    """Distribute the unchanged fixed COCO comparison and the added explanatory tables."""
    buf = io.BytesIO()
    with ZipFile(io.BytesIO(original)) as old:
        digest = {
            n: h
            for h, n in (
                line.split("  ")
                for line in old.read("SHA256SUMS").decode().splitlines()
            )
        }
        base = {name: old.read(name) for name in digest}
        if len(base) != 100 or any(
            hashlib.sha256(v).hexdigest() != digest[k] for k, v in base.items()
        ):
            raise ValueError("Unexpected comparison archive")
    for site in (Y, M, C):
        folder = project / site
        needed = (
            [
                "development",
                "method-key",
                "region-tests",
                "weight-regions",
                "weight-matrices",
                "weight-histogram",
            ]
            if site != C
            else ["path-pairs", "system-baseball", "screening"]
        )
        for k in needed:
            base[f"{site}/guide/{k}.csv"] = (
                folder / "data" / (k + ".csv")
            ).read_bytes()
        for f in sorted((folder / "figures").glob("*.svg")):
            name = site + "/" + f.name
            if name in base and base[name] != f.read_bytes():
                raise ValueError(("Modified original chart", name))
            base[name] = f.read_bytes()
    base[Y + "/guide/fusion-fit.csv"] = (
        project / Y / "data/fusion-fit.csv"
    ).read_bytes()
    base[Y + "/guide/fusion-results.csv"] = (
        project / Y / "data/fusion-results.csv"
    ).read_bytes()
    for table_name in ("ochuman", "coordinate-oks-bands", "oks-bands", "thresholds"):
        base[f"{M}/guide/{table_name}.csv"] = (
            project / M / "data" / f"{table_name}.csv"
        ).read_bytes()
    for name in ("coordinate-scores", "grid-fit", "grid-epochs", "grid-results"):
        src = project / M / "data" / (name + ".csv")
        if src.exists():
            base[M + "/guide/" + src.name] = src.read_bytes()
    for name in (
        "jobs.csv",
        "status.json",
        "calibration-jobs.csv",
        "pairs.csv",
        "contrasts.csv",
        "allocation.csv",
        "starting-points.csv",
    ):
        f = project / C / "data/1227" / name
        if f.is_file():
            base[C + "/guide/" + name] = f.read_bytes()
    base["study.xlsx"] = workbook
    base["README.md"] = (
        """# 四區量化與完整串接

先開 study.xlsx。可按總覽中的表名跳轉，再用左上標題返回。分區和方法整理兩個模型，初篩與決選分頁列出，串接成績另列 68 組及原系統。

每個模型的 guide/development.csv 可固定三欄再比較第四欄。用同一模型的 method-key.csv 查欄中代碼的實作和位元，兩模型的同名字母可能表示不同操作。YOLO 依原圖和翻轉損失加權，MambaPose 依兩批標註框 AP 平均。決選排名僅在自己的容量組內有效。region-tests.csv 是單區比較，各自的 fixed 欄列出固定條件。這兩表可能共用成績，不能累加筆數。

weight-regions.csv 是區域統計，weight-matrices.csv 是逐矩陣診斷，weight-histogram.csv 為 W8 組內 RMS 標準化直方圖。03-Combined/guide/screening.csv 檢查用不同誤差排列候選的結果。03-Combined/guide/path-pairs.csv 為固定權重、配對影像重抽的探索性比較。各類別的 SVG 可直接開啟。YOLO 的 fusion-fit.csv 與 MambaPose 的 grid-epochs.csv 可重現各輪檢核圖，grid-results.csv 只放已核對的串接結果。

## 原始對照的計數範圍

"""
    ).encode() + base["README.md"]
    with ZipFile(buf, "w") as z:
        base["SHA256SUMS"] = "".join(
            hashlib.sha256(v).hexdigest() + "  " + k + "\n"
            for k, v in sorted(base.items())
        ).encode()
        for k, v in sorted(base.items()):
            f = ZipInfo(k)
            f.external_attr = 0o100644 << 16
            z.writestr(f, v, compress_type=ZIP_DEFLATED, compresslevel=8)
    return buf.getvalue()


def interim(source, pdf, dest, project=PROJECT):
    from .workbook import primer

    dest.mkdir(parents=True, exist_ok=True)
    excel = dest / "study.xlsx"
    primer(excel, project)
    xlsx = excel.read_bytes()
    dom = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    raw = dom.select_one('a[download$=".zip"]')
    archive = extended_zip(
        base64.b64decode(raw["href"].split(",")[1], validate=True), project, xlsx
    )
    raw["href"] = data_uri(archive, "application/zip")
    raw["download"] = "study.zip"
    raw.string = "下載實驗資料與向量圖 ZIP"
    p = dom.select_one('a[download$=".pdf"]')
    p["href"] = data_uri(pdf.read_bytes(), "application/pdf")
    p["download"] = "summary.pdf"
    p.string = "下載四區圖解 PDF"
    x = dom.new_tag(
        "a",
        href=data_uri(
            xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ),
        download="study.xlsx",
    )
    x.string = "下載四區篩選 Excel"
    p.insert_after(x)
    dom.select_one("article header span").string = "從量化入門到實測驗證"
    dom.select_one("footer span").string = "可離線閱讀　·　工作紀錄只計已核對的實驗"
    dom.select_one('nav a[href="#queue"]').contents[-1].replace_with("實驗紀錄")
    interim_status(dom, project)
    decorate(dom, None, project)
    (dest / "index.html").write_text(str(dom), encoding="utf-8")
    (dest / "study.zip").write_bytes(archive)
    print(
        "Primer",
        len(dom.select("img")),
        "figures and",
        len(dom.select("a[download]")),
        "downloads",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "index.html")
    p.add_argument("--project", type=Path, default=PROJECT)
    p.add_argument("pdf", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    interim(args.source, args.pdf, args.dest, args.project)
