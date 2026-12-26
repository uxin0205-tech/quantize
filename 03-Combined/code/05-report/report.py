"""One portable, offline reading view built from immutable results and live queue evidence."""

import base64
import csv
import re
from datetime import datetime
from html import escape as esc
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

from markdown_it import MarkdownIt

from final06.coordinate_plan import ARMS
from final06.protocol import ROOT, RUN, read, sha
from final06.system_catalog import save_text

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
WORK = RUN / "thesis/review"
CROP = WORK / "03-crop"
LUT = WORK / "02-lut"
DEPLOYMENT = WORK / "delta-coco"
CROSS = WORK / "cross"
EXT = WORK.parent / "extension"
MAMBA = WORK.parent / "coordinates"
Y, M, S, I = [
    ROOT / "results" / name
    for name in ("01-YOLO", "02-MambaPose", "03-System", "04-Innovation")
]
MD = MarkdownIt("commonmark", {"html": False}).enable("table")
PAGES = {
    "home": "研究總覽",
    "yolo": "YOLO",
    "mamba": "MambaPose",
    "system": "兩者串接",
    "lut": "查表方案",
    "thesis": "論文與創新",
    "queue": "實驗進度",
}
NOTES = re.split(r"(?m)^## (?:摘要草稿|\d　[^\n]*)\n", (HERE / "notes.md").read_text())[
    1:
]
assert len(NOTES) == 10


def csv_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fmt(x):
    if x is None or x == "":
        return "—"
    if isinstance(x, float):
        return f"{x:.3f}"
    if isinstance(x, str) and re.fullmatch(r"-?\d+\.\d{4,}(?:e[+-]?\d+)?", x):
        return f"{float(x):.3f}"
    return str(x)


def tab(columns, data, selected="", attrs=None, table_id=""):
    def cell(tag, x):
        field = fmt(x)
        css = ' class="prose"' if len(field) > 31 else ""
        return f"<{tag}{css}>{esc(field)}</{tag}>"

    header = "".join(cell("th", c) for c in columns)
    body = []
    for i, row in enumerate(data):
        if len(columns) != len(row):
            raise ValueError(columns)
        info = attrs[i] if attrs else ""
        if row[0] == selected:
            info += ' class="chosen"'
        body.append(f"<tr{info}>" + "".join(cell("td", x) for x in row) + "</tr>")
    key = f' id="{table_id}"' if table_id else ""
    return f'<div class="wrap"{key}><table><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def grid(p, cols=None):
    rows = csv_rows(p)
    if not rows:
        return "<p>尚無完整資料。</p>"
    cols = cols or list(rows[0])
    return tab(cols, [[r[k] for k in cols] for r in rows])


def render(s, base=None):
    # All local reading material is embedded. Only primary publication links go online.
    s = re.sub(r"(?<!!)\[([^\]]+)\]\((?!https?://)[^)]*\)", r"\1", s)
    html = MD.render(s)
    html = html.replace("<table>", '<div class="wrap"><table>').replace(
        "</table>", "</table></div>"
    )
    if base:

        def embed(match):
            path = base / match[1]
            if path.suffix != ".png" or path.resolve().parent != base:
                raise ValueError(path)
            return (
                'src="data:image/png;base64,'
                + base64.b64encode(path.read_bytes()).decode()
                + '"'
            )

        html = re.sub(r'src="([^"]+)"', embed, html)
    return re.sub(r"<td([^>]*)>([^<]{24,})</td>", r'<td class="prose">\2</td>', html)


def disclosure(title, body):
    return f"<details><summary>{esc(title)}</summary>{body}</details>"


def history(folder, n):
    src = (folder / "README.md").read_text()
    parts = re.split(r"(?m)^## ", src)[1 : n + 1]
    text = ""
    for part in parts:
        title, content = part.split("\n", 1)
        content = re.sub(r"(?m)^0[1-4] +/.*$", "", content)
        content = content.split("### 目前的取捨")[0]
        text += disclosure(title, render(content, folder))
    return text


def intro(title, lead):
    return "<h1>" + esc(title) + "</h1><p class=lead>" + esc(lead) + "</p>"


def cards(*items):
    return (
        '<div class="cards">'
        + "".join(
            f'<div class="card">{k}<b>{v}</b><small>{desc}</small></div>'
            for k, v, desc in items
        )
        + "</div>"
    )


def active(q):
    name = q["active"] or ""
    labels = {
        "detect-roi": "YOLO 完整人框偵測",
        "crops-roi": "依人框裁切",
        "score-roi": "YOLO 串接姿態評分",
        "compare-roi": "YOLO 配對分析",
        "w8-grid": "建立 W8 座標對照",
        "prepare-": "M04 準備特徵",
        "fit-cr": "M04 座標 QAT",
        "pack-cr": "M04 整數封裝",
        "score-cr": "M04 串接評分",
        "pose-score": "跨偵測器評分",
        "compare-": "配對統計",
        "stream-": "影片測速",
        "timing-": "查表測速",
    }
    if not name:
        return esc(q["note"] or "等待下一項工作")
    label = next((v for k, v in labels.items() if name.startswith(k)), "執行中")
    return esc(f"{label} · {name}")


def progress(q):
    n = len(q["jobs"])
    done = sum(j["status"] in ("done", "reused") for j in q["jobs"])
    failed = sum(j["status"] == "failed" for j in q["jobs"])
    blocked = sum(j["status"] == "blocked" for j in q["jobs"])
    handoff = WORK / "04-main/handoff.json"
    retry = read(handoff)["state"] if handoff.exists() else None
    extra = ""
    if failed or blocked:
        msg = f"{failed} 項失敗，{blocked} 項因前置工作未完成而暫停。"
        if retry == "waiting":
            msg += "已排入重試。這輪測速結束後，會用已核對的 system 隔離副本接續。"
        extra = f'<div class="call warn">{msg}</div>'
    return (
        f'<div class="row"><strong>主實驗　{done} / {n}</strong><small>{active(q)}</small></div><div class="progress"><span style="width:{100 * done / n:.3f}%"></span></div>'
        + extra
        + extra_progress()
    )


def extra_progress():
    plan = CROSS / "plan.json"
    if not plan.exists():
        return ""
    stages = [
        ("已核對", "verified.json"),
        ("待比對", "scores/balanced-w6467/proof.json"),
        ("已裁切", "crops/balanced/proof.json"),
        ("已偵測", "detections/balanced/proof.json"),
    ]
    replay = next((s for s, p in stages if (DEPLOYMENT / p).is_file()), "待執行")
    names = read(plan)["profiles"]
    n = sum((RUN / "system/scores" / x / "proof.json").is_file() for x in names)
    analysis = "已統計" if (CROSS / "effects.json").is_file() else "待統計"
    return f'<p class="note">另列驗證計畫，不計入主佇列　·　差值版完整串接{replay}　·　雙模型交叉評分 {n} / {len(names)}，{analysis}</p>'


def deployment():
    file = DEPLOYMENT / "verified.json"
    if not file.exists():
        return None
    r = read(file)
    if (
        r["plan"] != sha(DEPLOYMENT / "plan.json")
        or r["code"] != sha(HERE / "delta_eval.py")
        or r["fp_opcodes"] != [0, 0]
        or r["scores"]
        != read(RUN / "system/scores/balanced-w6467/proof.json")["scores"]
        or r["joints"] != r["scores"]["boxes"] * 17
    ):
        raise ValueError("Different deployment evidence")
    return r


def deployment_note():
    r = deployment()
    if r is None:
        return "70.663 來自平衡版的完整評分。差值部署版已核對全部候選索引與兩個模型各 12 筆輸入，完整 COCO 比對尚待完成。"
    s = r["scores"]
    return f"差值部署版重跑 {s['images']:,} 張後得到 {s['AP']:.3f} AP。{s['boxes']:,} 個人框、{r['joints']:,} 組關節整數輸出、配對紀錄及完整指標皆與原查表版本相同。"


def home(q, models):
    sample = ["reference", "w8-w8", "w8-w6467", "balanced-w6467", "compact-w6467"]
    names = ["原始系統", "雙 W8 基準", "整數最高分", "採用的平衡版", "精簡版"]
    body = intro(
        "兩階段姿態估計的整數量化",
        "先用 YOLO 找人，再由 MambaPose 逐人估姿。採用平衡版後，兩份權重比雙 W8 小 26.74%，完整串接比原始系統低 0.278 AP。",
    )
    body += cards(
        ("串接 Pose AP", "70.663", "原版 70.941"),
        ("雙模型權重", "22.813 MB", "雙 W8 為 31.138 MB"),
        ("查表檔含標頭", "145,443 B", "INT16 基準加 INT8 差值"),
    )
    body += progress(q)
    body += """<div class="topics">
    <a href="#yolo"><b>01　YOLO</b>融合區量化、人框 QAT、球與球棒</a>
    <a href="#mamba"><b>02　MambaPose</b>SS2D、Transformer、關節座標 QAT</a>
    <a href="#system"><b>03　兩者串接</b>68 組模型、部署容量與影片速度</a></div>"""
    body += '<p class="note">工作數含訓練、封裝、評分及統計。新方法完成配對比較後才判讀效果。</p>'
    body += "<h2>哪個版本適合使用？</h2>"
    body += tab(
        ["用途", "模型組合", "Pose AP", "差原版", "權重 MB"],
        [
            [a, b, *[models[b][col] for col in ("Pose AP", "差原版", "QMS MB")]]
            for a, b in zip(names, sample, strict=True)
        ],
        "採用的平衡版",
    )
    body += f'<div class="call"><strong>查表只採用分塊差值</strong><p>省下 66,975 B，相當於原始查表的 31.53%。權重檔大小不變。{deployment_note()}</p></div>'
    body += '<p class="note">分頁按研究問題排列。點選各頁的三角形可展開原始比較與圖表。全文閱讀會把所有章節排在一起。</p>'
    return body


def forest(rows, coverage):
    """A symmetrical AP scale with the paired effect and interval printed for every row."""
    if not rows:
        return ""
    extent = max(abs(x) for _, mid, bounds in rows for x in (mid, *bounds))
    scale = 46 / max(0.001, extent)
    items = []
    for name, mid, (lo, hi) in rows:
        if lo > hi:
            raise ValueError("Reversed interval")
        items.append(
            f'<div class="estimate"><span>{esc(name)}</span>'
            f'<div class="axis" aria-hidden="true"><i style="left:{50 + lo * scale:.4f}%;width:{(hi - lo) * scale:.4f}%"></i>'
            f'<b style="left:{50 + mid * scale:.4f}%"></b></div>'
            f"<span>{mid:+.3f}　[{lo:+.3f}, {hi:+.3f}]</span></div>"
        )
    return (
        '<div class="charts"><strong>串接 Pose AP 差值</strong>'
        + "".join(items)
        + f"<small>圓點為三種子平均，橫線為 {coverage}% 配對區間。中線代表差值為零。往右表示 AP 較高，跨過中線時無法確定方向。</small></div>"
    )


def pose_effects():
    estimates = []
    for key, name in ARMS.items():
        p = MAMBA / "effects" / f"{key}.json"
        if p.exists():
            evidence = read(p)
            if evidence["plan"] != sha(MAMBA / "plan.json"):
                raise ValueError("Changed MambaPose comparison")
            result = evidence["contrasts"]["vector"]
            estimates.append((name, result["AP"]["difference"], result["adjusted"]))
    return estimates


def crop_replay():
    receipt = CROP / "paths.json"
    if not receipt.exists():
        return ""
    p = read(receipt)
    if (
        p["code"] != sha(HERE / "roi_paths.py")
        or p["results"] != sha(CROP / "paths.csv")
        or p["scores"] != sha(CROP / "scores.csv")
    ):
        raise ValueError("Changed crop replay")
    rows = csv_rows(CROP / "paths.csv")
    summary = []
    for key, title in [("equal", "等權"), ("shuffle", "錯配"), ("compact", "精簡版")]:
        group = [r for r in rows if r["reference"] == key]
        assert [r["seed"] for r in group] == ["1221", "1222", "1223"]
        summary.append(
            [
                title,
                *[
                    mean(float(r[k]) for r in group)
                    for k in (
                        "original",
                        "geometry_only",
                        "network_only",
                        "both",
                        "cell_change_pct",
                    )
                ],
            ]
        )
    return (
        "<h2>為什麼人框變動後，串接 AP 卻很接近？</h2>"
        + render(
            "**事後診斷**　固定同一份 M04 權重，利用已儲存的整數輸出重算 5,000 張。將對照組的裁切幾何或關節預測換成裁切尺度組的結果。幾何包括人框、中心、尺度與座標映回方式。關節預測包括裁切圖內的座標和信心。"
        )
        + tab(
            ["對照", "原本 AP", "只換幾何", "只換關節預測", "兩者都換", "選格改變 %"],
            summary,
        )
        + render(
            "相對等權組，單獨更換任一部分時平均 AP 均降低。兩者一起換回相符的配置，平均 AP 回到 70.542。此結果顯示裁切圖內的關節座標要搭配該次裁切的幾何一起解讀。單換一項是人為混合測試，不能當成實際部署的精度或獨立因果效應。"
        )
        + disclosure(
            "配對規則與九筆重播結果",
            render(
                f"每組有 10,750 個人框。按影像與偵測信心配對，共 {p['kept']:,} 個唯一對應，另 {p['ties']} 個同分框保留對照值。三個種子與三種對照合計 9 筆，兩項都換與正式結果最多相差 {max(abs(float(r['ties'])) for r in rows):.6f} AP。選格改變率分母為唯一對應的人框數乘以 17。"
            )
            + tab(
                [
                    "種子",
                    "對照",
                    "原本",
                    "只換幾何",
                    "只換關節預測",
                    "兩者都換",
                    "正式 AP",
                ],
                [
                    [
                        r[k]
                        for k in (
                            "seed",
                            "reference",
                            "original",
                            "geometry_only",
                            "network_only",
                            "both",
                            "full_AP",
                        )
                    ]
                    for r in rows
                ],
            ),
        )
    )


def yolo():
    body = intro(
        "人框、球與球棒分開看",
        "固定 MambaPose W6467，只換 YOLO 融合區時，T4 的串接 AP 最高。球 AP、球棒 AP、MLB 球 F1 則分別由 L4、H4 和 F4 領先。",
    )
    body += render(
        "**骨幹 7 · 融合 4 · 人框 7 · 球與球棒 7** 是部署版的權重位元。人框實驗改用較小的 6/4/6/6 配置，以確認低位元邊界偏移的影響。"
    )
    body += "<h2>裁切放大後，誤差會變多少？</h2><p>精簡版在已配對的標註人框上，中型人物的平均邊界誤差為 <em>5.085</em> 個裁切像素，大型為 <em>3.300</em>。因此加入正確尺度、等權及錯配尺度三組對照。</p>"
    body += render(
        "9 份權重皆已完成訓練與封裝。12 幀實拍核對中，每組 50 個人框的邊界都發生變動，信心和球類輸出一致。"
    )
    headers = ["方法", "種子 1221", "種子 1222", "種子 1223", "平均 AP"]
    scores = []
    for code, title in [("e", "等權"), ("c", "裁切尺度"), ("s", "尺度錯配")]:
        s = []
        for seed in (1221, 1222, 1223):
            name = f"roi{seed}{code}"
            p = RUN / "system/scores" / (name + "-w6467") / "proof.json"
            if p.exists():
                proof = read(p)
                assert (
                    proof["s16"] == name
                    and proof["scores"]["images"] == 5000
                    and proof["with_fp_opcode"] == 0
                )
                s.append(proof["scores"]["AP"])
            else:
                s.append("待評分")
        scores.append([title, *s, mean(s) if "待評分" not in s else None])
    body += tab(headers, scores)
    if (CROP / "effects.json").is_file():
        effects = read(CROP / "effects.json")
        body += render(
            "**裁切尺度沒有顯示穩定優勢。** 對等權的平均差為 +0.050 AP，主要來自種子 1223。另兩個種子的差值僅 +0.007 與 −0.008。和保留倍率分布的錯配組相比，平均差縮小到 +0.016。兩個校正區間都跨過零。未調整的精簡版得到 70.561 AP，仍高於三種訓練方法的平均。"
        )
        body += forest(
            [
                (title, effects[k]["delta"], effects[k]["ci"])
                for k, title in [
                    ("equal", "裁切尺度 − 等權"),
                    ("shuffle", "裁切尺度 − 錯配"),
                ]
            ],
            97.5,
        )
        body += disclosure(
            "逐種子 AP 差與區間",
            render((CROP / "RESULTS.md").read_text().split("\n", 1)[1]),
        )
        body += "<h2>投影誤差有變小嗎？</h2>"
        body += render(
            "將量化後的預測框與人工標註配對，再換算為 192 × 256 裁切圖的像素。下表取三個種子的平均，只比較各方法與未調整精簡版都命中的人物。正值代表邊界誤差變大。"
        )
        geom = csv_rows(CROP / "geometry.csv")
        metrics = csv_rows(CROP / "scores.csv")
        rows = []
        for code, title in [("e", "等權"), ("c", "裁切尺度"), ("s", "尺度錯配")]:
            group = [r for r in geom if r["detector"].endswith(code)]
            models = [r for r in metrics if r["detector"].endswith(code)]
            rows.append(
                [
                    title,
                    *[
                        f"{mean(float(r['mean_diff_px']) for r in group if r['area'] == a):+.3f}"
                        for a in ("medium", "large")
                    ],
                    *[
                        mean(float(r[k]) for r in models)
                        for k in ("person_AP", "AP75", "wrists")
                    ],
                ]
            )
        body += tab(
            ["人框訓練", "中型 Δ px", "大型 Δ px", "人框 AP", "姿態 AP75", "手腕 PCK"],
            rows,
        )
        body += render(
            "中型人物原本的投影誤差較高，但裁切尺度組的誤差又比精簡版增加 0.030 像素。現有證據無法支持這個加權方式能改善中型人物的邊界定位。"
        )
        body += disclosure(
            "9 組邊界與命中誤差",
            grid(CROP / "geometry.csv") + grid(CROP / "scores.csv"),
        )
        body += crop_replay()
    else:
        body += '<p class="note">表中只列已完成 5,000 張的串接 Pose AP。各方法皆採相同的 256 張訓練圖。</p>'
    body += disclosure(
        "訓練與 12 幀實拍核對",
        grid(
            DATA / "heads.csv",
            [
                "ID",
                "種子",
                "方法",
                "碼值改變",
                "倍率改變",
                "QMS_B",
                "影格人框",
                "座標有變",
                "平均邊界變動_px",
            ],
        ),
    )
    body += "<h2>先前的量化與球類實驗</h2>" + history(Y, 4)
    ball = (
        (EXT / "RESULTS.md").read_text().split("## YOLO 球類評分")[1].split("[補齊")[0]
    )
    body += disclosure(
        "補測的球類結果 · BBAT 683 張與 MLB 408 張",
        render(
            ball
            + "\n\nygate、yequal、yroll 和 ylut 的球類輸出與 compact 逐筆相同，已補齊原有 8 筆缺值。"
        ),
    )
    return body


def mamba():
    body = intro(
        "先找出關節位置偏差的來源",
        "部署版的骨幹、SS2D、Transformer 與讀出分別為 6/4/6/7 位元。以下用更低位元的 3/3/3/8 研究訓練能恢復多少精度。",
    )
    body += cards(
        ("訓練前", "68.134 AP", "固定精簡版人框"),
        ("向量監督", "69.174 AP", "三種子平均增加 1.040"),
        ("選格距離加權", "69.126 AP", "比向量監督低 0.049"),
    )
    body += "<h2>選錯格子，還是同一格內偏移？</h2><p>把同一個關節的格內座標換成 W8 輸出，比只換格子多改善 0.799 AP。這是混合輸出的診斷實驗。後續直接教學生在自己選的格子內預測座標。</p>"
    scores = (MAMBA / "RESULTS.md").read_text().split("### 三個種子對照", 1)[1]
    effects = pose_effects()
    if effects:
        body += "<h2>相對向量監督，哪些方法提高 AP？</h2>" + forest(effects, 99.375)
    body += render(scores.split("### 每次訓練")[0])
    body += disclosure(
        "各次訓練與逐種子評分", render(scores.split("### 每次訓練與整數推論")[-1])
    )
    body += "<h2>從狀態飽和到低位元 QAT</h2>" + history(M, 6)
    return body


def factorial():
    if not (CROSS / "plan.json").exists():
        return ""
    body = "<h2>人框與關節的兩種訓練方法能一起用嗎？</h2>"
    body += render(
        "固定低位元配置，以 YOLO 的等權與裁切尺度、M04 的向量與同格座標交叉組合。每個種子各跑 4 組，共 12 組，沿用相同的已訓練權重。兩個模型同時更換方法的總效果，和兩個方法是否互相增強，是不同問題。"
    )
    if not (CROSS / "effects.json").exists():
        return (
            body
            + '<p class="note">等 12 組完成後再計算交互作用。這是追加實驗，與原本 68 組分開列出。</p>'
        )
    data = read(CROSS / "effects.json")
    if data["plan"] != sha(CROSS / "plan.json") or data["scores"] != sha(
        CROSS / "scores.csv"
    ):
        raise ValueError("Changed factorial results")
    rows = csv_rows(CROSS / "scores.csv")
    cells = []
    for det, a in (("equal", "等權"), ("crop", "裁切尺度")):
        for pose, b in (("vector", "向量"), ("xy", "同格座標")):
            group = [r for r in rows if r["YOLO"] == det and r["M04"] == pose]
            assert [r["seed"] for r in group] == ["1221", "1222", "1223"]
            ap = [float(r["AP"]) for r in group]
            cells.append([a, b, *ap, mean(ap), mean(float(r["AP75"]) for r in group)])
    body += tab(
        ["人框 QAT", "姿態 QAT", "1221", "1222", "1223", "平均 AP", "平均 AP75"], cells
    )
    titles = {
        "combined": "兩者同時更換",
        "detector": "裁切尺度主效應",
        "pose": "同格座標主效應",
        "interaction": "交互作用",
    }
    body += forest(
        [(titles[k], r["delta"], r["ci"]) for k, r in data["contrasts"].items()], 98.75
    )
    body += render(
        "主效應是固定另一模型方法後的平均差。交互作用為裁切尺度下的座標增益減去等權下的座標增益。數值為正代表搭配裁切尺度時座標監督的增益較大。"
    )
    return body + disclosure(
        "交叉實驗的個別結果",
        grid(CROSS / "scores.csv", ["id", "boxes", "AP", "AP75", "wrists", "bytes"]),
    )


def stream_times():
    path = EXT / "stream/timing.csv"
    if not path.exists():
        return ""
    rows = csv_rows(path)
    summary = []
    for key, title in [
        ("w8-w8", "雙 W8"),
        ("balanced-w6467", "平衡版"),
        ("compact-w6467", "精簡版"),
    ]:
        group = [r for r in rows if r["系統"] == key and r["原版人數"] == "all"]
        assert len(group) == 3 and all(int(r["幀數"]) == 264 for r in group)
        summary.append(
            [
                title,
                *[
                    median(float(r[k]) for r in group)
                    for k in ("FPS", "P50 ms", "P95 ms")
                ],
                max(int(r["雙程序顯存取樣峰值 MiB"]) for r in group),
            ]
        )
    loss = 100 * (1 - summary[1][1] / summary[0][1])
    return (
        "<h2>壓縮後，影片推論有加快嗎？</h2>"
        + tab(
            ["系統", "FPS", "延遲 P50 ms", "延遲 P95 ms", "顯存取樣峰值 MiB"],
            summary,
            "平衡版",
        )
        + render(
            f"在 RTX 5090 上，平衡版權重縮小 26.74%，影片吞吐量較雙 W8 低 {loss:.2f}%。影片共 294 幀，前 30 幀暖機。延遲從開始偵測計至姿態結果產生，兩個程序可重疊處理相鄰幀。各欄為三輪中位數，顯存取三輪最高取樣值。這組測量使用原查表，差值版的單模型對照另見查表方案。"
        )
        + disclosure("空卡測速的逐輪與人數分層結果", grid(path))
    )


def system(models):
    body = intro(
        "固定評分流程，直接查模型組合",
        "使用 5,000 張 COCO val2017，門檻 0.25，B1、Joint4。Pose AP 包含前段偵測的影響。早期固定外部人框的 71.927 使用另一套輸入。",
    )
    body += (
        """<div class="filters"><input id="q" type="search" placeholder="搜尋模型或位元" aria-label="搜尋模型或位元"><select id="limit" aria-label="模型容量上限"><option value="100">不限容量</option>"""
        + "".join(
            f'<option value="{i}">≤ {i} MB</option>' for i in [17, 19, 21, 23, 25, 28]
        )
        + """</select><select id="rank" aria-label="排序"><option value="ap">姿態 AP 由高至低</option><option value="mb">權重由小至大</option><option value="ball">球 AP 由高至低</option><option value="bat">球棒 AP 由高至低</option></select><strong id="count">68 / 68 組</strong></div>"""
    )
    cols = [
        "組合 ID",
        "Pose AP",
        "差原版",
        "QMS MB",
        "球 AP",
        "球棒 AP",
        "MLB 球 F1",
        "人框 AP",
        "手腕 PCK",
        "人框數",
        "YOLO 位元",
        "M04 位元",
        "姿態 F1",
    ]
    numeric = {"ap": "Pose AP", "mb": "QMS MB", "ball": "球 AP", "bat": "球棒 AP"}
    rows = [v for k, v in models.items() if k != "reference"]
    attributes = [
        "".join(f' data-{key}="{float(r[k])}"' for key, k in numeric.items())
        for r in rows
    ]
    body += tab(
        cols,
        [[r[k] for k in cols] for r in rows],
        "balanced-w6467",
        attributes,
        "records",
    )
    body += '<p class="note">綠底為平衡版。橫向捲動可看完整欄位。68 組都已補齊球類成績，含一組查表對照。排序採未四捨五入數值。</p>'
    body += "<h2>換偵測器後，向量基準有何改變？</h2>"
    pairs = csv_rows(DATA / "vector-pairs.csv")
    nums = [
        [float(r[k]) for k in ("compact AP", "balanced AP", "平衡減精簡")]
        for r in pairs
    ]
    body += tab(
        ["種子", "精簡版 AP", "平衡版 AP", "平衡減精簡"],
        [[r["種子"], *a] for r, a in zip(pairs, nums, strict=True)]
        + [["平均", *[mean(v) for v in zip(*nums, strict=True)]]],
        "平均",
    )
    body += '<p class="note">每一列使用同一份 3/3/3/8 向量模型。平均差只描述這三個種子，不能套用到部署版。</p>'
    body += disclosure(
        "人數分層與跨偵測器比較",
        render(
            "先前回歸距離加權相對向量基準的差異如下。398 張至少有 5 位有效標註人物的影像平均少漏 5.67 人，但多 2 次誤報。"
        )
        + grid(DATA / "prior-effects.csv")
        + "".join(
            grid(EXT / k)
            for k in ("transfer.csv", "crowds-effects.csv")
            if (EXT / k).exists()
        ),
    )
    body += factorial() + stream_times() + history(S, 3)
    return body


def lut():
    body = intro(
        "INT16 基準加 INT8 差值",
        "只有相近且可精確還原的表值才共用基準。每個位置存一個有號差值，讀取時相加。無法安全縮小的表保持原來的整數表示。",
    )
    source = csv_rows(DATA / "costs.csv")
    bars = ""
    for mode, title in (("raw", "原始表"), ("delta", "差值表")):
        a, b = [int(r["ROM_B"]) for r in source if r["方法"] == mode]
        if mode == "delta":
            for key, v in (("s16", a), ("m04", b)):
                receipt = read(LUT / (key + "-deployment.json"))
                assert receipt["bytes"] == v and len(receipt["outputs"]) == 12
                assert receipt["rom"] == sha(LUT / "rom" / (key + "-delta.bin"))
                assert receipt["manifest"] == sha(
                    ROOT / "deploy/06-delta" / ("06-" + key) / "SHA256SUMS"
                )
            assert a + b == 145443
        bars += f'<div class="chart"><span>{title}</span><div class="bar"><i style="width:{100 * a / 212418:.5f}%">{a:,}</i><i style="width:{100 * b / 212418:.5f}%">{b:,}</i></div><strong>{a + b:,} B</strong></div>'
    body += (
        '<div class="charts">'
        + bars
        + "<small>深藍為 YOLO，綠色為 MambaPose。含每張候選表的描述資料。</small></div>"
    )
    body += '<div class="call"><strong>共省 66,975 B，減少 31.53%</strong><p>25 張表中有 9 張改用分塊差值。這個百分比只適用於查表檔，兩份 QMS 共 22.813 MB，大小維持不變。</p></div>'
    body += tab(
        ["模型", "原始 B", "含標頭 B", "節省 B", "原始峰值 MiB", "差值峰值 MiB"],
        [
            ["YOLO", "102,572", "70,837", "31,735", "86.648", "86.931"],
            ["MambaPose", "109,846", "74,606", "35,240", "43.287", "46.632"],
        ],
    )
    body += render(
        "**已核對**　86,027 個候選索引全部還原正確。兩個模型各 12 筆真實輸入與基準輸出一致。單模型的 GPU 張量峰值略有增加，尚未證明可加速推論。\n\n**使用位置**　`03-Combined/deployment/current/` 下的 YOLO 和 MambaPose 兩份部署副本預設使用此法。原始評分版本保留作對照。"
    )
    body += render(
        "### 一次實際查表\n\nYOLO 的 `logistic` 表每 64 個值共用一個基準。查第 150 號索引時，先以 150 除以 64 取整數 2，讀出第 2 組的基準 17,022，再讀出第 150 號的差值 −38。兩者相加，原值就是 **16,984**。每次只需一個基準和一個差值，無須讀取前 149 筆。\n\n在專案根目錄用 CPU 執行 `python3 -B 03-Combined/deployment/current/rom/rom_read.py --lookup s16 logistic 150`，可重現這筆查表並核對兩份 ROM 的解碼結果。位址說明檔另存，不計入 ROM。"
    )
    body += disclosure("用四個數字看懂編碼、標頭與運算成本", render(NOTES[7]))
    entries = [r for r in csv_rows(DATA / "tables.csv") if r["方法"] == "delta"]
    assert len(entries) == 25 and sum(int(r["區塊長度"]) > 0 for r in entries) == 9
    body += disclosure(
        "逐表核對 25 張表的容量",
        tab(
            ["模型", "表名", "分塊長度", "原始 B", "含標頭 B"],
            [
                [
                    r["模型"],
                    r["名稱"],
                    r["區塊長度"] if int(r["區塊長度"]) else "保留",
                    r["原始_B"],
                    r["含標頭_B"],
                ]
                for r in entries
            ],
        ),
    )
    times = []
    for tag in ("s16", "m04"):
        file = LUT / (tag + "-timing.json")
        if file.exists():
            rec = read(file)
            for mode in ("raw", "delta"):
                ns = [median(times) for _, kind, times in rec["rounds"] if kind == mode]
                if len(ns) != 4:
                    raise ValueError("Expected four timing rounds")
                times.append(
                    [tag, "基準" if mode == "raw" else "差值", *ns, median(ns)]
                )
    body += disclosure(
        "獨立 GPU 計時",
        "<p>每輪 24 次同步 B1 網路推論，取各輪中位數，輪替執行順序。</p>"
        + (
            tab(
                ["模型", "表示", "第 1 輪", "第 2 輪", "第 3 輪", "第 4 輪", "中位 ms"],
                times,
            )
            if times
            else "<p>等待空卡測速，尚無可用數據。</p>"
        ),
    )
    if len(times) == 4:
        body += "<h2>多一次相加，需要多少時間？</h2>"
        body += tab(
            ["模型", "原始 ms", "差值 ms", "增加 ms", "變動"],
            [
                [
                    title,
                    a[-1],
                    b[-1],
                    b[-1] - a[-1],
                    f"{100 * (b[-1] / a[-1] - 1):+.2f}%",
                ]
                for title, a, b in [
                    ("YOLO", times[0], times[1]),
                    ("MambaPose", times[2], times[3]),
                ]
            ],
        )
        body += render(
            "兩種表示各用 4 輪中位時間再取中位數。差值版多了基準索引、載入、型別擴寬及相加，數字涵蓋整個網路。這是同機測量差異，無法單獨歸因於一個加法指令。"
        )
    body += "<h2>完整部署版驗證</h2>" + render(deployment_note())
    return body


def thesis():
    body = intro(
        "研究貢獻與論文草稿",
        "核心問題是量化讓哪一段定位出錯。用替換實驗找出原因，再分別檢驗人框與關節的訓練方法。",
    )
    body += tab(
        ["研究問題", "現有證據", "判讀"],
        [
            ["分布碼表與跨組修正", "4 個主比較的校正區間均含零", "個別效果尚未確定"],
            ["選格或座標", "替換座標多改善 0.799 AP", "支持優先檢驗座標"],
            [
                "裁切尺度感知",
                "相對等權 +0.050、相對錯配 +0.016 AP",
                "兩項校正區間都跨零",
            ],
            ["同格座標感知", "8 種方式各 3 個種子", "以配對結果為準"],
            ["無損查表", "查表檔縮小 31.53%", "工程成果，非首創宣稱"],
        ],
    )
    body += "<h2>已完成的消融與反例</h2>" + history(I, 3)
    body += disclosure("逐項配對效果與信賴區間", grid(I / "data.csv"))
    body += "<h2>論文草稿</h2>" + render(NOTES[0])
    for i, label in enumerate(
        [
            "方法與共同評分基準",
            "八個分區的量化依據",
            "YOLO 方法與假設",
            "MambaPose 設計與控制",
            "串接與多重比較",
            "工程貢獻與限制",
            "查表公式與硬體成本",
            "相關研究與原始文獻",
        ],
        1,
    ):
        if i == 7:
            continue
        body += disclosure(label, render(NOTES[i]))
    body += '<p class="note">查表公式及二進位驗證收在「查表方案」。未完成方法的主張仍須依完整配對結果修訂。</p>'
    return body


def status(q):
    body = intro(
        "工作進度與結果核對",
        "164 項工作包含 33 組正式 QAT。其餘為校準、整數封裝、評分、統計和測速。",
    )
    body += progress(q)
    rows = q["jobs"]
    groups = [
        ("YOLO 球類評分", rows[:7]),
        ("查表、基準與短測", rows[7:12]),
        ("YOLO 特徵與 9 組訓練", rows[12:22]),
        ("YOLO 完整串接", rows[22:59]),
        ("M04 座標與跨偵測器驗證", rows[59:-12]),
        ("查表與影片測速", rows[-12:]),
    ]

    def counts(group):
        n = sum(r["status"] in {"done", "reused"} for r in group)
        bad = sum(r["status"] in {"failed", "blocked"} for r in group)
        active = sum(r["status"] == "running" for r in group)
        return [
            n,
            len(group),
            "需檢查"
            if bad
            else "完成"
            if n == len(group)
            else "執行中"
            if active
            else "待接續",
        ]

    body += tab(
        ["研究階段", "已完成或沿用", "合計", "狀態"],
        [[label, *counts(group)] for label, group in groups],
    )
    body += render(
        "重試時，每項 GPU 工作啟動前會間隔至少 10 秒檢查兩次。若有其他計算程序，會繼續等候。原有的顯存限額仍然適用。"
    )
    if q["active"]:
        body += f'<p class="note">工作紀錄更新於 {esc(q["updated"][:19].replace("T", " "))}。每次啟動、結束及長工作監測時產生報告。</p>'
    docs = csv_rows(DATA / "jobs.csv")
    assert [r["工作"] for r in docs] == [j["id"] for j in rows]
    states = {
        "done": "完成",
        "reused": "已沿用",
        "failed": "失敗",
        "blocked": "相依失敗",
        "waiting": "等候資源",
        "todo": "待接續",
        "running": "執行中",
    }
    body += disclosure(
        "全部工作與相依順序",
        tab(
            ["序號", "工作", "原計畫資源", "狀態", "相依"],
            [
                [r["序號"], r["工作"], r["資源"], states[j["status"]], r["依賴"]]
                for r, j in zip(docs, rows, strict=True)
            ],
        ),
    )
    body += disclosure("重現方法、GPU 限額與檔案位置", render(NOTES[9]))
    return body


def main():
    q = read(WORK / "04-main/queue.json")
    models = {row["組合 ID"]: row for row in csv_rows(DATA / "system-baseball.csv")}
    assert len(models) == 69 and len(q["jobs"]) == 164
    bodies = [
        home(q, models),
        yolo(),
        mamba(),
        system(models),
        lut(),
        thesis(),
        status(q),
    ]
    nav = []
    articles = []
    for i, ((key, title), body) in enumerate(zip(PAGES.items(), bodies, strict=True)):
        if i == 4:
            nav.append('<div class="auxiliary">附錄</div>')
        if 1 <= i <= 3:
            chart = DATA / (key + ".png")
            if chart.exists():
                png = base64.b64encode(chart.read_bytes()).decode("ascii")
                lead, content = body.split("</p>", 1)
                body = (
                    lead
                    + f'</p><img class="summary-plot" alt="{title}實驗比較" src="data:image/png;base64,{png}">'
                    + content
                )
        nav.append(f'<a href="#{key}"><span>{i:02d}</span>{title}</a>')
        articles.append(
            f'<section id="{key}"><div class="kicker">{i:02d}　/　{title}</div>{body}</section>'
        )
    stamp = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M")
    src = (HERE / "layout.html").read_text()
    out = (
        src.replace("@@NAV@@", "".join(nav))
        .replace("@@DATE@@", stamp)
        .replace("@@SECTIONS@@", "".join(articles))
    )
    save_text(ROOT / "index.html", out)
    (ROOT / "index.html").chmod(0o644)


if __name__ == "__main__":
    main()
