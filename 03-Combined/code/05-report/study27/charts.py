"""Stage-two figures. Every chart can be regenerated from the published summary data."""

import argparse
import csv
from html import escape
from itertools import pairwise
from math import ceil, floor
from pathlib import Path
from statistics import mean

from study_plots import COLOR, INK, LIGHT, NOTE, ORANGE, canvas, label

from .figures import BLUE, M_NAMES, Y_NAMES, box, contrast_plot, line, precision
from .share import DATA, SHARE, C, M, Y, write_figure

PRINCIPAL = {
    "yolo": {
        "joint-scale": "聯合訓練 − 只學步階",
        "joint-weight": "聯合訓練 − 只學權重",
        "person-joint": "人物加權 − 聯合訓練",
        "person-roll": "人物加權 − 權重圖移位",
    },
    "mamba": {
        "uj-us": "等距聯合 − 只學步階",
        "uj-uw": "等距聯合 − 只學權重",
        "dm-df": "平均格寬 − 固定碼值",
        "db-dm": "兩區局部格寬 − 平均格寬",
        "db-dr": "兩區局部格寬 − 格寬移位",
    },
    "external": {"compact": "精簡版人框，人體尺度 − 向量"},
    "combined.lsq4": {"both": "兩邊聯合訓練 − 兩邊原 LSQ4"},
    "combined.deployment": {"both": "同時替換 − 精簡版"},
}


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def groups(rows, field="arm"):
    out = {}
    for r in rows:
        out.setdefault(r[field], []).append(r)
    return out


def marker(x, y, paint, title, radius=5):
    return (
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{paint}" '
        f'stroke="white" stroke-width="1.1"><title>{escape(title)}</title></circle>'
    )


def standalone(title, subtitle, columns, rows, note, *, height=48):
    """Read a numeric panel from left to right. Green indicates a positive change."""
    items = []
    for x, name in columns:
        items.append(
            label(x, 119, name, 16, "start" if x == columns[0][0] else "end", NOTE)
        )
    items.append(line(28, 133, 1081, 133))
    for i, cells in enumerate(rows):
        y = 164 + i * height
        if i % 2:
            items.append(box(18, y - height * 0.68, 1076, height - 2, LIGHT, 0.3))
        for j, ((x, _), v) in enumerate(zip(columns, cells, strict=True)):
            styled = isinstance(v, tuple)
            text, color = v if styled else (v, INK)
            items.append(
                label(
                    x,
                    y,
                    text,
                    17 if j == 0 else 18,
                    "start" if j == 0 else "end",
                    color,
                    styled or j == 0,
                )
            )
    stop = 137 + height * len(rows)
    items.append(line(28, stop, 1081, stop))
    for k, msg in enumerate(note):
        items.append(label(28, stop + 34 + k * 30, msg, 16.5, color=NOTE))
    return canvas(title, subtitle, stop + 29 + 30 * len(note), items)


def change(x, n=3):
    if abs(x) < 0.5 * 10 ** (-n):
        return (f"{0:.{n}f}", NOTE)
    return f"{x:+.{n}f}", COLOR if x > 0 else ORANGE


def frontier(records):
    ref = next(float(r["AP"]) for r in records if r["members"] == "reference")
    data = [(float(r["bytes"]) / 1e6, float(r["AP"]), r) for r in records if r["bytes"]]
    by_id = {r["family"]: (a, b, r) for a, b, r in data}
    if (
        len(by_id) != len(data)
        or min(a for a, b, r in data) < 15
        or max(a for a, b, r in data) > 32
    ):
        raise ValueError("Check axis or repeated families")
    left, right, top, bottom = 89, 704, 114, 475
    # Focus on realistic candidates. The offline interactive plot includes all scores.
    limit = 69
    upper = max(71.25, ceil(max(b for a, b, r in data) * 2) * 0.5 + 0.25)

    def xx(v):
        return left + (right - left) * (v - 15) / 17

    def yy(v):
        return bottom - (bottom - top) * (v - limit) / (upper - limit)

    items = []
    for i in range(16, 33, 2):
        p = xx(i)
        items.extend([line(p, top, p, bottom), label(p, 500, i, 15, "middle", NOTE)])
    for i in range(2 * limit, 1 + floor(2 * upper)):
        b = i / 2
        y = yy(b)
        items.extend(
            [line(left, y, right, y), label(73, y + 5, f"{b:.1f}", 16, "end", NOTE)]
        )
    items.extend(
        [
            label(28, 106, "AP", 16, color=NOTE, bold=True),
            label(
                (left + right) / 2,
                531,
                "兩份封裝的平均容量（MB）",
                17,
                "middle",
                INK,
                True,
            ),
            f'<path d="M{left} {yy(ref):.3f} H{right}" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="7 6"/>',
            box(484, yy(ref) - 25, 222, 23, "white"),
            label(right - 5, yy(ref) - 7, f"原版 {ref:.3f}", 16, "end", ORANGE, True),
        ]
    )
    visible = [(a, b, r) for a, b, r in data if b >= limit]
    best = sorted((a, b) for a, b, r in visible if r["nondominated"] == "True")
    if any(a[1] > b[1] for a, b in pairwise(best)):
        raise ValueError("Inconsistent frontier")
    if best:
        points = " ".join(f"{xx(a):.1f},{yy(b):.1f}" for a, b in best)
        items.append(
            f'<polyline points="{points}" fill="none" stroke="{COLOR}" stroke-width="1.7"/>'
        )
    for a, b, r in sorted(visible, key=lambda v: v[2]["nondominated"] == "True"):
        front = r["nondominated"] == "True"
        txt = f"{r['yolo']} × {r['mamba']} · {a:.4f} MB · {b:.4f} AP"
        items.append(
            marker(
                xx(a), yy(b), COLOR if front else "#9aafb9", txt, 5.5 if front else 4.3
            )
        )
    labels = [
        ("w8 / w8", "雙 W8"),
        ("w8 / w6467", "W8 找人"),
        ("balanced / w6467", "平衡版"),
        ("compact / w6467", "精簡版"),
        ("fusion-joint / w6467", "融合區聯合"),
        ("compact / grid-db", "兩區格寬"),
        ("fusion-joint / grid-db", "同時替換"),
        ("yfour / mchoice", "小容量對照"),
    ]
    picks = [(by_id[k], v) for k, v in labels if k in by_id]
    items.extend(
        [
            label(746, 126, "對照組", 16, color=NOTE),
            label(960, 126, "MB", 16, "end", NOTE),
            label(1078, 126, "Pose AP", 16, "end", NOTE),
            line(744, 140, 1082, 140),
        ]
    )
    for i, ((a, b, r), name) in enumerate(picks):
        y = 171 + 44 * i
        color = COLOR if r["nondominated"] == "True" else INK
        if i % 2:
            items.append(box(737, y - 26, 350, 39, LIGHT, 0.36))
        items.extend(
            [
                label(746, y, name, 16.7, color=color, bold=True),
                label(960, y, f"{a:.3f}", 16.5, "end", color),
                label(1078, y, f"{b:.3f}", 17, "end", color, True),
            ]
        )
    items.extend(
        [
            line(28, 552, 1082, 552),
            label(
                28,
                583,
                "綠點代表沒有其他受測方法能用相同或更少的容量取得更高 AP，或以較小容量達到相同 AP。",
                16.6,
                color=COLOR,
                bold=True,
            ),
            label(
                28,
                612,
                f"只畫出 AP 至少為 {limit} 的 {len(visible)} 組，其餘 {len(data) - len(visible)} 組可在互動報告查閱。容量不含另計的查表檔。相近的點會重疊。",
                16.2,
                color=NOTE,
            ),
            label(
                28,
                640,
                "每組有三個種子時先取平均。圖中差異包含抽樣與訓練變動，主要結論請使用指定比較及其區間。",
                16.2,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "模型縮小之後，姿態還有多準？",
        f"COCO val2017  ·  {len(data)} 組整數串接設定  ·  橫軸越左容量越小，縱軸越高姿態越準。橘線為原系統。",
        668,
        items,
    )


def intervals(records):
    return {
        (row["family"], row["comparison"]): {
            "difference": float(row["mean"]),
            "ci": [float(row["low"]), float(row["high"])],
            "primary": row["primary"] == "True",
            "seeds": [float(row[str(s)]) for s in (1221, 1222, 1223)],
            "level": float(row["coverage_pct"]),
        }
        for row in records
    }


def selected(area, effects, key, title, subtitle, detail):
    batch = []
    for tag, name in PRINCIPAL[key].items():
        e = effects[key, tag]
        if not e["primary"]:
            raise ValueError("Expected planned primary contrast")
        batch.append((name, e))
    write_figure(area, "primary", contrast_plot(title, subtitle, batch, detail))


def yolo(rows, measures, effects):
    write_figure(
        Y,
        "fusion",
        precision(
            "YOLO 融合區的五種訓練方式",
            f"偵測器 6/4/6/6，固定 MambaPose 6/4/6/7。原 LSQ4 串接 AP {next(r['AP'] for r in rows if r['arm'] == 'ynlsq4'):.3f}。最後一欄只評人框。",
            rows,
            Y_NAMES,
            dict.fromkeys(Y_NAMES, "ynlsq4"),
        ),
    )
    selected(
        Y,
        effects,
        "yolo",
        "聯合訓練與人物加權，哪些差異有支持？",
        "COCO val2017  ·  每項皆為前者減後者的串接 Pose AP，取三次訓練的平均。",
        "四組主要比較使用各自的 98.75% 區間。人物加權與移位的比較，檢驗權重對準人物是否有額外幫助。",
    )
    names = {"ynlsq4": "原 LSQ4", **Y_NAMES}
    by_arm = groups(rows)
    output = []
    for k, name in names.items():
        subset = by_arm[k]
        values = [
            mean(float(f[m]) for f in subset)
            for m in ("person_AP", "AP", "BBAT_ball_AP", "BBAT_bat_AP", "MLB_ball_F1")
        ]
        output.append([name] + [f"{v:.3f}" for v in values])
    write_figure(
        Y,
        "sport",
        standalone(
            "以人物為目標訓練，球與球棒表現如何？",
            "前兩欄為 COCO。球和球棒取 BBAT 正式驗證集 AP，最後一欄取 MLB 測試集的棒球 F1。",
            [
                (28, "方法"),
                (398, "人框 AP"),
                (567, "Pose AP"),
                (725, "球 AP"),
                (900, "球棒 AP"),
                (1075, "MLB F1"),
            ],
            output,
            [
                "原 LSQ4 先重跑一次，每個新方法取三次訓練的平均。BBAT 共 683 張，MLB 共 408 張，MLB 信心門檻 0.275。",
                "這是對其他任務的檢查。各資料集與指標的尺度不同，不宜相加成單一分數。",
            ],
        ),
    )
    by_contrast = groups(
        [r for r in measures if r["baseline"] == "ynlsq4"], "treatment"
    )
    items = []
    for k, name in Y_NAMES.items():
        cases = by_contrast[k]
        if len(cases) != 3:
            raise ValueError(k)
        vals = [
            mean(float(v[m]) for v in cases)
            for m in (
                "new_matches",
                "lost_matches",
                "net_new",
                "improved_on_common",
                "worsened_on_common",
                "net_common",
                "net_hits",
            )
        ]
        if abs(vals[2] + vals[5] - vals[6]) > 1e-7:
            raise ValueError("Unbalanced counts")
        items.append(
            [name]
            + [
                change(x, 1) if j in (2, 5, 6) else f"{x:.1f}"
                for j, x in enumerate(vals)
            ]
        )
    write_figure(
        Y,
        "coverage",
        standalone(
            "找回更多人或定位更準？",
            "逐人比對 6,352 個有關節標註的人，以原 LSQ4 為起點。框 IoU ≥ 0.50 才配對，關節 OKS ≥ 0.75 算達標。",
            [
                (28, "方法"),
                (304, "新配對"),
                (419, "掉配對"),
                (556, "淨達標 A"),
                (676, "未達→達"),
                (795, "達→未達"),
                (932, "淨達標 B"),
                (1077, "總變動"),
            ],
            items,
            [
                "A 計算新增與流失配對中達標的人數差。B 只看兩邊都配到的人，計算有多少人跨過 0.75 的門檻。",
                "總變動等於 A 加 B。各欄為三種子平均人數，取整前相加。此診斷不做姿態抑制，無法直接換算成 AP。",
            ],
        ),
    )


def official_bands(category):
    names = Y_NAMES if category == Y else M_NAMES
    rows = table(SHARE / category / "data/oks-bands.csv")
    checks = {(r["arm"], r["metric"]): r for r in rows}
    summary = []
    for key, name in names.items():
        lo, hi, delta = [
            checks[key, k] for k in ("loose", "strict", "strict_minus_loose")
        ]
        a, b, d = [float(r["difference"]) for r in (lo, hi, delta)]
        if abs(b - a - d) > 1e-7:
            raise ValueError("Invalid AP bands")
        summary.append(
            [
                name,
                change((a + b) / 2),
                change(a),
                change(b),
                change(d),
                f"[{float(delta['sim_low']):+.3f}, {float(delta['sim_high']):+.3f}]",
            ]
        )
    caption = (
        "YOLO 融合區相對原 LSQ4。"
        if category == Y
        else "MambaPose 的前三列相對 LSQ4，後六列相對非等距起點。"
    )
    write_figure(
        category,
        "oks-bands",
        standalone(
            "正式 Pose AP 的增益來自哪些定位門檻？",
            caption
            + "固定另一路模型。每個結果是三次訓練減去對照的平均，單位為 AP 點。",
            [
                (27, "方法"),
                (346, "整體"),
                (483, "寬鬆"),
                (613, "嚴格"),
                (790, "嚴格減寬鬆"),
                (1078, "差的同時 95% 區間"),
            ],
            summary,
            [
                "寬鬆為 0.50 至 0.70，嚴格為 0.75 至 0.95，各有五個 OKS 門檻。整體增益為兩欄平均。負差表示嚴格組增益較小。",
                f"沿用正式評分，包含姿態去重及信心排序。事後比較按影像配對重抽 10,000 次，對 {len(rows)} 項差值使用共同誤差半寬。",
            ],
            height=43,
        ),
    )


def calibration(base):
    rows = table(base / "calibration-differences.csv")
    who = {"balanced": "平衡版", "compact": "精簡版"}
    what = {"pose": "Pose AP", "person": "人框 AP"}
    data = []
    for v in rows:
        name = who[v["before"]] + "  ·  " + what[v["metric"]]
        data.append(
            (
                name,
                {
                    "difference": float(v["difference"]),
                    "ci": [float(v["lo9875"]), float(v["hi9875"])],
                },
            )
        )
    if len(data) != 4:
        raise ValueError("Missing correction contrasts")
    write_figure(
        Y,
        "recalibration",
        contrast_plot(
            "校正時改用正確的人物框，整體分數變多少？",
            "重校正減去舊權重版本。影像、基礎模型、量化位元和評分流程相同。此補測與融合區 QAT 分開。",
            data,
            "四項均採配對 98.75% 區間。人框使用偵測 AP，Pose AP 包含從偵測到關節預測的完整流程。",
        ),
    )
    layers = {(r["zone"], r["method"]): r for r in table(base / "local-error.csv")}
    changes = table(base / "changed-weights.csv")
    items = []
    for r in changes:
        z, m = r["region"], r["method"]
        n = {"backbone": "骨幹", "neck": "融合", "detect": "偵測"}[z]
        before = layers[z, "replay_" + m]
        after = layers[z, "correct_" + m]
        g = "global_nrmse_pct"
        p = "person_nrmse_pct"
        items.append(
            [
                n + "  " + m.upper(),
                f"{float(r['changed_code_pct']):.2f}%",
                f"{float(r['changed_scale_pct']):.2f}%",
                f"{float(before[g]):.3f}",
                f"{float(after[g]):.3f}",
                f"{float(before[p]):.3f}",
                (
                    f"{float(after[p]):.3f}",
                    COLOR if float(after[p]) < float(before[p]) else INK,
                ),
            ]
        )
    write_figure(
        Y,
        "local",
        standalone(
            "校正改動在哪裡發生？",
            "同一批 128 張檢核圖與 534 個人物框。誤差欄以百分比表示，越低越好。每個區域各層等權。",
            [
                (28, "區域與方法"),
                (299, "碼值改變"),
                (458, "步階改變"),
                (604, "全圖原誤差"),
                (758, "全圖新誤差"),
                (912, "人物原誤差"),
                (1077, "人物新誤差"),
            ],
            items,
            [
                "碼值和步階欄分別以權重與分組為分母。每層以輸出平方和正規化重建誤差，跨層平均後開根號。",
                "以重新產生的舊版權重為對照，人物欄用正確標註評估雙方。有改善者標綠。局部重建誤差與串接 AP 分開判讀。",
            ],
            height=44,
        ),
    )


def mamba(rows, fits, effects):
    parent = {k: "lsq4" if k[0] == "u" else "mstart" for k in M_NAMES}
    write_figure(
        M,
        "grid",
        precision(
            "MambaPose 固定 4/4/4/8 的九種訓練",
            "前 3 行從 LSQ4 開始，後 6 行從 T4 / M4 / F4 開始。最後一欄另用 586 張影像的 1,654 個標註框。",
            rows,
            M_NAMES,
            parent,
            "gt_box_AP",
            "標註框 AP",
        ),
    )
    selected(
        M,
        effects,
        "mamba",
        "權重、步階與局部格寬各自貢獻多少？",
        "使用同一份精簡版 YOLO 人框。前兩項比較等距量化，後三項比較非等距量化。",
        "五組主要比較各採 99% 區間。最後一項檢驗保留相同格寬分布，改變格寬與權重的對應位置時有何差異。",
    )
    by_arm = groups(fits)
    items = []
    for k, name in M_NAMES.items():
        zone = groups(by_arm[k], "zone")
        columns = []
        for key in ("backbone", "ss2d", "transformer"):
            subset = zone[key]
            if len(subset) != 3:
                raise ValueError("Incomplete region data")
            for quantity, den in (
                ("changed_codes", "count"),
                ("changed_multipliers", "groups"),
            ):
                m = 100 * mean(int(v[quantity]) / int(v[den]) for v in subset)
                columns.append(
                    (
                        f"{m:.2f}%",
                        (INK if not m else COLOR)
                        if quantity == "changed_codes"
                        else BLUE,
                    )
                )
        items.append([name, *columns])
    write_figure(
        M,
        "updates",
        standalone(
            "訓練真的改到哪一區？",
            "依最終封裝反解每個權重的整數碼和倍率，與各自未訓練的起點比較。每種方式取三個種子的平均。",
            [
                (28, "方法"),
                (376, "骨幹碼"),
                (507, "骨幹倍率"),
                (636, "SS2D 碼"),
                (778, "SS2D 倍率"),
                (919, "注意力碼"),
                (1075, "注意力倍率"),
            ],
            items,
            [
                "注意力區對應 Transformer。碼欄以權重數為分母，倍率欄以分組數為分母。步階訓練也可能使權重跨過量化邊界。",
                "固定碼值組保留整數碼，只學倍率。讀出層固定 W8，不參與這九組訓練。",
            ],
            height=42,
        ),
    )
    write_figure(
        M,
        "factorial",
        contrast_plot(
            "哪一區會受格寬影響？",
            "固定碼表和訓練預算，在兩種另一區的設定下分別計算差值後取平均。單位為串接 Pose AP 點。",
            [
                (name, effects["mamba", key])
                for key, name in (
                    ("SS2D", "SS2D 平均效果"),
                    ("Transformer", "Transformer 平均效果"),
                    ("interaction", "兩區的交互作用"),
                )
            ],
            "此為探索性的配對 95% 區間。交互作用等於同時改兩區的效果，減去兩區單獨改變的效果總和。",
        ),
    )


def external(rows, effects):
    items = []
    by_key = {(r["det"], r["arm"]): [] for r in rows}
    for r in rows:
        by_key[r["det"], r["arm"]].append(r)
    for det, name in (
        ("compact", "精簡版 YOLO"),
        ("balanced", "平衡版 YOLO"),
        ("gt", "標註人框"),
    ):
        res = []
        for a in ("vector", "scale", "w6467"):
            subset = by_key[det, a]
            res.append(mean(float(r["AP"]) for r in subset))
        e = effects["external", det]
        if abs(res[1] - res[0] - e["difference"]) > 1e-7:
            raise ValueError("External score mismatch")
        lo, hi = e["ci"]
        items.append(
            [
                name,
                f"{res[0]:.3f}",
                f"{res[1]:.3f}",
                change(e["difference"]),
                f"[{lo:+.3f}, {hi:+.3f}]",
                f"{res[2]:.3f}",
            ]
        )
    write_figure(
        M,
        "ochuman",
        standalone(
            "遮擋較多時，人體尺度監督能改善定位嗎？",
            "OCHuman 測試鏡像 2,231 張。向量與尺度各取 3 個種子的 Pose AP 平均。差值是尺度減向量。",
            [
                (28, "人框來源"),
                (327, "向量"),
                (468, "人體尺度"),
                (619, "差值"),
                (868, "配對 95% 區間"),
                (1079, "6/4/6/7 對照"),
            ],
            items,
            [
                "只把第一列列為主要比較。標註人框用來移除偵測差異，與 YOLO 串接結果及 COCO 成績分開。",
                "此鏡像的訓練接觸史無法完整追溯。另有排除與驗證集重疊的影像 1194 後的敏感度分析。",
            ],
        ),
    )
    write_figure(
        M,
        "occlusion",
        contrast_plot(
            "可見和遮擋關節的變化一樣嗎？",
            "限 3,819 個標註框。預測點距離小於等於框面積平方根的 10% 算命中。人體尺度減向量的 PCK 百分點。",
            [
                (name, effects["external", key])
                for key, name in (
                    ("visible_pck", "可見關節"),
                    ("occluded_pck", "遮擋關節"),
                    ("occluded_minus_visible", "遮擋的差值 − 可見的差值"),
                )
            ],
            "按整張影像重抽，保留同一人的關節相關性。三項均為探索性 95% 區間，不含無標註的關節。",
        ),
    )


def combination(rows, effects):
    items = []
    titles = {"lsq4": "等距起點", "deployment": "部署取捨"}
    cols = [
        (28, "比較"),
        (320, "替換方式"),
        (474, "1221"),
        (630, "1222"),
        (783, "1223"),
        (930, "平均 AP"),
        (1077, "容量 MB"),
    ]
    labels = {
        "baseline": "起點",
        "yolo": "只換 YOLO",
        "mamba": "只換姿態",
        "both": "一起換",
    }
    for fam, desc in titles.items():
        by = groups([r for r in rows if r["family"] == fam], "condition")
        for k, title in labels.items():
            f = sorted(by[k], key=lambda x: int(x["seed"]))
            ap = [float(r["AP"]) for r in f]
            mb = mean(int(r["total_bytes"]) for r in f) / 1e6
            if len(ap) != 3:
                raise ValueError((fam, k))
            items.append(
                [
                    desc,
                    title,
                    *[f"{a:.3f}" for a in ap],
                    (f"{mean(ap):.3f}", COLOR if k == "both" else INK),
                    f"{mb:.3f}",
                ]
            )
    write_figure(
        C,
        "pairs",
        standalone(
            "同時換兩個模型會怎樣？",
            "第一組固定原 LSQ4 的位元與起點，第二組從精簡版換到融合區聯合訓練及兩區局部格寬。各欄為串接 Pose AP。",
            cols,
            items,
            [
                "各起點只有一份權重，重複列出以配對同一種子。兩組共享部分條件，共 24 個位置、20 個不同配對。",
                "容量為兩個封裝的平均大小。第二組會同時改變姿態模型的位元、起點及訓練，解讀時請視為整組替換。",
            ],
            height=44,
        ),
    )
    contrasts = []
    for fam, desc in titles.items():
        for key, text in (("both", "同時替換 − 起點"), ("interaction", "交互作用")):
            contrasts.append((desc + "  ·  " + text, effects["combined." + fam, key]))
    write_figure(
        C,
        "interaction",
        contrast_plot(
            "兩個模型的改善能直接相加嗎？",
            "COCO val2017 串接 Pose AP。交互作用等於一起換模型的增益，減去分別只換一個模型的兩份增益。",
            contrasts,
            "同時替換的兩項主要比較各用 97.5% 區間。交互作用是探索性診斷，使用 95% 區間。",
        ),
    )


def numeric(rows):
    for r in rows:
        for k in ("AP", "person_AP", "gt_box_AP", "seed"):
            if r.get(k):
                r[k] = float(r[k])
    return rows


def render():
    e = intervals(table(DATA / "contrasts.csv"))
    primary = {(k, t) for k, vs in PRINCIPAL.items() for t in vs}
    if {k for k, v in e.items() if v["primary"]} != primary:
        raise ValueError("Primary comparisons changed")
    y = SHARE / Y / "data"
    m = SHARE / M / "data"
    yolo(numeric(table(y / "fusion-results.csv")), table(DATA / "coverage.csv"), e)
    for category in (Y, M):
        official_bands(category)
    calibration(y)
    mamba(numeric(table(m / "grid-results.csv")), table(m / "grid-fit.csv"), e)
    external(table(m / "ochuman.csv"), e)
    combination(table(DATA / "pairs.csv"), e)
    write_figure(C, "frontier", frontier(table(DATA / "families.csv")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", type=Path)
    args = p.parse_args()
    if args.preview:
        (args.preview / "frontier.svg").write_text(
            frontier(table(args.preview / "families.csv")), encoding="utf-8"
        )
    else:
        render()
