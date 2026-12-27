"""Exploratory pre-NMS OKS sensitivity on people, keeping the detector match fixed."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from final06.protocol import read, sha, write
from final06.system_eval import HERE, scoring

from . import coverage as c
from .figures import (
    COLOR,
    INK,
    M_NAMES,
    NOTE,
    ORANGE,
    Y_NAMES,
    box,
    canvas,
    label,
    line,
)
from .share import SHARE, M, Y, save_table, write_figure

LEVELS = tuple(range(50, 100, 5))
NAMES = (
    "hit_new",
    "hit_lost",
    "improved_on_common",
    "worsened_on_common",
    "net_new",
    "net_common",
    "net_hits",
)
DOC = Path(__file__).with_name("THRESHOLDS.md")


def split(after, before, cutoff):
    a, _, x, *_ = after
    b, _, y, *_ = before
    h = a & (x >= cutoff)
    g = b & (y >= cutoff)
    added = int((h & ~b).sum())
    lost = int((g & ~a).sum())
    better = int((h & b & ~g).sum())
    worse = int((g & a & ~h).sum())
    delta = int(h.sum()) - int(g.sum())
    if added - lost + better - worse != delta:
        raise ValueError("Invalid person partition")
    return {
        "after": int(h.sum()),
        "before": int(g.sum()),
        **dict(
            zip(
                NAMES,
                (added, lost, better, worse, added - lost, better - worse, delta),
                strict=True,
            )
        ),
    }


def parent(area, arm):
    return "ynlsq4" if area == "yolo" else c.m.BASELINE[arm[0]]


def plot(area, results):
    yolo = area == "yolo"
    names = Y_NAMES if yolo else M_NAMES
    series = []
    for arm, name in names.items():
        ref = parent(area, arm)
        rows = [r for r in results if r["treatment"] == arm and r["baseline"] == ref]
        for key in ("net_new", "net_common") if yolo else ("net_hits",):
            vals = []
            for t in LEVELS:
                pts = [r for r in rows if r["oks"] == t / 100]
                if sorted(r["seed"] for r in pts) != list(c.SEEDS):
                    raise ValueError("Wrong seed coverage")
                vals.append(mean(r[key] for r in pts))
            series.append((name, key, vals))
    largest = max(1, max(abs(v) for _, _, vs in series for v in vs))
    items = [label(27, 120, "融合區訓練" if yolo else "前三區訓練", 17, bold=True)]
    if yolo:
        items.append(label(189, 120, "類別", 17, bold=True))
    for i, t in enumerate(LEVELS):
        items.append(
            label(
                281 + 84 * i,
                120,
                f"{t / 100:.2f}",
                17,
                "middle",
                COLOR if t == 75 else INK,
                True,
            )
        )
    for j, (name, key, vals) in enumerate(series):
        y = 156 + 43 * j
        if not yolo or j % 2 == 0:
            items.append(label(27, y + (26 if yolo else 6), name, 16, bold=True))
            if yolo or j in (0, 3):
                items.append(line(25, y - 22, 1080, y - 22))
        if yolo:
            items.append(
                label(
                    189, y + 6, "配對" if key == "net_new" else "共同", 16, color=NOTE
                )
            )
        for i, v in enumerate(vals):
            x = 281 + i * 84
            color = COLOR if v > 0 else ORANGE
            if v:
                items.append(
                    box(x - 39, y - 18, 78, 36, color, 0.06 + 0.26 * abs(v) / largest)
                )
            items.append(
                label(
                    x,
                    y + 6,
                    (f"{v:+.1f}" if v else "0").replace("-", "−"),
                    16,
                    "middle",
                    INK,
                    i == 5,
                )
            )
    low = y + 51
    items.extend(
        [
            label(
                28,
                low,
                "配對計算新增與流失的人中達標人數的差。共同只看兩邊都配到的人，計算其達標人數的差。"
                if yolo
                else "前三列相對等距 LSQ4 起點，後六列相對非等距起點。兩邊使用相同人框，所有差異都來自共同配對。",
                16,
                color=NOTE,
            ),
            label(
                28,
                low + 31,
                "綠色表示增加，橘色表示減少。顏色深淺按全圖最大絕對值縮放。這是姿態去重前的人數差，不能當作 AP。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "達標門檻改變，找回人物的效果還在嗎？"
        if yolo
        else "MambaPose 的達標人數變化集中在哪些門檻？",
        ("相對原 LSQ4。" if yolo else "固定精簡版 YOLO。")
        + "依序收緊 OKS 門檻，列出三個種子平均的達標人數淨變化。粗體欄為原診斷使用的 0.75。",
        low + 58,
        items,
    )


def measure(area, partial=False):
    scoring()
    prior = c.ROOT / f"coverage-{area}.json"
    if not partial:
        old = read(prior)
        if (
            old["gt"] != 6352
            or old["hit_oks"] != 0.75
            or old["bbox_iou"] != 0.5
            or old["oks_nms"]
        ):
            raise ValueError("Anchor changed")
        by_code = {x["code"]: x for x in old["rows"]}
        anchors = {
            (x["treatment"], x["baseline"], x["seed"]): x for x in old["comparisons"]
        }
    data = {}
    for arm, s, det, tag in c.trials(area):
        if (
            partial
            and not (HERE / "scores" / (det + "-" + tag) / "proof.json").exists()
        ):
            continue
        row, signals = c.measure(det, tag)
        if not partial and by_code[row["code"]] != {"arm": arm, "seed": s, **row}:
            raise ValueError(("Different matching or score", row["code"]))
        data[arm, s] = signals
    rows = []
    for a, b in c.comparisons(area):
        for s in c.SEEDS:
            k = (b, s) if (b, s) in data else (b, None)
            if partial and ((a, s) not in data or k not in data):
                continue
            x, y = data[a, s], data[k]
            if area == "mamba" and any(
                not np.array_equal(x[i], y[i]) for i in (0, 3, 4)
            ):
                raise ValueError("Boxes changed")
            orig = c.compare(x, y) if partial else anchors[a, b, s]
            for t in LEVELS:
                r = split(x, y, t / 100)
                if t == 75 and any(r[k] != orig[k] for k in NAMES):
                    raise ValueError("Different OKS 0.75 counts")
                rows.append(
                    {"treatment": a, "baseline": b, "seed": s, "oks": t / 100, **r}
                )
    for t in LEVELS:
        parents = [
            r
            for r in rows
            if r["baseline"] == parent(area, r["treatment"]) and r["oks"] == t / 100
        ]
        if not parents:
            continue
        print(
            area,
            t,
            len(parents),
            *[round(mean(r[k] for r in parents), 2) for k in NAMES[-3:]],
        )
    if partial:
        return
    if len(rows) != 420 or len(anchors) != 42:
        raise ValueError("Incomplete threshold evaluation")
    category = Y if area == "yolo" else M
    source = SHARE / category / "data" / "thresholds.csv"
    save_table(source, rows)
    write_figure(category, "thresholds", plot(area, rows))
    write(
        source.with_suffix(".json"),
        {
            "area": area,
            "rows": len(rows),
            "people": 6352,
            "oks": [t / 100 for t in LEVELS],
            "anchor": sha(prior),
            "thresholds": sha(source),
            "design": sha(DOC),
            "analysis": sha(Path(__file__)),
            "matching": sha(Path(c.__file__)),
            "figure": sha(SHARE / category / "figures/thresholds.svg"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("area", choices=("yolo", "mamba"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    measure(args.area, args.partial)
