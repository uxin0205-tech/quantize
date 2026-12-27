"""Aggregate the independently decoded W4 counts and visualize their denominators."""

import argparse
import csv
from collections import Counter, defaultdict

from final06.protocol import read, sha

from .figures import (
    BLUE,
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

CELL = {"center": "中心附近", "near": "靠近分界", "limit": "達限制", "outward": "向外"}
REGION = {
    "neck": "融合區",
    "ss2d": "SS2D",
    "transformer": "Transformer",
    "backbone": "骨幹",
}
N = {"neck": 7416064, "ss2d": 3210240, "transformer": 2293760, "backbone": 7490160}
COUNTS = (
    "n",
    "changed_codes",
    "changed_values",
    "toward",
    "both",
    "only_control",
    "only_method",
    "different_final_code",
    "closer",
    "farther",
)


def gather(category):
    path = SHARE / category / "data/transitions.csv"
    src = read(path.with_suffix(".json"))
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if sha(path) != src["results"] or len(rows) != src["rows"]:
        raise ValueError("Different transition evidence")
    a = defaultdict(Counter)
    pairs = {}
    for r in rows:
        key = r["zone"], r["arm"]
        if pairs.setdefault(key, r["control"]) != r["control"]:
            raise ValueError("Different baseline")
        for cell in ("all", r["cell"]):
            v = a[*key, cell]
            for k in COUNTS:
                v[k] += int(r[k])
            for k in ("before_sse", "after_sse", "teacher_energy"):
                v[k] += float(r[k])
    out = []
    for (zone, arm, c), counts in a.items():
        control = pairs[zone, arm]
        parents = a[zone, control, c]
        if (
            a[zone, arm, "all"]["n"] != 3 * N[zone]
            or counts["n"] != parents["n"]
            or counts["both"] + counts["only_control"] != parents["changed_codes"]
            or counts["both"] + counts["only_method"] != counts["changed_codes"]
            or not counts["n"]
        ):
            raise ValueError("Paired total differs")
        rates = {k + "_pct": 100 * counts[k] / counts["n"] for k in COUNTS if k != "n"}
        out.append(
            {
                "arm": arm,
                "control": control,
                "zone": zone,
                "cell": c,
                "share_pct": 100 * counts["n"] / (3 * N[zone]),
                **counts,
                **rates,
            }
        )
    save_table(path.with_name("changes.csv"), out)
    return {(r["zone"], r["arm"], r["cell"]): r for r in out}


def plot(category, data):
    is_y = category == Y
    if is_y:
        title = "YOLO｜只學步階，也會改變 4 位元的碼"
        sub = "42 個融合矩陣　·　每次 7,416,064 個權重　·　三次合併計數　·　表內比例以該欄的起始位置為分母"
        arms = list(Y_NAMES)
        zones = ["neck"]
        names = Y_NAMES
    else:
        title = "MambaPose｜調整格寬後，哪些權重換了碼？"
        sub = "非等距起點　·　同一位置對照　·　三次合併計數　·　表內比例以該區該欄的起始位置為分母"
        arms = ["df", "dm", "ds", "dt", "db", "dr"]
        zones = ["ss2d", "transformer"]
        names = M_NAMES
    headers = ["更新方式", *CELL.values(), "全部換碼", "數值改變"]
    items = []
    keys = list(CELL) + ["all", "all"]
    fields = ["changed_codes_pct"] * 5 + ["changed_values_pct"]
    y = 117
    for z in zones:
        top = max(
            data[z, arm, c][k]
            for arm in arms
            for c, k in zip(keys[:4], fields[:4], strict=True)
        )
        items.append(label(28, y, REGION[z] + "　" + f"{N[z]:,} 個權重", 18, bold=True))
        for i, h in enumerate(headers[1:]):
            x = 337 + i * 134
            items.append(label(x, y, h, 16, "middle", COLOR if i == 5 else INK, True))
            if i < 4:
                items.append(
                    label(
                        x,
                        y + 27,
                        f"占 {data[z, arms[0], keys[i]]['share_pct']:.1f}%",
                        15,
                        "middle",
                        NOTE,
                    )
                )
        items.append(label(28, y + 27, headers[0], 16, color=NOTE))
        items.append(line(27, y + 43, 1080, y + 43))
        y += 70
        for arm in arms:
            items.append(label(28, y + 6, names[arm], 17, bold=arm in ("joint", "db")))
            for i, (cell, k) in enumerate(zip(keys, fields, strict=True)):
                val = data[z, arm, cell][k]
                x = 337 + i * 134
                color = BLUE if i < 4 else ORANGE if i == 4 else COLOR
                scale = val / (max(top, 0.01)) if i < 4 else 0.23
                items.extend(
                    [
                        box(x - 60, y - 17, 120, 34, color, 0.045 + 0.29 * scale),
                        label(
                            x,
                            y + 6,
                            "<0.01%" if 0 < val < 0.005 else f"{val:.2f}%",
                            17,
                            "middle",
                            INK if i < 4 else color,
                            True,
                        ),
                    ]
                )
            y += 43
        y += 24
    items.extend(
        [
            line(27, y - 24, 1080, y - 24),
            label(
                28,
                y + 8,
                "起始位置以 W8 參考值到當前碼的距離，除以朝該方向的相鄰碼間距。中心附近低於 25%，達限制為 49% 以上。",
                16,
                color=NOTE,
            ),
            label(
                28,
                y + 38,
                "靠近分界在兩者之間。最外端且參考值在外側，另列為向外。兩個最右欄皆以該區全部權重為分母。",
                16,
                color=NOTE,
            ),
            label(
                28,
                y + 68,
                "換碼只看 W4 索引。數值改變比較碼值乘上實際步階的結果。只比較起點與終點，兩者可能重疊。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(title, sub, y + 93, items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("area", choices=("yolo", "mamba"))
    args = p.parse_args()
    category = Y if args.area == "yolo" else M
    write_figure(category, "transitions", plot(category, gather(category)))
