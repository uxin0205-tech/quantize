"""Offline SVG figures generated from paired estimates. Includes printable values."""

from html import escape
from math import ceil

INK = "#17384b"
COLOR = "#067466"
LIGHT = "#d6e2e5"
ORANGE = "#a1461c"
NOTE = "#4d6778"


def label(x, y, text, size=18, anchor="start", color=INK, bold=False):
    weight = 650 if bold else 400
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
        f'fill="{color}" font-weight="{weight}">{escape(str(text))}</text>'
    )


def canvas(title, subtitle, height, objects):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 {height}" width="1110" height="{height}"'
        ' font-family="Noto Sans CJK TC,Microsoft JhengHei,Arial,sans-serif" role="img">'
        f"<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>"
        f'<rect width="1110" height="{height}" fill="white"/>'
        + label(27, 40, title, 26, bold=True)
        + label(27, 75, subtitle, 17, color=NOTE)
        + "".join(objects)
        + "</svg>"
    )


def forest(title, subtitle, values, coverage, metric="Pose AP", *, lower_better=False):
    scale = max(abs(x) for _, d, lo, hi in values for x in (d, lo, hi))
    step = max(0.01, ceil(scale * 10 - 1e-10) / 20)
    stop = 130 + 54 * len(values)
    items = [
        label(27, 110, "配對比較", 16, color=NOTE),
        label(1076, 110, f"Δ {metric}   [下限, 上限]", 16, "end", NOTE),
    ]

    def xx(x):
        return round(540 + 120 * x / step, 2)

    for i in range(-2, 3):
        x = xx(i * step)
        color = INK if not i else LIGHT
        items.extend(
            [
                f'<path d="M{x} 126 V{stop}" stroke="{color}" stroke-dasharray="5 4"/>',
                label(
                    x,
                    stop + 24,
                    "0" if not i else f"{i * step:+.2f}",
                    15,
                    "middle",
                    NOTE,
                ),
            ]
        )
    for index, (name, mid, lo, hi) in enumerate(values):
        if not lo <= hi:
            raise ValueError(name)
        y = 155 + 54 * index
        c = COLOR if (mid <= 0 if lower_better else mid >= 0) else ORANGE
        items.extend(
            [
                label(27, y + 6, name, 17, bold=True),
                f'<path d="M{xx(lo)} {y} H{xx(hi)}" stroke="{c}" stroke-width="4"/>',
                f'<path d="M{xx(lo)} {y - 8} v16 M{xx(hi)} {y - 8} v16" stroke="{c}" stroke-width="2"/>',
                f'<circle cx="{xx(mid)}" cy="{y}" r="7.2" fill="{c}" stroke="#fff" stroke-width="1.4"/>',
                label(
                    1076,
                    y + 6,
                    f"{mid:+.3f}   [{lo:+.3f}, {hi:+.3f}]",
                    18,
                    "end",
                    c,
                    True,
                ),
            ]
        )
    items.append(
        label(
            27,
            stop + 69,
            f"COCO val2017 共 5,000 張，配對重抽 10,000 次。橫線為 {coverage}% 校正區間。跨過零表示無法確定差異方向。",
            17,
            color=NOTE,
        )
    )
    return canvas(title, subtitle, stop + 94, items)


def sensitivity(rows):
    items = []
    headers = ["比較項目", "種子 1221", "種子 1222", "種子 1223", "平均差"]
    for i, header in enumerate(headers):
        items.append(
            label(
                30 if not i else 178 + i * 202,
                116,
                header,
                17,
                "start" if i == 0 else "middle",
                NOTE,
            )
        )
    stop = 142 + 54 * len(rows)
    for j, (name, values) in enumerate(rows):
        y = 139 + j * 54
        items.append(label(30, y + 28, name, 18, bold=True))
        for col, d in enumerate([*values, sum(values) / 3]):
            x = 380 + col * 202
            c = COLOR if d >= 0 else ORANGE
            opacity = round(min(0.21, 0.03 + abs(d) * 1.1), 3)
            items.append(
                f'<rect x="{x - 94}" y="{y}" width="188" height="42" rx="3" fill="{c}" opacity="{opacity}"/>'
            )
            items.append(label(x, y + 28, f"{d:+.3f}", 18, "middle", c, col == 3))
    items.append(
        label(
            30,
            stop + 24,
            "綠色代表 AP 上升，棕色代表 AP 下降。每個數字是同一種子內的差，顏色深淺代表變化幅度。",
            17,
            color=NOTE,
        )
    )
    return canvas(
        "MambaPose 低位元訓練在三個種子下的表現",
        "固定精簡版 YOLO，M04 採 3/3/3/8 位元。各列為該方法減向量監督的串接 Pose AP。",
        stop + 50,
        items,
    )


def thresholds(rows):
    scale = max(abs(v) for _, values in rows for v in values)
    if not scale:
        scale = 1
    items = [label(27, 119, "OKS 門檻", 17, bold=True)]
    for i in range(10):
        items.append(
            label(242 + 86 * i, 119, f"{0.5 + 0.05 * i:.2f}", 17, "middle", NOTE, True)
        )
    stop = 138 + 52 * len(rows)
    for index, (name, values) in enumerate(rows):
        y = 137 + index * 52
        items.append(label(27, y + 27, name, 16, bold=True))
        for col, diff in enumerate(values):
            x = 242 + 86 * col
            c = COLOR if diff >= 0 else ORANGE
            shade = round(min(0.32, 0.03 + 0.29 * abs(diff) / scale), 4)
            items.extend(
                [
                    f'<rect x="{x - 41}" y="{y}" width="82" height="43" fill="{c}" opacity="{shade}" rx="3"/>',
                    label(
                        x,
                        y + 27,
                        f"{diff:+.3f}",
                        16,
                        "middle",
                        INK,
                        abs(diff) >= scale * 0.5,
                    ),
                ]
            )
    items.append(f'<path d="M629 94 V{stop - 8}" stroke="#527985" stroke-width="1.4"/>')
    items.append(
        label(
            27,
            stop + 27,
            "中線左右各包含 5 個門檻。綠色表示上升，棕色表示下降。各格為描述性結果，分組推論見配對區間。",
            17,
            color=NOTE,
        )
    )
    return canvas(
        "定位要求越嚴，座標監督的效果越好嗎？",
        "固定精簡版 YOLO。各格為該方法相對向量基準的平均 AP 差值。右側的評分要求關節更接近人工標註。",
        stop + 53,
        items,
    )
