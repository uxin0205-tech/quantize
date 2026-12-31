"""Generate the readable, method-first charts from audited public tables only."""

import argparse

from .figures import (
    BLUE,
    COLOR,
    INK,
    LIGHT,
    NOTE,
    ORANGE,
    box,
    canvas,
    fusion_fit,
    label,
    line,
    pose_curve,
)
from .guide import PROJECT, config_label, method_label
from .guide_diagnostic import METHODS, table
from .guide_diagnostic import verify as verify_screening
from .share import SHARE, C, M, Y, write_figure

META = {
    Y: ("YOLO", ["骨幹", "融合區", "人框", "球與球棒"], ["T7", "T4", "T7", "C7"]),
    M: ("MambaPose", ["骨幹", "SS2D", "Transformer", "讀出"], ["F6", "F4", "F6", "C7"]),
}
REGIONS = {
    Y: ("backbone", "neck", "detect", "pose"),
    M: ("backbone", "ss2d", "transformer", "readout"),
}
PAPER = "#edf5f4"
GREY = "#f2f6f9"
WARM = "#fff3e6"
PURPLE = "#735383"


def fmt(v, d=3):
    return f"{float(v):.{d}f}"


def sign(x):
    return f"{float(x):+.3f}".replace("-", "−")


def dot(x, y, r, col):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{col}"/>'


def mid(x, y, t, size=18, c=INK, b=False):
    return label(x, y, t, size, "middle", c, b)


def right(x, y, t, size=18, c=INK, b=False):
    return label(x, y, t, size, "end", c, b)


def map_overview():
    items = []

    def card(x, y, w, name, note, chosen=False):
        fill = PAPER if chosen else GREY
        items.extend(
            [
                box(x, y, w, 70, fill, 1, 8),
                mid(x + w / 2, y + 27, name, 19, INK, True),
                mid(x + w / 2, y + 54, note, 16, COLOR if chosen else BLUE, True),
            ]
        )

    def arrow(x, y, end):
        items.extend(
            [
                line(x, y, end - 5, y, NOTE, 2),
                f'<path d="M{end - 9} {y - 6}l9 6 -9 6" fill="none" stroke="{NOTE}" stroke-width="2"/>',
            ]
        )

    items.extend(
        [
            label(28, 119, "01　YOLO 先找人", 20, color=COLOR, bold=True),
            label(664, 119, "兩個輸出，分開計分", 20, color=COLOR, bold=True),
        ]
    )
    card(28, 188, 148, "骨幹", "T7  ·  7 位元")
    arrow(176, 223, 204)
    card(206, 188, 150, "特徵融合", "T4  ·  4 位元", True)
    items.extend([line(356, 223, 383, 223, NOTE, 2), line(383, 176, 383, 270, NOTE, 2)])
    arrow(383, 176, 415)
    arrow(383, 270, 415)
    card(417, 141, 190, "球與球棒", "C7  ·  7 位元")
    card(417, 235, 190, "人框", "T7  ·  7 位元")
    items.extend(
        [
            line(607, 176, 638, 176, LIGHT, 1.5),
            label(658, 173, "另外計算球與球棒的 AP、F1 和端點表現", 18, color=NOTE),
            label(658, 201, "只有人框會送進 MambaPose", 17, color=ORANGE, bold=True),
        ]
    )
    arrow(607, 270, 656)
    card(658, 235, 190, "裁切人物", "192 × 256")
    arrow(850, 270, 879)
    card(881, 235, 200, "17 個關節", "Pose AP   70.663", True)
    items.extend(
        [
            line(28, 334, 1081, 334, LIGHT),
            label(28, 375, "02　MambaPose 在人框內定位", 20, color=COLOR, bold=True),
            right(1080, 373, "下圖按權重分區排列，SS2D 分散在骨幹各層", 16, NOTE),
        ]
    )
    for i, (name, code, desc) in enumerate(
        zip(
            META[M][1],
            META[M][2],
            [
                "提取局部特徵",
                "沿不同方向累積資訊",
                "整合各關節的關係",
                "選格後修正座標",
            ],
            strict=True,
        )
    ):
        x = 28 + 268 * i
        card(x, 397, 247, name + "　" + code, desc, i == 1)
    items.extend(
        [
            label(28, 509, "03　串接", 17, color=BLUE, bold=True),
            label(
                133,
                509,
                "COCO 5,000 張　／　原系統 70.941　／　雙 W8  70.626　／　圖中權重合計 22.813 MB",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "四區權重怎麼讀？從一張圖到 17 個關節",
        "字母代表量化方式，數字代表每個權重的位元數。兩個模型各有一區採用 4 位元。",
        535,
        items,
    )


def codes(y, m):
    profiles = [
        ("W4、LSQ4", list(range(-8, 8)), "固定等距，LSQ4 另學步階", BLUE),
        (
            "SD4、LSSD4",
            [-64, -32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32, 64],
            "二次冪，兩個代碼都指向零",
            ORANGE,
        ),
    ]
    for name, r in [("YOLO 融合區 T4", y[1]), ("MambaPose SS2D T4", m[1])]:
        data = [int(s) for s in r["t4_grid"].split()]
        profiles.append((name, data, "依該區權重分布排 16 格", COLOR))
    items = []
    for i, (name, vals, note, col) in enumerate(profiles):
        y0 = 143 + i * 92
        items.extend(
            [
                label(28, y0 - 4, name, 19, color=col, bold=True),
                label(28, y0 + 24, note, 15, color=NOTE),
                line(321, y0, 1062, y0, LIGHT, 3),
            ]
        )
        for n in vals:
            x = 321 + 741 * (n - min(vals)) / (max(vals) - min(vals))
            if n == 0:
                items.append(line(x, y0 - 22, x, y0 + 19, INK, 1))
            items.append(dot(x, y0, 4 if i == 1 else 6, INK if n == 0 else col))
            if n in (vals[0], vals[-1], 0) or (i != 1 and (abs(n) >= 34 or i == 0)):
                items.append(
                    mid(
                        x,
                        y0 + 40 if n == 0 else y0 - 17,
                        str(n).replace("-", "−"),
                        14,
                        NOTE,
                    )
                )
    items.extend(
        [
            line(26, 469, 1082, 469, LIGHT),
            label(
                28,
                502,
                "每列按自己的最小到最大碼值展開。實際權重還要乘上分組步階，不能跨列直接比較整數大小。",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "同樣花 4 位元，16 個代碼可以怎麼分？",
        "每個點是一個可還原的數值。格子密的地方，接近的權重比較不容易被合併。深色豎線是零。",
        528,
        items,
    )


def weights(area, records, hist):
    name, zones, picked = META[area]
    items = []
    for x, t in [
        (29, "分區與選法"),
        (240, "權重數占比"),
        (548, "W8 權重分布"),
        (792, "近零"),
        (921, "尾端"),
        (1075, "尾端平方占比"),
    ]:
        items.append(
            label(
                x,
                119,
                t,
                16,
                "middle" if x == 548 else ("end" if x >= 792 else "start"),
                NOTE,
                True,
            )
        )
    peak = max(float(h["share_pct"]) for h in hist)
    for i, (z, title, p, r) in enumerate(
        zip(REGIONS[area], zones, picked, records, strict=True)
    ):
        if r["zone"] != z:
            raise ValueError(z)
        y = 182 + i * 101
        if i % 2 == 0:
            items.append(box(18, y - 47, 1072, 95, GREY, 1, 4))
        items.extend(
            [
                label(29, y - 4, title + "  " + p, 19, color=INK, bold=True),
                label(29, y + 22, f"{int(r['n']):,} 個", 16, color=NOTE),
                box(240, y - 20, 149, 14, LIGHT),
                box(240, y - 20, 149 * float(r["share_pct"]) / 60, 14, BLUE),
                label(
                    240,
                    y + 23,
                    f"{float(r['share_pct']):.2f}%",
                    17,
                    color=BLUE,
                    bold=True,
                ),
            ]
        )
        group = [h for h in hist if h["zone"] == z]
        if len(group) != 48 or sum(int(h["n"]) for h in group) != int(r["n"]):
            raise ValueError(z)
        items.append(line(415, y + 23, 681, y + 23, NOTE, 1))
        for j, h in enumerate(group):
            height = 62 * float(h["share_pct"]) / peak
            col = ORANGE if j < 12 or j >= 36 else (COLOR if j in (23, 24) else BLUE)
            items.append(
                box(416 + j * 5.5, y + 23 - height, 5, max(0.02, height), col, 1, 0)
            )
        if i == 3:
            for j, val in [(12, "−3"), (24, "0"), (36, "+3")]:
                x = 416 + j * 5.5
                items.extend(
                    [line(x, y + 24, x, y + 30, NOTE), mid(x, y + 47, val, 14, NOTE)]
                )
        for x, s, color in (
            (792, "near_zero_pct", COLOR),
            (921, "tail_pct", ORANGE),
            (1075, "tail_energy_pct", INK),
        ):
            items.append(
                right(
                    x,
                    y + 6,
                    fmt(r[s], 3 if s == "tail_pct" else 2) + "%",
                    19,
                    color,
                    True,
                )
            )
    items.extend(
        [
            line(28, 558, 1081, 558, LIGHT),
            label(
                28,
                589,
                "每組用自己的均方根（RMS）當單位。近零為絕對值小於 0.25，尾端為大於 3，長條每格寬 0.25。",
                16,
                color=NOTE,
            ),
            label(
                28,
                616,
                "尾端平方占比用原尺度的 W8 權重計算。此圖只描述分布，區域敏感度另用任務成績判斷。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        name + " 的四區各占多少？哪些區域有較多極端值？",
        "每列都是還原後的 W8 權重。分布圖在本圖內共用縱軸，橫軸為組內標準化後的權重。",
        640,
        items,
    )


def sweep(area, rows):
    yolo = area == Y
    name, zones, _ = META[area]
    methods = METHODS + (() if yolo else ("m4",))
    used = [r for r in rows if r["design"] == "four_bit"]
    items = []
    cols = REGIONS[area][: 4 if yolo else 3]
    step = 875 / len(cols)
    for j, z in enumerate(cols):
        x = 202 + (j + 0.5) * step
        sample = next(r for r in used if r["zone"] == z)
        items.extend(
            [
                mid(x, 125, zones[j], 20, INK, True),
                mid(x, 153, config_label(area, sample["fixed"]), 16, NOTE),
                mid(
                    x,
                    180,
                    "人框 AP ↑"
                    if z == "detect"
                    else "綜合損失 ↓"
                    if yolo
                    else "標註框 AP ↑",
                    16,
                    NOTE,
                ),
            ]
        )
    items.extend(
        [
            label(29, 125, "更換位置", 18, bold=True),
            label(29, 154, "? 代入下列方法", 16, color=NOTE),
            label(29, 180, "綠色標出第一名", 16, color=COLOR),
        ]
    )
    for i, m in enumerate(methods):
        y = 193 + 51 * i
        items.append(label(33, y + 30, method_label(area, m), 19, bold=True))
        for j, z in enumerate(cols):
            x = 202 + j * step
            candidates = [r for r in used if r["zone"] == z and r["method"] == m]
            if not candidates:
                items.extend(
                    [
                        box(x + 2, y, step - 5, 46, GREY),
                        mid(x + step / 2, y + 30, "未測", 16, NOTE),
                    ]
                )
                continue
            (r,) = candidates
            first = int(r["rank"]) == 1
            items.extend(
                [
                    box(
                        x + 2,
                        y,
                        step - 5,
                        46,
                        COLOR if first else "#e3eeef" if r["rank"] == "2" else GREY,
                        1,
                        6,
                    ),
                    mid(
                        x + step / 2,
                        y + 31,
                        fmt(r["score"]),
                        21,
                        "white" if first else INK,
                        True,
                    ),
                    right(
                        x + step - 18,
                        y + 29,
                        "#" + r["rank"],
                        14,
                        "white" if first else NOTE,
                    ),
                ]
            )
    y += 76
    items.extend(
        [
            label(
                28,
                y,
                "人框只比人框 AP。其他三區同時影響多個任務，用八項指標的下降量計算損失。"
                if yolo
                else "共用 T4 對照在三欄重複出現。讀出固定 W8，M4 只用於 SS2D。第四區另有獨立的讀出比較。",
                17,
                color=NOTE,
            ),
            label(
                28,
                y + 29,
                "各欄從同一組出發。第一名只代表該欄已測的候選，合在一起仍須重新評分。",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        name + "｜一次換一區，其餘三區固定",
        "每欄各自排名，↑ 越高越好，↓ 越低越好。這裡使用開發資料，與 5,000 張完整串接分開解讀。",
        y + 54,
        items,
    )


def reversals(area, data):
    y = area == Y
    if y:
        cases = ["p7_t4_t7_p7", "t7_t4_t7_p7"]
        names = ["C7 骨幹", "T7 骨幹"]
        fields = ["loss", "mirror_loss", "decision"]
        labels = ["原圖損失", "翻轉圖損失", "加權損失"]
        floor, ceiling = 0, 0.84
        title = "YOLO｜原圖上 C7 較好，納入翻轉圖後 T7 勝出"
        sub = "固定融合區 T4、人框 T7、球與球棒 C7。損失越低越好，最後一欄用 65% 原圖和 35% 翻轉圖。"
        note = (
            "骨幹 T7 在原圖多損失 0.048，翻轉後少損失 0.234。兩組都通過相同容量上限。"
        )
    else:
        cases = ["f6_d4_f6_c7", "f6_f4_f6_c7"]
        names = ["D4 掃描修正", "F4 特徵加權"]
        fields = ["AP", "confirmation_AP", "decision"]
        labels = ["開發框 AP", "確認框 AP", "平均 AP"]
        floor, ceiling = 78.75, 79.40
        title = "MambaPose｜SS2D 只差 0.004，換批資料就換了排名"
        sub = "固定骨幹 F6、Transformer F6、讀出 C7。AP 越高越好，兩批互異的標註人框各占一半。"
        note = "兩組搜尋封裝同為 9,612,372 B。F4 在確認資料高 0.077，兩批平均高 0.036。"
    d = {r["key"]: r for r in data}
    items = []
    for i in range(3):
        x = 44 + i * 357
        vals = [float(d[k][fields[i]]) for k in cases]
        top = (min if y else max)(vals)
        items.extend(
            [
                box(x - 16, 107, 336, 222, PAPER if i == 2 else GREY, 1, 8),
                label(x, 142, labels[i], 19, bold=True),
            ]
        )
        for j, (nm, v) in enumerate(zip(names, vals, strict=True)):
            col = COLOR if v == top else BLUE
            yc = 182 + j * 69
            items.extend(
                [
                    label(x, yc, nm, 17, color=col, bold=v == top),
                    right(x + 299, yc, fmt(v, 4), 19, col, True),
                    line(x, yc + 21, x + 295, yc + 21, LIGHT, 4),
                    dot(x + 295 * (v - floor) / (ceiling - floor), yc + 21, 8, col),
                ]
            )
        items.extend(
            [
                label(x, 312, fmt(floor, 2), 14, color=NOTE),
                right(x + 295, 312, fmt(ceiling, 2), 14, NOTE),
            ]
        )
    items.extend(
        [
            label(28, 373, note, 17, color=NOTE),
            label(
                28,
                405,
                "綠色為各欄較優者。另有其他配置入圍，這裡只挑出固定三區、能看清決策差異的一對。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(title, sub, 431, items)


def transitions(area, region, systems, weights, pairs):
    # A joint table, deliberately keeping the proxy and the actual AP on different scales.
    y = area == Y
    if y:
        choices = [
            ("W4", "w4", "ynw4"),
            ("LSQ4", "lsq4", "ynlsq4"),
            ("SD4", "sd4", "ynsd4"),
            ("LSSD4", "lssd4", "ynlssd4"),
            ("F4", "f4", "ynf4"),
            ("J4", "j4", "yj4"),
            ("H4", "h4", "yh4"),
            ("N4", "n4", "yn4"),
            ("L4", "l4", "yl4"),
            ("T4", "t4", "compact"),
        ]
        title = "YOLO 融合區｜局部誤差較小，串接 AP 也會較高嗎？"
        sub = "骨幹 C6、人框 T6、球類頭 Z1FP 與 MambaPose 6/4/6/7 固定。十組融合區都用 4 位元。"
        note = "N4 的局部誤差低於 T4，但串接分數低 0.142。局部誤差採各矩陣的輸入加權相對誤差中位數。"
        extra = "綠色是串接 AP 最高的候選。T4 對 W4 高 2.779，對 L4 只高 0.037，可靠程度不同。"
    else:
        choices = [
            ("SD4", "sd4", "mscan"),
            ("LSSD4", "lssd4", "mscanls"),
            ("T4", "t4", "table4"),
            ("M4", "m4", "bit-combined"),
            ("F4", "f4", "mchoice"),
        ]
        title = "MambaPose 的 SS2D｜標註框與預測框的排序不同"
        sub = "骨幹與 Transformer 固定 T4，讀出固定 W8。左側在 1,461 個標註框篩選，右側改用 YOLO 預測框。"
        note = "M4 的標註框 AP 比 T4 高 0.205，完整串接反而低約 0.004。F4 的串接點估計較高。"
        extra = "標註框與預測框來自不同資料，名次改變不能單獨歸因於人框。M4、F4 相對 T4 的區間皆含零。"
    trials = {r["組合 ID"]: r for r in systems}
    selected = {
        r["method"]: float(r["score"])
        for r in region
        if r["design"] == "four_bit" and r["zone"] == "ss2d"
    }
    record = weights[1]
    vals = []
    for show, method, key in choices:
        system = trials[key + "-w6467" if y else "compact-" + key]
        a = float(system["Pose AP"])
        b = system["人框 AP"] if y else selected[method]
        e = record.get(f"median_{method}_input_pct")
        vals.append((show, e, float(b), a, float(system["QMS MB"])))
    if y and any(
        abs(float(r["delta_Pose_AP"]) - (vals[-1][3] - v[3])) > 1e-9
        for r, v in zip(
            [p for p in pairs if p["family"] == "yolo"], vals[:-1], strict=True
        )
    ):
        raise ValueError("Different comparisons")
    items = []
    for x, t in [
        (30, "只換這一區"),
        (373, "局部誤差 ↓"),
        (577, "人框 AP ↑" if y else "標註框 AP ↑"),
        (833, "串接 Pose AP ↑"),
        (1075, "雙模型 MB"),
    ]:
        items.append(label(x, 125, t, 17, "start" if x == 30 else "end", NOTE, True))
    for i, (name, e, b, a, mb) in enumerate(vals):
        winner = a == max(v[3] for v in vals)
        yc = 164 + i * 44
        if i % 2 == 1 or winner:
            items.append(box(18, yc - 26, 1076, 41, PAPER if winner else GREY, 1, 4))
        if e:
            items.append(box(175, yc - 12, 109 * float(e) / 16, 12, BLUE, 0.75))
        items.extend(
            [
                label(31, yc + 2, name, 18, color=COLOR if winner else INK, bold=True),
                right(373, yc + 2, fmt(e, 2) + "%" if e else "—", 18, BLUE),
                right(577, yc + 2, fmt(b), 18, INK, b == max(v[2] for v in vals)),
                right(833, yc + 2, fmt(a), 19, COLOR if winner else INK, winner),
                right(1075, yc + 2, fmt(mb), 17, NOTE),
            ]
        )
    items.extend(
        [
            line(25, yc + 32, 1082, yc + 32, LIGHT),
            label(28, yc + 67, note, 17, color=NOTE),
            label(28, yc + 98, extra, 17, color=NOTE),
        ]
    )
    return canvas(title, sub, yc + 123, items)


def joint(systems, pairs):
    d = {r["組合 ID"]: r for r in systems}
    p = {r["contrast"]: r for r in pairs}
    items = [
        label(28, 127, "固定的 YOLO", 17, color=NOTE, bold=True),
        mid(446, 127, "MambaPose 全 W8", 18, INK, True),
        mid(728, 127, "MambaPose 6/4/6/7", 18, INK, True),
        mid(970, 127, "換姿態模型的差值", 17, NOTE, True),
    ]
    for i, (det, t, k) in enumerate(
        [
            ("w8", "全 W8", "pose_given_w8_yolo"),
            ("compact", "6/4/6/6", "pose_given_compact_yolo"),
        ]
    ):
        y = 151 + i * 132
        items.extend(
            [
                label(30, y + 43, "YOLO  " + t, 20, bold=True),
                label(
                    30,
                    y + 77,
                    f"{int(d[det + '-w8']['人框數']):,} 個人框",
                    17,
                    color=NOTE,
                ),
            ]
        )
        for j, pose in enumerate(["w8", "w6467"]):
            x = 316 + 282 * j
            r = d[det + "-" + pose]
            items.extend(
                [
                    box(x, y, 260, 109, PAPER if j else GREY, 1, 8),
                    mid(
                        x + 130,
                        y + 46,
                        fmt(r["Pose AP"]),
                        28,
                        COLOR if j else BLUE,
                        True,
                    ),
                    mid(x + 130, y + 82, fmt(r["QMS MB"]) + " MB", 17, NOTE),
                ]
            )
        v = p[k]
        delta = float(v["delta_Pose_AP"])
        items.extend(
            [
                mid(970, y + 45, sign(delta), 23, ORANGE if delta < 0 else COLOR, True),
                mid(
                    970,
                    y + 80,
                    "[" + sign(v["low95"]) + ", " + sign(v["high95"]) + "]",
                    16,
                    NOTE,
                ),
            ]
        )
    effect = p["interaction"]
    items.extend(
        [
            line(26, 421, 1082, 421, LIGHT),
            label(28, 458, "兩列差值再相減", 18, bold=True),
            label(
                231,
                458,
                sign(effect["delta_Pose_AP"]) + "  AP",
                20,
                color=ORANGE,
                bold=True,
            ),
            label(
                426,
                458,
                "影像配對 95% 區間  ["
                + sign(effect["low95"])
                + ", "
                + sign(effect["high95"])
                + "]，仍包含零。",
                17,
                color=NOTE,
            ),
            label(
                28,
                501,
                "COCO 5,000 張，按影像配對重抽 10,000 次。括號為逐項區間，結果只描述這四份固定權重組合。",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "兩個模型一起用｜同一次替換，為什麼要看兩列？",
        "每列只換 MambaPose，每欄只換 YOLO。格內為完整串接 Pose AP 與兩份權重的容量。",
        528,
        items,
    )


def replay_chart(site, data):
    d = {r["key"]: r for r in data}
    items = []
    if site == Y:
        topic = "融合區的六個選項，真正能單獨替換的是哪些？"
        sub = "固定 T7 骨幹、T7 人框和 C7 球類頭。每格取自同一批開發原圖，數字是八項綜合損失，越小越好。"
        labels = {
            "w4": "等距",
            "lsq4": "等距學步階",
            "h4": "等距跨組",
            "n4": "分布碼表",
            "l4": "全圖修正",
            "t4": "加物體區域",
        }
        for i, (m, name) in enumerate(labels.items()):
            key = f"t7_{m}_t7_p7"
            x = 28 + i * 177
            r = d[key]
            items.extend(
                [
                    box(x, 105, 166, 129, PAPER if m == "t4" else GREY, 1, 8),
                    mid(x + 83, 136, m.upper(), 18, BLUE, True),
                    mid(x + 83, 166, name, 16, NOTE),
                    mid(
                        x + 83,
                        208,
                        fmt(r["loss"], 4),
                        23,
                        COLOR if m == "t4" else INK,
                        True,
                    ),
                ]
            )
        items.append(
            label(
                28,
                273,
                "六組都只換融合區。右側兩組使用同一種非等距碼表，主要差別在跨組修正時看哪些位置。",
                17,
                color=NOTE,
            )
        )
        return canvas(topic, sub, 302, items)

    def node(x, y, w, k, caption):
        seen = d.get(k)
        items.extend(
            [
                box(x, y, w, 78, PAPER if seen else WARM, 1, 7),
                mid(x + w / 2, y + 29, k.upper().replace("_", " / "), 17, INK, True),
                mid(
                    x + w / 2,
                    y + 58,
                    caption + (fmt(seen["AP"]) if seen else "未測"),
                    16,
                    COLOR if seen else ORANGE,
                    True,
                ),
            ]
        )

    topic = "同樣從 F6 / F4 出發，第三區的選擇會限制下一步"
    sub = "沿上路保留 N6，只有 W8 讀出的成績。沿下路保留 F6，能進一步比較 9 種讀出。框內數字是開發 AP。"
    if "f6_f4_n6_c7" in d:
        raise ValueError("Revisit previously missing cell")
    items.extend([line(312, 199, 354, 199, NOTE, 2), line(354, 145, 354, 251, NOTE, 2)])
    for i, m in enumerate(["n6", "f6"]):
        y = 145 + 106 * i
        items.extend(
            [
                line(354, y, 393, y, NOTE, 2),
                line(678, y, 754, y, NOTE, 2),
                mid(717, y - 11, "讀出", 15, NOTE),
            ]
        )
        node(393, y - 39, 285, "f6_f4_" + m + "_w8", "保留 " + m.upper() + "    ")
        node(754, y - 39, 320, "f6_f4_" + m + "_c7", "換 C7    ")
    node(28, 160, 284, "f6_f4_f6_w8", "共同起點    ")
    items.append(
        label(
            28,
            328,
            "上路第二批 AP 78.633，下路換 C7 後第二批 AP 78.928。缺的那一格要另做實驗才能知道。",
            17,
            color=NOTE,
        )
    )
    return canvas(topic, sub, 357, items)


def scoring_map():
    items = []
    for i, (tag, t, c, sub, score, explain) in enumerate(
        [
            (
                "A",
                "先找人",
                "YOLO",
                "開發人物影像 384 張",
                "人框 AP 57.586",
                "只換人框頭 T4 的例子",
            ),
            (
                "B",
                "給定正確人框",
                "MambaPose",
                "1,461 個標註框",
                "姿態 AP 79.037",
                "前三區用 T4、M4、T4",
            ),
            (
                "C",
                "從原圖跑到底",
                "兩者串接",
                "COCO 5,000 張",
                "姿態 AP 70.182",
                "同一姿態設定，換實際人框",
            ),
        ]
    ):
        x = 28 + 355 * i
        color = (ORANGE, BLUE, COLOR)[i]
        items.extend(
            [
                box(x, 100, 337, 182, (WARM, GREY, PAPER)[i], 1, 7),
                label(x + 16, 135, tag + "　" + t, 19, color=color, bold=True),
                right(x + 320, 135, c, 15, NOTE),
                label(x + 16, 171, sub, 17, color=NOTE),
                label(x + 16, 218, score, 24, color=INK, bold=True),
                label(x + 16, 258, explain, 16, color=NOTE),
            ]
        )
    return canvas(
        "看分數之前，先辨認模型收到什麼輸入",
        "這裡是三種不同的評分例子。B 和 C 的影像與人框都不同，不能把兩個分數相減來估算偵測損失。",
        311,
        items,
    )


def ordinal(row):
    a, b = row["winner_proxy_rank"], row["winner_proxy_rank_end"]
    return a if a == b else a + "–" + b


def cross_groups(rows):
    cases = {}
    for row in rows:
        if row["menu"] == "all" and row["design"].startswith("w8_except_one_"):
            cases.setdefault((row["design"][-1], row["zone"]), {})[row["proxy"]] = row
    if len(cases) != 8:
        raise ValueError("Incomplete W8 screens")
    items = []
    for x, name in [
        (54, "位元"),
        (246, "區域"),
        (345, "候選數"),
        (535, "實測第一與 AP"),
        (688, "只看權重"),
        (851, "計入組內"),
        (1013, "加入跨組"),
    ]:
        items.append(
            label(
                x, 125, name, 17, "middle" if x == 54 or x > 550 else "end", NOTE, True
            )
        )
    for idx, (k, v) in enumerate(cases.items()):
        bits, part = k
        actual = v["weight"]
        y = 161 + idx * 46 + (12 if idx >= 4 else 0)
        if idx == 4:
            items.append(line(24, y - 33, 1085, y - 33, LIGHT, 1.5))
        items.extend(
            [
                mid(54, y + 5, bits, 20, BLUE, True),
                right(246, y + 5, META[M][1][REGIONS[M].index(part)], 18, INK, True),
                right(345, y + 5, actual["options"], 18, NOTE),
                right(417, y + 5, actual["winner"].upper(), 18, INK, True),
                right(535, y + 5, fmt(actual["winning_score"]), 18, INK),
            ]
        )
        for j, field in enumerate(("weight", "input", "full")):
            row = v[field]
            rank = int(row["winner_proxy_rank_end"])
            x = 688 + j * 162
            tone, ink = (
                (COLOR, "white")
                if rank == 1
                else (PAPER, COLOR)
                if rank <= 3
                else (GREY, NOTE)
            )
            items.extend(
                [
                    box(x - 72, y - 21, 144, 38, tone, 1, 5),
                    mid(x, y + 5, ordinal(row), 19, ink, rank <= 3),
                ]
            )
    for j, field in enumerate(("weight", "input", "full")):
        winners = sum(
            int(v[field]["winner_proxy_rank_end"]) == 1 for v in cases.values()
        )
        items.append(
            mid(
                688 + j * 162,
                y + 57,
                f"{winners} / 8",
                19,
                COLOR if winners else NOTE,
                True,
            )
        )
    items.extend(
        [
            right(535, y + 57, "排在第一的次數", 17, INK, True),
            line(27, y + 83, 1084, y + 83, LIGHT),
            label(
                28,
                y + 115,
                "深綠代表預測第一，淺綠代表排在前 3 名。名次範圍表示誤差相同。排名採未四捨五入的原始數值。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "先用局部誤差排序，實測第一名會排在哪裡？",
        "MambaPose 其餘三區固定 W8。每次先按標註框 AP 找出第一名，再查看三種誤差各把它排在第幾名。",
        y + 137,
        items,
    )


def agreement(rows):
    cases = {}
    for row in rows:
        if row["menu"] == "common" and row["design"] == "four_bit":
            cases.setdefault((row["area"], row["zone"]), {})[row["proxy"]] = row
    if len(cases) != 7:
        raise ValueError("Missing common tests")
    items = [
        label(28, 127, "只換的區域", 17, color=NOTE, bold=True),
        label(323, 127, "只看權重", 17, color=BLUE, bold=True),
        label(602, 127, "加入組內輸入", 17, color=COLOR, bold=True),
        right(1081, 127, "實測第一名", 17, NOTE, True),
    ]
    for idx, ((site, z), v) in enumerate(cases.items()):
        y = 166 + idx * 51 + (17 if idx >= 4 else 0)
        if idx == 4:
            items.append(line(22, y - 36, 1086, y - 36, LIGHT, 2))
        model, names, _ = META[site]
        items.extend(
            [
                label(28, y + 6, model, 17, color=NOTE),
                right(289, y + 6, names[REGIONS[site].index(z)], 18, INK, True),
            ]
        )
        for j, field in enumerate(("weight", "input")):
            r = v[field]
            x = 323 + 279 * j
            correct = int(r["correct"])
            if int(r["pairs"]) != 15 or int(r["ties"]):
                raise ValueError("Need to show ties")
            tone = BLUE if not j else COLOR
            for n in range(15):
                items.append(
                    box(x + 11 * n, y - 11, 8, 20, tone if n < correct else LIGHT, 1, 1)
                )
            items.extend(
                [
                    right(x + 199, y + 6, str(correct), 17, tone, True),
                    right(x + 250, y + 6, method_label(site, r["picked"]), 16, INK),
                ]
            )
        items.append(right(1063, y + 6, method_label(site, r["winner"]), 19, INK, True))
    for j, field in enumerate(("weight", "input")):
        total = sum(int(v[field]["correct"]) for v in cases.values())
        x = 323 + 279 * j
        items.append(
            label(
                x,
                y + 59,
                f"{total} / 105　{total / 105:.1%}",
                20,
                color=BLUE if not j else COLOR,
                bold=True,
            )
        )
    items.extend(
        [
            right(289, y + 59, "合計", 17, INK, True),
            line(28, y + 85, 1080, y + 85, LIGHT),
            label(
                28,
                y + 121,
                "每格代表一對方法。著色表示排序和該區實測方向相同，右側是相符對數及按誤差選出的第一名。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "只看權重，和把輸入也算進去，哪個排序較接近實測？",
        "每區比較 W4、LSQ4、SD4、LSSD4、F4、T4。六種方法兩兩比較共 15 對。各區使用自己的任務指標。",
        y + 146,
        items,
    )


def joint_example(folder):
    """Join existing detector and pose receipts for the first registered seed only."""
    detectors = ("ynlsq4", "n27j1221", "compact")
    poses = ("lsq4", "p27uj1221", "w6467")
    cells, columns, rows = {}, {}, {}
    for area, key in ((C, "1227/pairs"), (Y, "fusion-results"), (M, "grid-results")):
        for r in table(folder, area, key):
            d, p = r["det"], r["pose"]
            if d not in detectors or p not in poses:
                continue
            if area == C and r["seed"] != "1221":
                continue
            ident = d + "-" + p
            y = (r["det_sha"], int(r["s16_bytes"]), int(r["boxes"]))
            m = (r["pose_sha"], int(r["m04_bytes"]))
            result = (r["scores_sha"], float(r["AP"]), int(r["total_bytes"]))
            if (
                r["code" if area == C else "id"] != ident
                or rows.setdefault(d, y) != y
                or columns.setdefault(p, m) != m
                or cells.setdefault((d, p), result) != result
                or result[2] != y[1] + m[1]
            ):
                raise ValueError(("Mismatched score or checkpoint", ident))
    if len(cells) != 9 or len({k[0] for k in cells.values()}) != 9:
        raise ValueError("Nine distinct COCO evaluations required")
    items = [
        label(28, 125, "YOLO 融合區", 19, bold=True),
        label(28, 155, "4 位元，另三區固定", 16, color=NOTE),
    ]
    for j, title in enumerate(("姿態原 LSQ4", "姿態聯合補訓", "姿態混合位元")):
        x = 399 + 267 * j
        items.extend(
            [
                mid(x, 125, title, 19, INK, True),
                mid(x, 155, "4/4/4/8" if j < 2 else "6/4/6/7", 16, NOTE),
            ]
        )
    for i, (d, name) in enumerate(
        zip(detectors, ("原 LSQ4", "聯合補訓", "原 T4"), strict=True)
    ):
        y = 177 + 110 * i
        items.extend(
            [
                label(28, y + 39, name, 21, bold=True),
                label(28, y + 72, f"{rows[d][2]:,} 個人框", 17, color=NOTE),
            ]
        )
        for j, p in enumerate(poses):
            x = 399 + 267 * j
            _, ap, size = cells[d, p]
            shade, ink = (
                (GREY, BLUE)
                if i == 2 or j == 2
                else ((WARM, ORANGE) if i == j == 0 else (PAPER, COLOR))
            )
            items.extend(
                [
                    box(x - 125, y, 250, 96, shade, 1, 8),
                    mid(x, y + 42, fmt(ap), 28, ink, True),
                    mid(x, y + 74, f"{size / 1e6:.3f} MB", 17, NOTE),
                ]
            )
    items.extend(
        [
            line(28, 515, 1076, 515),
            label(
                28,
                551,
                "左上四格比較同一個 LSQ4 起點。灰色格子把原有的 T4 融合區或 6/4/6/7 姿態模型接回來。",
                17,
                color=NOTE,
            ),
            label(
                28,
                582,
                "同列共用一批人物裁切，同欄共用一份姿態權重。每格依序列出串接 Pose AP 和兩份權重的總容量。",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "固定一邊，另一邊換成補訓模型，分數會怎麼變？",
        "COCO val2017 共 5,000 張。YOLO 固定 6/4/6/6。用第一個種子 1221 展示配對，未補訓的對照直接沿用。",
        608,
        items,
    )


def draw(folder=SHARE, save=write_figure):
    verify_screening(folder)
    fits = [
        {
            "arm": row["arm"],
            "curves": [[float(row[f"holdout_nmse_{i}"])] for i in range(5)],
            "totals": {
                k: int(row[k]) for k in ("parameters", "codes", "effective_weights")
            },
        }
        for row in table(folder, Y, "fusion-fit")
    ]
    save(Y, "fusion-fit", fusion_fit(fits))
    save(M, "grid-epochs", pose_curve(table(folder, M, "grid-epochs")))
    diag = table(folder, C, "screening")
    save(M, "error-ranking", cross_groups(diag))
    save(C, "screening", agreement(diag))
    systems = table(PROJECT, C, "system-baseball")
    pairs = table(folder, C, "path-pairs")
    save(C, "how-it-works", map_overview())
    records = {x: table(folder, x, "weight-regions") for x in (Y, M)}
    save(C, "code-values", codes(records[Y], records[M]))
    for site in (Y, M):
        data = table(folder, site, "region-tests")
        group = table(folder, site, "development")
        save(
            site,
            "weight-distributions",
            weights(site, records[site], table(folder, site, "weight-histogram")),
        )
        save(site, "one-region", sweep(site, data))
        save(site, "selection", reversals(site, group))
        save(
            site,
            "from-layer-to-ap",
            transitions(site, data, systems, records[site], pairs),
        )
        save(site, "decision-path", replay_chart(site, group))
    save(C, "scoring", scoring_map())
    save(C, "paired-path", joint(systems, pairs))
    save(C, "paired-example", joint_example(folder))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--public",
        action="store_true",
        help="Read only the published CSVs and verify the 19 figures.",
    )
    args = p.parse_args()
    if args.public:
        seen = set()

        def verify(site, key, content):
            path = PROJECT / site / "figures" / (key + ".svg")
            if path in seen or path.read_bytes() != content.encode("utf-8"):
                raise ValueError(("Published figure does not match", site, key))
            seen.add(path)

        draw(PROJECT, verify)
        if len(seen) != 19:
            raise ValueError("Incomplete public chart set")
        print("Reproduced", len(seen), "SVG charts from published tables")
    else:
        draw()
