"""Paper figures from frozen numeric records. Render as accessible standalone SVG."""

from itertools import pairwise
from statistics import mean

from study_plots import COLOR, INK, LIGHT, NOTE, ORANGE, canvas, label

Y_NAMES = {
    "scale": "只學步階",
    "weight": "只學權重",
    "joint": "權重和步階",
    "person": "人物加權",
    "roll": "權重圖移位",
}
M_NAMES = {
    "us": "等距，只學步階",
    "uw": "等距，只學權重",
    "uj": "等距，聯合訓練",
    "df": "固定碼值",
    "dm": "各矩陣平均格寬",
    "ds": "SS2D 局部格寬",
    "dt": "Transformer 局部格寬",
    "db": "兩區局部格寬",
    "dr": "兩區格寬移位",
}
ROM_NAMES = {
    "literal": "原表",
    "delta_dist": "分散式基準",
    "delta_block": "分表使用 BRAM",
    "delta_pool": "合併基準表",
}
BLUE = "#326397"


def box(x, y, w, h, fill, opacity=1, rx=3):
    return f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{rx}" fill="{fill}" opacity="{opacity}"/>'


def line(x, y, u, v, color=LIGHT, width=1):
    return f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{color}" stroke-width="{width}"/>'


def hardware(evidence):
    rows = evidence["implementations"]
    raw = rows[0]
    items = [
        label(29, 120, "表格配置", 17, bold=True),
        label(220, 120, "BRAM 等效塊數", 17, bold=True),
        label(599, 120, "節省", 17, "end", bold=True),
        label(648, 120, "邏輯 LUT", 17, bold=True),
        label(951, 120, "暫存器", 17, "end", bold=True),
        label(1074, 120, "時序餘裕", 17, "end", bold=True),
    ]
    for i, r in enumerate(rows):
        y = 154 + 61 * i
        chosen = r["mode"] == "delta_pool"
        color = COLOR if chosen else (NOTE if not i else BLUE)
        if chosen:
            items.append(box(17, y - 25, 1075, 51, COLOR, 0.065, 6))
        items.extend(
            [
                label(29, y + 7, ROM_NAMES[r["mode"]], 18, color=color, bold=True),
                box(220, y - 11, 221, 22, LIGHT, 0.5),
                box(220, y - 11, 221 * r["bram_equiv"] / raw["bram_equiv"], 22, color),
                label(489, y + 6, f"{r['bram_equiv']:.1f}", 17, "end", color, True),
                label(
                    599,
                    y + 6,
                    "—" if not i else f"{r['saved_pct']:.2f}%",
                    17,
                    "end",
                    color,
                    chosen,
                ),
                box(648, y - 11, 125, 22, LIGHT, 0.5),
                box(
                    648,
                    y - 11,
                    125 * r["lut"] / max(x["lut"] for x in rows),
                    22,
                    ORANGE,
                ),
                label(823, y + 6, r["lut"], 17, "end", INK, chosen),
                label(951, y + 6, r["ff"], 17, "end", INK, chosen),
                label(
                    1074,
                    y + 6,
                    f"{r['clocked']['internal_setup_ns']:.3f} ns",
                    16,
                    "end",
                    INK,
                    chosen,
                ),
            ]
        )
    pooled = next(x for x in rows if x["mode"] == "delta_pool")
    items.extend(
        [
            line(28, 383, 1075, 383),
            label(
                29,
                416,
                f"合併基準表省下 {raw['bram_equiv'] - pooled['bram_equiv']:.0f} 塊 BRAM，增加 {pooled['added_lut']} 個 LUT 和 {pooled['added_ff']} 個暫存器。",
                20,
                color=COLOR,
                bold=True,
            ),
            label(
                29,
                452,
                "面積取自獨立查表模組。時序取自另外加入時鐘位置約束及內部測試電路後的暫存器間建立時間餘裕。",
                16,
                color=NOTE,
            ),
            label(
                29,
                479,
                "每個版本每拍接收一個查詢，延遲 4 拍。所有索引均已核對。此為模組佈局繞線結果，尚未在開發板量測。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "無損差值查表能省多少 FPGA 記憶體？",
        "Vivado 2025.2 · XCU50 · 250 MHz 目標。1 個 RAMB36 或 2 個 RAMB18 計為 1 塊。三種差值表使用相同資料。",
        505,
        items,
    )


def fusion_fit(fits):
    start = mean(f["curves"][0][0] for f in fits)
    items = [
        label(30, 122, "學習方法", 17, bold=True),
        label(843, 122, "整數碼改變", 17, "end", bold=True),
        label(1075, 122, "等效權重改變", 17, "end", bold=True),
    ]
    for j in range(5):
        x = 249 + j * 99
        items.append(
            label(x, 122, "初始化" if j == 0 else f"第 {j} 輪", 16, "middle", NOTE)
        )
    for i, (arm, description) in enumerate(Y_NAMES.items()):
        rows = [f for f in fits if f["arm"] == arm]
        if len(rows) != 3:
            raise ValueError(arm)
        y = 140 + 54 * i
        items.append(label(30, y + 28, description, 18, bold=True))
        for j in range(5):
            v = mean(f["curves"][j][0] for f in rows)
            x = 249 + j * 99
            items.append(
                box(x - 46, y, 92, 42, COLOR, round(0.035 + 0.32 * (1 - v / start), 3))
            )
            items.append(label(x, y + 28, f"{v:.4f}", 17, "middle", INK, j == 4))
        for k, x in (("codes", 843), ("effective_weights", 1075)):
            v = 100 * mean(r["totals"][k] / r["totals"]["parameters"] for r in rows)
            items.append(
                label(
                    x,
                    y + 28,
                    f"{v:.2f}%",
                    18,
                    "end",
                    COLOR if x > 900 else INK,
                    x > 900,
                )
            )
    items.extend(
        [
            line(29, 420, 1080, 420),
            label(
                29,
                456,
                "顏色越深代表檢核誤差越小。最後兩欄比較完成第 4 輪後，與起點不同的權重占比。",
                17,
                color=NOTE,
            ),
            label(
                29,
                486,
                "步階控制每個整數碼代表的值。即使整數碼維持不變，改變步階也可能改變等效權重。",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "YOLO 融合區學到了什麼？",
        "固定 42 個矩陣、7,416,064 個權重。64 張檢核圖的等權相對特徵均方誤差，取三個種子的平均。",
        513,
        items,
    )


def pose_curve(epochs):
    """Show common-scale changes within each starting family, never mixed AP."""
    keys = {(r["arm"], int(r["seed"]), int(r["epoch"])): r for r in epochs}
    seeds = (1221, 1222, 1223)
    if len(keys) != len(epochs) or set(keys) != {
        (arm, seed, t) for arm in M_NAMES for seed in seeds for t in range(9)
    }:
        raise ValueError("Expected 27 complete trajectories")
    items = []

    def note(x, y, txt, c=INK, bold=False, size=17):
        items.append(label(x, y, txt, size, "end", c, bold))

    for j, (arm, name) in enumerate(M_NAMES.items()):
        dist = arm[0] == "d"
        tint = BLUE if dist else COLOR
        y = 165 + j * 46 + (58 if dist else 0)
        if j in (0, 3):
            items.extend(
                [
                    box(22, y - 64, 1056, 38, tint, 0.09),
                    label(
                        33,
                        y - 39,
                        "非等距 T4 / M4 / F4" if dist else "等距 LSQ4",
                        18,
                        color=tint,
                        bold=True,
                    ),
                ]
            )
            note(
                516,
                y - 39,
                "8 輪變化，最高 " + ("0.016" if dist else "0.050"),
                NOTE,
                False,
                16,
            )
            for x, txt in (
                (623, "起點"),
                (738, "第 1 輪"),
                (857, "第 8 輪"),
                (1063, "最終選格不同率"),
            ):
                note(x, y - 39, txt, INK, True, 16)

        def avg(t, key, arm=arm):
            return mean(float(keys[arm, s, t][key]) for s in seeds)

        values = [avg(t, "vector_nmse") for t in range(9)]
        limit = 0.016 if dist else 0.05
        if not 0 < min(values) <= max(values) <= limit:
            raise ValueError("Out of plot range")
        items.extend(
            [label(33, y + 6, name, 17, bold=True), line(278, y + 15, 511, y + 15)]
        )
        points = [(280 + t * 28, y + 15 - 33 * v / limit) for t, v in enumerate(values)]
        for (x, v), (u, w) in pairwise(points):
            items.append(line(x, v, u, w, tint, 2))
        for t, (x, v) in enumerate(points):
            items.append(
                f'<circle cx="{x:.2f}" cy="{v:.2f}" r="{3.8 if t in (0, 8) else 2.5}" fill="{tint}"/>'
            )
        for x, t in ((623, 0), (738, 1), (857, 8)):
            note(x, y + 6, f"{values[t]:.5f}", tint if t == 8 else INK, t == 8)
        note(1063, y + 6, f"{100 * avg(8, 'changed_cell_fraction'):.2f}%", INK, True)
    items.extend(
        [
            line(27, 625, 1073, 625),
            label(
                30,
                661,
                "由左至右為起點與第 1 至 8 輪的檢核向量誤差，越低越好。兩組縱軸均從零開始，刻度上限不同。",
                16,
                color=NOTE,
            ),
            label(
                30,
                691,
                "最右欄為第 8 輪時，模型與 W8 教師選到不同位置格子的關節比例。這裡沒有使用人工關節標註。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "同樣訓練 8 輪，兩種起點的反應有何不同？",
        "固定前三區各 4 位元、讀出 8 位元。以下為三個種子各自檢核後的平均，兩組都使用同一批次序與教師。",
        720,
        items,
    )


def spacing(grids):
    rows = {r["zone"]: r for r in grids if r["family"] == "d"}
    items = []
    for panel, (zone, title, color) in enumerate(
        (("ss2d", "SS2D", COLOR), ("transformer", "Transformer", BLUE))
    ):
        r = rows[zone]
        base = 250 + 222 * panel
        labels = r["alphabet"]
        hist = r["histogram"]
        widths = r["unit"]
        items.append(label(28, base - 116, title, 22, color=color, bold=True))
        items.append(
            label(
                233,
                base - 116,
                f"{r['matrices']} 個矩陣  ·  {r['count']:,} 個權重",
                17,
                color=NOTE,
            )
        )
        items.append(
            label(
                1069,
                base - 116,
                f"格寬 {min(widths):g} 至 {max(widths):g}  ·  平移後 {100 * r['different_after_roll'] / r['count']:.1f}% 改變",
                17,
                "end",
                color,
            )
        )
        for t in (0, 5, 10):
            pos = base - t * 8.8
            items.append(label(114, pos + 5, f"{t}%", 14, "end", NOTE))
            items.append(line(130, pos, 1080, pos))
        items.extend(
            [
                label(30, base + 28, "碼值", 16, bold=True),
                label(30, base + 60, "格寬", 16, bold=True),
            ]
        )

        def xx(x):
            return 130 + (x + 135) * 3.52

        for x, v, w in zip(labels, hist, widths, strict=True):
            pos = xx(x)
            high = v / r["count"] * 880
            items.extend(
                [
                    box(pos - 11, base - high, 22, high, color, 0.85, 1),
                    label(pos, base + 28, x, 14, "middle", INK, True),
                    label(pos, base + 60, f"{w:g}", 14, "middle", color, True),
                ]
            )
        if panel == 0:
            items.append(line(28, base + 81, 1076, base + 81))
    items.extend(
        [
            line(28, 562, 1077, 562),
            label(
                28,
                594,
                "每個權重用 4 位元選 16 個碼值之一。越靠兩端，碼值通常相隔越遠。柱高是訓練前落在各碼值的比例。",
                17,
                color=NOTE,
            ),
            label(
                28,
                622,
                "局部格寬取兩側間距的平均，端點取最近間距。移位控制保留格寬分布，用來檢驗格寬是否需要對準原權重。",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "MambaPose 同樣用 4 位元，格寬為何不同？",
        "固定每區原有的 16 個整數碼值。只在訓練時依格寬調整權重更新幅度，推論不需要額外的格寬表。",
        651,
        items,
    )


def precision(
    title, subtitle, rows, labels, ref, second="person_AP", second_title="人框 AP"
):
    items = [label(30, 119, "方法", 17, bold=True)]
    columns = (348, 486, 624, 773, 917, 1078)
    for x, name in zip(
        columns,
        ["種子 1221", "種子 1222", "種子 1223", "平均 AP", "差起點", second_title],
        strict=True,
    ):
        items.append(label(x, 119, name, 16, "end", NOTE))
    group = {}
    for r in rows:
        group.setdefault(r["arm"], []).append(r)
    previous = None
    for i, (arm, full) in enumerate(labels.items()):
        start = ref[arm]
        score = group[start][0]["AP"]
        if start != previous:
            items.append(line(28, 129 + i * 45, 1077, 129 + i * 45, NOTE, 1))
            previous = start
        v = sorted(group[arm], key=lambda r: r["seed"])
        if len(v) != 3:
            raise ValueError("Incomplete three-seed row")
        mid = mean(r["AP"] for r in v)
        sec = mean(r[second] for r in v)
        change = mid - score
        y = 158 + i * 45
        if i % 2:
            items.append(box(17, y - 26, 1077, 41, LIGHT, 0.3))
        items.append(label(30, y, full, 17, bold=True))
        for j, a in enumerate([*[r["AP"] for r in v], mid, change, sec]):
            c = INK if j != 4 else (COLOR if a >= 0 else ORANGE)
            items.append(
                label(
                    columns[j],
                    y,
                    f"{a:+.3f}" if j == 4 else f"{a:.3f}",
                    18,
                    "end",
                    c,
                    j in (3, 4),
                )
            )
    stop = 141 + 45 * len(labels)
    items.extend(
        [
            line(28, stop, 1078, stop),
            label(
                28,
                stop + 32,
                "種子與平均欄均為 COCO val2017 的串接 Pose AP。差起點使用未取整的分數計算。",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(title, subtitle, stop + 61, items)


def contrast_plot(title, subtitle, rows, tail):
    from math import ceil, log10

    peak = max(abs(x) for _, v in rows for x in (v["difference"], *v["ci"]))
    base = 10.0 ** (ceil(log10(max(1e-6, peak))) - 2)
    limit = ceil(peak / (2 * base)) * (2 * base)
    height = 51 * len(rows)
    items = [
        label(26, 117, "分數差異", 17, bold=True),
        label(1080, 117, "估計值  [下限, 上限]", 16, "end", NOTE),
    ]

    def pos(v):
        return 576 + 219 * v / limit

    for t in (-1, -0.5, 0, 0.5, 1):
        v = t * limit
        x = pos(v)
        items.extend(
            [
                line(x, 132, x, 141 + height, NOTE if t == 0 else LIGHT),
                label(
                    x,
                    166 + height,
                    f"{v:+.3f}".rstrip("0").rstrip(".") if t else "0",
                    15,
                    "middle",
                    NOTE,
                ),
            ]
        )
    for i, (name, v) in enumerate(rows):
        y = 159 + 51 * i
        lo, hi = v["ci"]
        center = v["difference"]
        color = NOTE if lo <= 0 <= hi else (COLOR if center > 0 else ORANGE)
        items.extend(
            [
                label(27, y + 6, name, 16.7, bold=True),
                line(pos(lo), y, pos(hi), y, color, 3.4),
                line(pos(lo), y - 7, pos(lo), y + 7, color, 2),
                line(pos(hi), y - 7, pos(hi), y + 7, color, 2),
                f'<circle cx="{pos(center):.2f}" cy="{y}" r="6.8" fill="{color}" stroke="#fff" stroke-width="1.1"/>',
                label(
                    1080,
                    y + 6,
                    f"{center:+.3f}  [{lo:+.3f}, {hi:+.3f}]",
                    16.4,
                    "end",
                    color,
                    True,
                ),
            ]
        )
    items.extend(
        [
            label(28, 206 + height, tail, 16.5, color=NOTE),
            label(
                28,
                235 + height,
                "區間涵蓋零時用灰色。區間只反映影像抽樣的變化，沒有涵蓋未來重訓的變異。",
                16.5,
                color=NOTE,
            ),
        ]
    )
    return canvas(title, subtitle, height + 264, items)


def grounding(doc, masks):
    items = [
        label(28, 122, "①   校正用座標和原始 COCO 人框的重疊率", 20, bold=True),
        label(29, 157, "種子", 16, color=NOTE),
        label(166, 157, "人框數", 16, "end", NOTE),
        label(212, 157, "平均 IoU", 16, color=NOTE),
        label(748, 157, "舊讀法", 16, "end", ORANGE, True),
        label(904, 157, "外接框", 16, "end", COLOR, True),
        label(1078, 157, "最低 IoU", 16, "end", NOTE),
    ]
    for idx, row in enumerate(doc["sets"]):
        y = 193 + 55 * idx
        items.extend(
            [
                label(29, y + 6, row["seed"], 17, bold=True),
                label(166, y + 6, row["annotations"], 17, "end"),
                box(212, y - 16, 390, 13, LIGHT, 0.5),
                box(212, y - 16, 390 * row["old_mean_iou"], 13, ORANGE),
                box(212, y + 2, 390 * row["corrected_mean_iou"], 13, COLOR),
                label(748, y + 6, f"{row['old_mean_iou']:.5f}", 17, "end", ORANGE),
                label(
                    904,
                    y + 6,
                    f"{row['corrected_mean_iou']:.5f}",
                    17,
                    "end",
                    COLOR,
                    True,
                ),
                label(1078, y + 6, f"{row['corrected_min_iou']:.5f}", 17, "end"),
            ]
        )
    items.extend(
        [
            label(
                29,
                351,
                f"三份清單去重後有 {doc['unique_images']:,} 張圖、{doc['unique_person_boxes']:,} 個人框。最低值取自修正後的每一筆配對。",
                16,
                color=NOTE,
            ),
            line(28, 376, 1081, 376),
            label(
                28,
                414,
                "②   64 張檢核圖中，多少訓練權重落在 COCO 原始人框內？",
                20,
                bold=True,
            ),
            label(29, 451, "特徵層", 16, color=NOTE),
            label(212, 451, "框內權重占比", 16, color=NOTE),
        ]
    )
    keys = (
        ("uniform_pct", "均勻", NOTE),
        ("teacher_pct", "教師信心", COLOR),
        ("rolled_pct", "移位對照", ORANGE),
    )
    for i, (k, title, color) in enumerate(keys):
        items.append(label(748 + 165 * i, 451, title, 16, "end", color, True))
    for pos, r in enumerate(m for m in masks["rows"] if m["subset"] == "check"):
        y = 489 + 53 * pos
        all_levels = r["level"] == "all"
        if all_levels:
            items.append(box(17, y - 23, 1075, 48, COLOR, 0.06, 5))
        items.append(
            label(28, y + 6, "三層平均" if all_levels else r["level"], 17, bold=True)
        )
        for j, (k, title, color) in enumerate(keys):
            value = r[k]
            items.extend(
                [
                    box(212, y - 17 + 12 * j, 390, 9, LIGHT, 0.45),
                    box(212, y - 17 + 12 * j, 390 * value / 50, 9, color),
                    label(
                        748 + j * 165,
                        y + 6,
                        f"{value:.2f}%",
                        17,
                        "end",
                        color,
                        all_levels,
                    ),
                ]
            )
    items.extend(
        [
            label(
                28,
                708,
                "下圖橫條上限為 50%。依每張圖、每個特徵層等權平均。移位組保留每張權重圖的數值分布。",
                16,
                color=NOTE,
            ),
            label(
                28,
                738,
                "這項事後分析只檢查加權位置。姿態準確度要用獨立的 5,000 張驗證圖比較。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "YOLO｜先確認人物在哪裡，再檢查訓練權重落在哪裡",
        "上圖核對舊校正資料。下圖用原始人框檢查教師加權，融合區訓練本身只讀教師輸出。",
        763,
        items,
    )
