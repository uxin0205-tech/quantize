"""Paper figures from frozen numeric records. Render as accessible standalone SVG."""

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
