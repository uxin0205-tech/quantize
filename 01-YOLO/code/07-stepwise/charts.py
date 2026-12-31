"""Static, data-driven SVG figures. Tooltips and detail tables live in the HTML reader."""

from html import escape
from math import ceil, floor

from .catalog import MODE, ROUTE, ZONE, C, Y, finalist, label, t_counts

INK = "#19354a"
SOFT = "#516a78"
GREEN = "#006d64"
BLUE = "#235a9a"
ORANGE = "#9f4919"
PALE = "#eff5f7"
MINT = "#e1f4eb"
PAPER = "#fff0df"


class Figure:
    def __init__(self, h, title, caption):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {h}" width="1160" height="{h}" role="img" font-family="Noto Sans CJK TC,Microsoft JhengHei,Arial,sans-serif"><title>{escape(title)}</title><desc>{escape(caption)}</desc>',
            '<rect width="100%" height="100%" fill="#fff"/>',
        ]
        self.text(28, 40, title, 26, INK, 700)
        self.text(28, 73, caption, 17, SOFT)

    def text(self, x, y, value, size=16, color=INK, weight=400, anchor="start"):
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{escape(str(value))}</text>'
        )

    def box(self, x, y, w, h, fill=PALE, r=9):
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}"/>'
        )

    def line(self, x0, y0, x1, y1, c="#cedde1", width=1):
        self.parts.append(
            f'<path d="M{x0:g},{y0:g} L{x1:g},{y1:g}" fill="none" stroke="{c}" stroke-width="{width:g}" stroke-linecap="round"/>'
        )

    def bytes(self):
        return ("\n".join(self.parts) + "\n</svg>\n").encode()


def weights(regions):
    f = Figure(
        537,
        "權重分布與三元近似的誤差",
        "每組權重除以該組的最大絕對值。橫軸從 −1 到 +1，縱軸為占該區權重的百分比，四區共用同一比例。",
    )
    peak = max(max(r["hist"]) for r in regions.values())
    limit = ceil(peak)
    for i, g in enumerate(regions.values()):
        x = 26 + i * 280
        f.box(x, 99, 267, 361, "#f2f7f8")
        f.text(x + 15, 130, ZONE[i], 21, INK, 700)
        f.text(x + 15, 157, f"{g['layers']} 層  ·  {g['n']:,} 個權重", 15, SOFT)
        for tick in [0, limit]:
            y = 303 - 108 * tick / limit
            f.line(x + 43, y, x + 248, y)
            f.text(x + 38, y + 4, f"{tick}%", 12, SOFT, 400, "end")
        for j, v in enumerate(g["hist"]):
            h = 108 * v / limit
            f.box(x + 43 + j * 5, 303 - h, 4, h, GREEN if j == 20 else "#468997", 0)
        for j, k in enumerate(("−1", "0", "+1")):
            f.text(x + 45 + 100 * j, 324, k, 13, SOFT, 400, "middle")
        f.text(x + 15, 356, "前 1% 的能量占比", 15)
        f.text(x + 248, 356, f"{g['top']:.1f}%", 17, INK, 650, "end")
        for j, m in enumerate(("group", "w4", "t4")):
            v = g["methods"][m]["error"]
            f.text(
                x + 15,
                386 + j * 26,
                ("分組三元", "等距 W4", "補償 T4")[j] + " 誤差",
                15,
            )
            f.text(
                x + 248,
                386 + j * 26,
                f"{v:.2f}%",
                16,
                ORANGE if not j else GREEN,
                650,
                "end",
            )
    f.text(
        28,
        492,
        "前 1% 的能量占比按各矩陣絕對值最大的 1% 計算，再加總平方值。誤差為各層相對平方誤差的中位數。",
        16,
        SOFT,
    )
    f.text(
        28,
        517,
        "每組全零時以零入圖。已裁去其餘 79 類的人框輸出。這些分布用於解釋量化誤差，選型則看實測任務分數。",
        16,
        SOFT,
    )
    return f.bytes()


def path(d):
    f = Figure(
        553,
        "從全 W8 出發，每次只換一區",
        "同一列沿用前一步的入選方法，還沒輪到的區域保持 W8。格內為該步整份 YOLO 權重大小及串接 Pose AP。",
    )
    for i, z in enumerate(ZONE):
        f.text(303 + i * 238, 117, f"{i + 1}   {z}", 19, INK, 650, "middle")
    for j, (track, title) in enumerate(ROUTE.items()):
        y = 136 + j * 115
        f.text(26, y + 43, title, 17, INK, 650)
        f.text(26, y + 70, "從 W8 × 4 開始", 15, SOFT)
        for i, s in enumerate(k for k in d["steps"] if k["track"] == track):
            r = s["rows"][1]
            tag = next(
                c["tag"]
                for c in d["comparisons"]
                if c["kind"] == track and c["region"] == i + 1
            )
            score = d["results"][tag]["pose_AP"]
            x = 194 + i * 238
            f.box(x, y, 218, 100, (MINT, "#edf3fb", PALE)[j])
            f.text(x + 15, y + 32, label(r["method"]), 24, (GREEN, BLUE, INK)[j], 750)
            f.text(x + 202, y + 31, f"{r['bytes'] / 1e6:.3f} MB", 16, SOFT, 500, "end")
            f.text(x + 15, y + 63, f"Pose AP  {score:.3f}", 18, INK, 600)
            f.text(x + 15, y + 87, f"開發損失  {r['score']:.4f}", 15, SOFT)
            if i < 3:
                f.text(x + 228, y + 54, "→", 17, SOFT, 600, "middle")
    ref = d["results"]["w8"]
    f.text(
        28,
        509,
        f"起點的 YOLO 部署權重為 {ref['bytes'] / 1e6:.3f} MB，串接 Pose AP 為 {ref['pose_AP']:.3f}。三條路線都固定 MambaPose 6/4/6/7。",
        16,
        SOFT,
    )
    f.text(
        28,
        534,
        "人框和球類分別由兩個輸出頭處理。最後一步若只改球類頭，人框完全一致時 Pose AP 也相同。",
        16,
        SOFT,
    )
    return f.bytes()


def tgrid(d):
    counts = t_counts(d)
    f = Figure(
        542,
        "同一區、同一位元，T 排第幾？",
        f"自由比較共 {counts['cells']} 組。T 有 {counts['min']} 組達到最低損失，其中 {counts['ties']} 組並列。綠色表示 T 達最低值，藍灰色表示有其他方法損失更低。",
    )
    for b in range(3, 8):
        f.text(248 + (b - 3) * 198, 117, f"{b} bit", 18, INK, 650, "middle")
    for i, s in enumerate(d["steps"][:4]):
        y = 134 + i * 83
        f.text(28, y + 42, ZONE[i], 19, INK, 650)
        for j, b in enumerate(range(3, 8)):
            x = 151 + j * 198
            rows = [r for r in s["rows"] if r["bits"] == b]
            best = rows[0]
            t = next(r for r in rows if r["method"] == "t" + str(b))
            gap = t["score"] - best["score"]
            f.box(x, y, 188, 74, PALE if gap > 0 else MINT)
            f.text(
                x + 12,
                y + 29,
                label(best["method"]),
                21,
                GREEN if not gap else INK,
                700,
            )
            f.text(
                x + 175,
                y + 29,
                f"T 第 {t['within']} / {len(rows)}",
                15,
                SOFT,
                500,
                "end",
            )
            f.text(x + 12, y + 57, f"損失差  {gap:+.4f}", 15, SOFT)
    f.text(
        28,
        495,
        "大字標示按規則排第一的方法。損失差為 T 減第一名，愈小愈好。損失相同時依未壓縮整數檔大小和代號排序。",
        16,
        SOFT,
    )
    f.text(
        28,
        521,
        "各區的起點都來自自由比較路線。2 bit 的三元與四階比較另列，避免混入不同碼值數的問題。",
        16,
        SOFT,
    )
    return f.bytes()


def two(d):
    f = Figure(
        525,
        "同為 2 bit，三元與四階在相同條件下差多少？",
        "固定自由比較最後選出的其他三區。格內為只換掉左側區域後的完整系統分數，括號內是 YOLO 部署權重大小。",
    )
    for j, m in enumerate(("aware", "trif", "quad", "t2")):
        x = 172 + j * 243
        f.text(
            x + 115,
            113,
            ["三元", "三元加補償", "四階", "四階加補償"][j] + "   " + label(m),
            18,
            INK,
            650,
            "middle",
        )
        for i, z in enumerate(ZONE):
            key = next(
                r["key"]
                for r in d["matched"]
                if r["context"] == "final" and r["method"] == m and r["stage"] == i + 1
            )
            row = next(
                v
                for v in d["results"].values()
                if v["key"] == key and v["mode"] == "original"
            )
            y = 130 + i * 80
            if j == 0:
                f.text(28, y + 41, z, 18, INK, 650)
            f.box(x, y, 230, 71, PAPER if j < 2 else MINT)
            f.text(x + 12, y + 29, f"Pose  {row['pose_AP']:.3f}", 17, INK, 700)
            f.text(
                x + 218, y + 29, f"({row['bytes'] / 1e6:.2f} MB)", 14, SOFT, 400, "end"
            )
            f.text(
                x + 12,
                y + 55,
                f"球  {row['ball_AP']:.2f}    球棒  {row['bat_AP']:.2f}",
                15,
                SOFT,
            )
    base = d["results"][finalist(d)]
    f.text(
        28,
        479,
        f"換區前的 Pose AP 為 {base['pose_AP']:.3f}，球 AP 為 {base['ball_AP']:.2f}，球棒 AP 為 {base['bat_AP']:.2f}。球類頭的效果請看球與球棒。",
        16,
        SOFT,
    )
    f.text(
        28,
        504,
        "三元只允許 −1、0、+1。四階使用依區域分布學得的四個碼值。兩種方法都使用相同的 2 bit 欄位。",
        16,
        SOFT,
    )
    return f.bytes()


def effects(d):
    roles = []
    for track in ROUTE:
        c = next(c for c in d["comparisons"] if c["name"] == track + "_w8")
        roles.append((ROUTE[track] + " 減 W8", c))
    for i, c in enumerate(d["comparisons"]):
        if c["kind"].startswith("all_t_"):
            roles.append(("全 T 減" + ROUTE[c["kind"][6:]], c))
        if c["kind"] in ("replace_t", "insert_t"):
            roles.append(
                (
                    ZONE[c["region"] - 1]
                    + ("換出 T" if c["kind"] == "replace_t" else "換入 T"),
                    c,
                )
            )
    h = 210 + 47 * len(roles)
    f = Figure(
        h,
        "換方法後的 Pose AP 變化",
        "每條線為同一批 5,000 張影像的配對重抽樣 95% 區間。數字為 AP 點數，影像重抽 10,000 次。",
    )
    width = 384
    scale = max(0.05, max(max(abs(c["low"]), abs(c["high"])) for _, c in roles)) * 1.06

    def x(a):
        return 505 + width * 0.5 * a / scale

    f.text(29, 113, "比較", 16, SOFT)
    f.text(303, 113, "降低", 16, SOFT)
    f.text(505, 113, "0", 16, SOFT, 500, "middle")
    f.text(707, 113, "提高", 16, SOFT, 500, "end")
    f.text(737, 113, "估計差", 16, SOFT)
    f.text(865, 113, "95% 區間", 16, SOFT)
    f.line(505, 124, 505, h - 80, SOFT)
    for i, (title, c) in enumerate(roles):
        y = 147 + i * 47
        color = GREEN if c["low"] > 0 else ORANGE if c["high"] < 0 else BLUE
        f.text(29, y + 6, title, 16, INK, 500)
        f.line(x(c["low"]), y, x(c["high"]), y, color, 3)
        f.box(x(c["delta"]) - 5, y - 5, 10, 10, color, 5)
        f.text(737, y + 6, f"{c['delta']:+.3f}", 17, INK, 650)
        f.text(865, y + 6, f"[{c['low']:+.3f}, {c['high']:+.3f}]", 17, SOFT)
    f.text(
        28,
        h - 46,
        "換入或換出 T 都只變動一區，其他三區固定在自由比較的最終配置。換出時採用該位元排名最高的其他方法。",
        16,
        SOFT,
    )
    f.text(
        28,
        h - 21,
        "區間只反映這批驗證圖的抽樣變異。多項比較的校正區間另列在配對表。",
        16,
        SOFT,
    )
    return f.bytes()


def activations(d):
    f = Figure(
        391,
        "把特徵存成 INT8，尺度也要占空間",
        "固定同一份 YOLO 權重。以下計算送入兩個輸出頭的三層特徵，在一張 384 × 672 RGB 輸入下需要的邏輯儲存量。",
    )
    tag = d["activation_parent"]
    nodes = d["history"][0]["nodes"][-3:]
    wide = sum(n["wide"] for n in nodes)
    small = sum(n["codes"] for n in nodes)
    scales = sum(n["scales"] for n in nodes)
    for j, name in enumerate(("原 INT32", "INT8 加尺度")):
        y = 105 + j * 45
        f.text(28, y + 21, name, 17, INK, 650)
        f.box(200, y, 655 * (small / wide if j else 1), 28, GREEN if j else BLUE, 4)
        if j:
            f.box(200 + 655 * small / wide, y, 655 * scales / wide, 28, "#dea14f", 3)
        f.text(878, y + 21, f"{small + scales if j else wide:,} B", 17, INK, 600)
    f.text(
        28,
        211,
        f"INT8 碼值 {small:,} B 加上 INT16 尺度 {scales:,} B。三層合計減少 {100 - 100 * (small + scales) / wide:.2f}%，平均 10 bit／值。",
        17,
        SOFT,
    )
    for i, k in enumerate((tag, "seqar", "seqaf", "seqas")):
        r = d["results"][k]
        x = 28 + i * 279
        f.box(x, 235, 266, 95, PALE if not i else MINT)
        f.text(x + 14, 264, MODE[r["mode"]], 16, SOFT)
        f.text(x + 14, 303, f"Pose AP   {r['pose_AP']:.3f}", 22, INK, 650)
    f.text(
        28,
        366,
        "實測儲存量只包含三層特徵。注意力算子內部暫存、累加器、模型權重與 GPU 記憶體峰值分開處理。",
        16,
        SOFT,
    )
    return f.bytes()


def dictionary(books):
    f = Figure(
        560,
        "4 bit 的 16 個代碼怎麼用？",
        "每行都按該行最大絕對值正規化。每一個點代表一個可用數值。下方列的是乘上各組尺度前的整數碼值。",
    )
    series = [
        ("W4", list(range(-8, 8))),
        ("SD4", [-64, -32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32, 64]),
    ]
    series.extend(
        (title, books["4"][zone])
        for title, zone in zip(
            ZONE, ("backbone", "neck", "detect", "pose"), strict=True
        )
    )
    for i, (name, values) in enumerate(series):
        y = 122 + i * 65
        f.text(28, y + 6, name, 18, INK, 650)
        f.line(179, y, 1081, y)
        high = max(map(abs, values))
        for v in values:
            x = 630 + 451 * v / high
            f.box(
                x - 3.2,
                y - 6.5,
                6.4,
                13,
                ORANGE if v == 0 else GREEN if i >= 2 else BLUE,
                3,
            )
        f.text(630, y + 31, "   ·   ".join(map(str, values)), 15, SOFT, 400, "middle")
    f.text(
        28,
        506,
        "W4 使用等間隔，SD4 的兩個零代碼重合。後四列是各區 N4、L4、T4 共用的非等距碼表，橘色標示零。",
        16,
        SOFT,
    )
    f.text(
        28,
        533,
        "人框頭在零左右的最近值為 −6 和 6，球類頭為 −9 和 10。還原權重時會再乘上該組的實際尺度。",
        16,
        SOFT,
    )
    return f.bytes()


def cost_curve(d):
    b = d["budget"]
    grid = {r["key"]: r for r in b["rows"]}
    selected = {o["key"] for o in b["offers"] if o["key"]}
    upper = max(3.5, ceil(max(grid[k]["peak"] for k in selected)))
    visible = [r for r in b["rows"] if r["peak"] <= upper]
    minimum = floor(min(r["bytes"] / 1e6 for r in visible))
    maximum = ceil(max(r["bytes"] / 1e6 for r in visible))
    f = Figure(
        531,
        "同樣的退步上限，哪個 YOLO 最小？",
        f"共打包 {len(grid):,} 種配置，左圖顯示八項最大加權退步在 {upper:g} 點內的 {len(visible):,} 種。左下角代表容量小、退步少。",
    )

    def x(mb):
        return 83 + (mb - minimum) * 515 / max(1, maximum - minimum)

    def y(v):
        return 402 - 257 * v / upper

    f.text(34, 118, "開發集最大退步（點）", 15, SOFT)
    for j in range(5):
        v = upper * j / 4
        f.line(x(minimum), y(v), x(maximum), y(v))
        f.text(68, y(v) + 5, f"{v:.2f}", 14, SOFT, 400, "end")
    for a in range(minimum, maximum + 1, max(1, ceil((maximum - minimum) / 8))):
        f.text(x(a), 429, a, 14, SOFT, 400, "middle")

    def pos(r):
        return x(r["bytes"] / 1e6), y(r["peak"])

    for r in visible:
        dx, dy = pos(r)
        f.box(dx - 2, dy - 2, 4, 4, "#abc0cc", 2)
    for k in b["front"]:
        r = grid[k]
        if r["peak"] <= upper:
            dx, dy = pos(r)
            f.box(dx - 4, dy - 4, 8, 8, GREEN, 4)
    for k in sorted(selected):
        dx, dy = pos(grid[k])
        f.box(dx - 6, dy - 6, 12, 12, ORANGE, 2)
    f.text(340, 462, "YOLO 部署權重（MB）", 16, INK, 550, "middle")
    f.text(648, 118, "通過整機重測後，接上固定 MambaPose", 18, INK, 650)
    for px, title in ((654, "開發限制"), (808, "位元"), (947, "MB"), (1070, "Pose AP")):
        f.text(px, 155, title, 15, SOFT, 600, "start" if px == 654 else "middle")
    for i, p in enumerate(b["offers"]):
        h = 193 + i * 43
        if p["id"] == "risk10":
            f.box(636, h - 27, 493, 40, MINT)
        lab = (
            f"退 ≤ {p['peak']:g} 點"
            if "peak" in p
            else "W8 × " + ("2/3" if p["id"] == "size23" else "3/4")
        )
        f.text(654, h, lab, 16, INK, 550)
        if not p["key"]:
            f.text(795, h, "無符合配置", 15, SOFT)
            continue
        r = d["results"][b["tags"][p["id"]]]
        f.text(
            808,
            h,
            "/".join(str(d["legend"][v][1]) for v in r["key"].split("_")),
            17,
            INK,
            600,
            "middle",
        )
        f.text(947, h, f"{r['bytes'] / 1e6:.3f}", 17, INK, 550, "middle")
        f.text(1070, h, f"{r['pose_AP']:.3f}", 17, INK, 600, "middle")
    f.text(646, 461, "容量按 YOLO 權重計算，姿態成績來自正式串接。", 15, SOFT)
    f.box(34, 490, 12, 12, GREEN, 6)
    f.text(55, 502, "沒有另一組同時更省而且不增加退步的配置", 16, GREEN, 550)
    f.box(465, 490, 12, 12, ORANGE, 1)
    f.text(486, 502, "入圍者", 16, ORANGE, 550)
    f.text(646, 502, "淺綠列是開發集的預設折衷，其他門檻作敏感度分析。", 15, SOFT)
    return f.bytes()


def files(d):
    return {
        f"{Y}/figures/stepwise-{name}.svg": blob
        for name, blob in (
            ("weights", weights(d["regions"])),
            ("codebook", dictionary(d["books"])),
            ("reversal", reversal(d["steps"][0]["rows"])),
            ("path", path(d)),
            ("cost", cost_curve(d)),
            ("methods", tgrid(d)),
            ("two-bit", two(d)),
            ("activations", activations(d)),
        )
    } | {f"{C}/figures/stepwise-pose.svg": effects(d)}


def reversal(leaderboard):
    rows = {r["method"]: r for r in leaderboard}
    f = Figure(
        449,
        "骨幹 4 bit，原圖第一名為何沒有入選？",
        "同一份權重、同一批開發圖。沿著橫軸向右走，原圖占比增加。圖內只放按既定比重排在前三名的 N4、L4 與 T4。",
    )

    def loss(key, p):
        r = rows[key]
        return r["dev_loss"] * p + r["mirror_loss"] * (1 - p)

    lo = loss("n4", 0) - loss("t4", 0)
    cutoff = lo / (lo + loss("t4", 1) - loss("n4", 1))

    def x(p):
        return 100 + 576 * p

    def y(v):
        return 353 - (v - 1) * 117

    for tick in (1, 1.5, 2, 2.5, 3):
        f.line(100, y(tick), 676, y(tick))
        f.text(83, y(tick) + 5, f"{tick:.1f}", 14, SOFT, 400, "end")
    for p in (0, 0.25, 0.5, 0.65, 0.8, 1):
        f.text(x(p), 379, f"{p:.0%}", 14, INK, 650 if p == 0.65 else 400, "middle")
    f.text(41, 100, "損失", 14, SOFT)
    f.text(390, 418, "原圖在綜合損失中所占的比重", 16, SOFT, 500, "middle")
    f.line(x(0.65), 114, x(0.65), 353, INK, 1.4)
    f.text(x(0.65) - 9, 110, "採用 65%", 15, INK, 650, "end")
    f.text(748, 135, "方法", 15, SOFT)
    for xx, name in ((854, "原圖"), (960, "翻轉圖"), (1070, "合計")):
        f.text(xx, 135, name, 15, SOFT, 500, "middle")
    for j, (k, color) in enumerate(
        zip(("n4", "l4", "t4"), (BLUE, ORANGE, GREEN), strict=True)
    ):
        f.line(x(0), y(loss(k, 0)), x(1), y(loss(k, 1)), color, 3)
        f.box(x(0.65) - 5, y(loss(k, 0.65)) - 5, 10, 10, color, 5)
        h = 175 + j * 39
        f.box(728, h - 10, 10, 10, color, 5)
        f.text(748, h, k.upper(), 18, color, 700)
        for xx, p in ((854, 1), (960, 0), (1070, 0.65)):
            f.text(
                xx, h, f"{loss(k, p):.4f}", 17, INK, 650 if p == 0.65 else 400, "middle"
            )
    f.box(727, 288, 392, 116, MINT)
    f.text(746, 319, f"N4 與 T4 的交點為 {100 * cutoff:.2f}%", 18, GREEN, 700)
    f.text(746, 353, "T4 在翻轉圖上損失較少。原圖比重", 16)
    f.text(746, 380, "超過交點後，N4 的綜合損失才更低。", 16)
    return f.bytes()
