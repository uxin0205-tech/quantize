"""Draw the block-sharing ablation, an actual address pair and post-route tradeoffs."""

import argparse
import csv
import struct

from final06.protocol import read, sha, write

from ..figures import BLUE, COLOR, INK, LIGHT, NOTE, ORANGE, box, canvas, label, line
from ..share import DATA, C, write_figure
from .prepare import data
from .shape_read import Decoder
from .shapes import RESULT

VIOLET = "#835578"


def csvfile(name):
    with (DATA / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sharing():
    spec = read(DATA / "shapes.json")
    if sha(DATA / "shapes.csv") != spec["sweep"]:
        raise ValueError("Different evidence")
    rows = {(r["mode"], int(r["width"])): r for r in csvfile("shapes.csv")}
    cols = [
        ("directory_bytes", "目錄", NOTE),
        ("map_bytes", "基準及索引", BLUE),
        ("delta_bytes", "INT8 差值", COLOR),
        ("wide_bytes", "INT16 原值", ORANGE),
        ("fixed_bytes", "固定小表", VIOLET),
    ]
    items = []
    for i, (_, title, color) in enumerate(cols):
        x = 29 + 206 * i
        items.extend(
            [box(x, 105, 17, 13, color), label(x + 26, 118, title, 16, color=INK)]
        )
    for i, (key, name) in enumerate(
        [
            ("literal", "共用相同原值，無加法"),
            ("unshared", "分組後各自存放"),
            ("identical", "僅原值相同才共用"),
            ("table", "同一張表共用差值"),
            ("model", "同模型的表共用差值"),
            ("global", "兩個模型共用差值"),
            ("global_xy", "再允許兩種翻轉"),
        ]
    ):
        y = 157 + i * 43
        r = rows[key, 16]
        x = 257
        items.append(label(27, y + 6, name, 17, bold=i == 6))
        if sum(int(r[k]) for k, _, _ in cols) != int(r["total_bytes"]):
            raise ValueError("Payload not accounted for")
        for col, _, color in cols:
            w = 680 * int(r[col]) / 145443
            if w:
                items.append(box(x, y - 11, w, 22, color, 1, 0))
            x += w
        items.append(
            label(
                1073,
                y + 6,
                f"{int(r['total_bytes']):,} B",
                18,
                "end",
                COLOR if i == 6 else INK,
                True,
            )
        )
    items.extend(
        [
            line(27, 448, 1080, 448),
            label(28, 481, "每組幾格最省？", 18, bold=True),
            label(28, 525, "兩種翻轉，B", 16, color=NOTE),
        ]
    )
    totals = [int(rows["global_xy", 2**s]["total_bytes"]) for s in range(3, 10)]
    for i, v in enumerate(totals):
        x = 247 + 124 * i
        strong = v == min(totals)
        if strong:
            items.append(box(x - 53, 459, 106, 82, COLOR, 0.09))
        items.extend(
            [
                label(x, 481, f"{8 << i} 格", 16, "middle", NOTE),
                label(x, 526, f"{v:,}", 18, "middle", COLOR if strong else INK, strong),
            ]
        )
    items.extend(
        [
            label(
                28,
                573,
                "指定部署版為 145,443 B。這裡保留 12 個端點，計入檔頭與目錄 432 B，固定小表共 4,438 B。",
                16,
                color=NOTE,
            ),
            label(
                28,
                603,
                "只改共用範圍時，同模型可翻轉版為 47,478 B。跨模型再少 2,096 B，這兩個差額不能重複加總。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "查表容量｜哪些改動真的省空間？",
        "研究對照　·　每組 16 格　·　12 張長表、13 張固定小表　·　全部 105,143 格逐值一致",
        627,
        items,
    )


def example():
    t = data()
    d = Decoder((RESULT / "global_xy-16.qdr").read_bytes())
    examples = []
    for j, start in ((0, 5264), (18, 2832)):
        _, _, address, _, _ = d.tables[j]
        b, bank, idx, x, y = d.lookup[address | (start // 16)]
        values = [d.value(j, start + a) for a in range(16)]
        if bank or values != list(t[j][3][start : start + 16]):
            raise ValueError("Wrong example")
        examples.append(
            {
                "table": j,
                "start": start,
                "name": t[j][1]["name"],
                "base": b,
                "id": idx,
                "reverse": x,
                "invert": y,
                "values": values,
            }
        )
    a, c = examples
    if not (
        a["id"] == c["id"] == 231
        and not a["reverse"]
        and not a["invert"]
        and c["reverse"]
        and c["invert"]
    ):
        raise ValueError("Example no longer describes the archive")
    v = list(struct.unpack_from("<16b", d.delta, a["id"] * 16))
    write(DATA / "example.json", {"cases": examples, "delta": v})
    items = []
    for row, (tag, arr, col, detail) in enumerate(
        [
            ("共用的差值", v, BLUE, "區段 231　·　16 個 INT8，每格只存一次"),
            (
                "YOLO",
                a["values"],
                COLOR,
                "logistic 第 5,264 至 5,279 格　·　正向讀取，直接加上 30,447",
            ),
            (
                "MambaPose",
                c["values"],
                ORANGE,
                "score_sigmoid 第 2,832 至 2,847 格　·　反向讀取，每位元取反，再加上 246",
            ),
        ]
    ):
        y = 145 + row * 111
        items.extend(
            [
                label(29, y - 24, tag, 17, color=col, bold=True),
                label(197, y - 24, detail, 16, color=NOTE),
            ]
        )
        for i, item in enumerate(arr):
            x = 27 + i * 66.4
            mark = i == 0 or (not row and i == 15)
            items.extend(
                [
                    box(x, y - 6, 62, 42, col, 0.99 if mark else 0.08, 4),
                    label(
                        x + 31,
                        y + 21,
                        item,
                        16,
                        "middle",
                        "#ffffff" if mark else col,
                        True,
                    ),
                ]
            )
    items.extend(
        [
            line(28, 435, 1082, 435),
            label(29, 474, "讀第一格", 18, bold=True),
            label(
                192,
                474,
                "YOLO 取最左邊的 −8，得到 30,447 − 8 = 30,439。",
                18,
                color=COLOR,
                bold=True,
            ),
            label(
                192,
                509,
                "MambaPose 取最右邊的 8，逐位元取反得到 −9。246 − 9 = 237。",
                18,
                color=ORANGE,
                bold=True,
            ),
            label(
                29,
                561,
                "全部 6,400 組中，6,264 組使用差值，136 組的範圍過大，直接存 INT16。",
                16,
                color=NOTE,
            ),
            label(
                29,
                590,
                "兩個模型共用 131 組資料，其中 130 組會變動。共用並非只發生在整段相同的常數上。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "同一段差值，如何還原兩張不同的表？",
        "實際例子　·　索引從 0 算起　·　兩個模型都查第 231 組，但使用各自的基準值和讀取方向。",
        618,
        items,
    )


def hardware():
    groups = {1: "1 個讀取埠", 2: "2 個讀取埠共用", 4: "4 個讀取埠兩兩共用"}
    designs = {
        "narrow_literal": "窄欄位原表",
        "narrow_delta_pool": "窄欄位差值表",
        "shared_literal": "共用原值，無加法",
        "shared_global": "共用差值",
        "shared_global_xy": "共用差值，允許翻轉",
    }
    rows = {(int(r["ports"]), r["design"]): r for r in csvfile("shape-rtl.csv")}
    items = []
    for j, (n, name) in enumerate(groups.items()):
        x = 242 + 282 * j
        items.append(label(x + 127, 118, name, 18, "middle", INK, True))
        ref = float(rows[n, "narrow_literal"]["bram_equiv"])
        for i, (key, label_text) in enumerate(designs.items()):
            r = rows[n, key]
            block = float(r["bram_equiv"])
            color = NOTE if i < 2 else COLOR if i == 4 else BLUE
            met = r["met"] == "True"
            y = 157 + 100 * i
            if not j:
                items.append(label(27, y + 24, label_text, 17, color=color, bold=True))
            items.extend(
                [
                    box(x, y - 12, 251, 12, LIGHT, 0.6, 2),
                    box(x, y - 12, 251 * block / ref, 12, color, 0.94, 2),
                    label(x, y + 24, f"{block:.1f} BRAM", 17, color=color, bold=True),
                    label(x + 252, y + 24, f"{r['lut']} LUT", 16, "end", INK),
                    label(
                        x,
                        y + 51,
                        f"{float(r['setup_ns']):+.3f} / {float(r['hold_ns']):+.3f} ns",
                        15,
                        color=NOTE,
                    ),
                    label(
                        x + 252,
                        y + 51,
                        "達標" if met else "未達標",
                        15,
                        "end",
                        COLOR if met else ORANGE,
                        True,
                    ),
                ]
            )
    items.extend(
        [
            line(25, 632, 1082, 632),
            label(
                27,
                661,
                "長條相對於各欄首列，數值為 setup / hold 餘裕。記憶體與邏輯用量只計核心，時序包含測試電路。",
                16,
                color=NOTE,
            ),
            label(
                27,
                691,
                "每個埠皆逐值比對 105,143 個位址。目標時脈來自獨立電路的佈局繞線，尚無整機吞吐量與功耗量測。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "共用差值能否省下實體記憶體？",
        "Vivado 2025.2　·　相同窄欄位與 3 拍查表核心　·　每組 16 格的共用方案　·　時序目標 250 MHz",
        716,
        items,
    )


def transform():
    proof = read(DATA / "shift.json")
    if sha(DATA / "shift.csv") != proof["result"] or proof["verified"] != 105143:
        raise ValueError("Different right-shift experiment")
    rows = {r["mode"]: r for r in csvfile("shift.csv")}
    configurations = [
        ("global", "直接共用", NOTE),
        ("shift", "只允許右移", BLUE),
        ("global_xy", "只允許翻轉", VIOLET),
        ("shift_xy", "右移與翻轉", COLOR),
    ]
    items = [
        label(28, 125, "可用操作", 16, bold=True),
        label(211, 125, "要存的差值組數", 16, bold=True),
        label(696, 125, "差值容量", 16, "end", bold=True),
        label(883, 125, "整份容量", 16, "end", bold=True),
        label(1075, 125, "比直接共用省", 16, "end", bold=True),
    ]
    for i, (key, name, color) in enumerate(configurations):
        r = rows[key]
        count, size, total = [
            int(r[k]) for k in ("unique_delta", "delta_bytes", "bytes")
        ]
        if count * 16 != size or size + 34822 != total:
            raise ValueError("Variable cost is not the dictionary alone")
        y = 162 + i * 58
        if i == 3:
            items.append(box(16, y - 24, 1074, 51, color, 0.07, 5))
        saved = int(rows["global"]["bytes"]) - total
        items.extend(
            [
                label(28, y + 7, name, 18, color=color, bold=True),
                box(211, y - 10, 250, 20, LIGHT, 0.48),
                box(
                    211,
                    y - 10,
                    250 * count / int(rows["global"]["unique_delta"]),
                    20,
                    color,
                ),
                label(532, y + 7, f"{count:,}", 18, "end", color, True),
                label(696, y + 7, f"{size:,} B", 18, "end", INK),
                label(883, y + 7, f"{total:,} B", 18, "end", color, True),
                label(
                    1075, y + 7, f"{saved:,} B" if i else "—", 18, "end", color, True
                ),
            ]
        )
    a, b = rows["global_xy"], rows["shift_xy"]
    extra = int(a["unique_delta"]) - int(b["unique_delta"])
    shifted = sum(int(b[f"shift_{v}"]) for v in (1, 2, 3))
    from .shift import OUT, ShiftReader

    path = OUT / "shift_xy.qds"
    if sha(path) != b["sha256"]:
        raise ValueError("Wrong signed-shift example")
    d = ShiftReader(path.read_bytes())
    oracle = data()
    for j, start, base, bits, first in (
        (0, 1296, 21429, 0, 21402),
        (18, 5136, 32221, 1, 32207),
    ):
        slot = d.tables[j][2] + start // 16
        expected = list(oracle[j][3][start : start + 16])
        if (
            d.lookup[slot] != (base, False, 32, False, False)
            or d.amount[slot] != bits
            or struct.unpack_from("<b", d.delta, 32 * 16)[0] != -27
            or [d.value(j, start + k) for k in range(16)] != expected
            or first != expected[0]
        ):
            raise ValueError("The published example no longer matches the two models")
    items.extend(
        [
            line(28, 386, 1077, 386),
            label(
                29,
                426,
                f"已有翻轉時，允許右移少存 {extra} 組差值，相當於再省 {16 * extra:,} B。",
                20,
                color=COLOR,
                bold=True,
            ),
            label(
                29,
                463,
                f"兩種操作皆可用時，6,264 組中有 {shifted:,} 組實際右移 1 至 3 位。每組 16 格，136 組例外直接存 INT16。",
                16,
                color=NOTE,
            ),
            label(
                29,
                494,
                "四組皆另含 34,822 B，包含檔頭與目錄、基準與索引、例外及固定小表。容量未換算成硬體資源。",
                16,
                color=NOTE,
            ),
            line(28, 525, 1077, 525),
            label(29, 562, "實例　共用第 32 組的第一格，差值為 −27", 19, bold=True),
            label(29, 601, "YOLO　logistic[1296]", 17, color=BLUE, bold=True),
            label(382, 601, "直接讀取 −27", 17),
            label(776, 601, "21,429 − 27 = 21,402", 17, color=BLUE, bold=True),
            label(
                29, 638, "MambaPose　score_sigmoid[5136]", 17, color=COLOR, bold=True
            ),
            label(382, 638, "右移 1 位，向下取整為 −14", 17),
            label(776, 638, "32,221 − 14 = 32,207", 17, color=COLOR, bold=True),
        ]
    )
    return canvas(
        "同一段差值還能再利用嗎？",
        "探索性比較　·　每組欄位長度固定　·　25 張表的 105,143 筆整數皆逐值還原",
        667,
        items,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hardware", action="store_true")
    p.add_argument("--shift", action="store_true")
    opt = p.parse_args()
    write_figure(C, "sharing", sharing())
    write_figure(C, "example", example())
    if opt.hardware:
        write_figure(C, "dictionary", hardware())
    if opt.shift:
        write_figure(C, "shift", transform())


if __name__ == "__main__":
    main()
