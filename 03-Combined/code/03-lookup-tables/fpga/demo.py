"""Expose three adjacent blocks from the selected deployment format for the offline lesson."""

import struct

from final06.protocol import sha, write

from ..figures import BLUE, COLOR, INK, NOTE, ORANGE, box, canvas, label, line
from ..share import DATA, C, write_figure
from .prepare import ROM, data


def material():
    tag, record, width, raw, pair = data()[0]
    start, stop = 64, 256
    n = 1 << record["shift"]
    if (tag, record["name"], width, record["offset"], n) != (
        "s16",
        "logistic",
        16,
        0,
        64,
    ):
        raise ValueError("Unexpected deployment format")
    blob = (ROM / "s16-delta.bin").read_bytes()[: record["bytes"]]
    base, delta = pair
    body = 8 + len(base) * 2
    for i in range(start, stop):
        b = struct.unpack_from("<h", blob, 8 + 2 * (i // n))[0]
        d = struct.unpack_from("<b", blob, body + i)[0]
        if b != base[i // n] or d != delta[i] or b + d != raw[i]:
            raise ValueError(("Index mismatch", i))
    if (base[2], delta[150], raw[150]) != (17022, -38, 16984):
        raise ValueError("Current example differs")
    return {
        "source": sha(ROM / "s16-delta.bin"),
        "table": record["name"],
        "raw_sha256": record["raw_sha256"],
        "entries": record["count"],
        "bytes": record["bytes"],
        "header": 8,
        "delta_offset": body,
        "step": n,
        "begin": start,
        "end": stop,
        "bases": base[start // n : stop // n],
        "deltas": delta[start:stop],
        "values": raw[start:stop],
    }


def plot(r):
    b = r["bases"][1]
    j = 150 - r["begin"]
    d, v = r["deltas"][j], r["values"][j]
    parts = [
        label(28, 128, "原表", 19, bold=True),
        label(28, 156, "每格 2 B", 16, color=NOTE),
        label(28, 219, "差值表", 19, bold=True),
        label(28, 247, "每格 1 B", 16, color=NOTE),
    ]
    # These two strips show byte lengths. Mark index 150 in both.
    for i in range(64):
        x = 189 + i * 12
        x2 = 189 + 12 + i * 6
        focus = i == 22
        parts.extend(
            [
                box(x, 109, 11, 43, ORANGE if focus else BLUE, 1 if focus else 0.68, 0),
                box(
                    x2,
                    200,
                    5.5,
                    43,
                    ORANGE if focus else COLOR,
                    1 if focus else 0.78,
                    0,
                ),
            ]
        )
    parts.extend(
        [
            box(189, 200, 11, 43, BLUE, 1, 0),
            label(1077, 138, "128 B", 22, "end", BLUE, True),
            label(1077, 229, "66 B", 22, "end", COLOR, True),
            label(189, 178, "128", 14, color=NOTE),
            label(459, 178, "150", 16, "middle", ORANGE, True),
            label(956, 178, "191", 14, "end", NOTE),
            label(189, 270, "一個 2 B 基準", 16, color=BLUE, bold=True),
            label(336, 270, "150", 16, "middle", ORANGE, True),
            label(585, 270, "64 個差值", 16, "end", COLOR, bold=True),
            label(645, 227, "省 62 B", 18, color=COLOR, bold=True),
            line(28, 292, 1080, 292),
        ]
    )
    cells = [
        ("指定索引", "150", "150 ÷ 64 取整數為 2", INK),
        ("第 2 組基準", f"{b:,}", "INT16  ·  位址 12、13", BLUE),
        (
            "索引 150 的差值",
            f"−{abs(d):,}",
            f"INT8  ·  位址 {r['delta_offset'] + 150:,}",
            ORANGE,
        ),
        ("還原表值", f"{v:,}", "逐值核對一致", COLOR),
    ]
    for i, (title, number, caption, paint) in enumerate(cells):
        x = 28 + 272 * i
        parts.extend(
            [
                box(x, 310, 234, 119, paint, 0.072, 5),
                label(x + 117, 339, title, 17, "middle", paint, True),
                label(x + 117, 380, number, 27, "middle", paint, True),
                label(x + 117, 411, caption, 15, "middle", INK),
            ]
        )
        if i > 0:
            parts.append(
                label(x - 19, 379, ("→", "+", "=")[i - 1], 22, "middle", NOTE, True)
            )
    parts.extend(
        [
            label(
                28,
                466,
                "索引與位址從 0 起算。圖中按容量合併計算，實際儲存先放所有基準，再放所有差值。讀取時不必累加前面的數字。",
                16,
                color=NOTE,
            ),
            label(
                28,
                494,
                f"整張表有 {r['entries']:,} 格，原本 {2 * r['entries']:,} B。含 8 B 標頭、513 個基準與尾組，實際共 {r['bytes']:,} B。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "查一次只讀兩個數，相加就得到原值",
        "指定部署版  ·  YOLO logistic 表。以索引 128 至 191 為例，兩條色帶的長度按實際資料量繪製。",
        522,
        parts,
    )


def main():
    doc = material()
    write(DATA / "lookup.json", doc)
    write_figure(C, "lookup", plot(doc))
    print(len(doc["values"]), "independent address reads verified")


if __name__ == "__main__":
    main()
