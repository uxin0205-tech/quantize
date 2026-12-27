"""Plot the area change caused by pinning the exact same 32-bit directory to BRAM."""

from final06.protocol import read, sha

from ..figures import BLUE, COLOR, INK, NOTE, box, canvas, label, line
from ..share import DATA, C, write_figure
from .shape_plots import csvfile

NAMES = {
    "global": "直接共用",
    "shift": "只右移",
    "global_xy": "只翻轉",
    "shift_xy": "右移及翻轉",
}


def paired():
    proof = read(DATA / "matched.json")
    if proof["summary"] != sha(DATA / "matched.csv") or proof["control"] != sha(
        DATA / "shift-rtl.json"
    ):
        raise ValueError("Inconsistent directory comparison")
    rows = csvfile("matched.csv")
    if [(int(r["ports"]), r["mode"]) for r in rows] != [
        (n, m) for n in (1, 2, 4) for m in NAMES
    ]:
        raise ValueError("Missing one or more pairs")
    items = [
        label(27, 118, "埠", 17, bold=True),
        label(91, 118, "操作", 17, bold=True),
        label(242, 118, "原索引", 17, bold=True),
        label(342, 118, "BRAM 等效塊數", 17, bold=True),
        label(720, 118, "邏輯 LUT 個數", 17, bold=True),
        label(1068, 118, "自動 → 固定", 16, "end", NOTE),
    ]
    for i, r in enumerate(rows):
        n = int(r["ports"])
        y = 154 + i * 37 + (i // 4) * 12
        if not i % 4:
            items.extend(
                [
                    line(27, y - 22, 1080, y - 22),
                    label(29, y + 6, str(n), 18, bold=True),
                ]
            )
        if i % 4 == 3:
            items.append(box(80, y - 17, 1006, 33, COLOR, 0.052))
        items.extend(
            [
                label(91, y + 6, NAMES[r["mode"]], 17, bold=i % 4 == 3),
                label(
                    242,
                    y + 6,
                    {"LUT": "LUT", "Block RAM": "BRAM"}[r["control_directory"]],
                    16,
                    color=NOTE,
                ),
            ]
        )
        for x, end, key, form in (
            (342, 659, "bram_equiv", ".1f"),
            (720, 1068, "lut", ",.0f"),
        ):
            maxval = max(
                float(b[prefix + key]) for b in rows for prefix in ("control_", "")
            )
            a = float(r["control_" + key])
            b = float(r[key])
            items.extend(
                [
                    box(x, y - 10, 164 * a / maxval, 8, BLUE, 0.69, 1),
                    box(x, y + 2, 164 * b / maxval, 8, COLOR, 1, 1),
                    label(end, y + 6, f"{a:{form}} → {b:{form}}", 17, "end", INK),
                ]
            )
    items.extend(
        [
            line(27, 615, 1080, 615),
            box(28, 636, 18, 10, BLUE, 0.69, 1),
            label(55, 647, "自動配置", 17, color=BLUE),
            box(202, 636, 18, 10, COLOR, 1, 1),
            label(229, 647, "固定配置", 17, color=COLOR),
            label(
                422,
                647,
                "只固定基準和索引。1 或 2 埠用 8 塊 RAMB36，4 埠用 16 塊。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "同一份基準和索引，換個地方存會差多少？",
        "各列使用相同的整數表與測試輸入。左側標示原先的合成結果，右側兩欄分別從零起算。",
        671,
        items,
    )


if __name__ == "__main__":
    write_figure(C, "matched", paired())
