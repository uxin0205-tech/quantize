"""Recheck functional and implementation receipts, then publish comparable resources."""

import argparse
from collections import Counter

from final06.protocol import read, sha, write

from ..figures import (
    BLUE,
    COLOR,
    INK,
    LIGHT,
    NOTE,
    ORANGE,
    ROM_NAMES,
    box,
    canvas,
    label,
    line,
)
from ..share import DATA, C, save_table, write_figure
from . import latency, ports
from .prepare import MODES, SOURCE

CUT_LABELS = {"p4": "4 拍", "p3g": "3 拍 G", "p3m": "3 拍 M", "p2": "2 拍"}


def subtotal(r):
    fields = (
        "mode",
        "lut",
        "ff",
        "bram36",
        "bram18",
        "bram_equiv",
        "uram",
        "dsp",
        "period_ns",
        "setup_ns",
        "hold_ns",
        "internal_setup_ns",
        "internal_hold_ns",
        "met",
        "ooc_drc_warning",
    )
    return {k: r[k] for k in fields}


def plot_latency(results):
    area = {(r["mode"], r["cut"]): r for r in results}
    obj = []
    for col, cut in enumerate(CUT_LABELS):
        x = 221 + 215 * col
        obj.append(label(x + 98, 120, CUT_LABELS[cut], 19, "middle", INK, True))
    for i, mode in enumerate(MODES):
        y = 150 + i * 100
        obj.extend(
            [
                label(26, y + 28, ROM_NAMES[mode], 17, color=INK, bold=True),
                label(
                    27,
                    y + 56,
                    f"{area[mode, 'p4']['bram_equiv']:.1f} BRAM",
                    16,
                    color=NOTE,
                ),
            ]
        )
        for col, cut in enumerate(CUT_LABELS):
            r = area[mode, cut]
            color = COLOR if r["met"] else ORANGE
            x = 221 + col * 215
            obj.extend(
                [
                    box(x, y - 5, 200, 84, color, 0.077, 4),
                    label(
                        x + 100,
                        y + 22,
                        f"{r['lut']} LUT　{r['ff']} FF",
                        16,
                        "middle",
                        INK,
                        True,
                    ),
                    label(
                        x + 100,
                        y + 48,
                        f"{r['setup_ns']:+.3f} / {r['hold_ns']:+.3f} ns",
                        16,
                        "middle",
                        color,
                    ),
                    label(
                        x + 100,
                        y + 69,
                        "符合目標" if r["met"] else "未通過時序",
                        14.5,
                        "middle",
                        color,
                        True,
                    ),
                ]
            )
    obj.extend(
        [
            label(
                27,
                568,
                "G 保留分組選擇後的暫存器，M 保留解碼前的暫存器。時序餘裕依序為 setup 和 hold。",
                16,
                color=NOTE,
            ),
            label(
                27,
                598,
                "每拍一筆請求，逐組走完 105,143 個位址。核心資源不含測試電路，時序數據涵蓋測試電路。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "查表延遲｜同樣的記憶體，能縮短幾拍？",
        "Vivado 佈局繞線後的獨立模組比較。目標 250 MHz。固定一個讀取埠，調整兩級暫存器。",
        623,
        obj,
    )


def plot_ports(records):
    group = {(r["ports"], r["ports_per_copy"], r["mode"]): r for r in records}
    scale = max(r["bram_equiv"] for r in records)
    obj = [
        label(27, 123, "讀取埠配置", 17, bold=True),
        label(215, 123, "等效 BRAM", 17, bold=True),
        label(707, 123, "節省", 17, "end", INK, True),
        label(803, 123, "LUT", 17, "end", INK, True),
        label(882, 123, "FF", 17, "end", INK, True),
        label(1081, 123, "setup / hold (ns)", 17, "end", INK, True),
    ]
    for i, (n, s) in enumerate(ports.CASES):
        y = 169 + i * 81
        desc = "單埠" if n == 1 else f"{n} 埠" + ("各自複製" if s == 1 else "兩兩共用")
        raw = group[n, s, "literal"]
        pooled = group[n, s, "delta_pool"]
        obj.extend(
            [
                label(27, y + 6, desc, 17, bold=True),
                label(
                    707,
                    y + 6,
                    f"{100 * (1 - pooled['bram_equiv'] / raw['bram_equiv']):.1f}%",
                    16.5,
                    "end",
                    COLOR,
                    True,
                ),
            ]
        )
        for q, r in enumerate((raw, pooled)):
            yy = y - 13 + q * 28
            length = 306 * r["bram_equiv"] / scale
            color = BLUE if q == 0 else COLOR
            obj.extend(
                [
                    box(215, yy - 10, 306, 19, LIGHT, 0.42),
                    box(215, yy - 10, length, 19, color),
                    label(
                        590, yy + 5, f"{r['bram_equiv']:.1f}", 16.5, "end", color, True
                    ),
                    label(803, yy + 5, r["lut"], 16.5, "end", color),
                    label(882, yy + 5, r["ff"], 16.5, "end", color),
                    label(
                        1081,
                        yy + 5,
                        f"{r['setup_ns']:+.3f} / {r['hold_ns']:+.3f}",
                        16,
                        "end",
                        color if r["met"] else ORANGE,
                    ),
                ]
            )
        obj.append(line(27, y + 40, 1081, y + 40))
    obj.extend(
        [
            box(28, 566, 23, 13, BLUE),
            label(61, 579, "原表", 16),
            box(164, 566, 23, 13, COLOR),
            label(196, 579, "合併 INT16 基準與 INT8 差值", 16),
            label(
                28,
                613,
                "所有讀取埠同拍存取同一張表，逐埠驗證 105,143 筆連續回應。節省比例的分母為同一列的原表。",
                16,
                color=NOTE,
            ),
            label(
                28,
                643,
                "3 拍核心，測試頂層另加輸入和輸出各 1 拍。非板上量測。若時序餘裕為負即未達到 4 ns 目標。",
                16,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "多埠查表｜複製記憶體與共用讀取埠的差別",
        "兩兩共用時，每份記憶體提供兩組獨立位址。面積採實際繞線報告，包含解碼加法器。",
        668,
        obj,
    )


def pipeline():
    records = read(latency.EXP / "results.json")
    if Counter((r["cut"], r["mode"]) for r in records) != Counter(
        (c, m) for c in latency.CUTS for m in MODES
    ):
        raise ValueError("Missing pipeline combination")
    rows = []
    for r in records:
        folder = latency.EXP / r["cut"] / r["mode"]
        source = read(folder / "source.json")
        if (
            r != latency.checked(folder, source)
            or r["continuous"] != 105143
            or r["period_ns"] != 4
        ):
            raise ValueError("Unexpected latency validation")
        rows.append(
            {
                k: r[k]
                for k in (
                    "cut",
                    "latency",
                    "group_reg",
                    "merge_reg",
                    "valid",
                    "cycles",
                    "continuous",
                )
            }
            | subtotal(r)
        )
    save_table(DATA / "pipeline.csv", rows)
    write(DATA / "pipeline.json", records)
    write_figure(C, "pipeline", plot_latency(records))
    print("Pipeline timing", sum(r["met"] for r in records), "/", len(records))


def multiport():
    records = read(ports.FOLDER / "results.json")
    if Counter(
        (r["ports"], r["ports_per_copy"], r["mode"]) for r in records
    ) != Counter((n, s, m) for n, s in ports.CASES for m in ports.MODES):
        raise ValueError("Missing port experiment")
    rows = []
    vectors = {}
    baseline = {}
    for r in records:
        n, s, m = (r[k] for k in ("ports", "ports_per_copy", "mode"))
        folder = ports.FOLDER / f"n{n}s{s}" / m
        source = read(folder / "source.json")
        if (
            r != ports.checked(folder, source)
            or r["period_ns"] != 4
            or r["sites"] != 105143
            or r["sweep_responses"] != n * r["sites"]
            or vectors.setdefault(n, r["vectors"]) != r["vectors"]
        ):
            raise ValueError("Unmatched test or different implementation")
        if m == "literal":
            baseline[n, s] = r
        base = baseline[n, s]
        row = {
            k: r[k]
            for k in (
                "ports",
                "ports_per_copy",
                "core_cycles",
                "registered_cycles",
                "sites",
                "sweep_responses",
                "valid",
                "cycles",
            )
        }
        row.update(subtotal(r))
        row.update(
            saved_bram=base["bram_equiv"] - r["bram_equiv"],
            extra_lut=r["lut"] - base["lut"],
            extra_ff=r["ff"] - base["ff"],
        )
        rows.append(row)
    save_table(DATA / "ports.csv", rows)
    write(DATA / "ports.json", {"design": sha(SOURCE / "PORTS.md"), "cases": records})
    write_figure(C, "ports", plot_ports(records))
    print("Multiport timing", sum(r["met"] for r in records), "/", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=("pipeline", "ports", "all"))
    cfg = parser.parse_args()
    if cfg.target != "ports":
        pipeline()
    if cfg.target != "pipeline":
        multiport()
