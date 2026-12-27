"""Compare two ways of lowering weight storage from compact-w6467 to 18–19 MB.

Exploratory, with a fixed comparator. Average AP over seeds inside a resample,
then take a simultaneous radius within each research stage. No model selection.
"""

import argparse
from collections import defaultdict

import numpy as np

from final06.protocol import ROOT as PROJECT
from final06.protocol import read, sha
from study_plots import COLOR, INK, NOTE, ORANGE, canvas, label

from .control import OUT
from .estimate import DRAWS, ROOT
from .figures import BLUE, box, line
from .share import DATA, C, save_table, write_figure

BASELINE = "yfour-w6467"
PREVIOUS = "compact-w6467"
ORIGINAL = "第一階段"
GRID = "格寬實驗"
BUDGET = (18_000_000, 19_000_000)


def groups(rows):
    """Choose by the actual model pair and bytes, before reading any AP."""
    by_family = defaultdict(list)
    for i, v in enumerate(rows):
        if v["det"] != "compact" or v["m04_bits"] not in ("4/4/4/7", "4/4/4/8"):
            continue
        if not BUDGET[0] <= int(v["bytes"]) < BUDGET[1]:
            raise ValueError(("Outside the stated range", v["id"]))
        by_family[v["family"]].append(i)
    return by_family


def results(rows, draws, initial=False):
    idx = {r["id"]: i for i, r in enumerate(rows)}
    base, old = (rows[idx[c]] for c in (BASELINE, PREVIOUS))
    if (
        len(idx) != len(rows)
        or base["m04_sha256"] != old["m04_sha256"]
        or base["s16_bits"] != "4/4/4/4"
        or old["s16_bits"] != "6/4/6/6"
        or old["m04_bits"] != "6/4/6/7"
        or not BUDGET[0] <= base["bytes"] < BUDGET[1]
        or draws.shape != (len(rows), DRAWS + 1, 2)
    ):
        raise ValueError("Different S16 comparison or paired input")
    baseline = draws[idx[BASELINE], :, 0]
    np.testing.assert_allclose(
        [r["AP"] for r in rows], draws[:, 0, 0], rtol=0, atol=1e-8
    )
    blocks = {ORIGINAL: [], GRID: []}
    values = {}
    for family, ii in groups(rows).items():
        records = [rows[i] for i in ii]
        first = records[0]
        new = family.startswith("compact / grid-")
        if (
            len(ii) != (3 if new else 1)
            or {a["seed"] for a in records} != ({1221, 1222, 1223} if new else {None})
            or any(a["s16_sha256"] != old["s16_sha256"] for a in records)
            or len({a["m04_bits"] for a in records}) != 1
        ):
            raise ValueError(("Incompatible group", family))
        key = family.split(" / ")[1]
        study = GRID if new else ORIGINAL
        sizes = [a["bytes"] for a in records]
        ap = draws[ii, :, 0].mean(0)
        delta = values[key] = ap - baseline
        low, high = np.quantile(delta[1:], [0.025, 0.975])
        blocks[study].append(
            {
                "stage": study,
                "model": key,
                "name": first["mamba"],
                "bits": first["m04_bits"],
                "trials": len(ii),
                "members": " | ".join(a["id"] for a in records),
                "bytes": float(np.mean(sizes)),
                "min_bytes": min(sizes),
                "max_bytes": max(sizes),
                "AP": float(ap[0]),
                "versus": BASELINE,
                "base_bytes": base["bytes"],
                "base_AP": float(baseline[0]),
                "extra_bytes": float(np.mean(sizes) - base["bytes"]),
                "difference": float(delta[0]),
                "low95": float(low),
                "high95": float(high),
            }
        )
    if [len(a) for a in blocks.values()] != [19, 0 if initial else 9]:
        raise ValueError("Missing budget alternatives")
    output = []
    for family in blocks.values():
        if not family:
            continue
        diff = np.stack([values[r["model"]] for r in family])
        radius = float(np.quantile(abs(diff[:, 1:] - diff[:, :1]).max(axis=0), 0.95))
        for r in family:
            r.update(
                radius=radius,
                sim_low=r["difference"] - radius,
                sim_high=r["difference"] + radius,
            )
        output.extend(sorted(family, key=lambda r: -r["AP"]))
    return output, values


def signed(x):
    return f"{x:+.3f}".replace("-", "−")


def plot(rows):
    def xx(v):
        return 653 + (v + 1.5) / 3 * 243

    r0 = rows[0]
    g = [
        box(21, 95, 1066, 49, "#eaf0f3"),
        label(
            34,
            126,
            "對照　YOLO 全區 T4  4/4/4/4　＋　MambaPose  6/4/6/7",
            18,
            bold=True,
        ),
        label(
            1070,
            126,
            f"{r0['base_bytes'] / 1e6:.3f} MB　　Pose AP {r0['base_AP']:.3f}",
            18,
            "end",
            INK,
            True,
        ),
        label(
            28,
            178,
            "下列各組保留 YOLO 6/4/6/6，改壓 MambaPose。差值為該列 AP 減上方對照，越靠右越好。",
            18,
        ),
    ]
    y = 211
    for stage in (ORIGINAL, GRID):
        selected = [r for r in rows if r["stage"] == stage]
        if not selected:
            continue
        k = len(selected)
        r = selected[0]["radius"]
        g.extend(
            [
                box(
                    20, y - 14, 1070, 36, "#e7f4f1" if stage == ORIGINAL else "#e7eff8"
                ),
                label(32, y + 10, f"{stage}　{len(selected)} 組", 18, bold=True),
                label(
                    1070,
                    y + 10,
                    ("各一份權重" if stage == ORIGINAL else "三個種子平均")
                    + f"　·　共同 95% 區間半寬 {r:.3f} AP",
                    16,
                    "end",
                ),
            ]
        )
        y += 56
        for x, text, anchor in [
            (30, "MambaPose 配置", "start"),
            (302, "位元", "middle"),
            (437, "總 MB", "end"),
            (533, "Pose AP", "end"),
            (630, "差值", "end"),
            (1079, "共同 95% 區間", "end"),
        ]:
            g.append(label(x, y, text, 16, anchor, NOTE, True))
        for n in (-1, 0, 1):
            g.append(
                label(
                    xx(n),
                    y,
                    str(n).replace("-", "−") if n < 1 else "+1",
                    15,
                    "middle",
                    NOTE,
                    True,
                )
            )
        y += 30
        for j in range(k):
            if j % 2 == 0:
                g.append(box(20, y - 17 + j * 35, 1070, 34, "#f1f5f6"))
        for n in (-1, 0, 1):
            g.append(
                line(
                    xx(n),
                    y - 17,
                    xx(n),
                    y + 35 * k - 18,
                    NOTE if n == 0 else "#d9e2e6",
                    1.2,
                )
            )
        for item in selected:
            a, b, d = item["sim_low"], item["sim_high"], item["difference"]
            ink = COLOR if a > 0 else ORANGE if b < 0 else BLUE
            text = item["name"].removeprefix("W4 ") if stage == GRID else item["name"]
            if item["model"] == "w4447":
                text = "T4 / T96G4 / F4"
            g += [
                label(30, y + 6, text, 16, bold=True),
                label(302, y + 6, item["bits"], 16, "middle", NOTE),
                label(437, y + 6, f"{item['bytes'] / 1e6:.3f}", 16, "end"),
                label(533, y + 6, f"{item['AP']:.3f}", 17, "end", INK, True),
                label(630, y + 6, signed(d), 16, "end", ink, True),
                label(1079, y + 6, f"[{signed(a)}, {signed(b)}]", 16, "end", ink),
            ]
            if a < -1.5 or b > 1.5:
                g.append(label(xx(0), y + 6, "超出圖軸，見右欄", 15, "middle", ink))
            else:
                g += [
                    line(xx(a), y, xx(b), y, ink, 2.5),
                    f'<circle cx="{xx(d):.2f}" cy="{y}" r="5" fill="{ink}"/>',
                ]
            y += 35
        y += 19
    g.extend(
        [
            line(27, y - 8, 1082, y - 8),
            label(
                28,
                y + 24,
                "配對重抽 10,000 次，各階段分開校正。綠色為區間高於零，棕色低於零，藍色涵蓋零。",
                17,
                color=NOTE,
            ),
            label(
                28,
                y + 52,
                "只計兩個權重檔。各列實際容量不同，量化方法與訓練也可能不同。結果只適用於圖中這些組合。",
                17,
                color=NOTE,
            ),
        ]
    )
    return canvas(
        "18 至 19 MB 的預算，優先壓哪個模型？",
        "從精簡版 21.100 MB、70.561 AP 出發。COCO val2017 完整 5,000 張影像，先偵測人框再預測關節。",
        y + 75,
        g,
    )


def publish(rows, draws, initial=False):
    output, values = results(rows, draws, initial)
    save_table(DATA / "allocation.csv", output)
    save_table(
        ROOT / "allocation-draws.csv",
        [
            {"draw": i, **{k: float(a[i]) for k, a in values.items()}}
            for i in range(DRAWS + 1)
        ],
    )
    write_figure(C, "allocation", plot(output))
    for stage in (ORIGINAL, GRID):
        subset = [r for r in output if r["stage"] == stage]
        if subset:
            print(
                stage,
                len(subset),
                "simultaneous radius",
                subset[0]["radius"],
                "above",
                sum(r["sim_low"] > 0 for r in subset),
                "below",
                sum(r["sim_high"] < 0 for r in subset),
            )


def from_receipts(initial):
    """Reproduce either block before the remaining dual-model jobs finish."""
    from .comparison import matrix
    from .materials import legacy, score_record
    from .trials import describe

    entries = legacy()["AP"]
    if not initial:
        entries.extend(
            score_record(r)
            for r in read(ROOT / "mamba.json")["rows"]
            if r["seed"] is not None
        )
    filtered = [
        r
        for r in entries
        if r["id"] in (PREVIOUS, BASELINE) or r["id"].startswith("compact-")
    ]
    models = {}
    for p in (OUT / "storage/checked").glob("file-*.json"):
        d = read(p)
        if d["source"] != sha(PROJECT / "study27/integer_files.py") or d[
            "decoder"
        ] != sha(PROJECT / "adaptive/stream_decode.py"):
            raise ValueError("Model metadata needs updating")
        info = d["row"]
        models[info["qms"]] = {k: str(v) for k, v in info.items()}
    publish(describe(filtered, models), matrix(filtered), initial)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", action="store_true")
    from_receipts(p.parse_args().initial)
