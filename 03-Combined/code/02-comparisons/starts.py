"""Quantizer gaps before and after training, with eight simultaneous exploratory intervals."""

import argparse
from pathlib import Path

import numpy as np

from final06.protocol import read, sha

from .estimate import DRAWS, ROOT, SEEDS
from .figures import contrast_plot
from .share import DATA, C, save_table, write_figure
from .uncertainty import coco, m, recorded, y

LABELS = {
    "Y0": "YOLO　原 T4 − 原 LSQ4",
    "YU": "YOLO　聯合訓練 − 原 LSQ4",
    "Y1": "YOLO　聯合訓練 − 原 T4",
    "M0": "M04　訓練前，分布 − 等距",
    "MU": "M04　等距訓練增益",
    "MD": "M04　分布訓練增益",
    "M1": "M04　訓練後，分布 − 等距",
    "CHANGE": "M04　訓練後差距 − 訓練前差距",
}


def matched_training():
    pilot = m.POSE / "pilot.json"
    selected = read(pilot)["selected"]
    if selected["d"] != selected["u"] or selected["u"] != [0.003, 0.00075]:
        raise ValueError("Different learning rates")
    for seed in SEEDS:
        inputs = set()
        for arm in ("uj", "dm"):
            r = read(m.POSE / "fits" / (m.name(arm, seed) + ".json"))
            recipe = r["recipe"]
            inputs.add(recipe["input"])
            if (
                recipe["rates"] != selected["u"]
                or recipe["pilot"] != sha(pilot)
                or recipe["mode"] != arm
                or recipe["seed"] != seed
                or recipe["epochs"] != 8
                or recipe["batch"] != 32
                or r["training"]["steps"] != 392
            ):
                raise ValueError(("Mismatched training budget", arm, seed))
        if len(inputs) != 1:
            raise ValueError("Input splits changed")


def cohort(ids):
    if len(ids) not in (1, 3):
        raise ValueError(ids)
    return np.broadcast_to(np.stack([coco(i) for i in ids]), (3, DRAWS + 1))


def scores(final=True):
    ids = {
        "y0": ["ynlsq4-w6467"],
        "yt": ["compact-w6467"],
        "y1": [y.name("joint", s) + "-w6467" for s in SEEDS],
        "u0": ["compact-lsq4"],
        "d0": ["compact-mstart"],
    }
    if final:
        matched_training()
        for key, arm in (("u1", "uj"), ("d1", "dm")):
            ids[key] = ["compact-" + m.name(arm, s) for s in SEEDS]
    return ids, {k: cohort(keys) for k, keys in ids.items()}


def effects(x):
    result = {
        "Y0": x["yt"] - x["y0"],
        "YU": x["y1"] - x["y0"],
        "Y1": x["y1"] - x["yt"],
        "M0": x["d0"] - x["u0"],
    }
    if "u1" in x:
        result.update(MU=x["u1"] - x["u0"], MD=x["d1"] - x["d0"], M1=x["d1"] - x["u1"])
        result["CHANGE"] = result["M1"] - result["M0"]
        np.testing.assert_allclose(
            result["CHANGE"], result["MD"] - result["MU"], atol=1.0e-10, rtol=0
        )
    return result


def summarize(x):
    if list(x) != list(LABELS):
        raise ValueError("All eight contrasts are required")
    center = np.stack([v.mean(0) for v in x.values()])
    if center.shape != (8, DRAWS + 1) or not np.isfinite(center).all():
        raise ValueError("Invalid draws")
    radius = float(np.quantile(abs(center[:, 1:] - center[:, 0:1]).max(0), 0.95))
    rows = []
    for (key, rep), v in zip(x.items(), center, strict=True):
        lo, hi = np.quantile(v[1:], [0.025, 0.975])
        rows.append(
            {
                "contrast": key,
                "description": LABELS[key],
                **{str(s): float(b) for s, b in zip(SEEDS, rep[:, 0], strict=True)},
                "estimate": float(v[0]),
                "low": float(v[0] - radius),
                "high": float(v[0] + radius),
                "radius": radius,
                "unadjusted_low": float(lo),
                "unadjusted_high": float(hi),
                "design": sha(Path(__file__).with_name("STARTS.md")),
            }
        )
    return rows


def graph(rows):
    return contrast_plot(
        "4 位元起點與補訓後的差距",
        "完整串接 Pose AP 差值。按同一批影像配對重抽 10,000 次，八項探索比較採共同 95% 誤差半寬。",
        [
            (
                r["description"],
                {"difference": r["estimate"], "ci": (r["low"], r["high"])},
            )
            for r in rows
        ],
        "M04 固定 4/4/4/8，分布組使用每個矩陣的平均格寬。YOLO 僅補訓 LSQ4，原 T4 作為固定對照。",
    )


def analyze(initial):
    ids, x = scores(not initial)
    values = effects(x)
    for key, area, contrast in (
        ("YU", "yolo", "joint-ynlsq4"),
        ("Y1", "yolo", "joint-compact"),
        ("MU", "mamba", "uj-lsq4"),
        ("MD", "mamba", "dm-mstart"),
        ("M1", "mamba", "dm-uj"),
    ):
        if key in values:
            e = recorded(area)["effects"][contrast]
            np.testing.assert_allclose(
                values[key][:, 0], e["seeds"], atol=1.0e-9, rtol=0
            )
            np.testing.assert_allclose(
                np.quantile(values[key][:, 1:].mean(0), [0.025, 0.975]),
                e["ci95"],
                atol=1.0e-9,
                rtol=0,
            )
    print({k: float(v[:, 0].mean()) for k, v in values.items()})
    if initial:
        return
    rows = summarize(values)
    save_table(DATA / "starting-points.csv", rows)
    data = {i: coco(i) for group in ids.values() for i in group}
    save_table(
        ROOT / "starting-draws.csv",
        [
            {"draw": j, **{i: float(v[j]) for i, v in data.items()}}
            for j in range(DRAWS + 1)
        ],
    )
    write_figure(C, "starting-points", graph(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", action="store_true")
    analyze(p.parse_args().initial)
