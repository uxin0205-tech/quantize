"""Release paired AP differences for all primary comparisons, with fixed seed weights.

Each column contains one original estimate and 10,000 image-resampled estimates.
No images, annotations or predictions are included.
"""

import csv
from functools import lru_cache

import numpy as np

from final06.protocol import read, sha

from . import plan as y
from . import pose_plan as m
from .estimate import DRAWS, ROOT, SEED, SEEDS, cache_dir
from .paired_results import FAMILIES, cells


def recorded(area):
    return read(ROOT / (area + ".json"))


@lru_cache(None)
def coco(code):
    path = y.HERE / "scores" / code / "proof.json"
    p = read(path)
    f = cache_dir(code) / f"{code}-{p['matches']}-{SEED}-{DRAWS}.npy"
    a = np.load(f, allow_pickle=False)
    if a.shape != (DRAWS, 2) or not np.isfinite(a).all():
        raise ValueError(code)
    return np.r_[p["scores"]["AP"], a[:, 0]]


def external(row):
    code = row["det"] + "-" + row["pose"]
    p = ROOT / "auxiliary" / f"ochuman-{code}-{row['matches']}-{SEED}-{DRAWS}.npy"
    if sha(p) != read(p.with_suffix(".json"))["draws_sha"]:
        raise ValueError("External draw cache changed")
    return np.r_[row["AP"], np.load(p, allow_pickle=False)]


def differences():
    for area, pairs in (
        ("yolo", read(y.OUT / "protocol.json")["contrasts"]),
        ("mamba", m.PRIMARY),
    ):
        result = recorded(area)
        for upper, lower in pairs:
            title = f"{upper}-{lower}"
            block = []
            for seed in SEEDS:
                if area == "yolo":
                    plus = coco(y.name(upper, seed) + "-w6467")
                    minus = coco(y.name(lower, seed) + "-w6467")
                else:
                    plus = coco("compact-" + m.name(upper, seed))
                    minus = coco("compact-" + m.name(lower, seed))
                block.append(plus - minus)
            yield f"{area}.{title}", result["effects"][title], np.stack(block)
    result = recorded("combined")
    for family in FAMILIES:
        block = []
        for seed in SEEDS:
            base, _, _, joint = cells(family, seed)
            block.append(coco("-".join(joint)) - coco("-".join(base)))
        yield (
            f"combined.{family}.both",
            result["comparisons"][family]["effects"]["both"],
            np.stack(block),
        )
    result = recorded("external")
    sampled = {
        (row["arm"], row["seed"]): external(row)
        for row in result["rows"]
        if row["seed"] and row["det"] == "compact"
    }
    values = np.stack([sampled["scale", s] - sampled["vector", s] for s in SEEDS])
    yield "external.compact", result["effects"]["compact"], values


def export(dest):
    columns = {}
    for name, effect, draws in differences():
        mean = draws.mean(0)
        alpha = 1 - effect["confidence"] / 100
        if (
            draws.shape != (3, 10001)
            or not effect["primary"]
            or not np.isfinite(draws).all()
        ):
            raise ValueError("Unexpected comparison")
        np.testing.assert_allclose(draws[:, 0], effect["seeds"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(mean[0], effect["difference"], atol=1e-10, rtol=0)
        lo, hi = np.quantile(mean[1:], [alpha / 2, 1 - alpha / 2])
        np.testing.assert_allclose([lo, hi], effect["ci"], atol=1e-10, rtol=0)
        columns[name] = mean
    if len(columns) != 12:
        raise ValueError("Require 4 + 5 + 2 + 1 prespecified contrasts")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["draw", *columns])
        for j, row in enumerate(zip(*columns.values(), strict=True)):
            writer.writerow([j, *[f"{v:.12f}" for v in row]])
    return sha(dest)


if __name__ == "__main__":
    print(export(ROOT / "paired-draws.csv"))
