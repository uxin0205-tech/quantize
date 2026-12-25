"""Estimate S16 paired differences from a single pass of stored integer outputs."""

from collections import defaultdict

import numpy as np
import torch

from archive import setup_env
from paired_s16 import Matches
from region_formal import frozen
from region_layout import home, read, write
from region_search import BASELINE
from score_integer import rows_to_units


def evaluate(split, rng, draws, study=None, contrasts=None):
    from metrics import ap, batches, images_for, rows_for
    from paired import fractions, measure
    from samples import group

    bbat = split == "formal-val"
    dataset = "bbat" if bbat else "mlb"
    root = study or home("s16")
    choice = read(root / ("locked.json" if study else "selection.json"))
    cases = choice["formal_keys"] if study else [BASELINE, *frozen("s16")]
    names = ["ball", "bat"] if bbat else ["ball"]
    metrics = [n + "_AP" for n in names] + [n + "_F1" for n in names]
    if bbat:
        metrics.append("endpoints")
    metadata = [
        [(g, item) for _, g, item in batch] for batch in batches(images_for(split), 8)
    ]
    blocks = defaultdict(list)
    for i, item in enumerate(rec for batch in metadata for _, rec in batch):
        name = item["image"]
        blocks[group(name) if bbat else name].append(i)
    units = list(blocks.values())
    if len(units) != (258 if bbat else 408):
        raise ValueError("Unexpected source groups")
    truth, evals, counts, records = [], [], [], []
    for key in cases:
        folder = root / "formal" / key / dataset
        v = read(folder / "scores.json")["results"]
        with np.load(folder / "pose.npz", allow_pickle=False) as f:
            if len(f) != len(metadata):
                raise ValueError("Changed batches")
            predictions = [
                ([rows_to_units(torch.from_numpy(f[str(j)]))], [None] * len(meta), meta)
                for j, meta in enumerate(metadata)
            ]
        rows = rows_for(lambda a: a, predictions)
        if len(rows) != v["images"]:
            raise ValueError("Changed dataset")
        records.append(rows)
        evals.append([Matches(rows, n) for n in names])
        counts.append(np.asarray([measure(r, "joint", 0.275) for r in rows]))
        values = [v[n + "_ap"]["AP50_95"] for n in names] + [v[n]["f1"] for n in names]
        if bbat:
            values.append(v["points"]["point10"] / v["points"]["visible"])
        truth.append(values)
    truth = np.array(truth) * 100

    def score(idx):
        return np.asarray(
            [
                [
                    *[m(idx) for m in methods],
                    *(100 * fractions(tally[idx].sum(0, keepdims=True), bbat)[0]),
                ]
                for methods, tally in zip(evals, counts, strict=True)
            ]
        )

    if not np.allclose(score(list(range(len(records[0])))), truth, rtol=0, atol=1e-7):
        raise ValueError("Mismatched official metric")
    marks = []
    for draw in range(draws):
        idx = [i for b in rng.integers(len(units), size=len(units)) for i in units[b]]
        values = score(idx)
        if draw == 0:
            for i, rows in enumerate(records):
                for j, field in enumerate(names):
                    official = ap([rows[p] for p in idx], field)["AP50_95"] * 100
                    if abs(official - values[i, j]) > 1e-7:
                        raise ValueError(
                            "Resampled AP disagrees with original evaluator"
                        )
        marks.append(values)
        if (draw + 1) % 250 == 0:
            print(split, draw + 1, "draws", flush=True)
    marks = np.asarray(marks)
    results = {
        "unit": "source" if bbat else "image",
        "units": len(units),
        "images": len(records[0]),
    }
    if contrasts is None:
        contrasts = {
            tier: (chosen["key"], {"w8": BASELINE, "control": choice["controls"][tier]})
            for tier, chosen in choice["chosen"].items()
        }
    for tier, (chosen, controls) in contrasts.items():
        i = cases.index(chosen)
        for label, other in controls.items():
            j = cases.index(other)
            lo, hi = np.percentile(marks[:, i] - marks[:, j], [2.5, 97.5], axis=0)
            results[tier + "_minus_" + label] = {
                field: {"difference": b - a, "paired_percentile_95": [l, h]}
                for field, a, b, l, h in zip(
                    metrics, truth[j], truth[i], lo, hi, strict=True
                )
            }
    return results


def main():
    setup_env("s16")
    out = home("s16") / "paired.json"
    if out.exists():
        raise FileExistsError(out)
    report = {"draws": 1000, "seed": 1219}
    rng = np.random.default_rng(report["seed"])
    for dataset, split in (("bbat", "formal-val"), ("mlb", "test")):
        report[dataset] = evaluate(split, rng, report["draws"])
    write(out, report)
    print(out, flush=True)


if __name__ == "__main__":
    main()
