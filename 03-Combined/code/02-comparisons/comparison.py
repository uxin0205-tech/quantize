"""Explore fixed COCO trials in pairs. These diagnostics do not change planned contrasts."""

import argparse
import csv
from collections import Counter

import numpy as np

from final06.ablation_analysis import DRAWS, SEED, resample
from final06.protocol import RUN, sha, write
from final06.system_eval import scoring

from .estimate import ROOT
from .materials import BASE, legacy
from .share import DATA, save_table

ORIGINAL = "reference"
DUAL = "w8-w8"
CONTROL = "balanced-w6467"
REFERENCES = (ORIGINAL, DUAL, CONTROL, "compact-w6467", "w8-w6467")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def matrix(entries):
    if (SEED, DRAWS) != (1213, 10000):
        raise ValueError("Incompatible image sampling protocol")
    score = scoring()[1]
    files = {}
    for path in sorted(RUN.rglob(f"*-{SEED}-{DRAWS}.npy")):
        files.setdefault(path.name, path.parent)
    arrays = []
    shared = None
    for i, row in enumerate(entries, 1):
        tag = row["id"]
        file = f"{tag}-{row['matches']}-{SEED}-{DRAWS}.npy"
        path = files.get(file, ROOT / "draws")
        ids, gt, x, digest = resample(tag, score.weighted_ap, cache_dir=path)
        if shared is None:
            shared = ids, gt
        if not (
            np.array_equal(shared[0], ids)
            and np.array_equal(shared[1], gt)
            and digest == row["matches"]
            and int(row["images"]) == len(ids) == 5000
            and np.unique(ids).size == 5000
            and gt.sum() == 6352
            and np.allclose(
                x[0], [float(row["Pose_AP"]), float(row["F1"])], atol=1e-7, rtol=0
            )
        ):
            raise ValueError(("Unpaired results or different point estimate", tag))
        arrays.append(x)
        if i % 25 == 0 or file not in files:
            print("Checked", i, len(entries), tag, flush=True)
    result = np.stack(arrays)
    if result.shape != (len(entries), DRAWS + 1, 2) or not np.isfinite(result).all():
        raise ValueError("Bad draw matrix")
    return result


def summarize(x):
    """For each resample, max_{i,j}|(d_i-d_j)| is the range of centered errors."""
    centered = x[:, 1:] - x[:, 0:1]
    limits = np.ptp(centered, axis=0)
    maximum = np.quantile(limits, 0.95, axis=0)
    return limits, maximum


def paired(rows, x):
    """Upper triangle, preserving both AP and F1 without rounding before quantiles."""
    output = []
    for i, r in enumerate(rows[:-1]):
        diff = x[i] - x[i + 1 :]
        lower, upper = np.quantile(diff[:, 1:, :], [0.025, 0.975], axis=1)
        for j, other in enumerate(rows[i + 1 :]):
            output.append(
                {
                    "left": r["id"],
                    "right": other["id"],
                    "AP": diff[j, 0, 0],
                    "AP_low": lower[j, 0],
                    "AP_high": upper[j, 0],
                    "F1": diff[j, 0, 1],
                    "F1_low": lower[j, 1],
                    "F1_high": upper[j, 1],
                }
            )
    return output


def deployment(rows, x):
    """Average paired AP differences across named seeds, keeping each model separate."""
    from .trials import families

    groups = families(rows)
    idx = {r["id"]: i for i, r in enumerate(rows)}
    ref = rows[idx[DUAL]]["bytes"]
    results = []
    for fam, ii in groups.items():
        first = rows[ii[0]]
        for k in ("type", "s16_bits", "m04_bits", "yolo", "mamba"):
            if len({rows[i].get(k) for i in ii}) > 1:
                raise ValueError(("Incompatible family", fam, k))
        avg = x[ii].mean(axis=0)
        point = x[ii, 0, 0]
        record = {
            "family": fam,
            "type": first["type"],
            "yolo": first["yolo"],
            "mamba": first["mamba"],
            "s16_bits": first.get("s16_bits"),
            "m04_bits": first.get("m04_bits"),
            "trials": len(ii),
            "members": " | ".join(rows[i]["id"] for i in ii),
            "AP": avg[0, 0],
            "min_AP": point.min(),
            "max_AP": point.max(),
            "seed_sd": np.std(point, ddof=1) if len(ii) > 1 else None,
            "F1": avg[0, 1],
        }
        if "bytes" in first:
            sizes = [rows[i]["bytes"] for i in ii]
            record.update(
                bytes=np.mean(sizes),
                min_bytes=min(sizes),
                max_bytes=max(sizes),
                saved_vs_dual_pct=100 * (1 - np.mean(sizes) / ref),
            )
        for base in REFERENCES:
            diff = avg[:, 0] - x[idx[base], :, 0]
            a, b = np.quantile(diff[1:], [0.025, 0.975])
            record.update(
                {base + "_delta": diff[0], base + "_low": a, base + "_high": b}
            )
        results.append(record)
    # A separate frontier for equally deployable integer pairs. Descriptive only.
    integer = [r for r in results if "bytes" in r]
    for r in integer:
        r["nondominated"] = not any(
            s["AP"] >= r["AP"]
            and s["bytes"] <= r["bytes"]
            and (s["AP"] > r["AP"] or s["bytes"] < r["bytes"])
            for s in integer
        )
    return results


def publish(entries, x):
    from . import allocation
    from .trials import describe

    if len(entries) != 181 or len({r["id"] for r in entries}) != len(entries):
        raise ValueError("Expected 181 distinct evaluation IDs")
    models = {r["qms"]: r for r in table(DATA / "integer-models.csv")}
    rows = describe(entries, models)
    groups = deployment(rows, x)
    counts = Counter(r["type"] for r in rows)
    if counts != {"原始系統": 1, "固定原版人框": 2, "整數串接": 178} or Counter(
        r["trials"] for r in groups
    ) != {1: 58, 3: 41}:
        raise ValueError(("Missing deployment evidence", counts))
    pairs = paired(rows, x)
    if len(pairs) != 16290:
        raise ValueError("Unexpected pair count")
    ranges, width = summarize(x)
    peaks = [{"draw": i, "AP": a, "F1": f} for i, (a, f) in enumerate(ranges, 1)]
    files = {
        DATA / "systems.csv": rows,
        DATA / "families.csv": groups,
        ROOT / "pairwise.csv": pairs,
        ROOT / "maximum.csv": peaks,
    }
    for file, values in files.items():
        save_table(file, values)
    dual = next(r for r in rows if r["id"] == DUAL)
    ids = {r["first_identical_qms_pair"] for r in rows if "bytes" in r}
    info = {
        "rows": len(rows),
        "types": dict(counts),
        "distinct_qms_pairs": len(ids),
        "paired_contrasts": len(pairs),
        "families": len(groups),
        "three_seeds": 41,
        "dual_w8_bytes": dual["bytes"],
        "all_pair_halfwidth_95": {"AP": float(width[0]), "F1": float(width[1])},
        "draws": DRAWS,
        "seed": SEED,
        "unit": "image",
        "images": 5000,
        "sha256": {path.name: sha(path) for path in files},
    }
    write(DATA / "comparison.json", info)
    allocation.publish(rows, x)
    print(info, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--baseline", action="store_true", help="Check the 124 original scores only"
    )
    opt = p.parse_args()
    entries = legacy()["AP"] if opt.baseline else table(BASE / "AP.csv")
    x = matrix(entries)
    print("Paired image resampling", x.shape, flush=True)
    if not opt.baseline:
        publish(entries, x)


if __name__ == "__main__":
    main()
