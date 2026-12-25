"""AP contrasts for packed input variants with unchanged weights and matched bit budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .act_choose import verify
from .act_formal import check, directory, equivalent, factorial, registered
from .act_range import verify as verify_range
from .act_study import BASE, ROOT, all_regions, reference
from .m04_data import receipt
from .m04_paired import DRAWS, SEED, N, bootstrap


def pairs(record):
    comps = {}
    for tier, k in record["chosen"].items():
        comps[tier + "_minus_a8"] = (k, BASE)
        comps[tier + "_minus_std"] = (k, record["peers"][tier])
    for b in "46":
        for a, c in (
            ("std", "a8"),
            ("peak", "a8"),
            ("peak", "std"),
            ("peak", "neg"),
            ("peak", "full"),
        ):
            comps["a" + b + "_" + a + "_minus_" + c] = (
                all_regions(a + b),
                BASE if c == "a8" else all_regions(c + b),
            )
    if set(record["formal"]) != {k for c in comps.values() for k in c}:
        raise ValueError("Missing contrast")
    ranged = verify_range()
    for cap, key in ranged["chosen"].items():
        target = equivalent(key)
        choices = {
            **ranged["controls"][cap],
            "a8": BASE,
            "peak4": all_regions("peak4"),
            "std4": all_regions("std4"),
        }
        for label, k in choices.items():
            if target != equivalent(k):
                comps["range" + cap + "_minus_" + label] = (target, equivalent(k))
    comps["range8_minus_range16"] = tuple(
        equivalent(ranged["chosen"][cap]) for cap in ("8", "16")
    )
    matrix = factorial()
    for (f, s, r), key in matrix.items():
        if r:
            comps[f"{f}_unit{1 << s}_refit"] = (key, matrix[f, s, False])
        if s == 2:
            comps[f"{f}_refit{int(r)}_unit4_minus_1"] = (key, matrix[f, 0, r])
        if f == "peak":
            comps[f"unit{1 << s}_refit{int(r)}_peak_minus_std"] = (
                key,
                matrix["std", s, r],
            )
    if set(registered()) != {k for pair in comps.values() for k in pair}:
        raise ValueError("Missing range contrast")
    return comps


def resample(key):
    doc = check(key)
    rec = bootstrap(reference()[0]["key"]) if key == BASE else bootstrap(key, ROOT)
    if rec["payload_sha256"] != doc["payload_sha256"]:
        raise ValueError("Mismatched weight payload")
    return rec


def contrast(series, plus, minus):
    # Each item uses exactly the same image multiplicities in a draw.
    point = sum(series[k]["point"] for k in plus) - sum(
        series[k]["point"] for k in minus
    )
    values = sum(np.asarray(series[k]["draws"]) for k in plus) - sum(
        np.asarray(series[k]["draws"]) for k in minus
    )
    if len(values) != DRAWS or not np.all(np.isfinite(values)):
        raise ValueError("Incomplete paired contrast")
    return {
        "delta": point,
        "paired_percentile_95": np.percentile(values, [2.5, 97.5]).tolist(),
    }


def interactions(series):
    matrix = factorial()
    out = {}
    for r in (False, True):
        plus = [matrix["peak", 2, r], matrix["std", 0, r]]
        minus = [matrix["std", 2, r], matrix["peak", 0, r]]
        out[f"unit_by_peak_refit{int(r)}"] = {
            "plus": plus,
            "minus": minus,
            **contrast(series, plus, minus),
        }
    return out


def main(ready):
    record = verify()
    (ROOT / "paired_draws").mkdir(exist_ok=True)
    keys = registered()
    if ready:
        keys = [k for k in keys if (directory(k) / "scores.json").exists()]
        if not keys:
            print("No finished models")
            return
    with ProcessPoolExecutor(max_workers=4) as workers:
        series = dict(zip(keys, workers.map(resample, keys), strict=True))
    if len({s["membership"] for s in series.values()}) != 1:
        raise ValueError("Different resampling populations")
    if len(keys) != len(registered()):
        print(len(keys), "models complete")
        return
    result = {
        "seed": SEED,
        "images": N,
        "draws": DRAWS,
        "points": {k: d["point"] for k, d in series.items()},
        "differences": {},
        "deltas": {k: contrast(series, [k], [BASE]) for k in keys},
        "interactions": interactions(series),
        "membership": series[BASE]["membership"],
    }
    for name, (a, c) in pairs(record).items():
        result["differences"][name] = {
            "candidate": a,
            "control": c,
            **contrast(series, [a], [c]),
        }
    receipt(ROOT / "paired.json", result)
    print("Activation contrasts", len(result["differences"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    main(p.parse_args().ready)
