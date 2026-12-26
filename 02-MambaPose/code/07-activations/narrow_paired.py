"""Resample the frozen feature-storage results, with exact-byte controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from .act_paired import contrast
from .act_study import all_regions
from .data import study
from .dev import BASE
from .m04_data import TAG, receipt
from .m04_paired import DRAWS, SEED, N, bootstrap
from .narrow_probe import ROOT, identity
from .narrow_study import ORIGINAL, directory, result, verify


def pairs(plan):
    comparisons = []
    for k in plan["formal_keys"]:
        comparisons.extend(((k, ORIGINAL), (k, BASE)))
    comparisons.extend(
        (all_regions(a), all_regions(b))
        for a, b in (
            ("switch", "g16"),
            ("peak", "g32"),
            ("peak", "g16"),
            ("switch", "peak"),
            ("g16", "g32"),
            ("wide", "switch"),
        )
    )
    for label, k in plan["chosen"].items():
        ref = plan["peers"][label]
        if k != ref:
            comparisons.append((k, ref))
        if k != all_regions("switch"):
            comparisons.append((k, all_regions("switch")))
    return list(dict.fromkeys(comparisons))


def score(k):
    d = result(k)
    ref = k in (BASE, ORIGINAL)
    values = bootstrap(
        identity()["key"] if k == ORIGINAL else k, study(TAG) if ref else ROOT
    )
    if abs(values["point"] - d["results"]["scores"]["AP"]) > 1e-8:
        raise ValueError("AP mismatch")
    return values


def summary(data, plan):
    if len({s["membership"] for s in data.values()}) != 1:
        raise ValueError("Different COCO populations")
    diffs = {
        a + "_minus_" + b: {"candidate": a, "control": b, **contrast(data, [a], [b])}
        for a, b in pairs(plan)
    }
    return {
        "seed": SEED,
        "draws": DRAWS,
        "images": N,
        "membership": data[BASE]["membership"],
        "points": {k: d["point"] for k, d in data.items()},
        "matches": {k: d["matches_sha256"] for k, d in data.items()},
        "differences": diffs,
    }


def main(ready):
    plan = verify()
    keys = [BASE, *plan["finalists"]]
    todo = (
        [k for k in keys if (directory(k) / "scores.json").is_file()] if ready else keys
    )
    (ROOT / "paired_draws").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = dict(zip(todo, pool.map(score, todo), strict=True))
    if len(todo) == len(keys):
        receipt(ROOT / "paired.json", summary(data, plan))
        print("Verified", len(pairs(plan)), "contrasts")
    else:
        print(len(todo), "of", len(keys), "ready")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    main(p.parse_args().ready)
