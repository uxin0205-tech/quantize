"""Paired image bootstrap contrasts for explicit and index-derived weight directions."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from .act_paired import contrast
from .m04_data import receipt
from .m04_paired import DRAWS, SEED, N, bootstrap
from .mirror_data import ROOT, key, primary, tuned
from .mirror_study import origin, result, verify


def pairs():
    comparisons = {}
    for name, methods in (
        ("w3", {m: key(m, 3) for m in "toxy"}),
        ("w4", {m: key(m, 4) for m in "toxy"}),
        ("trained", {m: tuned(m) for m in "toxy"}),
    ):
        for a, b in (
            ("y", "o"),
            ("x", "o"),
            ("y", "x"),
            ("o", "t"),
            ("y", "t"),
            ("x", "t"),
        ):
            comparisons[f"{name}_{a}_minus_{b}"] = (methods[a], methods[b])
    for m in "toxy":
        comparisons[f"training_{m}"] = (tuned(m), key(m, 3))
    if {k for pair in comparisons.values() for k in pair} != set(primary()):
        raise ValueError("Missing comparison")
    return comparisons


def get(k):
    row = result(k)
    r = bootstrap(k, origin(k))
    if abs(row["scores"]["AP"] - r["point"]) > 1e-8:
        raise ValueError("Unreproducible point estimate")
    return r


def compare(series):
    if (
        set(series) != set(primary())
        or len({r["membership"] for r in series.values()}) != 1
    ):
        raise ValueError("Unpaired image lists")
    differences = {
        name: {"candidate": a, "control": b, **contrast(series, [a], [b])}
        for name, (a, b) in pairs().items()
    }
    return {
        "images": N,
        "seed": SEED,
        "draws": DRAWS,
        "membership": series[key("t", 3)]["membership"],
        "ap_points": {k: r["point"] for k, r in series.items()},
        "matches": {k: r["matches_sha256"] for k, r in series.items()},
        "differences": differences,
    }


def main(ready):
    keys = verify()["formal_keys"]
    (ROOT / "paired_draws").mkdir(exist_ok=True)
    if ready:
        # Let the primary study publish its shared files exactly once.
        keys = [
            k
            for k in keys
            if (origin(k) / "formal" / k / "coco/scores.json").is_file()
            and (
                origin(k) == ROOT
                or (origin(k) / "paired_draws" / (k + ".json")).is_file()
            )
        ]
    with ProcessPoolExecutor(max_workers=3) as ex:
        data = dict(zip(keys, ex.map(get, keys), strict=True))
    if len(data) == len(primary()):
        receipt(ROOT / "paired.json", compare(data))
        print("Finished all", len(pairs()), "mirror comparisons")
    else:
        print("Cached", len(data), "of", len(primary()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    main(p.parse_args().ready)
