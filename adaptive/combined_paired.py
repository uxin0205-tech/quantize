"""Paired COCO differences and two-factor interactions for each fixed weight model."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from .act_paired import contrast
from .combined_data import MODES, NAMES, ROOT, WEIGHTS, directory, paths
from .combined_study import result, verify
from .dev import BASE
from .m04_data import receipt
from .m04_paired import DRAWS, SEED, N, bootstrap


def differences():
    pairs = []
    for w in WEIGHTS:
        base = w + "_base"
        pairs.extend((w + "_" + m, BASE) for m in MODES)
        pairs.extend((w + "_" + m, base) for m in MODES if m != "base")
        pairs.extend((w + "_both", w + "_" + m) for m in ("input", "feature"))
        pairs.append((w + "_lean", w + "_both"))
    return pairs


def interactions():
    return {
        w: ([w + "_both", w + "_base"], [w + "_input", w + "_feature"]) for w in WEIGHTS
    }


def get(k):
    doc = result(k)
    root, src = paths(k)
    series = bootstrap(src, root)
    if (
        abs(series["point"] - doc["results"]["scores"]["AP"]) > 1e-8
        or series["payload_sha256"] != doc["payload_sha256"]
    ):
        raise ValueError(("Unreproducible paired AP", k))
    return series


def compare(series):
    if len({v["membership"] for v in series.values()}) != 1 or set(series) != {
        *NAMES,
        BASE,
    }:
        raise ValueError("Unpaired populations")
    return {
        "seed": SEED,
        "draws": DRAWS,
        "images": N,
        "membership": series[BASE]["membership"],
        "points": {k: r["point"] for k, r in series.items()},
        "matches": {k: r["matches_sha256"] for k, r in series.items()},
        "differences": {
            a + "_minus_" + b: {
                "candidate": a,
                "control": b,
                **contrast(series, [a], [b]),
            }
            for a, b in differences()
        },
        "interactions": {
            w: {"plus": plus, "minus": minus, **contrast(series, plus, minus)}
            for w, (plus, minus) in interactions().items()
        },
    }


def available(k):
    root, name = paths(k)
    return (directory(k) / "scores.json").is_file() and (
        root == ROOT or (root / "paired_draws" / (name + ".json")).is_file()
    )


def main(ready):
    verify()
    (ROOT / "paired_draws").mkdir(exist_ok=True)
    keys = [k for k in (BASE, *NAMES) if not ready or available(k)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = dict(zip(keys, pool.map(get, keys), strict=True))
    if len(data) == len(NAMES) + 1:
        receipt(ROOT / "paired.json", compare(data))
        print(
            "Verified",
            len(differences()),
            "paired AP comparisons and",
            len(interactions()),
            "interactions",
        )
    else:
        print("Cached", len(data), "of", len(NAMES) + 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    main(p.parse_args().ready)
