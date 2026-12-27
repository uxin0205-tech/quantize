"""Post hoc sensitivity to the relative weights of the three paired training runs.

Do not interpret the 27 seed orderings as new training replications. Both methods in
a comparison always receive the same index. Images are shared across all three seeds.
"""

import csv
from itertools import product

import numpy as np

from final06.protocol import sha, write

from .estimate import DRAWS, ROOT, SEEDS
from .share import DATA, save_table
from .uncertainty import differences

ORDERS = list(product(range(3), repeat=3))
COUNTS = np.array([[row.count(j) for j in range(3)] for row in ORDERS])
SOURCE = ROOT / "seed-draws.csv"


def sensitivity(name, effect, x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (len(SEEDS), DRAWS + 1) or not np.isfinite(x).all():
        raise ValueError("Incomplete paired data")
    if not effect["primary"]:
        raise ValueError("Expected a fixed primary comparison")
    point = x[:, 0]
    loo = (point.sum() - point) / 2
    expected = x.mean(axis=0)
    alpha = (100 - effect["confidence"]) / 100
    probs = [alpha / 2, 1 - alpha / 2]
    np.testing.assert_allclose(point, effect["seeds"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(loo, effect["leave_one_out"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        np.quantile(expected[1:], probs), effect["ci"], rtol=0, atol=1e-10
    )
    # Enumerate the exact empirical seed distribution for each of the 10,000
    # shared image draws. Repeated counts are retained with their multiplicity.
    mixed = COUNTS @ x[:, 1:] / 3.0
    if mixed.shape != (27, DRAWS):
        raise ValueError("Different seed budget")
    np.testing.assert_allclose(mixed.mean(axis=0), expected[1:], rtol=1e-13, atol=1e-12)
    lo, hi = np.quantile(mixed, probs)
    img_lo, img_hi = effect["ci"]
    return {
        "comparison": name,
        "estimate": float(point.mean()),
        "sd_across_seeds": float(point.std(ddof=1)),
        "positive_seeds": int((point > 0).sum()),
        "negative_seeds": int((point < 0).sum()),
        "min_seed": float(point.min()),
        "max_seed": float(point.max()),
        "min_leave_one_out": float(loo.min()),
        "max_leave_one_out": float(loo.max()),
        "percentile_span": effect["confidence"],
        "images_low": img_lo,
        "images_high": img_hi,
        "images_plus_seed_weights_low": float(lo),
        "images_plus_seed_weights_high": float(hi),
        "fixed_sign_supported": bool(img_lo > 0 or img_hi < 0),
        "sensitivity_same_direction": bool(
            (lo > 0 and img_lo > 0) or (hi < 0 and img_hi < 0)
        ),
    }


def run():
    rows = []
    fields = {}
    for name, e, x in differences():
        rows.append(sensitivity(name, e, x))
        for j, s in enumerate(SEEDS):
            fields[f"{name}.{s}"] = x[j]
    if len(rows) != 12 or len(fields) != 36:
        raise ValueError("Wrong primary comparison list")
    with SOURCE.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["draw", *fields])
        for j, values in enumerate(zip(*fields.values(), strict=True)):
            w.writerow([j, *[f"{v:.12f}" for v in values]])
    target = DATA / "seed-sensitivity.csv"
    save_table(target, rows)
    write(
        DATA / "seed-sensitivity.json",
        {
            "type": "Post hoc descriptive sensitivity, not a new primary interval",
            "training_seeds": SEEDS,
            "image_resamples": DRAWS,
            "paired_seed_orders": len(ORDERS),
            "unique_multiplicities": len(set(map(tuple, COUNTS))),
            "paired_seed_draws_sha256": sha(SOURCE),
            "summary_sha256": sha(target),
            "primary": len(rows),
            "fixed_excludes_zero": sum(v["fixed_sign_supported"] for v in rows),
            "remaining_under_sensitivity": sum(
                v["sensitivity_same_direction"] for v in rows
            ),
        },
        mutable=True,
    )
    print("Paired seed-weight diagnostic checked", len(rows), flush=True)


if __name__ == "__main__":
    run()
