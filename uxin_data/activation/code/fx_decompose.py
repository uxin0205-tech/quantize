"""Estimate average regional contributions over every ordering of four restorations."""

from itertools import permutations
from math import factorial

import act_plan as p
import fx_records as data
import fx_regions as f
import fx_tables
import numpy as np
from fx_records import OUT, case, row


def regions(mask):
    return "+".join(k for i, k in enumerate(f.REGIONS) if mask & (1 << i)) or "none"


def factorial_rows(b):
    for mask in range(16):
        r = row(b, f.name(mask))
        yield dict(mask=mask, exact_regions=regions(mask), **r)


def allocation(b):
    trial = [case(b, f.name(mask)) for mask in range(16)]
    # Pair each draw by COCO image. Column 0 holds the official AP.
    estimates = np.array(
        [[data.results(k)[0]["AP"], *data.results(k)[1]] for k in trial]
    )
    assert estimates.shape == (16, 10001)
    per_order = []
    for order in permutations(range(4)):
        effects = np.zeros((4, estimates.shape[1]))
        previous = 0
        for i in order:
            mask = previous | (1 << i)
            effects[i] = estimates[mask] - estimates[previous]
            previous = mask
        per_order.append(effects)
    assert len(per_order) == factorial(4)
    out = np.mean(per_order, axis=0)
    np.testing.assert_allclose(
        out.sum(axis=0), estimates[-1] - estimates[0], atol=1e-10, rtol=0
    )
    for i, reg in enumerate(f.REGIONS):
        flag = 1 << i
        lo, hi = np.percentile(out[i, 1:], [2.5, 97.5])
        alone = data.diff(trial[flag], trial[0])
        last = data.diff(trial[15], trial[15 ^ flag])
        yield {
            "bits": b,
            "region": reg,
            "orders": len(per_order),
            "average_AP": out[i, 0],
            "low_95": lo,
            "high_95": hi,
            "first_AP": alone["delta"],
            "first_low_95": alone["low_95"],
            "first_high_95": alone["high_95"],
            "last_AP": last["delta"],
            "last_low_95": last["low_95"],
            "last_high_95": last["high_95"],
            "total_gap": estimates[-1, 0] - estimates[0, 0],
        }


def publish():
    pairs = f.pairs("fxregions")
    assert len(set(pairs)) == len(pairs) == 41
    p.table(OUT / "scan.csv", (row(b, tag) for b in p.BITS for tag in f.BOUNDARIES))
    p.table(
        OUT / "region_combinations.csv",
        (r for b in f.DECISION for r in factorial_rows(b)),
    )
    p.table(OUT / "region_effects.csv", (r for b in f.DECISION for r in allocation(b)))
    p.table(OUT / "region_audit.csv", fx_tables.audit(pairs))
    groups = f.groups(7)
    s = {
        (k, "ss2d" if k in f.original_groups(7)["ssin"] else r["region"])
        for k, r in f.f.feature_map(7).items()
    }
    p.table(
        OUT / "region_sites.csv",
        (
            {
                "site": k,
                "factor": z,
                **{tag: int(k in groups[tag]) for tag in f.BOUNDARIES},
            }
            for k, z in sorted(s)
        ),
    )
    print(
        len(pairs),
        "new runs and 6 shared conditions. Both 4-region factorials checked.",
    )


if __name__ == "__main__":
    publish()
