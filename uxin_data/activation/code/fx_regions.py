"""Disentangle SS2D from the other three regions at the A7/A6 decision point.

A mask bit means keep that region's full feature between products. Assign
the four LayerNorm results immediately before in_proj to SS2D here. The
four output projection results remain in SS2D. Avoid repeating three known
masks in every factorial (base, full SS2D, products only).
"""

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import act_plan as p
import fx_pose as f

REGIONS = p.levels("m04")
DECISION = (7, 6)
REUSE = {0: "base", 2: "ssall", 15: "matrix"}
BOUNDARIES = ("scanout", "scanio", "afteradd")
original_groups = f.groups
original_design = f.design


def name(mask):
    return REUSE.get(mask, f"region{mask:02d}")


def pairs(scope):
    assert scope == "fxregions"
    return [
        (f"uniform{b}", f"fx_{tag}{b}")
        for b in f.BITS
        for tag in [
            *BOUNDARIES,
            *(
                [name(i) for i in (1, 4, 8, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14)]
                if b in DECISION
                else []
            ),
        ]
    ]


def groups(b):
    features = f.feature_map(b)
    cfg = original_groups(b)
    mapping = {
        k: "ss2d" if k in cfg["ssin"] else r["region"] for k, r in features.items()
    }
    parts = [{k for k, r in mapping.items() if r == region} for region in REGIONS]
    assert set.union(*parts) == cfg["matrix"] and sum(map(len, parts)) == 152
    out = {k for k in features if k.endswith((".op.scan", ".op.phase_mixer"))}
    after = {k.removesuffix(".op.out_proj") + ".residual" for k in cfg["ssout"]}
    assert len(out) == len(after) == 4 and after <= cfg["resid"]
    plan = {"scanout": out, "scanio": out | cfg["scanact"], "afteradd": after}
    for mask in range(16):
        keys = set().union(*(v for i, v in enumerate(parts) if mask & (1 << i)))
        if mask in REUSE:
            assert keys == (set() if mask == 0 else cfg[name(mask)])
        else:
            plan[name(mask)] = keys
    return plan


def design(y, m):
    with patch.object(f, "groups", groups):
        sig = original_design(y, m)
    return {**sig, "regions_code": p.sha(Path(__file__))}


def run():
    with patch.multiple(f, design=design, groups=groups, pairs=pairs):
        f.main()


if __name__ == "__main__":
    scope = "fxregions"
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--follow", action="store_true")
        args = cli.parse_args()
        p.jobs()
        os.environ["FX_SCOPE"] = scope
        if args.score:
            import pose_scores

            with patch.object(pose_scores, "pairs", pairs):
                pose_scores.main(scope, args.follow, 4)
            raise SystemExit(0)
    p.queue(__file__, "pose-" + scope, [f.sp.dest(*k) for k in pairs(scope)], run)
