"""Fixed bit width, smaller MambaPose channel groups on identical detector crops."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import act_plan as p
import local_groups as g
import sweep_extra as extra
import sweep_groups as parent
import variants as v
from sweep_pose import dest

CAPS = (8, 4, 2)
TAGS = {f"g{k}a": k for k in CAPS}


def pairs(scope="caps"):
    if scope == "caps":
        return [k for tag in TAGS for k in pairs(tag)]
    assert scope in TAGS
    return [("uniform" + str(b), scope + str(b)) for b in reversed(p.BITS)]


def plan(scope):
    cap = TAGS[scope]
    return {**parent.plan(), "cap": cap, "cap_code": p.sha(Path(__file__))}


def capped(base, b, scope):
    cfg = plan(scope)
    cap = cfg["cap"]
    net, policy = g.install(base, b, cfg["grouping"])
    net.width = cap
    products = list(net.net.layers.values())
    for desc in net.net.scans.values():
        for left, right in desc[3]:
            products.extend([left, right])
    for layer in products:
        # Product.g indexes input scales. Shape, weight groups, quantized
        # weights, multipliers and bias are exactly the original objects.
        layer.op.g = min(cap, layer.op.g)
    return net, policy


def check(rows, b, scope):
    ref = p.read(dest(f"uniform{b}", f"grouped{b}"))
    keys = ("kind", "region", "site")
    target = {tuple(r[k] for k in keys): r for r in ref["sites"]}
    assert (
        len(target) == len(rows) == 215
        and sum(r["kind"] == "input" for r in rows) == 63
    )
    assert {tuple(r[k] for k in keys) for r in rows} == set(target)
    for r in rows:
        old = target[tuple(r[k] for k in keys)]
        assert old["bits"] == r["bits"] == b
        assert r["group"] == min(TAGS[scope], old["group"])
        assert old["step_bits"] == r["step_bits"]
        assert old["values"] == r["values"]
    return {v.sid(r): r for r in v.unique_sites(rows)}


def run(scope):
    def install(net, b, widen, promote):
        assert widen and not promote
        return capped(net, b, scope)

    def validate(rows, b, widen, promote):
        assert widen and not promote
        return check(rows, b, scope)

    policy = SimpleNamespace(
        __file__=v.__file__, install=install, check=validate, PRE_NORM=v.PRE_NORM
    )
    with (
        patch.multiple(extra, plan=plan, pairs=pairs, v=policy),
        patch.dict(os.environ, ACT_EXTRA=scope),
    ):
        extra.main()


def main():
    for tag in TAGS:
        run(tag)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--follow", action="store_true")
        args = cli.parse_args()
        p.jobs()
        assert all(dest(f"uniform{b}", f"grouped{b}").is_file() for b in p.BITS)
        if args.score:
            import pose_scores

            with patch.object(pose_scores, "pairs", pairs):
                pose_scores.main("caps", args.follow, 4)
            raise SystemExit(0)
    p.queue(__file__, "pose-caps", [dest(*q) for q in pairs()], main)
