"""Exploratory Transformer check after the regional comparison.

Only features with non-product readers are candidates. Direct Conv/Linear
inputs, including project_cell, retain their original width and grouping.
"""

import argparse
import os
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import act_plan as p
import compact_steps
import fx_pose as f
import local_groups

signature = f.design
install_base = f.install
check_base = f.check
DIAGNOSTIC = ("tqkv", "tpre", "tnorm", "tstream", "tunion")
GROUPS = ("tg8", "tg4", "tg2")
OTHER = ("tqkv4", "tpre4", "tnorm4", "tsmall8", "tstream8", "tunion8")
TAGS = DIAGNOSTIC + GROUPS + OTHER


def pairs(scope):
    assert scope == "fxfocus"
    return [("uniform7", f"fx_{tag}7") for tag in TAGS] + [
        ("uniform6", f"fx_{tag}6") for tag in GROUPS
    ]


def choose(b, tag):
    rows = f.feature_map(b)
    sets = {
        "tqkv": {k for k in rows if k.endswith(".fn.fn.to_qkv")},
        "tpre": {k for k in rows if k.endswith(".fn.fn.net.0")},
        "tnorm": {
            k for k in rows if k.endswith(("core.within_norm_2", "core.within_norm"))
        },
        "tstream": set(local_groups.stream(4)),
    }
    assert [len(s) for s in sets.values()] == [4, 3, 2, 18]
    small = sets["tqkv"] | sets["tpre"] | sets["tnorm"]
    sets["tunion"] = small | sets["tstream"]
    assert len(sets["tunion"]) == 27
    assert all(
        rows[k]["region"] == "transformer" and rows[k]["group"] == 16 for k in small
    )
    if tag in DIAGNOSTIC:
        return sets[tag], {}
    if tag in GROUPS:
        return set(), {k: (b, int(tag[-1])) for k in small}
    if tag.endswith("4"):
        return set(), {k: (b, 4) for k in sets[tag[:-1]]}
    assert tag.endswith("8")
    sel = small if tag == "tsmall8" else sets[tag[:-1]]
    return set(), {k: (8, rows[k]["group"]) for k in sel}


def design(y, m):
    off, policy = choose(int(m[-1]), m[3:-1])
    return {
        **signature(y, "fx_ref" + m[-1]),
        "pose": m,
        "bypass": sorted(off),
        "alternate": {k: list(policy[k]) for k in sorted(policy)},
        "focus_code": p.sha(Path(__file__)),
    }


def install(tag, net, b, skipped):
    import act_ops
    from boundaries import Feature

    off, policy = choose(b, tag)
    assert skipped == off
    if off:
        return install_base(net, b, skipped)
    original = local_groups.install
    features = f.feature_map(b)

    def factory(*args):
        inner, stats = original(*args)
        store = inner.save

        def save(region, key, x, *, wide=False):
            if key not in policy:
                return store(region, key, x, wide=wide)
            assert not wide and region == "transformer"
            bits, g = policy[key]
            if bits == b:
                assert features[key]["step_bits"] == 16
                q, s = stats.compress(region, key, x, g, "feature")
            else:
                assert bits == 8
                step = features[key]["step_bits"]
                spec = ("feature", region, key, g, bits, step)
                idx = stats.sites.setdefault(spec, len(stats.sites))
                q, s = act_ops.encode(x, g, bits, stats.tensors[idx], step == 32)
            return Feature(q, s, g, bits)

        inner.save = save
        return inner, stats

    with patch.object(local_groups, "install", factory):
        pose, stats = compact_steps.install(net, b)
    return pose, stats, set()


def check(tag, raw, b, skipped, n):
    off, policy = choose(b, tag)
    assert skipped == off
    rows = []
    found = set()
    prior = f.feature_map(b)
    for s in raw["sites"]:
        k = s["site"]
        if s["kind"] == "feature" and k in policy:
            assert (s["bits"], s["group"]) == policy[k]
            found.add(k)
            s = {**s, "bits": b, "group": prior[k]["group"]}
        rows.append(s)
    assert found == set(policy)
    check_base({**raw, "sites": rows}, b, skipped, n)


def run():
    for pair in pairs("fxfocus"):
        tag = pair[1][3:-1]
        with patch.multiple(
            f,
            pairs=lambda scope, pair=pair: [pair],
            design=design,
            install=partial(install, tag),
            check=partial(check, tag),
        ):
            f.main()


if __name__ == "__main__":
    scope = "fxfocus"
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
