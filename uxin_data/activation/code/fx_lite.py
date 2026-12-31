"""Limited precision exceptions on branches with non-product consumers.

Use separate views of the very same source. The projection matrices receive
the original B-bit codes. The scan or the residual sum receives the higher
precision view. This is a numerical simulation, not a memory benchmark.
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
import fx_regions
import local_groups

BASE_DESIGN = f.design
TAGS = (
    "highscan",
    "highout",
    "highpair",
    "pluspair",
    "highmerge",
    "highinternal",
    "highpost",
)


def pairs(scope):
    assert scope == "fxlite"
    return [
        ("uniform8", "fx_" + t + "8") for t in ("highpair", "highinternal", "highpost")
    ] + [
        (f"uniform{b}", f"fx_{tag}{b}")
        for b in (7, 4, 6, 5)
        for tag in TAGS
        if tag != "pluspair" or b < 7
    ]


def settings(m):
    tag = m[3:-1]
    b = int(m[-1])
    assert tag in TAGS
    g = f.groups(b)
    if tag in ("highmerge", "highinternal", "highpost"):
        pick = {
            "highmerge": "scanout",
            "highinternal": "scanio",
            "highpost": "afteradd",
        }[tag]
        return 8, sorted(fx_regions.groups(b)[pick])
    chosen = set()
    if tag != "highout":
        chosen |= g["scanact"]
    if tag != "highscan":
        chosen |= g["ssout"]
    return (b + 1 if tag == "pluspair" else 8), sorted(chosen)


def design(y, m):
    extra, sites = settings(m)
    return {
        **BASE_DESIGN(y, "fx_ref" + m[-1]),
        "pose": m,
        "branch_bits": extra,
        "branches": sites,
        "branch_driver": p.sha(Path(__file__)),
    }


def install(m, net, b, skipped):
    import step_codec
    import torch
    from act_ops import Quantization
    from boundaries import Feature

    assert not skipped
    bits, sites = settings(m)
    assert b <= bits <= 8
    selected = set(sites)
    original = local_groups.install
    extra = Quantization("m04", f"uniform{bits}")
    large = torch.zeros(512, dtype=torch.int64, device="cuda")
    counters = large.unbind(0)
    consumed = set()

    class Branch(Feature):
        def __init__(self, normal, other, k):
            super().__init__(normal.codes, normal.step, normal.g, normal.bits)
            self.other = other
            self.key = k

        def restore(self):
            consumed.add(self.key)
            return self.other.restore()

    def retain(*args):
        inner, stats = original(*args)
        old = inner.save

        def save(region, key, x, *, wide=False):
            current = old(region, key, x, wide=wide)
            if key not in selected:
                return current
            assert region in ("ss2d", "backbone") and current.g == 16
            if wide:
                assert current.step.dtype == torch.int32
                q, s = extra.compress(region, key, x, current.g, "feature", True)
                return Branch(current, Feature(q, s, current.g, bits), key)
            assert current.step.dtype == torch.int16
            spec = ("feature", region, key, current.g, bits, 16)
            i = extra.sites.setdefault(spec, len(extra.sites))
            q, s = step_codec.encode(x, current.g, bits, extra.tensors[i], counters[i])
            return Branch(current, Feature(q, s, current.g, bits), key)

        inner.save = save
        return inner, stats

    with patch.object(local_groups, "install", retain):
        model, policy = compact_steps.install(net, b)
    prior_reset, prior_report = policy.reset, policy.report

    def reset():
        prior_reset()
        extra.reset()
        large.zero_()

    def report():
        items = prior_report()
        branches = {r["site"]: r for r in extra.report()}
        assert set(branches) == selected == consumed
        hits = large.tolist()
        for r in items:
            if r["kind"] == "feature" and r["site"] in selected:
                alt = branches[r["site"]]
                assert all(
                    alt[k] == r[k] for k in ("values", "calls", "group", "step_bits")
                )
                spec = (
                    "feature",
                    r["region"],
                    r["site"],
                    r["group"],
                    bits,
                    r["step_bits"],
                )
                r["branch"] = {**alt, "extended_groups": hits[extra.sites[spec]]}
        return items

    policy.reset = reset
    policy.report = report
    return model, policy, set()


def run():
    # Set the selected view separately on every model and reuse the checked
    # single-vs-batch tests and scoring workflow used by the main study.
    for pair in pairs("fxlite"):
        with patch.multiple(
            f,
            pairs=lambda scope, pair=pair: [pair],
            design=design,
            install=partial(install, pair[1]),
        ):
            f.main()


if __name__ == "__main__":
    scope = "fxlite"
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
