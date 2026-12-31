"""Use the existing 16-bit step fields for the full A8 range without promoting codes."""

import argparse
import os
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import act_plan as p
import local_groups
import sweep_extra as extra
import sweep_groups
import variants as v
from sweep_pose import dest


def pairs(scope="compact"):
    assert scope in ("compact", "compact-all")
    items = [(y, "compact" + m[-1]) for y, m in sweep_groups.pairs()]
    return (
        items
        if scope == "compact-all"
        else [k for k in items if k[0][:-1] == "uniform" and k[0][-1] == k[1][-1]]
    )


def plan(scope="compact"):
    assert scope in ("compact", "compact-all")
    return {
        **sweep_groups.plan(),
        "large_unit": 32,
        "step_driver": p.sha(Path(__file__)),
        "step_codec": p.sha(p.CODE / "step_codec.py"),
        "range_script": p.sha(p.CODE / "range_control.py"),
        "products": p.sha(p.ENGINE / "integer_ops.py"),
    }


def install(base, b, widen=True, promote=()):
    import act_ops
    import boundaries
    import step_codec as codec
    import torch

    assert widen and not promote
    net, pol = local_groups.install(base, b, plan()["grouping"])
    products = list(net.net.layers.values())
    for desc in net.net.scans.values():
        for left, right in desc[3]:
            products.extend([left, right])
    for layer in products:
        layer.op.codes = MethodType(codec.codes, layer.op)
    counts = torch.zeros(512, device="cuda", dtype=torch.int64)
    rows = counts.unbind(0)

    def compress(region, key, x, g, kind="input", wide=False):
        if wide:
            return act_ops.Quantization.compress(pol, region, key, x, g, kind, True)
        spec = (kind, region, key, g, b, 16)
        idx = pol.sites.setdefault(spec, len(pol.sites))
        return codec.encode(x, g, b, pol.tensors[idx], rows[idx])

    def reset():
        act_ops.Quantization.reset(pol)
        counts.zero_()

    def report():
        hits = counts.tolist()
        items = act_ops.Quantization.report(pol)
        for r in items:
            spec = tuple(
                r[k] for k in ("kind", "region", "site", "group", "bits", "step_bits")
            )
            n = hits[pol.sites[spec]]
            assert 0 <= n <= r["values"] // r["group"]
            r["extended_groups"] = n
        return items

    pol.compress = compress
    pol.report = report
    pol.reset = reset

    class Pose:
        counts = net.counts

        def __call__(self, x):
            with patch.object(boundaries, "restore", codec.restore):
                return net(x)

    return Pose(), pol


def check(rows, b, widen=True, promote=()):
    assert widen and not promote
    active = local_groups.validate(rows, b, plan()["grouping"])
    ref = p.read(dest(f"uniform{b}", f"grouped{b}"))["sites"]
    fields = ("kind", "region", "site", "bits", "group", "step_bits")
    assert [tuple(r[k] for k in fields) for r in rows] == [
        tuple(r[k] for k in fields) for r in ref
    ]
    return active


def main():
    import step_codec

    step_codec.test()
    policy = SimpleNamespace(
        __file__=v.__file__, install=install, check=check, PRE_NORM=v.PRE_NORM
    )
    with patch.multiple(extra, plan=plan, pairs=pairs, v=policy):
        extra.main()
    for y, m in pairs(os.environ["ACT_EXTRA"]):
        data = p.read(dest(y, m))
        before = p.read(dest(y, "grouped" + m[-1]))
        assert data["design"]["boxes"] == before["design"]["boxes"]
        n = sum(r["extended_groups"] for r in data["sites"])
        if not n:
            assert data["raw"] == before["raw"]
        print(y, m, n, "extended groups", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--follow", action="store_true")
        cli.add_argument(
            "--cross",
            action="store_true",
            help="Also evaluate all other YOLO widths and the reference crops.",
        )
        opt = cli.parse_args()
        p.jobs()
        scope = "compact-all" if opt.cross else "compact"
        os.environ["ACT_EXTRA"] = scope
        if opt.score:
            import pose_scores

            with patch.object(pose_scores, "pairs", pairs):
                pose_scores.main(scope, opt.follow, 4)
            raise SystemExit(0)
    scope = os.environ["ACT_EXTRA"]
    p.queue(__file__, "pose-" + scope, [dest(*key) for key in pairs(scope)], main)
