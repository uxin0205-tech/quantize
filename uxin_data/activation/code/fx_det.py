"""Isolate YOLO post-SiLU precision without mixing it into fixed-crop pose runs.

Keep a parallel exact value only for branches that read the post-SiLU
feature outside a product. Every Conv still consumes the original B-bit
input encoding. Split/resize propagate both views. Concatenations in this
S16 graph feed a Conv directly and need only the encoded view.
"""

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import act_plan as p
import baseball_eval as sport
import sweep_det as det

NAMES = tuple(f"fxdet{b}" for b in (7, 6, 8, 5, 4))
original_evidence = det.evidence


def evidence(scope, code):
    assert scope == "fxdet"
    return {**original_evidence("uniform", code), "intervention": p.sha(Path(__file__))}


def install(base, tag, name, load):
    import torch
    from boundaries import Feature

    assert name in NAMES and tag == "s16"
    net, stats = load(base, tag, "uniform" + name[-1])
    silu = net.silu
    store = net.store
    report = stats.report
    activated = set()
    exact = set()
    last = None

    class Post(Feature):
        def __init__(self, encoded, x, site):
            super().__init__(encoded.codes, encoded.step, encoded.g, encoded.bits)
            self.x = x
            self.site = site

        def restore(self):
            exact.add(self.site)
            return self.x

        def map(self, fn):
            return Post(super().map(fn), fn(self.x), self.site)

    def activate(x):
        nonlocal last
        assert last is None
        last = silu(x)
        return last

    def boundary(k, x):
        nonlocal last
        res = store(k, x)
        if last is None:
            return res
        assert x is last and x.dtype == torch.int32 and res.g == 8
        last = None
        activated.add(k)
        return Post(res, x, k)

    def audit():
        assert last is None and exact and exact <= activated
        rows = report()
        for row in rows:
            if row["kind"] == "feature":
                row["silu"] = row["site"] in activated
                row["int32_branch"] = row["site"] in exact
        assert {r["site"] for r in rows if r.get("silu")} == activated
        return rows

    net.silu = activate
    net.store = boundary
    stats.report = audit
    return net, stats


def worker():
    from functools import partial

    import act_ops

    with (
        patch.object(act_ops, "install", partial(install, load=act_ops.install)),
        patch.object(det, "evidence", evidence),
        patch.object(sport, "evidence", evidence),
    ):
        det.main()
        sport.main()


def score(names):
    import detect_scores as d

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    gt, samples = d.coco.prepare()
    with patch.object(d, "evidence", evidence):
        for name in names:
            assert p.read(det.target(name))["design"]["intervention"] == p.sha(
                Path(__file__)
            )
            d.score_net(name, gt, samples)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--bits", type=int, nargs="+", choices=p.BITS, default=p.BITS)
        args = cli.parse_args()
        p.jobs()
        names = [n for n in NAMES if int(n[-1]) in args.bits]
        if args.score:
            score(names)
            raise SystemExit(0)
        os.environ["ACT_CASES"] = " ".join(names)
    targets = [
        target(y)
        for target in (det.target, sport.target)
        for y in os.environ["ACT_CASES"].split()
    ]
    p.queue(__file__, "det-fx", targets, worker)
