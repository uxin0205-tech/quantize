"""Replay exactly the selected grouping through the common full-sweep runner."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import act_plan as p
import local_groups as g
import sweep_extra as extra
import variants as v
from screen_groups import DESIGN, path
from sweep_pose import dest

TEMPLATE = extra.pairs("scaled")
SCOPE = "grouped"


def pairs(scope=SCOPE):
    assert scope == SCOPE
    return [(y, SCOPE + m[-1]) for y, m in TEMPLATE]


def plan(scope=SCOPE):
    assert scope == SCOPE
    selected = p.read(g.CHOICE)
    assert p.sha(DESIGN) == selected["design"]
    setup = p.read(DESIGN)
    assert setup["implementation"] == p.sha(Path(g.__file__))
    assert setup["code"] == p.sha(p.CODE / "screen_groups.py")
    assert setup["weights"] == p.QMS["m04"]
    assert setup["candidates"] == g.specifications()
    assert all(p.sha(path(k)) == h for k, h in selected["sources"].items())
    name = selected["selected"]
    assert name != "scaled", "Use the existing scaled scores"
    config = g.specifications()[name]
    assert config == selected["config"] and g.costs(config) == selected["cost"]
    return {
        "widen": True,
        "promote": [],
        "decision": p.sha(g.CHOICE),
        "profile": name,
        "grouping": config,
        "grouping_code": p.sha(Path(__file__)),
        "policy_code": setup["implementation"],
    }


def main():
    config = plan()["grouping"]

    def install(net, b, widen, promote):
        assert widen and not promote
        return g.install(net, b, config)

    def check(rows, b, widen, promote):
        assert widen and not promote
        return g.validate(rows, b, config)

    # Keep the prediction, storage, source checks and batch-size assertions
    # identical to the scale and A8 controls. Only the activation policy differs.
    policy = SimpleNamespace(
        __file__=v.__file__, install=install, check=check, PRE_NORM=v.PRE_NORM
    )
    with patch.multiple(extra, plan=plan, pairs=pairs, v=policy):
        extra.main()


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--follow", action="store_true")
        a = cli.parse_args()
        p.jobs()
        plan()
        if a.score:
            import pose_scores

            with patch.object(pose_scores, "pairs", pairs):
                pose_scores.main(SCOPE, a.follow, 4)
            raise SystemExit(0)
        os.environ["ACT_EXTRA"] = SCOPE
    p.queue(__file__, "pose-" + SCOPE, [dest(*k) for k in pairs()], main)
