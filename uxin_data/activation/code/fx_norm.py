"""Separate the two outputs between the three final normalizations. No internal arithmetic changes."""

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import act_plan as p
import fx_focus as focus
import fx_pose as f
from local_groups import TP

ORDER = (
    TP + "pose_interaction.core.within_norm_2",
    TP + "pose_interaction.core.within_norm",
)
A7 = ("n1i", "n2i", "n1g4", "n2g4", "n1a8", "n2a8", "n12g8", "n12g2", "n12a8")
ORIGINAL = focus.design


def pairs(scope):
    assert scope in ("fxnorm", "fxfocus")
    return [("uniform7", f"fx_{t}7") for t in A7] + [
        (f"uniform{b}", f"fx_{t}{b}") for b in (6, 8, 5, 4) for t in ("n12i", "n12g4")
    ]


def choose(b, tag):
    assert tag in (A7 if b == 7 else ("n12i", "n12g4"))
    use = set(ORDER) if tag.startswith("n12") else {ORDER[int(tag[1]) - 1]}
    if tag.endswith("i"):
        return use, {}
    if tag.endswith("a8"):
        return set(), {k: (8, 16) for k in use}
    return set(), {k: (b, int(tag[-1])) for k in use}


def design(y, m):
    with patch.object(focus, "choose", choose):
        return {**ORIGINAL(y, m), "norm_code": p.sha(Path(__file__))}


def check(*args):
    with patch.object(focus, "choose", choose):
        focus.check(*args)


def run():
    with patch.multiple(focus, design=design, choose=choose, pairs=pairs):
        focus.run()


if __name__ == "__main__":
    scope = "fxnorm"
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
