"""Run the sensitivity screen with an audit of shared consumer widths.

The two final Transformer blocks share an MLP. While testing just one of
their two upstream norms, a single reused projection sees both A8 and A4/A5.
Validate its two entries separately before counting the projection once.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import act_plan as p
import screen_pose as experiment
import variants as v

SHARED = "model.model.base.head.tokenpose.transformer.layers.2.1.fn.fn.net.0 [stored]"
NORMS = {
    f"feature/model.model.base.head.tokenpose.transformer.layers.{n}.1.fn.norm"
    for n in (2, 3)
}
CHECK = v.check
RECEIPT = v.CAL / "shared.json"


def checked(records, b, widen, promote=()):
    split = [r for r in records if r["site"] == SHARED]
    should_split = b != 8 and len(NORMS.intersection(promote)) == 1
    assert len(split) == 1 + int(should_split)
    if should_split:
        assert {r["bits"] for r in split} == {8, b}
        assert all(
            r["kind"] == "input"
            and r["group"] == 16
            and r["step_bits"] == 16
            and r["clipped"] == r["to_zero"] == 0
            for r in split
        )
        assert split[0]["calls"] == split[1]["calls"]
        assert (
            split[0]["values"]
            == split[1]["values"]
            == 4352 * split[0]["calls"] * experiment.BATCH
        )
        # Group only the consumer reference. The two quantized producers and
        # all their actual widths, clipping and rounding statistics stay separate.
        one = {**split[0], "bits": "mixed"}
        for k in ("values", "nonzero", "calls"):
            one[k] = sum(r[k] for r in split)
        records = [r for r in records if r["site"] != SHARED] + [one]
    return CHECK(records, b, widen, promote)


def run():
    with patch.object(v, "check", checked):
        experiment.main()
    keys = [i for i, row in enumerate(v.inventory()) if v.sid(row) in NORMS]
    assert len(keys) == 2
    refs = [experiment.path(b, i) for b in experiment.RANK_BITS for i in keys]
    assert all(p.read(f)["site"] in NORMS for f in refs)
    p.write(
        RECEIPT,
        {
            "implementation": p.sha(Path(__file__)),
            "decision": p.sha(v.DECISION),
            "shared": SHARED,
            "producers": sorted(NORMS),
            "checks": {f.name: p.sha(f) for f in refs},
        },
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        p.jobs()
        p.write(experiment.DESIGN, experiment.design())
    cases = [
        experiment.path(b, i)
        for b in experiment.RANK_BITS
        for i in range(len(v.inventory()))
    ]
    p.queue(__file__, "sensitivity", cases + [v.DECISION, RECEIPT], run)
