"""Compare scale range and activation exceptions with identical YOLO results."""

import argparse
import gc
import os
import sys
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import act_plan as p
import numpy as np
import variants as v
from sweep_det import evidence
from sweep_pose import BATCH, crop_dir, dest, geometry, predict

MODES = ("scaled", "protected")


def plan(scope):
    assert scope in MODES
    design = p.read(v.CAL / "design.json")
    assert design["weights"] == p.QMS["m04"]
    assert design["variant"] == p.sha(Path(v.__file__))
    assert design["code"] == p.sha(p.CODE / "screen_pose.py")
    f = v.CAL / "scales.json" if scope == "scaled" else v.DECISION
    record = p.read(f)
    assert record["version"] == p.sha(v.CAL / "design.json")
    if scope == "scaled":
        return {"widen": True, "promote": [], "decision": p.sha(f)}
    assert record["scales"] == p.sha(v.CAL / "scales.json")
    assert record["ranked"] == p.sha(v.CAL / "ranking.json")
    assert record["sites"] and record["share"] <= design["max_share"]
    return {"widen": record["widen"], "promote": record["sites"], "decision": p.sha(f)}


def pairs(scope):
    cases = p.conditions("uniform") + ["input8"]
    levels = p.BITS if scope == "scaled" else p.BITS[1:]
    pairs = [(d, scope + str(b)) for d in cases for b in levels]
    return sorted(
        pairs,
        key=lambda k: (
            k[0] == "input8",
            k[0][-1] != k[1][-1],
            k[0] != "uniform8",
            -int(k[0][-1]),
            -int(k[1][-1]),
        ),
    )


def main():
    import torch
    from final06.system_pose import save

    scope = os.environ["ACT_EXTRA"]
    config = plan(scope)
    with torch.inference_mode():
        last = None
        pixels = None
        for y, m in pairs(scope):
            b = int(m[-1])
            to = dest(y, m)
            signature = dict(
                detector=y,
                pose=m,
                boxes=p.sha(crop_dir(y) / "proof.json"),
                qms=p.QMS["m04"],
                batch=BATCH,
                **config,
                **evidence("uniform", __file__),
                variant=p.sha(Path(v.__file__)),
                predict=p.sha(p.CODE / "sweep_pose.py"),
            )
            if to.exists():
                saved = p.read(to)
                assert saved["design"] == signature and saved["raw"] == p.sha(
                    to.with_suffix(".npz")
                )
                continue
            if y != last:
                del pixels
                gc.collect()
                torch.cuda.empty_cache()
                _, proof = geometry(y)
                rgb = np.load(crop_dir(y) / "rgb.npy", mmap_mode="c")
                assert rgb.shape == (proof["n"], 3, 256, 192) and rgb.dtype == np.uint8
                pixels = torch.from_numpy(rgb).cuda()
                last = y
            start = monotonic()
            net, stats = v.install(p.load("m04"), b, config["widen"], config["promote"])
            values, report = predict(net, stats, pixels)
            actual = v.check(report["sites"], b, config["widen"], config["promote"])
            if config["widen"]:
                assert not any(actual["feature/" + s]["clipped"] for s in v.PRE_NORM)
            file = to.with_suffix(".npz")
            save(file, values)
            p.write(
                to, dict(design=signature, n=len(pixels), raw=p.sha(file), **report)
            )
            print(
                p.current(),
                y,
                m,
                round(monotonic() - start, 2),
                "s",
                "scan saturations",
                sum(q[0] for q in report["scans"]),
                "clips",
                sum(r["clipped"] for r in actual.values()),
                flush=True,
            )
            del net, stats
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("scope", choices=MODES)
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--follow", action="store_true")
        a = cli.parse_args()
        p.jobs()
        plan(a.scope)
        if a.score:
            import pose_scores

            with patch.object(pose_scores, "pairs", pairs):
                pose_scores.main(a.scope, a.follow, 4)
            raise SystemExit(0)
        os.environ["ACT_EXTRA"] = a.scope
    scope = os.environ["ACT_EXTRA"]
    p.queue(__file__, "pose-" + scope, [dest(*k) for k in pairs(scope)], main)
