"""YOLO × MambaPose activation sweep. Only change the final within_norm layout.

Use the same integer predictor and COCO scorer for the grids and the hardware
controls. The optional controls relax the 18 earlier Transformer exceptions.
"""

import argparse
import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import act_plan as p
import compact_steps
import local_groups as groups
import sweep_extra as extra
import sweep_groups
import variants
from sweep_det import evidence
from sweep_pose import BATCH, crop_dir, dest

SITE = groups.TP + "pose_interaction.core.within_norm"
STAGES = {"widths": ("w4x", "w4s"), "widthhw": ("w8s", "w2s", "w4n", "w4b")}
Y_ORDER = (7, 8, 6, 5, 4)


def split(name):
    tag, b = name[:-1], int(name[-1])
    assert tag in STAGES["widths"] + STAGES["widthhw"] and b in p.BITS
    return tag, b


def pairs(scope):
    if scope in STAGES:
        return [key for tag in STAGES[scope] for key in pairs(tag)]
    ys = Y_ORDER if scope in STAGES["widths"] else (7,)
    assert scope in STAGES["widths"] + STAGES["widthhw"]
    return [(f"uniform{y}", f"{scope}{m}") for y in ys for m in Y_ORDER]


def plan(tag):
    split(tag + "7")
    steps = "extended" if tag.endswith("x") else "literal"
    setup = compact_steps.plan() if steps == "extended" else sweep_groups.plan()
    assert setup["profile"] == "residual2w"
    config = dict(setup["grouping"])
    assert config["group"] == 2 and config["extra"] == config["small"] == list(
        groups.stream(4)
    )
    if tag in ("w4n", "w4b"):
        config["extra"] = []
    if tag == "w4b":
        config.update(group=16, small=[])
    return {
        **setup,
        "base_grouping": setup["grouping"],
        "grouping": config,
        "site": SITE,
        "site_group": int(tag[1]),
        "mode": tag,
        "steps": steps,
        "width_driver": p.sha(Path(__file__)),
    }


def signature(y, m):
    tag, _ = split(m)
    assert (y, m) in pairs(tag)
    return dict(
        detector=y,
        pose=m,
        boxes=p.sha(crop_dir(y) / "proof.json"),
        qms=p.QMS["m04"],
        batch=BATCH,
        **plan(tag),
        **evidence("uniform", extra.__file__),
        variant=p.sha(Path(variants.__file__)),
        predict=p.sha(p.CODE / "sweep_pose.py"),
    )


def install(tag, base, b, widen=True, promote=()):
    from boundaries import Feature

    assert widen and not promote
    cfg = plan(tag)
    build = groups.install

    def factory(net, bits, grouping):
        assert bits == b and grouping == cfg["grouping"]
        pose, stats = build(net, bits, grouping)
        original = pose.save

        def save(region, key, x, *, wide=False):
            if key != SITE:
                return original(region, key, x, wide=wide)
            assert not wide and region == "transformer" and x.shape[-1] == 256
            g = cfg["site_group"]
            q, s = stats.compress(region, key, x, g, "feature")
            return Feature(q, s, g, b)

        pose.save = save
        return pose, stats

    if cfg["steps"] == "extended":
        with patch.object(groups, "install", factory):
            return compact_steps.install(base, b)
    return factory(base, b, cfg["grouping"])


def check(tag, rows, b, widen=True, promote=()):
    cfg = plan(tag)
    assert widen and not promote
    (site,) = [s for s in rows if s["site"] == SITE and s["kind"] == "feature"]
    assert (site["bits"], site["group"], site["step_bits"]) == (
        b,
        cfg["site_group"],
        16,
    )
    assert all(("extended_groups" in r) == (cfg["steps"] == "extended") for r in rows)
    restored = [dict(r, group=16) if r is site else r for r in rows]
    groups.validate(restored, b, cfg["grouping"])
    return {variants.sid(r): r for r in variants.unique_sites(rows)}


def verify(y, m):
    tag, b = split(m)
    dst = dest(y, m)
    data = p.read(dst)
    assert data["design"] == signature(y, m)
    assert data["raw"] == p.sha(dst.with_suffix(".npz"))
    assert data["n"] == p.read(crop_dir(y) / "proof.json")["n"]
    check(tag, data["sites"], b)
    (site,) = [s for s in data["sites"] if s["site"] == SITE and s["kind"] == "feature"]
    assert site["values"] == data["n"] * 17 * 256
    if tag in STAGES["widths"]:
        reference = p.read(dest(y, ("compact" if tag == "w4x" else "grouped") + str(b)))
        for r, t in zip(data["sites"], reference["sites"], strict=True):
            for field in (
                "region",
                "site",
                "kind",
                "bits",
                "group",
                "step_bits",
                "calls",
                "values",
            ):
                if field == "group" and r is site:
                    assert t[field] == 16
                else:
                    assert r[field] == t[field], (y, m, field, r, t)
    if (y, m) == ("uniform7", "w4x7"):
        pilot = dest(y, "fx_n2g47")
        if pilot.exists():
            old = p.read(pilot)
            assert old["raw"] == p.sha(pilot.with_suffix(".npz")) == data["raw"]
            assert old["sites"] == data["sites"]
    return data


def main():
    for tag in STAGES[os.environ["WIDTH_STAGE"]]:
        variant = SimpleNamespace(
            __file__=variants.__file__,
            install=partial(install, tag),
            check=partial(check, tag),
            PRE_NORM=variants.PRE_NORM,
        )
        with (
            patch.multiple(extra, plan=plan, v=variant, pairs=pairs),
            patch.dict(os.environ, ACT_EXTRA=tag),
        ):
            extra.main()
        for key in pairs(tag):
            verify(*key)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("stage", choices=tuple(STAGES))
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--follow", action="store_true")
        opt = cli.parse_args()
        p.jobs()
        os.environ["WIDTH_STAGE"] = opt.stage
        if opt.score:
            import pose_scores

            with patch.object(pose_scores, "pairs", pairs):
                pose_scores.main(opt.stage, opt.follow, 4)
            raise SystemExit(0)
    stage = os.environ["WIDTH_STAGE"]
    p.queue(__file__, "pose-" + stage, [dest(*k) for k in pairs(stage)], main)
