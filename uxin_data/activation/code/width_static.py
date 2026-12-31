"""Transfer the simplified layout to every detector width and test the last wide steps."""

import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import act_plan as p
import sweep_extra as extra
import variants as v
import width_sweep as w
from sweep_pose import dest

STAGE = "widthstatic"
DROP = ("sback", "sscan", "splain")
TAGS = (*DROP, "stwo", "slite")


def pairs(tag):
    if tag == STAGE:
        return [k for t in TAGS for k in pairs(t)]
    assert tag in TAGS
    if tag != "slite":
        return [("uniform7", tag + "7")]
    return [(f"uniform{y}", f"slite{m}") for y in p.BITS if y != 7 for m in w.Y_ORDER]


def controls(tag):
    prior = p.read(dest("uniform7", "w4n7"))
    special = {r["site"] for r in prior["sites"] if r["step_bits"] == 32}
    down = set(v.PRE_NORM)
    scan = special - down
    assert len(special) == 10 and len(down) == 3 and len(scan) == 7
    return {
        "sback": down,
        "sscan": scan,
        "splain": special,
        "stwo": set(),
        "slite": set(),
    }[tag]


def plan(tag):
    return {
        **w.plan("w4n"),
        "mode": tag,
        "site_group": 2 if tag == "stwo" else 4,
        "narrowed": sorted(controls(tag)),
        "static_code": p.sha(Path(__file__)),
    }


def install(tag, base, b, widen=True, promote=()):
    net, policy = w.install("w4n", base, b, widen, promote)
    disable = controls(tag)
    original = policy.compress

    def encode(region, key, x, g, kind="input", wide=False):
        return original(region, key, x, g, kind, wide and key not in disable)

    if tag == "stwo":
        from boundaries import Feature

        store = net.save

        def save(region, key, x, *, wide=False):
            if key != w.SITE:
                return store(region, key, x, wide=wide)
            assert not wide
            q, step = original(region, key, x, 2, "feature")
            return Feature(q, step, 2, b)

        net.save = save
    else:
        policy.compress = encode
    return net, policy


def check(tag, rows, b, widen=True, promote=()):
    assert widen and not promote
    ref = p.read(dest("uniform7", "w4n" + str(b)))
    exceptions = controls(tag)
    assert len(rows) == 215
    for r, t in zip(rows, ref["sites"], strict=True):
        assert all(r[f] == t[f] for f in ("region", "kind", "bits", "site"))
        assert r["group"] == (
            2 if tag == "stwo" and r["site"] == w.SITE else t["group"]
        )
        assert r["step_bits"] == (16 if r["site"] in exceptions else t["step_bits"])
    return {v.sid(r): r for r in v.unique_sites(rows)}


def verify(y, m):
    tag, b = m[:-1], int(m[-1])
    assert (y, m) in pairs(tag)
    data = p.read(dest(y, m))
    ref = p.read(dest(y, "w4s" + str(b)))
    sig = ref["design"]
    for field in (
        "detector",
        "boxes",
        "batch",
        "qms",
        "probe",
        "source",
        "code",
        "variant",
        "predict",
    ):
        assert sig[field] == data["design"][field]
    assert data["design"] == {**sig, **plan(tag), "pose": m}
    assert data["n"] == ref["n"] and data["raw"] == p.sha(
        dest(y, m).with_suffix(".npz")
    )
    check(tag, data["sites"], b)
    for r, t in zip(data["sites"], ref["sites"], strict=True):
        assert r["values"] == t["values"] and r["calls"] == t["calls"]
    return data


def main():
    for tag in TAGS:
        variant = SimpleNamespace(
            __file__=v.__file__,
            install=partial(install, tag),
            check=partial(check, tag),
            # Only the rows still using a widened step must be clip-free.
            PRE_NORM=tuple(k for k in v.PRE_NORM if k not in controls(tag)),
        )
        with (
            patch.multiple(extra, plan=plan, v=variant, pairs=pairs),
            patch.dict(os.environ, ACT_EXTRA=tag),
        ):
            extra.main()
        for k in pairs(tag):
            verify(*k)


if __name__ == "__main__":
    p.jobs()
    if "--score" in sys.argv:
        import pose_scores

        with patch.object(pose_scores, "pairs", pairs):
            pose_scores.main(STAGE, "--follow" in sys.argv, 4)
    else:
        assert sys.argv[1:] in ([], ["worker"])
        p.queue(__file__, "pose-" + STAGE, [dest(*k) for k in pairs(STAGE)], main)
