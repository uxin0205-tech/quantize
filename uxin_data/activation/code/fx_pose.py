"""Full COCO ablation. Keep the same code width at every product input.

Omit exactly the selected feature roundings. Any new product encoding due to
lost code reuse must have the same width, group and element count as before.
"""

import argparse
import gc
import os
import sys
from functools import cache
from time import monotonic
from unittest.mock import patch

import act_plan as p
import compact_steps
import local_groups
import numpy as np
import sweep_pose as sp
from sweep_det import evidence

BITS = (7, 6, 8, 5, 4)
CORE = ("ssin", "ssout", "ssio", "act", "both", "scanact", "otheract", "matrix")
CONTEXT = ("inner", "ssall", "pre", "resid", "onlyio", "onlyact", "onlyboth")


def base(b):
    return f"uniform{b}", f"compact{b}"


def pairs(scope):
    if scope == "fx":
        return [("uniform7", "fx_ref7")] + [
            (f"uniform{b}", f"fx_{tag}{b}") for b in BITS for tag in CORE
        ]
    if scope == "fxcontext":
        return [(f"uniform{b}", f"fx_{tag}{b}") for b in BITS for tag in CONTEXT]
    if scope == "fxdet":
        return [
            (f"fxdet{b}", f"fx_{t}{b}") for b in BITS for t in ("ref", "act", "both")
        ]
    raise ValueError(scope)


@cache
def baseline(b):
    return p.read(sp.dest(*base(b)))


def feature_map(b):
    features = {r["site"]: r for r in baseline(b)["sites"] if r["kind"] == "feature"}
    assert len(features) == 152
    return features


def groups(b):
    features = feature_map(b)
    all_keys = set(features)

    def suffix(*ends):
        return {k for k in all_keys if k.endswith(ends)}

    output = suffix(".op.out_proj")
    entry = {k.removesuffix(".op.out_proj") + ".norm" for k in output}
    scan = suffix(".op.act")
    act = suffix(
        "patch_embed.4",
        ".mlp.act",
        ".op.act",
        ".fn.fn.net.1",
        "reader.selector.1",
        "reader.direct.1",
        "local.relu",
    )
    pre = suffix(
        "patch_embed.2",
        ".mlp.fc1",
        ".op.conv2d",
        ".fn.fn.net.0",
        "reader.selector.0",
        "reader.direct.0",
        "model.student.local",
    )
    resid = suffix(".residual", ".skip")
    ss = {k for k, r in features.items() if r["region"] == "ss2d"} | entry
    io = entry | output
    assert len(entry) == len(output) == len(scan) == 4 and entry <= all_keys
    assert len(act) == len(pre) == 16 and not act & io and len(ss) == 51
    assert len(resid) == 19 and not (io | act) & resid
    return {
        "ref": set(),
        "ssin": entry,
        "ssout": output,
        "ssio": io,
        "act": act,
        "scanact": scan,
        "otheract": act - scan,
        "both": io | act,
        "matrix": all_keys,
        "inner": ss - io - act,
        "ssall": ss,
        "pre": pre,
        "resid": resid,
        "onlyio": all_keys - io,
        "onlyact": all_keys - act,
        "onlyboth": all_keys - (io | act),
    }


def design(y, m):
    b = int(m[-1])
    assert m.startswith("fx_") and y[-1] == m[-1]
    tag = m[3:-1]
    return dict(
        detector=y,
        pose=m,
        boxes=p.sha(sp.crop_dir(y) / "proof.json"),
        qms=p.QMS["m04"],
        batch=sp.BATCH,
        baseline=p.sha(sp.dest(*base(b))),
        bypass=sorted(groups(b)[tag]),
        **compact_steps.plan(),
        **evidence("uniform", __file__),
        predict=p.sha(p.CODE / "sweep_pose.py"),
    )


def install(net, b, skipped):
    import torch
    from boundaries import Feature

    features = feature_map(b)
    original = local_groups.install
    seen = set()

    def selected(*args):
        inner, stats = original(*args)
        store = inner.save

        def save(region, key, x, *, wide=False):
            if key not in skipped:
                return store(region, key, x, wide=wide)
            r = features[key]
            assert r["region"] == region and x.dtype == torch.int32, (key, x.dtype)
            seen.add(key)
            return Feature(x, None, r["group"], 32)

        inner.save = save
        # read() concatenates chosen pairs, so it needs to know if they have steps.
        inner.identity = "pairs" in skipped
        if inner.identity:
            # Only the pairs concatenation needs identity mode. Storage.save
            # must still quantize any feature retained in the inverse controls.
            def mixed(region, key, x, *, wide=False):
                inner.identity = False
                try:
                    return save(region, key, x, wide=wide)
                finally:
                    inner.identity = True

            inner.save = mixed
        return inner, stats

    with patch.object(local_groups, "install", selected):
        pose, stats = compact_steps.install(net, b)
    return pose, stats, seen


def check(report, b, skipped, n):
    def signature(rows, count):
        values = {}
        for r in rows:
            key = (r["kind"], r["site"].removesuffix(" [stored]"))
            assert key not in values and r["values"] % count == 0
            assert r["bits"] == b
            values[key] = (
                r["region"],
                r["group"],
                r["bits"],
                r["step_bits"],
                r["values"] // count,
            )
        return values

    ref = baseline(b)
    expected = signature(ref["sites"], ref["n"])
    for k in skipped:
        del expected[("feature", k)]
    actual = signature(report["sites"], n)
    assert len(actual) == 215 - len(skipped) and actual == expected, (
        actual.items() ^ expected.items()
    )
    assert sum(k[0] == "input" for k in actual) == 63
    assert not any("float" in s for s in report["types"])


def main():
    import torch
    from final06.system_pose import save

    last = None
    pixels = None
    with torch.inference_mode():
        for y, m in pairs(os.environ["FX_SCOPE"]):
            b = int(m[-1])
            to = sp.dest(y, m)
            sig = design(y, m)
            out = to.with_suffix(".npz")
            if to.exists():
                old = p.read(to)
                assert old["design"] == sig and old["raw"] == p.sha(out)
                continue
            if y != last:
                del pixels
                gc.collect()
                torch.cuda.empty_cache()
                _, proof = sp.geometry(y)
                rgb = np.load(sp.crop_dir(y) / "rgb.npy", mmap_mode="c")
                assert rgb.shape == (proof["n"], 3, 256, 192) and rgb.dtype == np.uint8
                pixels = torch.from_numpy(rgb).cuda()
                print(p.current(), y, len(pixels), "crops", flush=True)
                last = y
            start = monotonic()
            skipped = set(sig["bypass"])
            net, stats, seen = install(p.load("m04"), b, skipped)
            values, report = sp.predict(net, stats, pixels)
            assert seen == skipped
            check(report, b, skipped, len(pixels))
            if (y, m) == ("uniform7", "fx_ref7") or (y, m) == (
                "uniform8",
                "fx_matrix8",
            ):
                ref = sp.dest(y, "compact7" if b == 7 else "input8")
                assert p.read(ref)["raw"] == p.sha(ref.with_suffix(".npz"))
                with np.load(ref.with_suffix(".npz")) as z:
                    for k, a in values.items():
                        np.testing.assert_array_equal(a, z[k], err_msg=k)
            save(out, values)
            p.write(to, dict(design=sig, n=len(pixels), raw=p.sha(out), **report))
            print(
                p.current(),
                y,
                m,
                len(seen),
                "bypassed",
                round(monotonic() - start, 2),
                "s",
                flush=True,
            )
            del net, stats
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("scope", choices=("fx", "fxcontext", "fxdet"))
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--follow", action="store_true")
        args = cli.parse_args()
        p.jobs()
        os.environ["FX_SCOPE"] = args.scope
        if args.score:
            import pose_scores

            with patch.object(pose_scores, "pairs", pairs):
                pose_scores.main(args.scope, args.follow, 4)
            raise SystemExit(0)
    scope = os.environ["FX_SCOPE"]
    p.queue(__file__, "pose-" + scope, [sp.dest(*k) for k in pairs(scope)], main)
