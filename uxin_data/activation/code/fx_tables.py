"""Produce separate CSV results for identical crops, inverse tests and end-to-end tests."""

from unittest.mock import patch

import act_plan as p
import act_records as a
import fx_pose as f
import fx_records as data
import numpy as np
from fx_records import OUT, case, contrast, diff, proof, results, row


def fixed():
    for b in p.BITS:
        for tag in ("base", *f.CORE, *f.CONTEXT):
            yield row(b, tag)


def intervals():
    for b in p.BITS:
        tests = [
            ("SS2D I/O", "ssio", "base"),
            ("Activation output", "act", "base"),
            ("Both", "both", "base"),
            ("Matrix only", "matrix", "base"),
            ("SS2D I/O with exact activations", "both", "act"),
            ("Activation with exact SS2D I/O", "both", "ssio"),
            ("Remaining gap", "matrix", "both"),
            ("Quantize SS2D I/O only", "onlyio", "matrix"),
            ("Quantize activation only", "onlyact", "matrix"),
            ("Quantize both only", "onlyboth", "matrix"),
            ("Quantize remaining sites only", "both", "matrix"),
        ]
        for title, t, r in tests:
            yield dict(
                bits=b,
                comparison=title,
                treatment=t,
                reference=r,
                **diff(case(b, t), case(b, r)),
            )
        for title, z, x, y, w in [
            ("Interaction when restoring", "both", "ssio", "act", "base"),
            ("Interaction when quantizing", "onlyboth", "onlyio", "onlyact", "matrix"),
        ]:
            yield dict(
                bits=b,
                comparison=title,
                treatment=z + " + " + w,
                reference=x + " + " + y,
                **contrast(
                    {case(b, z): 1, case(b, x): -1, case(b, y): -1, case(b, w): 1}
                ),
            )


def identity():
    # Equality is measured from all saved integer outputs, even if scores tie.
    for b in p.BITS:
        checks = [
            ("ssin", "base"),
            ("ssio", "ssout"),
            ("act", "scanact"),
            ("otheract", "base"),
        ]
        if b == 7:
            checks.insert(0, ("ref", "base"))
        if b == 8:
            checks.append(("matrix", "input8"))
        for x, y in checks:
            k = case(b, x)
            ref = case(b, y) if y != "input8" else ("uniform8", "input8")
            vals = data.change(k, ref)
            match = vals["changed_people"] == 0
            if match:
                assert results(k)[0] == results(ref)[0]
                np.testing.assert_array_equal(results(k)[1], results(ref)[1])
            yield dict(bits=b, variant=x, reference=y, identical=match, **vals)


def sites():
    b = 7
    feature = f.feature_map(b)
    g = f.groups(b)
    for key, r in feature.items():
        yield dict(
            site=key,
            region=r["region"],
            group=r["group"],
            step_bits=r["step_bits"],
            values_per_person=r["values"] // f.baseline(b)["n"],
            **{tag: int(key in g[tag]) for tag in (*f.CORE, *f.CONTEXT)},
        )


def audit(pairs):
    for k in pairs:
        y, m = k
        result = results(k)[0]
        raw = proof(k)
        pred = p.read(a.record(*k))
        yield {
            "detector": y,
            "pose": m,
            "images": result["images"],
            "people": raw["n"],
            "qms": raw["design"]["qms"],
            "boxes": raw["design"]["boxes"],
            "descriptor": p.sha(a.dest(*k)),
            "predictions": raw["raw"],
            "score": p.sha(a.record(*k)),
            "matches": pred["matches"],
            "draws": pred["draws"],
        }


def details(cases):
    joints, subsets, oks = [], [], []
    with patch.object(a, "points", lambda k: results(k)[0]):
        for k in cases:
            jo, sp, grid = a.joint_info(k)
            joints.extend(jo)
            subsets.extend(sp)
            oks.extend(grid)
    p.table(OUT / "joints.csv", joints)
    p.table(OUT / "sports_frames.csv", subsets)
    p.table(OUT / "oks.csv", oks)


def branch_results():
    import fx_lite as lite

    pairs = lite.pairs("fxlite")
    assert len(pairs) == len(set(pairs)) == 30
    assert all(data.change(k, case(8))["changed_people"] == 0 for k in pairs[:3])

    for k in pairs:
        y, m = k
        b = int(m[-1])
        tag = m[3:-1]
        bits, sites = lite.settings(m)
        target = {
            "highout": "ssout",
            "highmerge": "scanout",
            "highinternal": "scanio",
            "highpost": "afteradd",
            "highscan": "act",
            "highpair": "both",
            "pluspair": "both",
        }[tag]
        raw = proof(k)
        rows = [r["branch"] for r in raw["sites"] if "branch" in r]
        assert {r["site"] for r in rows} == set(sites)
        assert {r["bits"] for r in rows} == {bits} and {r["group"] for r in rows} == {
            16
        }
        scan = (
            sum(r["values"] for r in rows if r["site"].endswith(".op.act")) // raw["n"]
        )
        out = (
            sum(
                r["values"]
                for r in rows
                if r["site"].endswith(
                    (".op.out_proj", ".op.scan", ".op.phase_mixer", ".residual")
                )
            )
            // raw["n"]
        )
        assert (scan + out) * raw["n"] == sum(r["values"] for r in rows)
        frame = row(b, tag)
        # The scan path may store a second view while the product keeps
        # its own B-bit code. The SiLU step occupies 16 bits per 16 channels.
        estimate = (scan * (bits + 1) + out * (bits - b)) / 8 if bits > b else 0.0
        yield dict(
            bits=b,
            change=tag,
            branch_bits=bits,
            detector=y,
            pose=m,
            sites=len(sites),
            values_per_crop=scan + out,
            **{
                f: frame[f]
                for f in (
                    "images",
                    "boxes",
                    "AP",
                    "AP50",
                    "AP75",
                    "delta",
                    "low_95",
                    "high_95",
                    "arms",
                    "wrists",
                    "median_shift_px",
                )
            },
            int32_reference=target,
            **{"vs_int32_" + key: v for key, v in diff(k, case(b, target)).items()},
            single_copy_extra_bytes=(scan + out) * (bits - b) / 8,
            parallel_extra_bytes=estimate,
            branch_clipped=sum(r["clipped"] for r in rows),
            state_saturations=frame["state_saturations"],
        )


def focus_results(norm=False):
    import fx_focus as focus
    import fx_norm

    cases = (
        fx_norm.pairs("fxnorm") + [case(7, "tnorm"), case(7, "tnorm4")]
        if norm
        else focus.pairs("fxfocus")
    )
    for k in cases:
        y, m = k
        b = int(m[-1])
        tag = m[3:-1]
        off, profile = (fx_norm if tag.startswith("n") else focus).choose(b, tag)
        rec = row(b, tag)
        extra = rec["extra_feature_bytes"]
        features = f.feature_map(b)
        n = f.baseline(b)["n"]
        for key, (bits, g) in profile.items():
            src = features[key]
            diff_bits = bits - b + src["step_bits"] * (1 / g - 1 / src["group"])
            extra += diff_bits * src["values"] / n / 8
        ref = (y, "compact8")
        if tag == "tunion":
            ref4 = case(b, "region04")
            assert data.change(k, ref4)["changed_people"] == 0
        yield {
            "bits": b,
            "change": tag,
            "detector": y,
            "pose": m,
            "sites": len(off) + len(profile),
            **{
                key: rec[key]
                for key in (
                    "images",
                    "boxes",
                    "AP",
                    "AP50",
                    "AP75",
                    "delta",
                    "low_95",
                    "high_95",
                    "arms",
                    "wrists",
                    "clipped",
                    "state_saturations",
                )
            },
            "extra_feature_bytes": extra,
            "extra_feature_pct": 100 * extra / rec["base_feature_bytes"],
            "pose_A8": results(ref)[0]["AP"],
            **{"vs_pose8_" + t: x for t, x in diff(k, ref).items()},
        }


def norm_stats():
    import fx_norm

    cases = (
        [case(b) for b in p.BITS]
        + [("uniform7", "compact8"), case(7, "tnorm"), case(7, "tnorm4")]
        + fx_norm.pairs("fxnorm")
    )
    for k in cases:
        raw = proof(k)
        row = results(k)[0]
        by_site = {s["site"]: s for s in raw["sites"] if s["kind"] == "feature"}
        with np.load(a.folder(*k) / "s16-m04-matches.npz") as z:
            score = a.envelope(z["tp"], z["fp"], int(z["gt"].sum())).mean(axis=1)
        assert abs(score.mean() - row["AP"]) < 1e-7
        for i, key in enumerate(fx_norm.ORDER, 1):
            s = by_site.get(key)
            wide = s is None
            assert wide == (key in raw["design"].get("bypass", []))
            yield {
                "detector": k[0],
                "pose": k[1],
                "order": i,
                "site": key,
                "bits": 32 if wide else s["bits"],
                "group": 0 if wide else s["group"],
                "step_bits": 0 if wide else s["step_bits"],
                "nonzero": None if wide else s["nonzero"],
                "to_zero": None if wide else s["to_zero"],
                "to_zero_pct": None if wide else 100 * s["to_zero"] / s["nonzero"],
                "AP": row["AP"],
                "AP95": float(score[-1]),
                "arms": row["arms"],
                "wrists": row["wrists"],
            }


def path_to_a7():
    phases = [
        ("Original A8", ("input8", "input8")),
        ("YOLO uniform A7", ("uniform7", "input8")),
        ("MambaPose products A7", case(7, "matrix")),
        ("Add SS2D I/O and activation outputs", case(7, "onlyboth")),
        ("Add remaining 128 features", case(7)),
    ]
    start = previous = phases[0][1]
    for i, (phase, k) in enumerate(phases):
        r = results(k)[0]
        yield {
            "order": i,
            "step": phase,
            "detector": k[0],
            "pose": k[1],
            **{v: r[v] for v in ("images", "boxes", "AP", "AP50", "AP75")},
            **diff(k, previous),
            "from_original": diff(k, start)["delta"],
            "score_sha256": p.sha(a.record(*k)),
        }
        previous = k


def publish_pose():
    cases = [case(b) for b in p.BITS] + f.pairs("fx") + f.pairs("fxcontext")
    assert len(cases) == len(set(cases)) == 81
    table = list(fixed())
    assert len(table) == 80 and all(r["images"] == 5000 for r in table)
    checks = list(identity())
    p.table(OUT / "pose.csv", table)
    p.table(OUT / "path_to_a7.csv", path_to_a7())
    p.table(OUT / "contrasts.csv", intervals())
    p.table(OUT / "equivalence.csv", checks)
    p.table(OUT / "sites.csv", sites())
    p.table(OUT / "pose_audit.csv", audit(cases))
    details(cases)
    print(
        len(cases),
        "paired pose records,",
        sum(v["identical"] for v in checks),
        "exact matches out of",
        len(checks),
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--focus"]:
        import fx_focus

        p.table(OUT / "transformer.csv", focus_results())
        p.table(OUT / "transformer_audit.csv", audit(fx_focus.pairs("fxfocus")))
    elif sys.argv[1:] == ["--norm"]:
        import fx_norm

        p.table(OUT / "normalization.csv", focus_results(norm=True))
        p.table(OUT / "normalization_stats.csv", norm_stats())
        p.table(OUT / "normalization_audit.csv", audit(fx_norm.pairs("fxnorm")))
    elif sys.argv[1:] == ["--branches"]:
        import fx_lite

        p.table(OUT / "branches.csv", branch_results())
        p.table(OUT / "branch_audit.csv", audit(fx_lite.pairs("fxlite")))
    else:
        assert not sys.argv[1:]
        publish_pose()
