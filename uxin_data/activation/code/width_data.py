"""Read validated grid outputs, de-duplicate reused activation codes, compute paired deltas."""

from functools import cache
from unittest.mock import patch

import act_plan as p
import act_records as a
import numpy as np
import width_static as static
import width_sweep as w
from sweep_pose import geometry
from variants import unique_sites

OUT = p.OUT / "widths"
BITS = p.BITS
GRIDS = ("w4x", "w4s", "compact", "grouped")
STANDARD = ("person_AP", "bbat_ball_AP", "bbat_bat_AP")
DETECT = (*STANDARD, "ball_AP", "bat_AP", "mlb_ball_AP")
BASE_POSE = a.pose


def key(y, m, profile="w4x"):
    assert y in BITS and m in BITS
    if profile == "slite" and y == 7:
        profile = "w4n"
    return f"uniform{y}", f"{profile}{m}"


def expand(k):
    return {
        "detector": k[0],
        "pose": k[1],
        "yolo_bits": int(k[0][-1]),
        "pose_bits": int(k[1][-1]),
    }


def matrix(profile="w4x"):
    return [key(y, m, profile) for y in BITS for m in BITS]


@cache
def proof(k):
    if k[1][:-1] in static.TAGS:
        return static.verify(*k)
    return w.verify(*k) if k[1].startswith("w") else p.read(a.dest(*k))


@cache
def detector(y):
    d = a.detector(y)
    meta = p.read(a.target(y))
    assert d["person_boxes"] == geometry(y, check_rgb=False)[1]["n"]
    assert meta["shapes"] == 28 and not any("float" in v for v in meta["types"])
    if y.startswith("uniform"):
        sites = unique_sites(meta["sites"])
        assert len(sites) == 165 and all(
            r["group"] == 8 and r["step_bits"] == 16 and r["bits"] == int(y[-1])
            for r in sites
        )
    return d


@cache
def read(k):
    if not k[1].startswith("w") and k[1][:-1] not in static.TAGS:
        return BASE_POSE(*k)
    raw = proof(k)
    info = p.read(a.record(*k))
    assert (info["detector"], info["pose"]) == k and info["pairs"] == p.sha(a.dest(*k))
    y, m = k
    r = info["result"]
    assert r["images"] == 5000 and r["box_threshold"] == 0.25
    assert raw["n"] == r["boxes"] == detector(y)["person_boxes"]
    assert sum(v[1] for v in raw["scans"]) == 847872 * raw["n"]
    assert raw["ops"] > 0 and not any("float" in v for v in raw["types"])
    path = a.folder(*k)
    assert r == p.read(path / "s16-m04-scores.json")["result"]
    for f, suffix in (
        ("outputs", "outputs.npz"),
        ("images", "s16-m04-images.csv"),
        ("joints", "s16-m04-joints.csv"),
        ("matches", "s16-m04-matches.npz"),
        ("scores", "s16-m04-scores.json"),
    ):
        assert info[f] == p.sha(path / suffix)
    seed = path.parent.parent / "auxiliary" / info["sample"]
    assert seed.name == f"{m}-{info['matches']}-1213-10000.npy" and info[
        "draws"
    ] == p.sha(seed)
    samples = np.load(seed)
    assert samples.shape == (10000,) and np.isfinite(samples).all()
    return r, samples


def points(k):
    return read(k)[0]


@cache
def details(k):
    with patch.object(a, "points", points):
        return a.joint_info(k)


def diff(k, ref, prefix=""):
    r, u = read(k)
    q, v = read(ref)
    lo, hi = np.percentile(u - v, [2.5, 97.5])
    return {
        prefix + "delta": r["AP"] - q["AP"],
        prefix + "low_95": float(lo),
        prefix + "high_95": float(hi),
    }


def coverage(items, n):
    rows = unique_sites(items)
    rec = a.totals(items)
    q = sum(r["values"] * r["bits"] for r in rows)
    s = sum(r["values"] // r["group"] * r["step_bits"] for r in rows)
    # A simple byte-aligned alternative: pad each code group to whole bytes.
    g = sum(
        (r["bits"] * r["group"] + 7) // 8 * (r["values"] // r["group"]) for r in rows
    )
    assert abs((q + s) / rec["values"] - rec["ideal_bpv"]) < 1e-12
    return dict(
        **rec,
        units=n,
        codes_per_unit=rec["values"] / n,
        code_bytes=q / (8 * n),
        step_bytes=s / (8 * n),
        ideal_bytes=(q + s) / (8 * n),
        int8_bytes=(8 * rec["values"] + s) / (8 * n),
        aligned_bytes=(8 * g + s) / (8 * n),
        wide_sites=sum(r["step_bits"] == 32 for r in rows),
        extended_groups=sum(r.get("extended_groups", 0) for r in rows),
    )


@cache
def cost(k):
    if isinstance(k, str):
        raw = p.read(a.target(k))
        assert detector(k)["images"] == 5000
        return coverage(raw["sites"], 5000)
    raw = proof(k)
    assert raw["n"] == points(k)["boxes"]
    return coverage(raw["sites"], raw["n"])


def rows(k, profile):
    hdr = expand(k)
    y, m = hdr["yolo_bits"], hdr["pose_bits"]
    r = points(k)
    rec = proof(k)
    (site,) = [
        s for s in rec["sites"] if s["kind"] == "feature" and s["site"] == w.SITE
    ]
    at8 = key(8, 8, profile)
    control = key(y, m, "compact" if profile in ("w4x", "compact") else "grouped")
    return dict(
        **hdr,
        profile=profile,
        group=site["group"],
        steps="extended" if profile in ("w4x", "compact") else "literal",
        **{
            f: r[f]
            for f in (
                "images",
                "boxes",
                "after_nms",
                "AP",
                "AP50",
                "AP75",
                "AP_M",
                "AP_L",
                "AR",
                "arms",
                "wrists",
                "elbows",
            )
        },
        PCK_all=r["all"],
        **diff(k, at8),
        **diff(k, control, "vs_G16_"),
        **diff(k, key(y, 8, profile), "mamba_"),
        **diff(k, key(8, m, profile), "yolo_"),
        **diff(k, key(y, m, "w4x"), "vs_extended_G4_"),
        scan_clips=sum(v[0] for v in rec["scans"]),
        norm_zero_pct=100 * site["to_zero"] / site["nonzero"],
        **cost(k),
    )


def paired(k, ref, label):
    cur, prior = points(k), points(ref)
    return dict(
        comparison=label,
        **expand(k),
        ref_detector=ref[0],
        ref_pose=ref[1],
        AP=cur["AP"],
        reference_AP=prior["AP"],
        **diff(k, ref),
        **{"delta_" + f: cur[f] - prior[f] for f in ("AP50", "AP75", "arms", "wrists")},
        same_crops=int(k[0] == ref[0]),
        draws=10000,
        seed=1213,
    )


def allocation(y, m):
    k = key(y, m)
    start = key(8, 8)
    one = key(y, 8)
    two = key(8, m)
    delta = diff(k, start)
    firstY = diff(one, start)
    firstM = diff(two, start)
    d = delta["delta"] - firstY["delta"] - firstM["delta"]
    v = read(k)[1] - read(one)[1] - read(two)[1] + read(start)[1]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(
        **expand(k),
        AP=points(k)["AP"],
        **delta,
        yolo_only_AP=points(one)["AP"],
        pose_only_AP=points(two)["AP"],
        yolo_delta=firstY["delta"],
        pose_delta=firstM["delta"],
        interaction=d,
        interaction_low_95=lo,
        interaction_high_95=hi,
    )


def detector_rows():
    for scope in ("uniform", "input"):
        for y in p.conditions(scope):
            yield dict(scope=scope, **detector(y), **cost(y))


def detector_intervals():
    import detection_ci as d
    import sports_ci as s

    for r in d.intervals() + s.intervals():
        if r["reference"] == r["detector"][:-1] + "8":
            assert r["AP"] == detector(r["detector"])[r["metric"]]
            yield {**r, "groups": r.get("groups", r["images"])}


def audit(k):
    info = p.read(a.record(*k))
    rec = proof(k)
    return dict(
        **expand(k),
        images=points(k)["images"],
        people=rec["n"],
        qms=rec["design"]["qms"],
        crops=rec["design"]["boxes"],
        meta=p.sha(a.dest(*k)),
        raw=rec["raw"],
        record=p.sha(a.record(*k)),
        **{f: info[f] for f in ("scores", "outputs", "matches", "draws")},
    )


def check_match(k, other):
    h, i = proof(k), proof(other)
    assert k[0] == other[0] and h["design"]["boxes"] == i["design"]["boxes"]
    with (
        np.load(a.dest(*k).with_suffix(".npz")) as x,
        np.load(a.dest(*other).with_suffix(".npz")) as z,
    ):
        assert set(x.files) == set(z.files) == {"xy", "selected", "score"}
        changed = {f + "_changed": int((x[f] != z[f]).sum()) for f in sorted(x.files)}
    same = not any(changed.values())
    if same:
        assert points(k) == points(other)
        np.testing.assert_array_equal(read(k)[1], read(other)[1])
    if not cost(k)["extended_groups"]:
        assert same
    return dict(
        **expand(k),
        literal=other[1],
        people=h["n"],
        identical=int(same),
        **changed,
        extended_groups=cost(k)["extended_groups"],
        literal_clipped=cost(other)["clipped"],
        extended_AP=points(k)["AP"],
        literal_AP=points(other)["AP"],
        **diff(k, other),
    )


def detection_audit(y):
    meta = a.target(y)
    scores = meta.with_name("scores.json")
    return {
        "detector": y,
        "images": detector(y)["images"],
        "qms": p.read(meta)["design"]["qms"],
        "proof": p.sha(meta),
        "scores": p.sha(scores),
        "sports": p.sha(a.sport(y)),
        "people": detector(y)["person_boxes"],
        "crops": p.sha(a.crop_dir(y) / "proof.json"),
    }
