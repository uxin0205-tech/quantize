"""Read, pair and audit the original integer predictions and new counterfactuals."""

from functools import cache, lru_cache

import act_plan as p
import act_records as a
import fx_pose as f
import numpy as np

OUT = p.OUT / "ss2d_act"


def case(b, tag="base", yolo=False):
    if tag == "base":
        assert not yolo
        return f.base(b)
    return (f"fxdet{b}" if yolo else f"uniform{b}", f"fx_{tag}{b}")


@cache
def proof(k):
    return p.read(a.dest(*k))


@cache
def results(k):
    y, m = k
    if not m.startswith("fx_"):
        return a.pose(*k)
    b = int(m[-1])
    to = a.dest(*k)
    raw = proof(k)
    spec = raw["design"]
    if m[3:-1] in f.groups(b):
        assert spec == f.design(y, m)
    elif m.startswith("fx_n"):
        import fx_norm

        assert spec == fx_norm.design(y, m)
    elif m.startswith("fx_t"):
        import fx_focus

        assert spec == fx_focus.design(y, m)
    elif m.startswith(("fx_high", "fx_plus")):
        import fx_lite

        assert spec == fx_lite.design(y, m)
    else:
        import fx_regions

        assert spec == fx_regions.design(y, m)
    assert raw["raw"] == p.sha(to.with_suffix(".npz"))
    assert raw["n"] == p.read(a.crop_dir(y) / "proof.json")["n"]
    assert sum(r[1] for r in raw["scans"]) == 847872 * raw["n"]
    if m.startswith("fx_n"):
        fx_norm.check(m[3:-1], raw, b, set(spec["bypass"]), raw["n"])
    elif m.startswith("fx_t"):
        fx_focus.check(m[3:-1], raw, b, set(spec["bypass"]), raw["n"])
    else:
        f.check(raw, b, set(spec["bypass"]), raw["n"])
    info = p.read(a.record(*k))
    assert (info["detector"], info["pose"]) == k and info["pairs"] == p.sha(to)
    r = info["result"]
    assert r["images"] == 5000 and r["box_threshold"] == 0.25 and r["boxes"] == raw["n"]
    folder = a.folder(*k)
    assert r == p.read(folder / "s16-m04-scores.json")["result"]
    for field, suffix in (
        ("outputs", "outputs.npz"),
        ("matches", "s16-m04-matches.npz"),
        ("scores", "s16-m04-scores.json"),
        ("images", "s16-m04-images.csv"),
        ("joints", "s16-m04-joints.csv"),
    ):
        assert p.sha(folder / suffix) == info[field]
    seed = to.parent.parent / "auxiliary" / info["sample"]
    assert seed.name == f"{m}-{info['matches']}-1213-10000.npy" and info[
        "draws"
    ] == p.sha(seed)
    draws = np.load(seed)
    assert draws.shape == (10000,) and np.isfinite(draws).all()
    return r, draws


@lru_cache(maxsize=4)
def predictions(k):
    h = proof(k)
    file = a.dest(*k).with_suffix(".npz")
    assert h["raw"] == p.sha(file)
    with np.load(file) as d:
        assert set(d.files) == {"xy", "selected", "score"}
        assert d["xy"].shape == (h["n"], 17, 2)
        return dict(d)


def change(k, ref):
    assert (
        k[0] == ref[0] and proof(k)["design"]["boxes"] == proof(ref)["design"]["boxes"]
    )
    x, y = predictions(k), predictions(ref)
    diff = x["xy"].astype(np.float64) - y["xy"]
    distance = np.linalg.norm(diff, axis=2) / 128
    keys = {
        v: int(np.any((x[v] != y[v]).reshape(len(distance), 17, -1), axis=-1).sum())
        for v in x
    }
    changed = np.logical_or.reduce(
        [np.any((x[v] != y[v]).reshape(len(distance), -1), axis=1) for v in x]
    )
    return {
        "changed_people": int(changed.sum()),
        "joints": int(distance.size),
        "xy_changed": keys["xy"],
        "selected_changed": keys["selected"],
        "score_changed": keys["score"],
        "mean_shift_px": float(distance.mean()),
        "median_shift_px": float(np.median(distance)),
        "over_1px_pct": float(100 * np.mean(distance > 1)),
        "reference_score_ge_half": int((y["score"] >= 16384).sum()),
        "mean_shift_ge_half_px": float(distance[y["score"] >= 16384].mean()),
        "p95_shift_px": float(np.percentile(distance, 95)),
        "max_shift_px": float(distance.max()),
    }


def contrast(terms):
    assert sum(terms.values()) == 0
    point = sum(results(k)[0]["AP"] * c for k, c in terms.items())
    draws = sum(results(k)[1] * c for k, c in terms.items())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"delta": point, "low_95": float(lo), "high_95": float(hi)}


def diff(k, ref):
    if k == ref:
        return {"delta": 0.0, "low_95": 0.0, "high_95": 0.0}
    return contrast({k: 1, ref: -1})


def footprint(b, skipped):
    n = f.baseline(b)["n"]
    features = f.feature_map(b)
    size = {k: r["values"] // n for k, r in features.items()}
    bits = {k: (b + r["step_bits"] / r["group"]) * size[k] for k, r in features.items()}
    extra = sum(32 * size[k] - bits[k] for k in skipped)
    return {
        "int32_sites": len(skipped),
        "int32_values_per_person": sum(size[k] for k in skipped),
        "base_feature_bytes": sum(bits.values()) / 8,
        "extra_feature_bytes": extra / 8,
        "extra_feature_pct": 100 * extra / sum(bits.values()),
    }


def row(b, tag, yolo=False):
    k = case(b, tag, yolo)
    ref = case(b)
    r = results(k)[0]
    original = results(ref)[0]
    shared = case(b, "ref", True) if yolo else ref
    raw = proof(k)
    skipped = raw["design"].get("bypass", [])
    return dict(
        bits=b,
        change=tag,
        detector=k[0],
        pose=k[1],
        **{
            key: r[key]
            for key in (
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
                "elbows",
                "wrists",
            )
        },
        **diff(k, ref),
        delta50=r["AP50"] - original["AP50"],
        delta75=r["AP75"] - original["AP75"],
        same_crop_reference=shared[1],
        **change(k, shared),
        **footprint(b, skipped),
        state_saturations=sum(v[0] for v in raw["scans"]),
        clipped=sum(v["clipped"] for v in raw["sites"]),
        matrix_inputs=sum(v["kind"] == "input" for v in raw["sites"]),
        stored_features=sum(v["kind"] == "feature" for v in raw["sites"]),
    )


def preview():
    for b in f.BITS:
        for tag in ("base", "ref", *f.CORE, *f.CONTEXT):
            k = case(b, tag)
            if a.record(*k).exists():
                r = row(b, tag)
                print(
                    f"{b} {tag:<9} {r['AP']:7.4f} {r['delta']:+7.4f} [{r['low_95']:+7.4f}, {r['high_95']:+7.4f}] xy {r['xy_changed']} sel {r['selected_changed']} score {r['score_changed']}"
                )


if __name__ == "__main__":
    preview()
