"""Same 5,000-image bootstrap, seed and F1 definition as system/comparision/paired.py."""

import argparse

import numpy as np

from .protocol import read, sha, write
from .system_eval import BASE, CMP, HERE, scoring
from .system_plan import FACTORS, plan

DRAWS = 1000
SEED = 1213
METRICS = ("AP", "F1")


def pack(name, weighted_ap):
    p = HERE / "scores" / name
    info = read(p / (BASE + "-scores.json"))
    scores = info["result"]
    proof = read(HERE / "reference.json" if name == "reference" else p / "proof.json")
    file = p / (BASE + "-matches.npz")
    if (
        sha(file) != info["matches_sha"]
        or proof["scores"] != scores
        or proof["source"] != sha(HERE / "sources.json")
        or scores["images"] != 5000
        or scores["box_threshold"] != 0.25
        or info["annotations_sha"] != read(HERE / "sources.json")["annotations"]
    ):
        raise ValueError(("Score identity mismatch", name))
    if name != "reference" and (
        proof["matches"] != info["matches_sha"]
        or proof["with_fp_opcode"] != 0
        or proof["outputs"] != sha(p / "outputs.npz")
        or info["source_sha"] != proof["outputs"]
    ):
        raise ValueError(("Changed predictions", name))
    with np.load(file) as f:
        d = dict(f)
    keep = np.any(d["tp"] | d["fp"], axis=0)
    for k in ("tp", "fp", "groups", "scores"):
        d[k] = d[k][..., keep]
    mask = d["scores"] >= 0.25
    counts = np.stack(
        [
            np.bincount(d["groups"][mask], weights=v[0, mask], minlength=5000)
            for v in (d["tp"], d["fp"])
        ]
    )
    if (
        tuple(counts.sum(1)) != (scores["TP"], scores["FP"])
        or len(d["gt"]) != 5000
        or int(d["gt"].sum()) != 6352
        or abs(weighted_ap(d) - scores["AP"]) > 1e-7
    ):
        raise ValueError(("COCO replay differs", name))
    return d, counts, np.array([scores[k] for k in METRICS]), info["matches_sha"]


def statistic(point, draws):
    return {
        key: {
            "delta": float(point[i]),
            "CI95": np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
        }
        for i, key in enumerate(METRICS)
    }


def draws_for(name, d, counts, weighted_ap, digest):
    root = HERE / "resampling"
    root.mkdir(exist_ok=True)
    file = root / f"{name}-{digest}-{SEED}-{DRAWS}.npy"
    if not file.exists():
        rng = np.random.default_rng(SEED)
        draws = np.zeros((DRAWS, 2))
        for i in range(DRAWS):
            w = np.bincount(rng.integers(0, 5000, 5000), minlength=5000)
            t, f = counts @ w
            draws[i] = weighted_ap(d, w), 200 * t / (w @ d["gt"] + t + f)
        tmp = file.with_suffix(".tmp.npy")
        np.save(tmp, draws)
        tmp.replace(file)
    out = np.load(file)
    if out.shape != (DRAWS, 2) or not np.isfinite(out).all():
        raise ValueError("Malformed resampling output")
    return out


def main(group):
    weighted_ap = scoring()[1].weighted_ap
    names = (
        list(FACTORS)
        if group == "core"
        else [j.name[6:] for j in plan() if j.name.startswith("score-")]
    )
    names = ["reference", *names]
    observed = {}
    draws = {}
    matches = {}
    for name in names:
        d, counts, observed[name], matches[name] = pack(name, weighted_ap)
        if name == "reference":
            ids, gt = d["image_ids"], d["gt"]
        np.testing.assert_array_equal(ids, d["image_ids"])
        np.testing.assert_array_equal(gt, d["gt"])
        draws[name] = draws_for(name, d, counts, weighted_ap, matches[name])
        print(name, observed[name], flush=True)

    def diff(a, b):
        return statistic(observed[a] - observed[b], draws[a] - draws[b])

    def cross(x):
        return x["compact-w6467"] - x["compact-w8"] - x["w8-w6467"] + x["w8-w8"]

    doc = {
        "seed": SEED,
        "draws": DRAWS,
        "paired_source": sha(CMP / "paired.py"),
        "matches": matches,
        "vs_system": {k: diff(k, "reference") for k in names[1:]},
        "s16_only": diff("compact-w8", "w8-w8"),
        "m04_only": diff("w8-w6467", "w8-w8"),
        "combined": diff("compact-w6467", "w8-w8"),
        "interaction": statistic(cross(observed), cross(draws)),
    }
    if group == "all":
        doc["method_effects"] = {
            a + " minus " + b: diff("compact-" + a, "compact-" + b)
            for a, b in (
                ("lsq4", "uniform4"),
                ("table4", "lsq4"),
                ("feature4", "table4"),
                ("bit-combined", "table4"),
                ("vector", "parent"),
                ("fit-pair", "parent"),
                ("spatial", "rolled"),
            )
        }
    write(HERE / ("core.json" if group == "core" else "paired.json"), doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("core", "all"))
    main(p.parse_args().group)
