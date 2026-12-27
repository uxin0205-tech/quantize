"""Two simultaneous replacement experiments. All detector/person joins are explicit."""

import argparse

import numpy as np

from final06.ablation_analysis import resample
from final06.protocol import read, sha, write
from final06.system_eval import HERE, scoring

from . import plan as y
from . import pose_plan as m
from .combination import comparisons
from .estimate import DRAWS, ROOT, SEED, SEEDS, cache_dir, interval, proof, trials

CONDITIONS = ("baseline", "yolo", "mamba", "both")
FAMILIES = ("lsq4", "deployment")


def cells(family, seed):
    if family == "lsq4":
        old_y, old_m, new_m = "ynlsq4", "lsq4", m.name("uj", seed)
    elif family == "deployment":
        old_y, old_m, new_m = "compact", "w6467", m.name("db", seed)
    else:
        raise ValueError(family)
    new_y = y.name("joint", seed)
    return [(old_y, old_m), (new_y, old_m), (old_y, new_m), (new_y, new_m)]


def design():
    return {f: [cells(f, s) for s in SEEDS] for f in FAMILIES}


def effect_table(values):
    z, a, b, c = values
    return {
        "yolo_first": interval(a - z),
        "mamba_first": interval(b - z),
        "yolo_second": interval(c - b),
        "mamba_second": interval(c - a),
        "both": interval(c - z, 0.025, True),
        "interaction": interval(c - a - b + z),
    }


def audit():
    existing = {(d, l) for _a, _s, d, l in trials("yolo")}
    existing |= {("compact", m.name("db", s)) for s in SEEDS}
    pairs = {pair for f in design().values() for rep in f for pair in rep}
    if (
        len(pairs) != 20
        or pairs - existing != set(comparisons())
        or len(list(comparisons())) != 13
    ):
        raise ValueError("Mismatch between planned score jobs and paired comparisons")
    return sorted(pairs)


def analyze(partial=False):
    scorer = scoring()[1]
    material = {}
    ref = None
    records = []
    det_keys, pose_keys = {}, {}
    for det, label in audit():
        code = det + "-" + label
        folder = HERE / "scores" / code
        if partial and not (folder / "proof.json").exists():
            continue
        rec = proof(det, label)
        ids, truth, stat, digest = resample(
            code, scorer.weighted_ap, cache_dir=cache_dir(code)
        )
        if ref is None:
            ref = ids, truth
        if (
            not np.array_equal(ids, ref[0])
            or not np.array_equal(truth, ref[1])
            or rec["matches"] != digest
            or abs(rec["AP"] - stat[0, 0]) > 1e-7
        ):
            raise ValueError(("Pairing failure", code))
        det_key = (
            rec["det_sha"],
            rec["detections_sha"],
            read(folder / "proof.json")["inputs"],
        )
        if (
            det_keys.setdefault(det, det_key) != det_key
            or pose_keys.setdefault(label, rec["pose_sha"]) != rec["pose_sha"]
        ):
            raise ValueError(("Inconsistent paired checkpoint or crop identity", code))
        records.append(rec)
        material[det, label] = stat[:, 0]
        print(code, rec["AP"], flush=True)
    if partial:
        return records
    families = {}
    for family, blocks in design().items():
        points = []
        vals = []
        for stage, sets in zip(CONDITIONS, zip(*blocks, strict=True), strict=True):
            a = np.stack([material[key] for key in sets])
            points.append(
                {
                    "condition": stage,
                    "mean": float(a[:, 0].mean()),
                    "seeds": a[:, 0].tolist(),
                    "codes": [d + "-" + p for d, p in sets],
                }
            )
            vals.append(a)
        effects = effect_table(vals)
        # Both replacements equal the two single effects plus their interaction,
        # including every leave-in seed and every image replicate.
        z, a, b, c = vals
        np.testing.assert_allclose(
            (a - z) + (b - z) + (c - a - b + z), c - z, atol=1e-10, rtol=0
        )
        families[family] = {"cells": points, "effects": effects}
        print(family, effects["both"], effects["interaction"])
    out = {
        "rows": records,
        "comparisons": families,
        "images": 5000,
        "seeds": SEEDS,
        "unit": "image",
        "draws": DRAWS,
        "draw_seed": SEED,
        "paired": True,
        "additional": [d + "-" + p for d, p in comparisons()],
        "source": sha(HERE / "sources.json"),
    }
    write(ROOT / "combined.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    analyze(p.parse_args().partial)
