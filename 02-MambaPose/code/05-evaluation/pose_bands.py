"""Post-hoc threshold breakdown of stored COCO keypoint matches, without new training.

The first four 10-threshold point estimates were inspected before defining these bands.
No claims of prospective testing or unseen validation images are made.
"""

import os
from pathlib import Path

import numpy as np

from final06 import coordinate_plan as coord
from final06 import site_plan
from final06.protocol import read, sha, write
from final06.system_catalog import write_csv
from final06.system_eval import HERE, scoring
from final06.system_stats import pack
from research06.shared import OUT as REVIEW

OUT = REVIEW / "pose-oks"
SEED = 1213
DRAWS = 10000
THRESHOLDS = tuple(range(50, 100, 5))
ARMS = tuple(coord.ARMS)
BANDS = ("50–70", "75–95", "strict-minus-loose")
TAIL = 0.025 / (len(ARMS) * len(BANDS))


def estimate(name, cache, weighted, shared):
    data, _, point, digest = pack(name, weighted)
    for key in ("gt", "image_ids"):
        np.testing.assert_array_equal(shared.setdefault(key, data[key]), data[key])
    proof = read(HERE / "scores" / name / "proof.json")
    if (proof["batch"], proof["joint_group"], proof["scores"]["boxes"]) != (
        1,
        4,
        10750,
    ):
        raise ValueError("Mismatched crops")
    if data["tp"].shape[0] != 10 or data["tp"].shape != data["fp"].shape:
        raise ValueError("Ten OKS thresholds required")

    def subset(index):
        return dict(data, tp=data["tp"][index], fp=data["fp"][index])

    pts = np.array([weighted(subset(slice(k, k + 1))) for k in range(10)])
    np.testing.assert_allclose(
        [pts[0], pts[5], pts.mean()],
        [proof["scores"]["AP50"], proof["scores"]["AP75"], point[0]],
        atol=1e-7,
        rtol=0,
    )
    orig = np.load(
        cache / "draws" / f"{name}-{digest}-{SEED}-{DRAWS}.npy", allow_pickle=False
    )
    file = OUT / (name + ".npy")
    signature = {
        "matches": digest,
        "original": sha(cache / "draws" / f"{name}-{digest}-{SEED}-{DRAWS}.npy"),
        "plan": sha(OUT / "plan.json"),
    }
    if not file.is_file():
        loose, strict = subset(slice(5)), subset(slice(5, 10))
        rng = np.random.default_rng(SEED)
        values = np.empty((DRAWS, 2))
        for k in range(DRAWS):
            weights = np.bincount(rng.integers(0, 5000, 5000), minlength=5000)
            values[k] = [weighted(loose, weights), weighted(strict, weights)]
        np.testing.assert_allclose(values.mean(1), orig[:, 0], atol=1e-9, rtol=0)
        tmp = file.with_suffix(".tmp.npy")
        np.save(tmp, values)
        tmp.replace(file)
        write(file.with_suffix(".json"), dict(signature, data=sha(file)))
        print("Replayed", name, DRAWS, flush=True)
    if read(file.with_suffix(".json")) != dict(signature, data=sha(file)):
        raise ValueError("Changed matches or draw file")
    values = np.load(file, allow_pickle=False)
    np.testing.assert_allclose(values.mean(1), orig[:, 0], atol=1e-9, rtol=0)
    return pts, np.vstack([[pts[:5].mean(), pts[5:].mean()], values])


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    coord.validate()
    write(
        OUT / "plan.json",
        {
            "design": "post hoc, after observing xy/joint/scale/oks point scores by threshold",
            "source": sha(coord.OUT / "plan.json"),
            "code": sha(Path(__file__)),
            "crops": sha(HERE / "crops/compact/proof.json"),
            "labels": list(ARMS),
            "seeds": list(coord.SEEDS),
            "reference": "vector",
            "thresholds": list(THRESHOLDS),
            "bands": list(BANDS),
            "draws": DRAWS,
            "resample_seed": SEED,
            "family": len(ARMS) * len(BANDS),
            "coverage": 1 - 2 * TAIL,
        },
    )
    weighted = scoring()[1].weighted_ap
    shared, points, results = {}, {}, {}
    by_seed, summary = [], []
    for arm in ("vector", *ARMS):
        evidence = coord.OUT / "effects" / (arm + ".json")
        if arm != "vector" and not evidence.is_file():
            continue
        values, draws = [], []
        for seed in coord.SEEDS:
            tag = "compact-" + coord.label(seed, arm)
            cache = site_plan.SITE if arm == "vector" else coord.OUT
            p, s = estimate(tag, cache, weighted, shared)
            by_seed.append([arm, seed, tag, *p, p.mean()])
            values.append(p)
            draws.append(s)
        points[arm] = np.stack(values)
        results[arm] = np.stack(draws)
        if arm == "vector":
            continue
        delta = results[arm] - results["vector"]
        reference = read(evidence)["contrasts"]["vector"]
        np.testing.assert_allclose(
            delta[:, 0].mean(1), reference["seeds"], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            np.quantile(delta[:, 1:].mean(axis=(0, 2)), [0.025 / 8, 1 - 0.025 / 8]),
            reference["adjusted"],
            atol=1e-7,
            rtol=0,
        )
        low, high = delta[:, :, 0], delta[:, :, 1]
        for k, values in zip(BANDS, (low, high, high - low), strict=True):
            center = values.mean(0)
            summary.append(
                [
                    arm,
                    k,
                    *values[:, 0],
                    center[0],
                    *np.quantile(center[1:], [TAIL, 1 - TAIL]),
                ]
            )
    output = [
        [key, *(points[key] - points["vector"]).mean(0)]
        for key in points
        if key != "vector"
    ]
    write_csv(
        OUT / "thresholds.csv", ["method", "seed", "id", *THRESHOLDS, "AP"], by_seed
    )
    write_csv(OUT / "deltas.csv", ["method", *THRESHOLDS], output)
    write_csv(
        OUT / "bands.csv",
        ["method", "band", *coord.SEEDS, "mean", "low", "high"],
        summary,
    )
    write(
        OUT / "verified.json",
        {
            "plan": sha(OUT / "plan.json"),
            "methods": list(points),
            "models": len(by_seed),
            "contrasts": len(summary),
            "reconstructed_AP_draws": len(by_seed) * DRAWS,
            **{k: sha(OUT / k) for k in ("thresholds.csv", "deltas.csv", "bands.csv")},
        },
        mutable=True,
    )
    print(len(by_seed), "trials", len(summary), "contrasts", flush=True)


if __name__ == "__main__":
    main()
