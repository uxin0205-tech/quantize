"""Fixed-model, exploratory pairings. Change one stage at a time along a named path."""

import os
from pathlib import Path

import numpy as np

from final06.ablation_analysis import DRAWS, SEED, resample
from final06.protocol import read, sha, write
from final06.system_catalog import write_csv
from final06.system_eval import HERE, lock, scoring
from research06.shared import OUT as REVIEW

OUT = REVIEW / "deployment-path"
TARGET = "balanced-w6467"
STEPS = [
    ("pose", "reference-w6467", "reference"),
    ("detector", TARGET, "reference-w6467"),
    ("total", TARGET, "reference"),
    ("dual8", TARGET, "w8-w8"),
    ("maxAP", TARGET, "w8-w6467"),
    ("compact", TARGET, "compact-w6467"),
]


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or lock() != read(
        HERE / "sources.json"
    ):
        raise ValueError("CPU only, original source data required")
    names = dict.fromkeys(n for _, a, b in STEPS for n in (a, b))
    files = {
        n: HERE / "scores" / n / "proof.json"
        if n != "reference"
        else HERE / "reference.json"
        for n in names
    }
    proofs = {n: read(p) for n, p in files.items()}
    for n, p in proofs.items():
        if n.endswith("w6467") and (p["manifest"], p["qms"]) != (
            proofs[TARGET]["manifest"],
            proofs[TARGET]["qms"],
        ):
            raise ValueError("Pose network changed")
        if n != "reference" and p["inputs"] != sha(
            HERE / "crops" / p["s16"] / "proof.json"
        ):
            raise ValueError("Crop data changed")
    if (
        proofs["reference-w6467"]["scores"]["boxes"]
        != proofs["reference"]["scores"]["boxes"]
    ):
        raise ValueError("Reference box count changed")
    tail = 0.025 / len(STEPS)
    write(
        OUT / "plan.json",
        {
            "script": sha(Path(__file__)),
            "type": "post hoc, fixed models and one order of substitution",
            "comparisons": [list(s) for s in STEPS],
            "metric": "Pose AP",
            "seed": SEED,
            "draws": DRAWS,
            "coverage": 1 - 2 * tail,
            "proofs": {n: sha(p) for n, p in files.items()},
        },
    )
    weighted = scoring()[1].weighted_ap
    shared, estimates = {}, {}
    for n in names:
        ids, gt, obs, _ = resample(n, weighted, cache_dir=OUT / "draws")
        for k, v in [("ids", ids), ("gt", gt)]:
            np.testing.assert_array_equal(shared.setdefault(k, v), v)
        estimates[n] = obs[:, 0]
        print(n, obs[0, 0], flush=True)
    deltas, rows = {}, []
    for label, a, b in STEPS:
        d = estimates[a] - estimates[b]
        lo, hi = np.quantile(d[1:], [tail, 1 - tail])
        rows.append([label, a, b, estimates[a][0], estimates[b][0], d[0], lo, hi])
        deltas[label] = d
    np.testing.assert_allclose(
        deltas["total"], deltas["pose"] + deltas["detector"], atol=1e-11, rtol=0
    )
    write_csv(
        OUT / "scores.csv",
        ["comparison", "A", "B", "AP_A", "AP_B", "delta", "lower", "upper"],
        rows,
    )
    write(
        OUT / "checked.json",
        {
            "plan": sha(OUT / "plan.json"),
            "scores": sha(OUT / "scores.csv"),
            "matched_images": len(ids),
        },
    )


if __name__ == "__main__":
    main()
