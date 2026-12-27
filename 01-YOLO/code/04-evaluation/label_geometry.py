"""Does teacher edge agreement carry over to labeled people? Exploratory fixed-set comparison."""

import os
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from final06.protocol import read, sha, write
from final06.system_catalog import rows, write_csv
from final06.system_eval import HERE, LABELS, boxes_for
from projection_study import (
    CONTROLS,
    DRAW_SEED,
    DRAWS,
    OUT,
    ROI,
    SEEDS,
    TRIALS,
    check_features,
)
from research06 import geometry as g

HERE_OUT = OUT.parent / "projection-geometry"
CONTRASTS = ("codes", "steps", "mixed")
AREAS = ("medium", "large")
TAIL = 0.025 / (len(AREAS) * len(CONTRASTS))


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    check_features()
    proof = read(OUT / "boxes.json")
    if (
        proof["features"] != sha(OUT / "features.json")
        or sha(LABELS) != read(HERE / "sources.json")["annotations"]
    ):
        raise ValueError("Mismatched detector or labels")
    write(
        HERE_OUT / "plan.json",
        {
            "code": sha(Path(__file__)),
            "geometry": sha(Path(g.__file__)),
            "labels": sha(LABELS),
            "boxes": sha(OUT / "boxes.json"),
            "type": "post hoc following inspection of bbox AP, conditional on a match for all 25 configurations",
            "match": "confidence order, greedy IoU >= 0.5, annotated noncrowd persons with keypoints",
            "metric": "MAE of 4 box edges in pixels of a 192x256 crop defined by the ground truth, padded 1.25",
            "arms": list(CONTRASTS),
            "areas": list(AREAS),
            "baseline": "compact",
            "seeds": list(SEEDS),
            "resample_seed": DRAW_SEED,
            "draws": DRAWS,
            "coverage": 1 - 2 * TAIL,
        },
    )
    gt = defaultdict(dict)
    ids, group, owner = {}, {}, {}
    labels = read(LABELS)
    ids = {k: i for i, k in enumerate(sorted(im["id"] for im in labels["images"]))}
    for a in labels["annotations"]:
        if a["iscrowd"] or not a["num_keypoints"]:
            continue
        key = a["id"]
        group[key] = "large" if a["area"] >= 96**2 else "medium"
        if a["area"] < 32**2:
            raise ValueError("Unexpected small keypoint annotation")
        owner[key] = ids[a["image_id"]]
        unit = 1.25 * max(a["bbox"][2] / 192, a["bbox"][3] / 256)
        gt[a["image_id"]][key] = (g.edges(a["bbox"]), unit, group[key])
    if len(group) != 6352 or len(ids) != 5000:
        raise ValueError("Unexpected keypoint population")

    def predictions(tag):
        path = (
            HERE / "detections" / tag / "boxes.json"
            if tag in CONTROLS
            else OUT / "boxes" / (tag + ".json")
        )
        if sha(path) != proof["digests"][tag]:
            raise ValueError(tag)
        return boxes_for(tag) if tag in CONTROLS else read(path)

    with patch.object(g, "boxes_for", predictions):
        matches = {tag: g.match(tag, gt) for tag in TRIALS}
    common = set.intersection(*(set(t) for t in matches.values()))
    control = matches["compact"]
    for row in rows(ROI / "geometry.csv"):
        pred = matches[row["detector"]]
        shared = sorted(
            k for k in control.keys() & pred.keys() if group[k] == row["area"]
        )
        if len(shared) != int(row["shared"]):
            raise ValueError("Different control match")
        np.testing.assert_allclose(
            np.mean([pred[k] for k in shared]), float(row["MAE_px"]), atol=1e-12, rtol=0
        )
    by_model, values, counts = [], [], []
    for area in AREAS:
        keys = sorted(k for k in common if group[k] == area)
        full = {k for k in group if group[k] == area}
        errors = {}
        for tag in TRIALS:
            z = matches[tag]
            errors[tag] = np.array([z[k] for k in keys])
            by_model.append(
                [
                    tag,
                    area,
                    len(full),
                    len(keys),
                    len(z.keys() & full),
                    len((z.keys() - control.keys()) & full),
                    len((control.keys() - z.keys()) & full),
                    errors[tag].mean(),
                    np.quantile(errors[tag], 0.9),
                ]
            )
        image = np.array([owner[k] for k in keys])
        for arm in CONTRASTS:
            diff = np.stack([errors[arm + str(s)] - errors["compact"] for s in SEEDS])
            values.append(np.bincount(image, weights=diff.mean(0), minlength=5000))
            counts.append(np.bincount(image, minlength=5000))
    values, counts = np.stack(values), np.stack(counts)
    rng = np.random.default_rng(DRAW_SEED)
    draws = np.empty((DRAWS, len(values)))
    for i in range(DRAWS):
        w = np.bincount(rng.integers(0, 5000, 5000), minlength=5000)
        draws[i] = (values @ w) / (counts @ w)
    if not np.isfinite(draws).all():
        raise ValueError("Invalid paired sample")
    lo, hi = np.quantile(draws, [TAIL, 1 - TAIL], axis=0)
    pairs = [(a, t) for a in AREAS for t in CONTRASTS]
    summary = [
        [a, t, int(counts[i].sum()), values[i].sum() / counts[i].sum(), lo[i], hi[i]]
        for i, (a, t) in enumerate(pairs)
    ]
    write_csv(
        HERE_OUT / "common.csv",
        [
            "id",
            "area",
            "ground_truth",
            "common",
            "matched",
            "gained",
            "lost",
            "MAE_px",
            "P90_px",
        ],
        by_model,
    )
    write_csv(
        HERE_OUT / "effects.csv",
        ["area", "method", "common", "delta_px", "lower", "upper"],
        summary,
    )
    write(
        HERE_OUT / "verified.json",
        {
            "common": len(common),
            "inspected": len(group),
            "profiles": len(matches),
            **{
                k: sha(HERE_OUT / k) for k in ("plan.json", "effects.csv", "common.csv")
            },
        },
    )
    print("Common annotated persons", len(common), "of", len(group))


if __name__ == "__main__":
    main()
