"""Image-paired percentile intervals from the original per-detection COCO matches."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0,
    str(
        HERE.parent
        / "mambapose/workspace/architechure_research/operator/study/operator"
    ),
)
from research.float_evaluation import aggregate_ap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", default=["val_integer", "val_mix30"])
    p.add_argument("--seed", type=int, default=1219)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--out", type=Path, default=HERE / "runs/m04/paired_ap.json")
    args = p.parse_args()
    root = HERE / "runs/m04"
    specs = {
        "fp": root / "val_weights/fp.matches.npz",
        **{case: root / case / "integer.matches.npz" for case in args.runs},
    }
    data = {}
    for k, path in specs.items():
        with np.load(path, allow_pickle=False) as f:
            data[k] = dict(f)
    base = data["fp"]
    if len(base["image_ids"]) != 5000:
        raise ValueError("Expected complete val2017")
    scores = {}
    for k, arrays in data.items():
        if any(
            not np.array_equal(arrays[field], base[field])
            for field in ("image_ids", "ngt")
        ):
            raise ValueError("Unmatched image or ground truth set")
        scores[k] = aggregate_ap(arrays)
        report = json.loads((specs[k].parent / "scores.json").read_text())["results"]
        ref = report["fp"] if k == "fp" else report
        if abs(scores[k] - ref["scores"]["AP"]) > 1e-8:
            raise ValueError("Could not reproduce AP")
    rng = np.random.default_rng(args.seed)
    marks = []
    for i in range(args.draws):
        ids = rng.integers(5000, size=5000)
        marks.append([aggregate_ap(values, ids) for values in data.values()])
        if (i + 1) % 200 == 0:
            print(i + 1, "draws", flush=True)
    marks = np.asarray(marks)
    out = {
        "images": 5000,
        "seed": args.seed,
        "draws": args.draws,
        "ap_points": scores,
        "differences": {},
    }
    for i, name in enumerate(data):
        for j, other in enumerate(data):
            if i <= j:
                continue
            interval = np.percentile(marks[:, i] - marks[:, j], [2.5, 97.5])
            out["differences"][name + "_minus_" + other] = {
                "difference": scores[name] - scores[other],
                "paired_percentile_95": interval.tolist(),
            }
    args.out.write_text(json.dumps(out, allow_nan=False, indent=2))
    print(out)


if __name__ == "__main__":
    main()
