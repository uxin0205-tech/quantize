"""Link packed paired-gain and feature-storage COCO runs with their transfer tests."""

import argparse
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT

from .extension_transfer import (
    NARROW,
    ROOT,
    TWIN,
    cases,
    check_real,
    contrasts,
    hashes,
    validate,
)
from .low_report import coupled, publish, summarize
from .narrow_study import verify


def collect():
    plan = verify()
    models = cases(plan)
    tests = contrasts(plan, models)
    sums = hashes()
    splits = {}
    for split in ("video", "val", "test"):
        doc = validate(split, sums, models, tests)
        if any(x[0] for row in doc["scan_saturations_updates"].values() for x in row):
            raise ValueError("Review transfer saturation")
        if split == "video":
            with np.load(ROOT / split / "predictions.npz", allow_pickle=False) as data:
                check_real(data, models)
        splits[split] = {key: v for key, v in doc.items() if key != "examples"}
    return summarize(models, **splits), len(tests)


def export(folder):
    data, count = collect()
    results = coupled(data, folder, (("twin", TWIN), ("narrow", NARROW)), count)
    publish(folder, "extension", data, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
