"""Evaluate prospective 6 MB proposals on CrowdPose and repeat all three controls."""

import argparse

import numpy as np

from .data import digest
from .dev import BASE
from .extension_transfer import STD, check_real, run, validate
from .low_report import summarize
from .m04_secondary import corroborate
from .package import verify_bundle
from .resident_build import OUT
from .six_package import NAME
from .six_paired import pairs
from .six_select import CONTROLS, PARENT, ROOT, labels
from .six_study import verify

DATA = {STD: PARENT / "resident", NAME: ROOT}
TRANSFER = ROOT / "transfer"
BASES = {BASE: BASE, "t3": CONTROLS["t3"], "qa": CONTROLS["qa"]}


def cases():
    models = {
        label: (STD, "w8" if k == BASE else label, k) for label, k in BASES.items()
    }
    models.update({label: (NAME, label, k) for label, k in labels().items()})
    return models


def study_config():
    lock = verify()
    models = cases()
    lookup = {v[2]: k for k, v in models.items()}
    if set(lookup) != set(lock["records"]):
        raise ValueError("Incomplete six MB transfer set")
    tests = [(lookup[b], lookup[a]) for a, b in pairs().values()]
    sums = {pkg: verify_bundle(pkg, OUT) for pkg in DATA}
    sums["selection"] = digest(ROOT / "locked.json")
    return models, tests, sums


def collect():
    settings, tests, sums = study_config()
    result = {}
    for split in ("video", "val", "test"):
        doc = validate(split, sums, settings, tests, root=TRANSFER, bases=BASES)
        if any(s for row in doc["scan_saturations_updates"].values() for s, _ in row):
            raise ValueError("Review SS2D saturation")
        with np.load(TRANSFER / split / "predictions.npz", allow_pickle=False) as data:
            corroborate(doc, data, split, BASES)
            if split == "video":
                check_real(data, settings, studies=DATA)
        result[split] = {k: v for k, v in doc.items() if k != "examples"}
    return summarize(settings, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("video", "val", "test"))
    run(
        p.parse_args().splits, *study_config(), root=TRANSFER, bases=BASES, studies=DATA
    )
