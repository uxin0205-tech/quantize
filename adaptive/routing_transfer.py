"""Replay resident routed weights and matched fixed-index controls on the same people."""

import argparse

import numpy as np

from .combined_transfer import compare_data
from .data import digest, study
from .dev import BASE
from .extension_transfer import STD, TW, TWIN, check_real, run, validate
from .low_report import summarize
from .m04_data import TAG
from .m04_secondary import corroborate
from .package import verify_bundle
from .resident_build import OUT
from .routing_data import CONTROLS, ROOT, labels
from .routing_package import NAME
from .routing_paired import pairs
from .routing_study import verify

DATA = {STD: study(TAG) / "resident", TWIN: TW, NAME: ROOT}
TRANSFER = ROOT / "transfer"
BASES = {BASE: BASE}


def cases():
    settings = {BASE: (STD, "w8", BASE)}
    settings.update({n: (TWIN, n, k) for n, k in CONTROLS.items() if k != BASE})
    settings.update({n: (NAME, n, k) for n, k in labels().items()})
    if len(settings) != 15 or len({v[2] for v in settings.values()}) != 15:
        raise ValueError("Incorrect projection arms")
    return settings


def study_config():
    verify()
    settings = cases()
    names = {v[2]: k for k, v in settings.items()}
    tests = [(names[b], names[a]) for a, b in pairs().values()]
    sums = {pkg: verify_bundle(pkg, OUT) for pkg in DATA}
    sums["selection"] = digest(ROOT / "locked.json")
    return settings, tests, sums


def collect():
    settings, tests, sums = study_config()
    splits = {}
    replay = {k: k for k, v in settings.items() if v[0] != NAME}
    for split in ("video", "val", "test"):
        doc = validate(split, sums, settings, tests, root=TRANSFER, bases=BASES)
        if any(s for item in doc["scan_saturations_updates"].values() for s, _ in item):
            raise ValueError("Review scan saturation")
        with np.load(TRANSFER / split / "predictions.npz", allow_pickle=False) as data:
            corroborate(doc, data, split, BASES)
            compare_data("extension", data, split, replay)
            if split == "video":
                check_real(data, settings, studies=DATA)
        splits[split] = {k: v for k, v in doc.items() if k != "examples"}
    return summarize(settings, **splits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("video", "val", "test"))
    run(
        p.parse_args().splits, *study_config(), root=TRANSFER, bases=BASES, studies=DATA
    )
