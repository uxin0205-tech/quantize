"""Replay a fixed-pair study with the exact W8, qh_x and routing control crops."""

import argparse

import numpy as np

from .combined_transfer import compare_data
from .data import digest, study
from .dev import BASE
from .extension_transfer import STD, TW, TWIN, check_real, run, validate
from .levels_data import CONTROLS
from .low_report import summarize
from .m04_data import TAG
from .m04_secondary import corroborate
from .package import verify_bundle
from .resident_build import OUT
from .routing_data import ROOT as GAINS
from .routing_package import NAME as ROUTING

BASES = {BASE: BASE}


class FixedPairTransfer:
    def __init__(self, name, root, labels, pairs, verify):
        self.name = name
        self.root = root
        self.transfer = root / "transfer"
        self.labels = labels
        self.pairs = pairs
        self.verify = verify
        self.data = {ROUTING: GAINS, STD: study(TAG) / "resident", TWIN: TW, name: root}

    def cases(self):
        settings = {BASE: (STD, "w8", BASE)}
        settings.update(
            {
                n: (TWIN if n == "qh_x" else ROUTING, n, k)
                for n, k in CONTROLS.items()
                if k != BASE
            }
        )
        settings.update({n: (self.name, n, k) for n, k in self.labels().items()})
        if len(settings) != len(self.labels()) + len(CONTROLS) or len(
            {v[2] for v in settings.values()}
        ) != len(self.labels()) + len(CONTROLS):
            raise ValueError("Incorrect projection arms")
        return settings

    def study_config(self):
        self.verify()
        settings = self.cases()
        names = {v[2]: k for k, v in settings.items()}
        tests = [(names[b], names[a]) for a, b in self.pairs().values()]
        sums = {pkg: verify_bundle(pkg, OUT) for pkg in self.data}
        sums["selection"] = digest(self.root / "locked.json")
        return settings, tests, sums

    def collect(self):
        settings, tests, sums = self.study_config()
        splits = {}
        replay = {k: k for k, v in settings.items() if v[0] != self.name}
        for split in ("video", "val", "test"):
            doc = validate(
                split, sums, settings, tests, root=self.transfer, bases=BASES
            )
            if any(
                s for item in doc["scan_saturations_updates"].values() for s, _ in item
            ):
                raise ValueError("Review scan saturation")
            with np.load(
                self.transfer / split / "predictions.npz", allow_pickle=False
            ) as data:
                corroborate(doc, data, split, BASES)
                compare_data("routing/transfer", data, split, replay)
                if split == "video":
                    check_real(data, settings, studies=self.data)
            splits[split] = {k: v for k, v in doc.items() if k != "examples"}
        return summarize(settings, **splits)

    def main(self):
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("splits", nargs="+", choices=("video", "val", "test"))
        run(
            p.parse_args().splits,
            *self.study_config(),
            root=self.transfer,
            bases=BASES,
            studies=self.data,
        )
