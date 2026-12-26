"""Join shortlist evidence, fixed-box AP, measured cost and cross-domain scores."""

import argparse
from pathlib import Path

from region_layout import ROOT as PROJECT

from .low_report import coupled, publish
from .paired_results import hardware, publish_results, summary
from .six_measure import options
from .six_package import NAME, bundle
from .six_paired import experiment, pairs
from .six_select import CONTROLS, known
from .six_study import records, verify
from .six_transfer import collect


def inventory():
    lock = verify()
    return {**summary(lock, records("holdout"), bundle, CONTROLS), "selection": known()}


def export(out):
    report = inventory()
    report["device"] = hardware(bundle, options)
    replay = collect()
    publish_results(out, report, experiment, NAME)
    matched = coupled(replay, out, (("six", NAME),), len(pairs()))
    publish(out, "six-cross", replay, matched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
