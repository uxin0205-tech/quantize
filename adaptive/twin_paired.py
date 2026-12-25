"""Prespecified pairwise AP tests for splitting, pair coding and shared training."""

import argparse

from .paired_tables import PairedStudy
from .twin_data import CONTROLS, ROOT, labels, source
from .twin_study import verify


def pairs():
    goals = {
        "same": ["original"],
        "half": ["same", "original"],
        "qs": ["original_qat", "same"],
        "qh": ["qs", "half", "original_qat"],
        "x": ["same", "original"],
        "qh_x": ["qs", "original_qat", "x"],
        "shared": ["x", "original_qat", "qs", "qh", "qh_x", "w8", "qat_2338"],
        "reshared": ["qh_x", "shared", "original_qat", "qh", "w8", "qat_2338"],
    }
    for prefix, parent in (("", "half"), ("qh_", "qh")):
        for m in "ivmx":
            goals.setdefault(prefix + m, []).append(parent)
        for a, b in (
            ("v", "i"),
            ("m", "i"),
            ("m", "v"),
            ("x", "i"),
            ("x", "m"),
            ("x", "v"),
        ):
            goals[prefix + a].append(prefix + b)
    codes = {**labels(), **CONTROLS}
    if {k for a, v in goals.items() for k in [a, *v]} != set(codes):
        raise ValueError("Incomplete pair coverage")
    return {
        a + "_minus_" + b: (codes[a], codes[b]) for a, bs in goals.items() for b in bs
    }


experiment = PairedStudy(ROOT, source, verify, pairs)
get = experiment.get
compare = experiment.compare
main = experiment.main


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    main(p.parse_args().ready)
