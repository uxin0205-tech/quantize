"""Paired comparisons of integer index projection, shared training and calibration size."""

import argparse

from .paired_tables import PairedStudy
from .routing_data import CONTROLS, ROOT, labels, source
from .routing_study import verify


def pairs():
    goals = {
        "same_large": ["qs", "w8"],
        "half_large": ["qh", "same_large", "w8"],
        "half_large_x": ["half_large", "qh_x", "same_large", "w8"],
        "t_large": ["reshared", "qh_x", "half_large_x", "w8"],
    }
    for size, tied in (("small", "reshared"), ("large", "t_large")):
        suffix = "_" + size
        for rule in "egb":
            refs = [tied, "qh_x", "w8"]
            if rule in "gb":
                refs.append("e" + suffix)
            if rule == "b":
                refs.append("g" + suffix)
            if size == "large":
                refs.extend((rule + "_small", "half_large_x", "same_large"))
            goals[rule + suffix] = refs
    codes = {**labels(), **CONTROLS}
    result = {
        a + "_minus_" + b: (codes[a], codes[b]) for a, bs in goals.items() for b in bs
    }
    if (
        set(goals) != set(labels())
        or len(set(result.values())) != sum(map(len, goals.values()))
        or {v for pair in result.values() for v in pair} != set(codes.values())
    ):
        raise ValueError("Missing or repeated routing contrasts")
    return result


experiment = PairedStudy(ROOT, source, verify, pairs)
get = experiment.get
compare = experiment.compare
main = experiment.main


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    main(p.parse_args().ready)
