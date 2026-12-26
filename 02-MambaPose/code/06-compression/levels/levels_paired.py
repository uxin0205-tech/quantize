"""Matched comparisons of distribution-conditioned table levels."""

import argparse

from .levels_data import CONTROLS, ROOT, labels, source
from .levels_study import verify
from .paired_tables import PairedStudy


def pairs():
    data = {**labels(), **CONTROLS}
    out = {}
    for name in labels():
        method, size = name.split("_")
        controls = ["w8", "qh_x", "e_" + size]
        if method == "x":
            controls += ["w_" + size]
        if size == "small" and method != "c":
            controls.append("c_small")
        if name == "x_small":
            controls.append("p_small")
        if size == "large":
            controls.append(method + "_small")
        for ref in controls:
            out[name + "_minus_" + ref] = (data[name], data[ref])
    if len(out) != 26 or len(set(out.values())) != len(out):
        raise ValueError("Incomplete contrast list")
    return out


experiment = PairedStudy(ROOT, source, verify, pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    experiment.main(p.parse_args().ready)
