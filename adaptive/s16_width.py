"""Counterfactual changes in S16 zone precision, including the local YOLO methods."""

import argparse

from .dev import Session


def alternatives():
    neck = [
        "w4",
        "lsq4",
        "sd4",
        "lssd4",
        "paper",
        "exact",
        "filter",
        "c4",
        "b4",
        "g4",
        "f4",
        "d4",
        "j4",
        "r4",
        "n4",
        "h4",
        "p4",
        "l4",
        "t4",
    ]
    cases = [f"p6_{m}_t6_t6" for m in neck]
    for m in ["w4", "lsq4", "c4", "p4", "t4"]:
        cases += [f"{m}_t6_t6_t6", f"p6_t6_{m}_t6", f"p6_t6_t6_{m}"]
    cases += ["p6_t6_t6_t6", "p6_t5_t6_t6", "p6_t4_t6_t6"]
    return list(dict.fromkeys(cases))


def depths():
    cases = [f"p6_{m}3_t6_t6" for m in "wcgjnhptl"]
    cases += [
        f"{b}_{m}_t6_t6" for b in ("p7", "t7", "w7", "c7") for m in ("t4", "l4", "p4")
    ]
    cases += [f"{b}_{m}_p6_p5" for b in ("p7", "t7") for m in ("t3", "l3", "p3")]
    cases += [f"w8_{m}_t6_t6" for m in ("t3", "l3", "p3")]
    return cases


def high():
    groups = {
        "p6_t4": ["t6_t7", "t7_t7", "p7_p7", "w8_w8", "t6_w8"],
        "p6_t5": ["t6_t7", "t7_t7", "p7_p7", "t7_w8", "p7_w8"],
        "p6_p5": ["p7_p7", "t7_t7", "p7_w8"],
        "t6_t5": ["t7_t7", "t7_w8"],
    }
    for b in ("p7_t4", "t7_t4", "p7_p4", "t7_l4"):
        groups[b] = ["t7_t7", "p7_p7", "t6_w8", "p6_w8", "w8_p6"]
    return [f"{trunk}_{heads}" for trunk, tasks in groups.items() for heads in tasks]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    opts = {"alternatives": alternatives, "depths": depths, "high": high}
    p.add_argument("stage", choices=tuple(opts))
    cache = Session("s16")
    cache.run(sorted(opts[p.parse_args().stage]()), cache=True)
