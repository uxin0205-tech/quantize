"""Keep the predeclared 14 cases and seven nested sensitivity cases distinguishable."""

from .scale6_data import ARCHIVE as MAIN_ARCHIVE
from .scale6_data import TRAIN as MAIN_TRAIN
from .scale6_data import before, child, compressed
from .scale6_data import labels as primary

ARCHIVE = {**MAIN_ARCHIVE, "nf": "x", "nl": "x"}
SIZES = {"small": ("qd", "qa", "qg"), "inherit": ("nf",), "large": ("ql", "qr", "nl")}


def inherited():
    return {
        m: f"{v}_t3_t3_w8"
        for m, v in zip(
            ("scale", "proposal", "feedback"), ("pm16", "pb16", "pf16"), strict=True
        )
    }


def jobs(size):
    sources = {**before(), **inherited()}
    students = {**MAIN_TRAIN, "nf": "feedback", "nl": "feedback"}
    return {p: sources[students[p]] for p in SIZES[size]}


def labels():
    second = {
        **inherited(),
        **{p: child(p) for p in ("nf", "nl")},
        **{p + "_x": compressed(p, "x") for p in ("nf", "nl")},
    }
    original = primary()
    if (
        len(original),
        len(second),
        len(set(original.values()) | set(second.values())),
    ) != (14, 7, 21):
        raise ValueError("Different scale design")
    return {**original, **second}
