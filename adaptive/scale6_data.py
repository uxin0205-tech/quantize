"""Calibration ledger for the fixed 2/3/3/8, 5 MB experiment."""

import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import bitstorage
import integer_ops
from region_layout import read

from . import storage
from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .scale6_codec import JOINT, decode_groups
from .storage import Bank
from .two_data import ROOT as PREVIOUS
from .two_data import check
from .two_data import labels as old_labels
from .two_study import calibration

ROOT = study(TAG) / "scale6"
PTQ = {"dense16": "pd16", "adapt16": "pa16", "adapt32": "pa32"}
TRAIN = {
    "qd": "dense16",
    "qa": "adapt16",
    "qg": "adapt32",
    "ql": "adapt16",
    "qr": "adapt16",
}
ARCHIVE = {"qa": "ucsx", "ql": "x", "qr": "x"}
PARENTS = {
    "original": old_labels()["adapt2_2338"],
    "original_qat": old_labels()["qat_adapt2_2338"],
    "w8": BASE,
    "qa0v": "qa0vb_qa0vs_qa0vt_w8",
}


def origin(k):
    if k in (PARENTS["original"], PARENTS["original_qat"]):
        return PREVIOUS
    return study(TAG) if k in PARENTS.values() else ROOT


def before():
    return {k: f"{m}_t3_t3_w8" for k, m in PTQ.items()}


def child(prefix):
    return "_".join([prefix + "v" + z for z in "bst"] + ["w8"])


def compressed(prefix, format_name):
    return prefix + format_name + "6_" + child(prefix).split("_", 1)[1]


def labels():
    return {
        **before(),
        **{p: child(p) for p in TRAIN},
        **{
            p + "_" + v: compressed(p, v) for p, kinds in ARCHIVE.items() for v in kinds
        },
    }


def identity():
    calibration()
    files = ["scale6_codec.py", "scale6_data.py", "scale6_fit.py"]
    return {
        "parent": digest(PREVIOUS / "fit.json"),
        "t3": read(study(TAG) / "bank/t3/spec.json")["sha256"],
        "sources": {n: digest(Path(__file__).with_name(n)) for n in files},
    }


def validate(fields, bits, shape):
    if bits == 2 and fields["codec"].item() == JOINT:
        return decode_groups(fields, math.prod(shape))
    return check(fields, bits, shape)


class ScaleBank(Bank):
    minimum_bits = 2

    def __init__(self):
        super().__init__(TAG)
        self.data("t3")
        self.store = ROOT / "bank"
        self.store.mkdir(exist_ok=True, parents=True)

    def save(self, m, *args, **kwargs):
        if m in self.cache or (ROOT / "finalists.json").exists():
            raise ValueError("Closed scale calibration")
        with patch.object(storage, "validate", validate):
            return super().save(m, *args, **kwargs)


@contextmanager
def decoding():
    with (
        patch.object(bitstorage, "decode_groups", decode_groups),
        patch.object(integer_ops, "decode_groups", decode_groups),
    ):
        yield
