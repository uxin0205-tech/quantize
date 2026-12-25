"""Frozen four-region experiments on adjacent half groups under four megabytes."""

import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import bitstorage
import integer_ops

from . import storage
from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .storage import Bank
from .twin_codec import TWIN, decode_groups
from .two_data import ROOT as PREVIOUS
from .two_data import check, trained
from .two_data import labels as before
from .two_study import calibration

ROOT = study(TAG) / "twin"
CONTROLS = {
    "w8": BASE,
    "original": before()["adapt2"],
    "original_qat": before()["qat_adapt2"],
    "qat_2338": before()["qat_adapt2_2338"],
}
TUNES = {"ts": "same", "th": "half", "tx": "x", "ty": "qh_x"}


def source(k):
    if k == BASE:
        return study(TAG)
    return PREVIOUS if k in CONTROLS.values() else ROOT


def model(name):
    return "_".join([name] * 3 + ["w8"])


def labels():
    return {
        "same": model("same2"),
        "half": model("half2"),
        **{k: model("hp" + k + "2") for k in "ivmx"},
        "qs": trained("ts"),
        "qh": trained("th"),
        **{"qh_" + k: model("ht" + k + "2") for k in "ivmx"},
        "shared": model("hst2"),
        "reshared": model("hrt2"),
    }


def validate(fields, bits, shape):
    if bits == 2 and fields["codec"].item() == TWIN:
        return decode_groups(fields, math.prod(shape))
    return check(fields, bits, shape)


class TwinBank(Bank):
    minimum_bits = 2

    def __init__(self):
        super().__init__(TAG)
        self.store = ROOT / "bank"
        self.store.mkdir(exist_ok=True, parents=True)

    def save(self, m, *args, **kwargs):
        if m in self.cache or (ROOT / "finalists.json").exists():
            raise ValueError("Frozen paired multiplier experiment")
        with patch.object(storage, "validate", validate):
            return super().save(m, *args, **kwargs)


@contextmanager
def decoding():
    with (
        patch.object(bitstorage, "decode_groups", decode_groups),
        patch.object(integer_ops, "decode_groups", decode_groups),
    ):
        yield


def identity():
    calibration()
    files = ("twin_codec", "twin_data", "twin_fit", "scale6_nested")
    return {
        "source": {v: digest(Path(__file__).with_name(v + ".py")) for v in files},
        "adapt2": digest(PREVIOUS / "bank/adapt2/ints.npz"),
        "calibration": digest(PREVIOUS / "fit.json"),
    }
