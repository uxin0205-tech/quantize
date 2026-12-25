"""Keep all candidate weights and scores for the four-value experiment separate."""

import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import bitstorage
import integer_ops
from region_layout import read

from . import storage
from .data import digest, study
from .m04_data import TAG
from .storage import Bank, validate
from .two_codec import TERNARY, TWO, decode_groups

ROOT = study(TAG) / "two_bit"
ZONES = ("backbone", "ss2d", "transformer")
METHODS = {
    "tri2": "T",
    "zero2": "Z",
    "dense2": "D",
    "flip2": "ZR",
    "tails2": "DH",
    "raw2": "ZRDH",
    "adapt2": "ZRDH",
}


def key(m):
    return "_".join([m] * 3 + ["w8"])


def initial():
    rows = {m: key(m) for m in METHODS}
    for m in ("dense2", "adapt2"):
        rows[m + "_3228"] = "t3_" + m + "_" + m + "_w8"
        rows[m + "_2338"] = m + "_t3_t3_w8"
    return rows


def tuning():
    return {
        "zd": "dense2",
        "zw": "raw2",
        "za": "adapt2",
        "zb": "adapt2_3228",
        "zc": "adapt2_2338",
    }


def trained(prefix):
    return "_".join([prefix + "v" + x for x in "bst"] + ["w8"])


def labels():
    return {**initial(), **{"qat_" + m: trained(code) for code, m in tuning().items()}}


def singles():
    rows = {}
    for j, z in enumerate(ZONES):
        row = key("dense2").split("_")
        row[j] = "adapt2"
        rows["only_" + z] = "_".join(row)
    return rows


def check(fields, bits, shape):
    if bits != 2:
        return validate(fields, bits, shape)
    if int(fields["codec"].item()) not in (TERNARY, TWO):
        raise ValueError("Expected four-value table")
    result = decode_groups(fields, math.prod(shape))
    if result["grid"].size != math.prod(shape):
        raise ValueError("Incorrect two-bit matrix")
    return result


class TwoBank(Bank):
    minimum_bits = 2

    def __init__(self):
        super().__init__(TAG)
        self.data("t3")
        self.store = ROOT / "bank"
        self.store.mkdir(parents=True, exist_ok=True)

    def save(self, m, *args, **kwargs):
        if (ROOT / "finalists.json").exists() or m in self.cache:
            raise ValueError("Frozen two-bit archive")
        with patch.object(storage, "validate", check):
            return super().save(m, *args, **kwargs)


@contextmanager
def decoding():
    with (
        patch.object(bitstorage, "decode_groups", decode_groups),
        patch.object(integer_ops, "decode_groups", decode_groups),
    ):
        yield


def identity():
    root = study(TAG)
    names = ["two_codec.py", "two_data.py", "two_fit.py"]
    return {
        "primary": digest(root / "locked.json"),
        "t3": read(root / "bank/t3/spec.json")["sha256"],
        "calibration": digest(root / "moments_1220/summary.json"),
        "sources": {f: digest(Path(__file__).with_name(f)) for f in names},
    }
