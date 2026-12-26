"""A separate M04 study with a fixed decoder and read-only access to baseline weights."""

import math
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import bitstorage
import integer_ops
from region_layout import read

from . import storage
from .data import digest, study
from .m04_data import TAG
from .mirror_codec import EXPLICIT, IMPLICIT, decode_groups
from .storage import Bank
from .storage import validate as original_check

ROOT = study(TAG) / "mirror"
MODES = ("o", "x", "y")
ZONES = ("backbone", "ss2d", "transformer")
BASE = "w8_w8_w8_w8"


def key(mode, b):
    return "_".join([mode + str(b)] * 3 + ["w8"])


def tuned(mode):
    prefix = "qa0" if mode == "t" else "mir" + mode
    return "_".join([prefix + "v" + c for c in "bst"] + ["w8"])


def primary():
    return [key(m, b) for b in (3, 4) for m in ("t", *MODES)] + [
        tuned(m) for m in ("t", *MODES)
    ]


def singles():
    for b in (3, 4):
        for i in range(3):
            fields = key("o", b).split("_")
            fields[i] = "y" + str(b)
            yield "_".join(fields)


def check_matrix(fields, depth, shape):
    if "codec" not in fields or int(fields["codec"][0]) < EXPLICIT:
        return original_check(fields, depth, shape)
    if int(fields["codec"][0]) not in (EXPLICIT + depth, IMPLICIT + depth):
        raise ValueError("Wrong mirrored width")
    v = decode_groups(fields, math.prod(shape))
    if (
        set(v) != {"mult", "grid", "shift", "tail"}
        or v["tail"].size
        or (v["grid"] == -128).any()
        or np.isin(v["mult"], [0, -128]).any()
    ):
        raise ValueError("Unexpected mirrored payload")
    return v


class MirrorBank(Bank):
    def __init__(self):
        super().__init__(TAG)
        # Materialize read-only reference data before separating the storage.
        for name in ("t3", "t4", *tuned("t").split("_")[:3]):
            self.data(name)
        self.store = ROOT / "bank"
        self.store.mkdir(parents=True, exist_ok=True)

    def save(self, m, *args, **kwargs):
        if (ROOT / "locked.json").exists() or m in self.cache:
            raise ValueError("Original and evaluated weights are immutable")
        with patch.object(storage, "validate", check_matrix):
            return super().save(m, *args, **kwargs)


@contextmanager
def decoding():
    # Only research processes need this binding. The standalone package imports
    # the extension directly. Restore both aliases at the end of this context.
    with (
        patch.object(bitstorage, "decode_groups", decode_groups),
        patch.object(integer_ops, "decode_groups", decode_groups),
    ):
        yield


def identity():
    from pathlib import Path

    files = ("mirror_codec.py", "mirror_fit.py", "mirror_data.py")
    return {
        "primary": digest(study(TAG) / "locked.json"),
        "moments": digest(study(TAG) / "moments_1220/summary.json"),
        "sources": {k: digest(Path(__file__).with_name(k)) for k in files},
        "widths": {
            m: read(study(TAG) / "bank" / m / "spec.json")["sha256"]
            for m in ("t3", "t4")
        },
    }
