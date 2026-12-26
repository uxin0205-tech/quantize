"""M04 two-bit matrices. All scales, codebooks, selectors and outputs are integers."""

import numpy as np

from bitstorage import decode_groups as ordinary
from bitstorage import unpack

TERNARY = 97
TWO = 98


def decode_groups(fields, size):
    if "codec" not in fields:
        return ordinary(fields, size)
    tag = int(fields["codec"].item())
    if tag not in (TERNARY, TWO):
        return ordinary(fields, size)
    expected = {"codec", "alphabet", "mult", "shift", "stream"}
    n = fields["alphabet"].size // 4
    if n > 1:
        expected.add("choice")
    if fields.keys() != expected or any(
        a.dtype != np.int8 or a.ndim != 1 for a in fields.values()
    ):
        raise ValueError("Invalid integer fields")
    mult = fields["mult"]
    groups = mult.size
    tab = fields["alphabet"]
    if (
        n not in (1, 2, 4)
        or len(tab) != 4 * n
        or not size
        or not groups
        or size % groups
        or fields["shift"].shape != (1,)
        or fields["codec"].shape != (1,)
        or np.isin(mult, [0, -128]).any()
        or (tab == -128).any()
    ):
        raise ValueError("Invalid grid parameters")
    table = tab.reshape(n, 4)
    if (table[:, 1:] <= table[:, :-1]).any():
        raise ValueError("Expected increasing codes")
    idx = unpack(fields["stream"], size, 2).reshape(groups, -1)
    if tag == TERNARY and (tab.tolist() != [-126, 0, 126, 127] or (idx == 3).any()):
        raise ValueError("Invalid ternary grid")
    if n > 1:
        which = unpack(fields["choice"], groups, n.bit_length() - 1)
        q = table[which[:, None], idx]
    else:
        q = tab[idx]
    return {
        "grid": q,
        "mult": mult,
        "tail": np.empty(0, dtype=np.int16),
        "shift": fields["shift"],
    }
