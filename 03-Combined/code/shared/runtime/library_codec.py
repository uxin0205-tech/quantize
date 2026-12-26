"""Side information for the original variable-cardinality M04 codebooks."""

import numpy as np

from bitstorage import unpack


def basic_selector(key, mult, side):
    tag = side[key + "_codec"][0]
    size = len(side[key + "_alphabet"])
    raw = side.get(key + "_choice")
    if tag not in (97, 98) or (tag == 97 and size != 4):
        raise ValueError("Invalid two-bit table")
    if size == 4 and raw is None:
        return mult, np.zeros(len(mult), dtype=np.uint8)
    if size not in (8, 16) or raw is None:
        raise ValueError("Invalid table selector")
    return mult, unpack(np.frombuffer(raw, np.int8), len(mult), 1 if size == 8 else 2)
