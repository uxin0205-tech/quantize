"""Integer-only M04 weight decoder, including explicit or index-derived table signs."""

import numpy as np

from bitstorage import TABLE_TAG, unpack
from bitstorage import decode_groups as original

# T and O use the unchanged table codec. X has one bit per group, Y reuses index parity.
EXPLICIT = 64
IMPLICIT = 80


def decode_groups(fields, size):
    tag = int(fields["codec"].item()) if "codec" in fields else 0
    if tag < EXPLICIT:
        return original(fields, size)
    mode, b = divmod(tag, 16)
    mode *= 16
    if mode not in (EXPLICIT, IMPLICIT) or b not in (3, 4):
        raise ValueError("Unknown mirrored weight format")
    entries = {"stream", "codec", "mult", "shift", "alphabet"}
    if mode == EXPLICIT:
        entries.add("directions")
    if set(fields) != entries:
        raise ValueError("Unexpected orientation metadata")
    if any(v.dtype != np.int8 for v in fields.values()):
        raise TypeError("Expected signed byte storage")
    if fields["codec"].shape != (1,) or fields["shift"].shape != (1,):
        raise ValueError("Non-scalar metadata")
    groups = len(fields["mult"])
    if fields["mult"].shape != (groups,) or not groups or not size or size % groups:
        raise ValueError("Group sizes")
    data = dict(fields)
    if mode == EXPLICIT:
        reverse = unpack(data.pop("directions"), groups, 1)
    else:
        idx = unpack(data["stream"], size, b).reshape(groups, -1)
        reverse = np.bitwise_xor.reduce(idx, axis=1) & 1
    data["codec"] = np.array([TABLE_TAG + b], np.int8)
    result = original(data, size)
    # The reference decoder rejects -128, so inversion cannot overflow.
    grid = result["grid"]
    grid[reverse != 0] *= -1
    return result
