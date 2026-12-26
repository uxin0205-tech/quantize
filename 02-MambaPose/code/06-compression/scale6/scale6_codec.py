"""One byte per group. Two high bits choose the grid and six select a multiplier."""

import numpy as np

from bitstorage import pack

if __package__:
    from .two_codec import TWO
    from .two_codec import decode_groups as full
else:
    from two_codec import TWO
    from two_codec import decode_groups as full

JOINT = 99


def values(m):
    t = m.astype(np.int32)
    return np.where(t < 0, -t, t * 16)


def unpack_byte(fields):
    if fields.keys() != {
        "codec",
        "palette",
        "alphabet",
        "mult",
        "shift",
        "stream",
    } or any(v.dtype != np.int8 or v.ndim != 1 for v in fields.values()):
        raise ValueError("Malformed multiplier archive")
    palette = fields["palette"]
    if (
        fields["codec"].shape != (1,)
        or int(fields["codec"].item()) != JOINT
        or palette.shape != (64,)
        or np.isin(palette, [-128, 0]).any()
        or (np.diff(values(palette)) <= 0).any()
        or fields["alphabet"].shape != (16,)
        or not fields["mult"].size
    ):
        raise ValueError("Invalid six-bit multiplier table")
    ids = fields["mult"].view(np.uint8)
    raw = dict(fields)
    del raw["palette"]
    raw["mult"] = palette[ids & 63]
    raw["choice"] = pack(ids >> 6, 2)
    raw["codec"] = np.array([TWO], dtype=np.int8)
    return raw


def decode_groups(fields, size):
    if "codec" in fields and int(fields["codec"].item()) == JOINT:
        fields = unpack_byte(fields)
    return full(fields, size)
