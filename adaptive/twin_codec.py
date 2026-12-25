"""Read a six-bit pair of scales and two independent two-bit selectors."""

import numpy as np

from bitstorage import pack, unpack

if __package__:
    from .two_codec import TWO
    from .two_codec import decode_groups as full
else:
    from two_codec import TWO
    from two_codec import decode_groups as full

TWIN = 100
HEAD = 128


def unpack_pair(fields):
    if set(fields) != {"codec", "alphabet", "mult", "shift", "stream", "choice"} or any(
        v.dtype != np.int8 or v.ndim != 1 for v in fields.values()
    ):
        raise ValueError("Malformed paired multiplier fields")
    raw = fields["mult"]
    if (
        fields["codec"].shape != (1,)
        or int(fields["codec"][0]) != TWIN
        or raw.size <= HEAD
        or fields["alphabet"].size != 16
        or np.isin(raw[:HEAD], [-128, 0]).any()
    ):
        raise ValueError("Invalid table or empty stream")
    table = raw[:HEAD].reshape(64, 2)
    word = raw[HEAD:].view(np.uint8)
    ids = word & 63
    selectors = np.stack([word >> 6, unpack(fields["choice"], len(word), 2)], axis=1)
    return dict(
        fields,
        codec=np.array([TWO], np.int8),
        mult=table[ids].flatten(),
        choice=pack(selectors, 2),
    )


def decode_groups(fields, size):
    if "codec" in fields and int(fields["codec"].item()) == TWIN:
        fields = unpack_pair(fields)
    return full(fields, size)
