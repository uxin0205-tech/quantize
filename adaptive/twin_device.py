"""Read two alternating gains and two selectors without expanding them in device storage."""

import math

import numpy as np
import torch
import triton
import triton.language as tl

if __package__:
    from .twin_codec import HEAD, TWIN
    from .twin_codec import decode_groups as cpu_reference
    from .two_device import attach as normal_attach
    from .two_device import decode_groups as normal_decode
    from .two_device import read_weight, take
else:
    from twin_codec import HEAD, TWIN
    from twin_codec import decode_groups as cpu_reference
    from two_device import attach as normal_attach
    from two_device import decode_groups as normal_decode
    from two_device import read_weight, take


def decode_groups(fields, size):
    if "codec" not in fields or fields["codec"].item() != TWIN:
        return normal_decode(fields, size)
    if not 0 < size < 1 << 28 or cpu_reference(fields, size)["grid"].size != size:
        raise ValueError("Invalid paired archive")
    return fields


def attach(op, data, shape, direction):
    if "codec" not in data or data["codec"].item() != TWIN:
        return normal_attach(op, data, shape, direction)
    n, part = 1, 0
    count = math.prod(shape)
    if direction is not None:
        n, rows, width = shape
        shape = (rows, width)
        part = direction
    groups = data["mult"].size - HEAD
    if groups % n or not 0 <= part < n or count % (2 * groups):
        raise ValueError("Direction bisects a multiplier pair")
    op.wbits = 2
    op.wbook = HEAD
    op.wg = count // (2 * groups)
    payload = [
        data["alphabet"],
        data["mult"][:HEAD],
        take(data["stream"], count, 2, n, part),
        take(data["choice"], groups, 2, n, part),
    ]
    op.q = torch.from_numpy(np.concatenate(payload)).cuda()
    op.mul = torch.from_numpy(data["mult"][HEAD:].reshape(n, -1)[part]).cuda()
    return shape


@triton.jit
def read_pair(Q, MULT, index, mask, WB: tl.constexpr, BOOK: tl.constexpr, WG, COUNT):
    if WB == 2 and BOOK == 128:
        block = index // WG
        pair = block >> 1
        half = block & 1
        word = tl.load(MULT + pair, mask, 0).to(tl.int32)
        scale = tl.load(Q + 16 + 2 * (word & 63) + half, mask, 0).to(tl.int32)
        start = 144 + ((COUNT + 3) >> 2)
        right = tl.load(Q + start + (pair >> 2), mask, 0).to(tl.int32)
        which = tl.where(half == 0, word >> 6, right >> ((pair & 3) * 2)) & 3
        stream = tl.load(Q + 144 + (index >> 2), mask, 0).to(tl.int32)
        idx = (stream >> ((index & 3) * 2)) & 3
        weight = tl.load(Q + which * 4 + idx, mask, 0).to(tl.int32)
        return weight, scale
    else:
        scale = tl.load(MULT + index // WG, mask, 0).to(tl.int32)
        return read_weight(Q, index, mask, WB, BOOK, WG, COUNT), scale
