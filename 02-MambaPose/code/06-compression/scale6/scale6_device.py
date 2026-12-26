"""Decode an eight-bit joint selector directly in the signed integer CUDA product."""

import math

import numpy as np
import torch
import triton
import triton.language as tl

if __package__:
    from .scale6_codec import JOINT
    from .scale6_codec import decode_groups as cpu_reference
    from .two_device import attach as attach_full
    from .two_device import decode_groups as decode_full
    from .two_device import read_weight
else:
    from scale6_codec import JOINT
    from scale6_codec import decode_groups as cpu_reference
    from two_device import attach as attach_full
    from two_device import decode_groups as decode_full
    from two_device import read_weight


def decode_groups(fields, size):
    if "codec" not in fields or fields["codec"].item() != JOINT:
        return decode_full(fields, size)
    if not 0 < size < 1 << 28 or cpu_reference(fields, size)["grid"].size != size:
        raise ValueError("Malformed multiplier stream")
    return fields


def attach(op, data, shape, direction):
    if "codec" not in data or data["codec"].item() != JOINT:
        return attach_full(op, data, shape, direction)
    if direction is not None or len(shape) not in (2, 4):
        raise ValueError("Joint metadata only allowed on the backbone")
    op.wbits = 2
    op.wbook = 64
    op.wg = math.prod(shape) // data["mult"].size
    op.q = torch.from_numpy(
        np.concatenate([data["alphabet"], data["palette"], data["stream"]])
    ).cuda()
    op.mul = torch.from_numpy(data["mult"]).cuda()
    return shape


@triton.jit
def read_pair(Q, MULT, index, mask, WB: tl.constexpr, BOOK: tl.constexpr, WG, COUNT):
    byte = tl.load(MULT + index // WG, mask, 0).to(tl.int32)
    if WB == 2 and BOOK == 64:
        scale = tl.load(Q + 16 + (byte & 63), mask, 0).to(tl.int32)
        choices = ((byte >> 6) & 3) * 4
        stream = tl.load(Q + 80 + (index >> 2), mask, 0).to(tl.int32)
        code = (stream >> ((index & 3) * 2)) & 3
        weight = tl.load(Q + choices + code, mask, 0).to(tl.int32)
        return weight, scale
    else:
        return read_weight(Q, index, mask, WB, BOOK, WG, COUNT), byte
