"""GPU-resident 2-bit indices and 0/1/2-bit table selectors for M04 projections."""

import math

import numpy as np
import torch
import triton
import triton.language as tl

from bitstorage import pack, unpack

if __package__:
    from .resident_codec import attach as normal_attach
    from .resident_codec import decode_groups as normal_decode
    from .resident_codec import read_weight as normal_read
    from .two_codec import TERNARY, TWO
    from .two_codec import decode_groups as cpu_reference
else:
    from resident_codec import attach as normal_attach
    from resident_codec import decode_groups as normal_decode
    from resident_codec import read_weight as normal_read
    from two_codec import TERNARY, TWO
    from two_codec import decode_groups as cpu_reference


def decode_groups(fields, size):
    if "codec" not in fields or fields["codec"].item() not in (TWO, TERNARY):
        return normal_decode(fields, size)
    # Validate length, table order, reserved codes and trailing padding on the host.
    if size <= 0 or size >= 1 << 28 or cpu_reference(fields, size)["grid"].size != size:
        raise ValueError("Invalid matrix")
    return fields


def take(buf, count, bits, n, part):
    length = count // n
    if length * bits % 8 == 0 or n == 1:
        return buf.reshape(n, -1)[part]
    x = unpack(buf, count, bits).reshape(n, length)[part]
    if bits == 1:
        return np.packbits(x, bitorder="little").view(np.int8)
    return pack(x, bits)


def attach(op, data, shape, direction):
    if "codec" not in data or data["codec"].item() not in (TWO, TERNARY):
        return normal_attach(op, data, shape, direction)
    total = math.prod(shape)
    count = data["mult"].size
    n, part = 1, 0
    if direction is not None:
        n, r, c = shape
        shape = (r, c)
        part = direction
    if count % n or not 0 <= part < n:
        raise ValueError("Direction cuts a group")
    table = data["alphabet"]
    op.wbook = len(table) // 4
    op.wbits = 2
    op.wg = total // count
    payload = [table, take(data["stream"], total, 2, n, part)]
    if op.wbook > 1:
        payload.append(take(data["choice"], count, op.wbook.bit_length() - 1, n, part))
    op.q = torch.from_numpy(np.concatenate(payload)).cuda()
    op.mul = torch.from_numpy(data["mult"].reshape(n, -1)[part]).cuda()
    return shape


@triton.jit
def read_weight(Q, index, mask, WB: tl.constexpr, BOOK: tl.constexpr, WG, COUNT):
    if WB == 2:
        offset: tl.constexpr = BOOK * 4
        b = tl.load(Q + offset + (index >> 2), mask, 0).to(tl.int32)
        idx = (b >> ((index & 3) * 2)) & 3
        if BOOK > 1:
            group = index // WG
            start = offset + ((COUNT + 3) >> 2)
            if BOOK == 2:
                word = tl.load(Q + start + (group >> 3), mask, 0).to(tl.int32)
                which = (word >> (group & 7)) & 1
            else:
                word = tl.load(Q + start + (group >> 2), mask, 0).to(tl.int32)
                which = (word >> ((group & 3) * 2)) & 3
            idx += which * 4
        return tl.load(Q + idx, mask, 0).to(tl.int32)
    else:
        return normal_read(Q, index, mask, WB, BOOK)
