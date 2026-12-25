"""Keep the weight streams in device memory. Decode individual values in registers."""

import math

import numpy as np
import torch
import triton
import triton.language as tl

from bitstorage import TABLE_TAG, pack, unpack
from bitstorage import decode_groups as expand


def decode_groups(fields, size):
    """Preserve packed data after validating it with the original CPU reference."""
    if "codec" not in fields:
        return expand(fields, size)
    raw = int(fields["codec"].item())
    bits = raw - TABLE_TAG if raw >= TABLE_TAG else raw
    if bits not in (3, 4, 5, 6, 7) or any(q.dtype != np.int8 for q in fields.values()):
        raise ValueError("Incompatible packed matrix")
    expected = {"codec", "shift", "mult", "stream"}
    if raw >= TABLE_TAG:
        expected.add("alphabet")
    if (
        fields.keys() != expected
        or fields["shift"].shape != (1,)
        or fields["codec"].shape != (1,)
        or fields["mult"].ndim != 1
        or not fields["mult"].size
        or size % fields["mult"].size
        or not 0 < size < (1 << 28)
        or np.isin(fields["mult"], [0, -128]).any()
    ):
        raise ValueError("Invalid packed matrix fields")
    # No expanded grid is transferred. The validation array dies on return.
    check = expand(fields, size)
    if check["tail"].size or np.any(check["grid"] == -128):
        raise ValueError("Escapes are not supported")
    return dict(fields, bits_per_index=bits)


def codes(data, shape, direction):
    """Return one contiguous stream prefixed by its small integer table, if present."""
    count = math.prod(shape)
    partitions = 1
    part = 0
    if direction is not None:
        partitions, n, c = shape
        shape = (n, c)
        part = direction
    total = data["mult"].size
    if (
        not (0 <= part < partitions)
        or total % partitions
        or count % total
        or data["mult"].ndim != 1
    ):
        raise ValueError("Direction/group layout mismatch")
    mult = data["mult"].reshape(partitions, -1)[part]
    span = count // total
    bits = data.get("bits_per_index", 8)
    if bits == 8:
        if data["tail"].size or np.any(data["grid"] == -128) or not np.all(mult):
            raise ValueError("Unexpected uncompressed lattice")
        return shape, data["grid"].reshape(partitions, -1)[part], mult, span, 8, False
    amount = count // partitions
    nbits = amount * bits
    if partitions == 1:
        buf = data["stream"]
    elif nbits % 8 == 0:
        buf = data["stream"].reshape(partitions, -1)[part]
    else:
        # A split inside a byte must not carry bits from the next scan direction.
        ids = unpack(data["stream"], count, bits).reshape(partitions, amount)[part]
        buf = pack(ids, bits)
    if buf.size != (nbits + 7) // 8:
        raise ValueError("Unexpected packed size")
    if "alphabet" in data:
        buf = np.concatenate((data["alphabet"], buf))
    return shape, buf, mult, span, bits, "alphabet" in data


def attach(op, data, shape, direction):
    shape, q, m, op.wg, op.wbits, op.wbook = codes(data, shape, direction)
    op.q = torch.from_numpy(q).cuda()
    op.mul = torch.from_numpy(m).cuda()
    return shape


@triton.jit
def read_weight(Q, index, mask, WB: tl.constexpr, BOOK: tl.constexpr):
    if WB == 8:
        return tl.load(Q + index, mask, 0).to(tl.int32)
    else:
        head: tl.constexpr = (1 << WB) if BOOK else 0
        bit = index * WB
        addr = (bit >> 3) + head
        shift = bit & 7
        lo = tl.load(Q + addr, mask, 0).to(tl.int32) & 255
        if WB == 4:
            code = (lo >> shift) & 15
        else:
            hi = tl.load(Q + addr + 1, mask & (shift + WB > 8), 0).to(tl.int32) & 255
            code = ((lo | (hi << 8)) >> shift) & ((1 << WB) - 1)
        if BOOK:
            return tl.load(Q + code, mask, 0).to(tl.int32)
        else:
            half: tl.constexpr = 1 << (WB - 1)
            return (code ^ half) - half
