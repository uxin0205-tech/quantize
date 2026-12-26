"""Strict integer products with the existing explicit or parity-derived mirror sign."""

import numpy as np
import torch
import triton
import triton.language as tl

from bitstorage import unpack

if __package__:
    from . import mirror_codec as mirror
    from . import resident_codec as standard
else:
    import mirror_codec as mirror
    import resident_codec as standard


def decode_groups(fields, size):
    tag = int(fields["codec"].item()) if "codec" in fields else 0
    if tag < mirror.EXPLICIT:
        return standard.decode_groups(fields, size)
    # Validate the on-disk representation with the original CPU decoder.
    if (
        not 0 < size < 1 << 28
        or mirror.decode_groups(fields, size)["grid"].size != size
    ):
        raise ValueError("Invalid orientation data")
    width = tag & 15
    groups = fields["mult"].size
    if tag - width == mirror.EXPLICIT:
        signs = unpack(fields["directions"], groups, 1)
    else:
        codes = unpack(fields["stream"], size, width).reshape(groups, -1)
        signs = (codes.sum(axis=1) & 1).astype(np.uint8)
    return {**fields, "signs": signs, "bits_per_index": width}


LAYOUTS = ("bitmap", "table", "auto")
LAYOUT = "auto"


def signs_and_steps(mult, flags, mode):
    if (
        mode not in LAYOUTS
        or mult.dtype != np.int8
        or mult.ndim != 1
        or flags.shape != mult.shape
        or not np.isin(flags, [0, 1]).all()
        or np.isin(mult, [0, -128]).any()
    ):
        raise ValueError("Invalid signed scale layout")
    empty = np.empty(0, dtype=np.int8)
    if mode == "auto" and not flags.any():
        return 1, mult, empty
    high = flags.astype(np.uint8) << 7
    if mode == "auto" and (mult > 0).all():
        return 3, (mult.view(np.uint8) | high).view(np.int8), empty
    bitmap = np.packbits(flags, bitorder="little").view(np.int8)
    if mode != "bitmap":
        palette, ids = np.unique(mult, return_inverse=True)
        if len(palette) <= 128 and (mode == "table" or len(palette) < len(bitmap)):
            words = (ids.reshape(-1).astype(np.uint8) | high).view(np.int8)
            return 4, words, palette
    return 2, mult, bitmap


def codes(data, shape, direction, mode=None):
    """Each SS2D scan gets its own packed sign bits, including partial bytes."""
    s, q, m, span, bits, book = standard.codes(data, shape, direction)
    if "signs" in data:
        if not book or bits not in (3, 4):
            raise ValueError("Unsupported orientation")
        n, idx = (1, 0) if direction is None else (shape[0], direction)
        flags = data["signs"].reshape(n, -1)[idx]
        if flags.size != m.size:
            raise ValueError("One direction per multiplier")
        book, m, extra = signs_and_steps(m, flags, LAYOUT if mode is None else mode)
        if extra.size:
            q = np.concatenate((q, extra))
    return s, q, m, span, bits, book


def attach(op, data, shape, direction):
    size, q, m, op.wg, op.wbits, op.wbook = codes(data, shape, direction)
    op.q = torch.from_numpy(q).cuda()
    op.mul = torch.from_numpy(m).cuda()
    return size


read_weight = standard.read_weight


@triton.jit
def read_combined(
    Q, MULT, index, mask, WB: tl.constexpr, BOOK: tl.constexpr, WG: tl.constexpr, COUNT
):
    group = index // WG
    mult = tl.load(MULT + group, mask, 0).to(tl.int32)
    weight = read_weight(Q, index, mask, WB, BOOK != 0)
    if BOOK == 2:
        offset = (1 << WB) + ((COUNT * WB + 7) >> 3)
        flags = tl.load(Q + offset + (group >> 3), mask, 0).to(tl.int32)
        flipped = (flags >> (group & 7)) & 1
        weight = tl.where(flipped != 0, -weight, weight)
    elif BOOK == 3:
        weight = tl.where(mult < 0, -weight, weight)
        mult = mult & 127
    elif BOOK == 4:
        offset = (1 << WB) + ((COUNT * WB + 7) >> 3)
        weight = tl.where(mult < 0, -weight, weight)
        mult = tl.load(Q + offset + (mult & 127), mask, 0).to(tl.int32)
    return weight, mult
