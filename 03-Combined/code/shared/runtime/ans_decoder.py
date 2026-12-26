"""Integer-only byte reconstruction of a distribution-coded group_v1 weight payload."""

import math
import struct
import zlib

import numpy as np

MAGIC = b"QMS1"
R = 12
TOTAL = 1 << R
LOW = 1 << 16
ENTRY = struct.Struct("<HHBB")
PREFIX = struct.Struct("<4sBHII")
STEP_LANES = 256
INDEX_LANES = 1024


def widths(items):
    by_zone = np.zeros(4, dtype=np.int64)
    for _, _, z, b in items:
        if z >= 4 or b < 2 or b > 8 or by_zone[z] not in (0, b):
            raise ValueError("Expected exactly one width per zone")
        by_zone[z] = b
    if not by_zone.all():
        raise ValueError("Missing matrices")
    return 1 << by_zone


def layout(header, items):
    entries = {r["key"]: math.prod(r["shape"]) for r in header["entries"]}
    arrays = header["arrays"]
    used = set()
    sections = []
    for qi, mi, z, b in items:
        if max(qi, mi) >= len(arrays) or qi == mi or used.intersection((qi, mi)):
            raise ValueError("Inconsistent array directory")
        used.update((qi, mi))
        qname, dtype, qshape = arrays[qi]
        sname, stype, sshape = arrays[mi]
        prefix, attr = qname.split("_", 1)
        n = entries[prefix]
        g = math.prod(sshape)
        if (
            dtype != "|i1"
            or stype != dtype
            or sname != prefix + "_mult"
            or attr != ("grid" if b == 8 else "stream")
            or n < 1
            or (n * b + 7) // 8 != math.prod(qshape)
            or g < 1
            or n % g
        ):
            raise ValueError("Matrix storage dimensions differ")
        sections.append((qi, mi, z, b, n, g))
    return sections


def step_context(sections):
    return np.repeat(
        np.array([z for _, _, z, _, _, _ in sections], np.uint8),
        [g for *_, g in sections],
    )


def index_context(sections, scales, classes):
    result = []
    off = 0
    for _, _, z, _, n, g in sections:
        if classes == 1:
            result.append(np.full(n, z, dtype=np.uint8))
        else:
            m = scales[off : off + g].view(np.int8).astype(np.int32)
            step = np.where(m < 0, -m, m * 16)
            if (step < 1).any() or (m == -128).any():
                raise ValueError("Invalid group multiplier")
            count = np.bincount(step)
            # Midranks keep all groups with the same magnitude together.
            rank = ((2 * count.cumsum() - count) * classes // (2 * g))[step]
            result.append(np.repeat((z * classes + rank).astype(np.uint8), n // g))
        off += g
    if off != len(scales):
        raise ValueError("Wrong multiplier count")
    return np.concatenate(result)


def decode(stream, contexts, sizes, lanes):
    """Interleaved word rANS. Each update pulls at most one 16-bit word per lane."""
    count = int(sum(sizes))
    min_bytes = 2 * count + 4 * lanes
    if len(stream) < min_bytes or len(stream) % 2 or contexts.max() >= len(sizes):
        raise ValueError("Invalid rANS stream")
    raw = np.frombuffer(stream, dtype="<u2", count=count)
    lookup = []
    start = 0
    for n in sizes:
        freq = raw[start : start + n].astype(np.int64)
        if freq.sum() != TOTAL:
            raise ValueError("Bad rANS normalization")
        cdf = freq.cumsum() - freq
        t = np.stack([np.arange(n), freq, cdf], axis=-1)
        lookup.append(np.repeat(t, freq, axis=0))
        start += n
    lut = np.concatenate(lookup).T.copy()
    state = np.frombuffer(stream, dtype="<u4", count=lanes, offset=2 * count).astype(
        np.int64
    )
    if (state < LOW).any():
        raise ValueError("Truncated initial state")
    words = np.frombuffer(stream, dtype="<u2", offset=min_bytes)
    output = np.empty(len(contexts), np.uint8)
    used = 0
    for j in range(0, len(output), lanes):
        group = contexts[j : j + lanes].astype(np.int64)
        x = state[: len(group)]
        idx = x & (TOTAL - 1)
        code, freq, base = lut[:, (group << R) + idx]
        output[j : j + len(group)] = code
        x[:] = freq * (x >> R) + idx - base
        refill = x < LOW
        amount = int(refill.sum())
        if used + amount > len(words):
            raise ValueError("Missing renormalization words")
        x[refill] = (x[refill] << 16) + words[used : used + amount]
        used += amount
    if used != len(words) or (state != LOW).any():
        raise ValueError("rANS stream does not terminate")
    return output


def recover(blob, header):
    view = memoryview(blob)
    if len(view) < PREFIX.size:
        raise ValueError("Missing archive")
    magic, classes, qty, mbytes, qbytes = PREFIX.unpack_from(view)
    if (
        magic != MAGIC
        or classes not in (1, 4)
        or not 1 <= qty <= len(header["entries"])
    ):
        raise ValueError("Invalid compressed model")
    end = PREFIX.size + qty * ENTRY.size
    if end + mbytes + qbytes >= len(view):
        raise ValueError("Truncated payload")
    items = list(ENTRY.iter_unpack(view[PREFIX.size : end]))
    levels = widths(items)
    sections = layout(header, items)
    scales = decode(
        view[end : end + mbytes], step_context(sections), [256] * 4, STEP_LANES
    )
    end += mbytes
    contexts = index_context(sections, scales, classes)
    indices = decode(
        view[end : end + qbytes], contexts, np.repeat(levels, classes), INDEX_LANES
    )
    pieces = [None] * len(header["arrays"])
    a = b = 0
    for qi, mi, _, bits, n, g in sections:
        q = indices[a : a + n]
        if bits == 8:
            packed = q
        else:
            packed = np.packbits(
                (q[:, None] >> np.arange(bits, dtype=np.uint8)) & 1, bitorder="little"
            )
        pieces[qi] = packed.tobytes()
        pieces[mi] = scales[b : b + g].tobytes()
        a += n
        b += g
    other = {
        i: np.dtype(t).itemsize * math.prod(shape)
        for i, (_, t, shape) in enumerate(header["arrays"])
        if pieces[i] is None
    }
    expected = sum(other.values())
    reader = zlib.decompressobj()
    raw = reader.decompress(view[end + qbytes :], expected + 1)
    if (
        len(raw) != expected
        or not reader.eof
        or reader.unused_data
        or reader.unconsumed_tail
    ):
        raise ValueError("Non-matrix byte count differs")
    offset = 0
    for i, length in other.items():
        pieces[i] = raw[offset : offset + length]
        offset += length
    return b"".join(pieces)
