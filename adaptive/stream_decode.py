"""Restore the complete integer network from one QMS2 file, including its lookup tables."""

import hashlib
import json
import math
import struct
import zlib

import numpy as np

if __package__:
    from .ans_decoder import ENTRY, INDEX_LANES, STEP_LANES, decode, widths
else:
    from ans_decoder import ENTRY, INDEX_LANES, STEP_LANES, decode, widths

MAGIC = b"QMS2"
# magic, ranks, per-matrix scale contexts, condition on W2 selector, reserved,
# matrix count, lengths for directory and coefficient streams
HEADER = struct.Struct("<4s4BH3I")
LENS = struct.Struct("<5I")
FILES = ("index.json", "sites.json", "tables.npz", "weights.bin")
MAX_METADATA = 8 << 20


def reject(value):
    raise TypeError(("Real-valued model metadata", value))


def header_of(buf):
    idx = json.loads(buf, parse_float=reject, parse_constant=reject)
    if (
        idx.get("model") not in ("s16", "m04")
        or idx.get("allow_tail", True)
        or idx["packing"] != "group_v1"
        or len(idx["region_policy"]) != 4
    ):
        raise ValueError("Wrong integer format")
    return idx


def split(buf, lengths):
    if sum(lengths) != len(buf) or any(n < 0 for n in lengths):
        raise ValueError("Wrong stream lengths")
    sections = []
    j = 0
    for n in lengths:
        sections.append(buf[j : j + n])
        j += n
    return sections


def expand(data):
    decoder = zlib.decompressobj()
    raw = decoder.decompress(data, MAX_METADATA + 1)
    if (
        len(raw) > MAX_METADATA
        or not decoder.eof
        or decoder.unused_data
        or decoder.unconsumed_tail
    ):
        raise ValueError("Invalid QMS2 metadata")
    return raw


def restore_lookup(table):
    # Difference two byte positions apart. This preserves the exact ZIP
    # container and works even when an NPY field starts at an odd offset.
    raw = np.frombuffer(table, dtype=np.uint8).copy()
    for i in (0, 1):
        raw[i::2] = np.cumsum(raw[i::2], dtype=np.uint8)
    return raw.tobytes()


def shape_info(idx, entries):
    if len(entries) > 256 or len(entries) > len(idx["entries"]):
        raise ValueError("Unexpected matrix count")
    widths(entries)
    sizes = {}
    for k, t, shape in idx["arrays"]:
        if (
            k in sizes
            or t not in ("|i1", "<i2")
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError("Invalid array")
        sizes[k] = math.prod(shape) * (1 if t == "|i1" else 2)
    if not 0 < sum(sizes.values()) <= 64 << 20:
        raise ValueError("Incorrect model size")
    shapes = {r["key"]: math.prod(r["shape"]) for r in idx["entries"]}
    names = list(sizes)
    used = set()
    rows = []
    for q, m, z, b in entries:
        if (
            max(q, m) >= len(names)
            or q == m
            or q in used
            or m in used
            or idx["arrays"][q][1] != "|i1"
            or idx["arrays"][m][1] != "|i1"
        ):
            raise ValueError("Duplicate or invalid matrix fields")
        used.update((q, m))
        prefix = names[q].split("_", 1)[0]
        n = shapes[prefix]
        key = prefix + ("_grid" if b == 8 else "_stream")
        if (
            names[q] != key
            or names[m] != prefix + "_mult"
            or n <= 0
            or sizes[key] != (n * b + 7) // 8
            or sizes[names[m]] <= 0
        ):
            raise ValueError("Misaligned matrix")
        rows.append((prefix, z, b, n, sizes[names[m]]))
    if sum(r[3] for r in rows) > 32 << 20:
        raise ValueError("Too many coefficients")
    remaining = {k: s for i, (k, s) in enumerate(sizes.items()) if i not in used}
    return rows, remaining


def unpack_selector(raw, n):
    x = np.frombuffer(raw, dtype=np.uint8)
    if len(x) != (n + 3) // 4:
        raise ValueError("Incorrect selector length")
    return ((x[:, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3).reshape(-1)[:n]


def multiplier_info(key, bits, m, side):
    """Expose the multiplier and local two-bit table choice before decoding q."""
    if bits != 2:
        return m, None
    tag = side[key + "_codec"][0]
    if tag == 98:
        return m, unpack_selector(side[key + "_choice"], len(m))
    if tag == 99:
        table = np.frombuffer(side[key + "_palette"], np.uint8)
        if len(table) != 64:
            raise ValueError("Missing scale palette")
        return table[m & 63], m >> 6
    if tag != 100 or len(m) <= 128:
        raise ValueError("Wrong paired header")
    table = m[:128].reshape(64, 2)
    words = m[128:]
    right = unpack_selector(side[key + "_choice"], len(words))
    ids = np.stack([words >> 6, right], axis=1)
    return table[words & 63].ravel(), ids.ravel()


def multiplier_context(rows, local):
    keys = (
        np.arange(len(rows), dtype=np.uint8)
        if local
        else np.array([r[1] for r in rows], np.uint8)
    )
    return np.repeat(keys, [r[4] for r in rows]), [256] * (len(rows) if local else 4)


def alphabet_context(rows, scale, side, ranks, selectors):
    bits = {z: b for _, z, b, _, _ in rows}
    offsets = {}
    labels = []
    for z in range(4):
        # The small W8 readout never needs more than four scale classes.
        by_gain = min(ranks, 4) if bits[z] == 8 else ranks
        grids = 4 if selectors and bits[z] == 2 else 1
        offsets[z] = (len(labels), by_gain, grids)
        labels.extend([1 << bits[z]] * (by_gain * grids))
    if len(labels) > 256:
        raise ValueError("Too many contexts")
    j = 0
    contexts = []
    for k, z, b, n, g in rows:
        pos, h, c = offsets[z]
        raw, choice = multiplier_info(k, b, scale[j : j + g], side)
        j += g
        groups = len(raw)
        signed = raw.view(np.int8).astype(np.int32)
        if n % groups or (signed == 0).any() or (signed == -128).any():
            raise ValueError("Unusable group layout")
        amount = np.where(signed < 0, -signed, 16 * signed)
        count = np.bincount(amount)
        rank = ((2 * count.cumsum() - count) * h // (2 * groups))[amount]
        context = pos + rank * c + (choice if c > 1 else 0)
        contexts.append(np.repeat(context.astype(np.uint8), n // groups))
    if j != len(scale):
        raise ValueError("Unused gains")
    return np.concatenate(contexts), labels


def recover(blob):
    if not HEADER.size + 32 < len(blob) <= 72 << 20:
        raise ValueError("Unexpected stream size")
    body = memoryview(blob)[:-32]
    if hashlib.sha256(body).digest() != blob[-32:]:
        raise ValueError("QMS2 checksum failed")
    magic, ranks, local, selectors, zero, n, *lengths = HEADER.unpack_from(body)
    if (
        magic != MAGIC
        or ranks not in (1, 4, 8, 16)
        or local > 1
        or selectors > 1
        or zero
    ):
        raise ValueError("Wrong QMS2 parameters")
    aux, mstream, qstream = split(body[HEADER.size :], lengths)
    meta = expand(aux)
    if len(meta) < LENS.size:
        raise ValueError("Missing headers")
    lens = LENS.unpack_from(meta)
    index, sites, encoded, side, frequencies, items = split(
        meta[LENS.size :], [*lens, n * ENTRY.size]
    )
    header = header_of(index)
    out = {"index.json": index}
    if header["model"] == "m04":
        json.loads(sites, parse_float=reject, parse_constant=reject)
        out["sites.json"] = sites
        out["tables.npz"] = restore_lookup(encoded)
        for f in FILES[1:3]:
            if hashlib.sha256(out[f]).hexdigest() != header["table_checksums"][f]:
                raise ValueError("Changed lookup data")
    elif sites or encoded:
        raise ValueError("Extraneous lookup data")
    rows, other = shape_info(header, list(ENTRY.iter_unpack(items)))
    parts = dict(zip(other, split(side, other.values()), strict=True))
    mctx, msizes = multiplier_context(rows, local)
    k = 2 * sum(msizes)
    scale = decode(frequencies[:k] + mstream.tobytes(), mctx, msizes, STEP_LANES)
    qctx, qsizes = alphabet_context(rows, scale, parts, ranks, selectors)
    if len(frequencies) != k + 2 * sum(qsizes):
        raise ValueError("Incorrect frequency bytes")
    q = decode(frequencies[k:] + qstream.tobytes(), qctx, qsizes, INDEX_LANES)
    a = j = 0
    for key, _, b, n, g in rows:
        block = q[a : a + n]
        if b < 8:
            block = np.packbits(
                (block[:, None] >> np.arange(b, dtype=np.uint8)) & 1, bitorder="little"
            )
        parts[key + ("_grid" if b == 8 else "_stream")] = block.tobytes()
        parts[key + "_mult"] = scale[j : j + g].tobytes()
        a += n
        j += g
    payload = b"".join(parts[k] for k, _, _ in header["arrays"])
    if hashlib.sha256(payload).hexdigest() != header["payload_sha256"]:
        raise ValueError("Reconstructed weight checksum differs")
    out["weights.bin"] = payload
    return out
