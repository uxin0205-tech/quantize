"""Integer streams for the original mixed groups and region-wide formats."""

import hashlib
import math

import numpy as np

LEVELS = (4, 6, 7, 8)
SD4 = (1, 2, 4, 8, 16, 32, 64, 0, -1, -2, -4, -8, -16, -32, -64, 0)
SD4_TAG = 14
TABLE_TAG = 32


def pack(values, bits):
    if bits not in (2, 3, 4, 5, 6, 7, 8):
        raise ValueError(bits)
    raw = values.ravel().view(np.uint8)
    pieces = (raw[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(pieces.reshape(-1), bitorder="little").view(np.int8)


def unpack(raw, size, bits):
    if raw.shape != ((size * bits + 7) // 8,):
        raise ValueError("Bitstream length differs from the grid")
    decoded = np.unpackbits(raw.view(np.uint8), bitorder="little")
    if decoded[size * bits :].any():
        raise ValueError("Nonzero padding")
    values = decoded[: size * bits].reshape(size, bits) << np.arange(
        bits, dtype=np.uint8
    )
    return values.sum(axis=-1, dtype=np.uint8)


def encode_groups(fields):
    data = dict(fields)
    if "grid" not in data:
        return data
    q = data["grid"]
    if np.any(q == -128) or data.pop("tail").size:
        raise ValueError("This integer engine requires no escapes")
    widths = data.pop("bits", np.full(len(q), 8, dtype=np.int8))
    if np.all(widths == 8):
        return data
    if not np.isin(widths, LEVELS).all() or widths.shape != (len(q),):
        raise ValueError("Invalid group precision")
    tags = np.searchsorted(LEVELS, widths).astype(np.uint8)
    data.pop("grid")
    data["levels"] = pack(tags, 2)
    for depth in LEVELS:
        selected = q[widths == depth]
        if not len(selected):
            continue
        drop = 8 - depth
        if np.any(selected & ((1 << drop) - 1)):
            raise ValueError("Grid has values outside the declared lattice")
        data[str(depth)] = pack(selected >> drop, depth)
    return data


def decode_groups(fields, size):
    data = dict(fields)
    if "codec" in data:
        # Region studies use a single precision per tensor, with no per-group tags.
        tag = int(data.pop("codec").item())
        table = tag >= TABLE_TAG
        bits = tag - TABLE_TAG if table else (4 if tag == SD4_TAG else tag)
        if bits not in (2, 3, 4, 5, 6, 7) or "grid" in data or "levels" in data:
            raise ValueError("Unknown region format")
        raw = unpack(data.pop("stream"), size, bits)
        if table:
            values = data.pop("alphabet")
            if (
                values.dtype != np.int8
                or values.shape != (1 << bits,)
                or np.any(values[1:] <= values[:-1])
                or values[0] == -128
                or not np.any(values == 0)
            ):
                raise ValueError("Invalid integer codebook")
            grid = values[raw]
        elif tag == SD4_TAG:
            grid = np.asarray(SD4, dtype=np.int8)[raw]
        else:
            high = 1 << (bits - 1)
            grid = ((raw ^ high) - high).view(np.int8)
            if bits == 2 and np.any(grid == -2):
                raise ValueError("Invalid ternary code")
        data["grid"] = grid.reshape(len(data["mult"]), -1)
    if "levels" in data:
        groups = len(data["mult"])
        if not groups or size % groups:
            raise ValueError("Invalid group size")
        tags = unpack(data.pop("levels"), groups, 2)
        grid = np.empty((groups, size // groups), dtype=np.int8)
        for i, depth in enumerate(LEVELS):
            keep = tags == i
            count = int(keep.sum()) * grid.shape[1]
            if not count:
                continue
            values = unpack(data.pop(str(depth)), count, depth)
            grid[keep] = (
                (values << (8 - depth)).view(np.int8).reshape(-1, grid.shape[1])
            )
        data["grid"] = grid
    if "grid" in data:
        data["tail"] = np.empty(0, dtype=np.int16)
        if data["grid"].size != size or data["grid"].shape[0] != data["mult"].size:
            raise ValueError("Invalid affine tensor size")
    return data


def load_fields(folder, index):
    body = (folder / "weights.bin").read_bytes()
    if hashlib.sha256(body).hexdigest() != index["payload_sha256"]:
        raise ValueError("Weight checksum mismatch")
    out = {}
    offset = 0
    for key, dtype, shape in index["arrays"]:
        if (
            dtype not in ("|i1", "<i2")
            or key in out
            or any(type(s) is not int or s < 0 for s in shape)
        ):
            raise ValueError("Invalid field")
        v = np.frombuffer(
            body, dtype=np.dtype(dtype), count=math.prod(shape), offset=offset
        )
        offset += v.nbytes
        out[key] = v.reshape(shape).copy()
    if offset != len(body):
        raise ValueError("Unaccounted payload bytes")
    return out
