"""Independent decoding and byte totals for resident signed M04 group steps."""

import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from bitstorage import load_fields
from region_layout import ROOT as PROJECT
from region_layout import read, region

from . import mirror_codec
from . import oriented_device as device
from .data import digest
from .m04_data import TAG, receipt
from .mirror_stream import DEST, NAME, OUT, inventory
from .storage import blocks

KINDS = ("uniform", "shared", "bitmap", "positive", "table")
TOTAL = 13_077_468


def identity():
    return {
        "source": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "oriented_device",
                "oriented_check",
                "resident_codec",
                "mirror_codec",
            )
        },
        "plan": digest(PROJECT / "docs/m04-mirror-device-plan.md"),
    }


def restore_steps(book, m, other):
    raw = m.view(np.uint8)
    mask = raw >= 128
    if book == 4:
        if not 0 < len(other) <= 128 or (np.diff(other.astype(int)) <= 0).any():
            raise ValueError("Invalid signed palette")
        return other[raw % 128], mask
    if book == 2:
        decoded = np.unpackbits(other.view(np.uint8), bitorder="little")
        if len(other) != (len(m) + 7) // 8 or decoded[len(m) :].any():
            raise ValueError("Wrong number of flags")
        return m, decoded[: len(m)].astype(bool)
    if other.size:
        raise ValueError("Unexpected extra bytes")
    if book == 3:
        return (raw % 128).astype(np.int8), mask
    if book not in (0, 1):
        raise ValueError("Unsupported sign format")
    return m, np.zeros(len(m), dtype=bool)


def restore(q, m, span, bits, book):
    if q.dtype != np.int8 or m.dtype != np.int8:
        raise TypeError("Only signed bytes")
    count = len(m) * span
    head = 1 << bits if book else 0
    end = head + (count * bits + 7) // 8
    stream = q[head:end]
    if bits == 8:
        weight = stream.copy()
    else:
        codes = np.unpackbits(stream.view(np.uint8), bitorder="little")
        if not book or bits not in (3, 4) or np.any(codes[count * bits :]):
            raise ValueError("Unsupported payload")
        ids = codes[: count * bits].reshape(count, bits) @ (
            1 << np.arange(bits, dtype=np.uint8)
        )
        weight = q[:head][ids]
    vals, signs = restore_steps(book, m, q[end:])
    weight = weight.reshape(len(m), span)
    weight[signs] *= -1
    return weight, vals, int(signs.sum()), len(q) - end


def edges():
    checks = 0
    pool = np.r_[np.arange(-127, 0), np.arange(1, 128)].astype(np.int8)
    for distinct in (1, 2, 7, 8, 9, 126, 127, 128, 129, 200, 254):
        for repeat in (1, 8, 9):
            for arr in (
                np.tile(pool[:distinct], repeat),
                np.tile(pool[127 : 127 + min(distinct, 127)], repeat),
            ):
                for fill in (
                    np.zeros(len(arr), np.uint8),
                    np.ones(len(arr), np.uint8),
                    np.arange(len(arr)) % 2,
                ):
                    for form in device.LAYOUTS:
                        book, codes, other = device.signs_and_steps(arr, fill, form)
                        mult, flags = restore_steps(book, codes, other)
                        if not np.array_equal(arr, mult) or not np.array_equal(
                            fill, flags
                        ):
                            raise ValueError(("Broken sign round trip", distinct, form))
                        if form == "auto" and len(other) > (len(arr) + 7) // 8:
                            raise ValueError("Above bitmap budget")
                        if form == "table" and (book == 4) != (
                            len(np.unique(arr)) <= 128
                        ):
                            raise ValueError("Seven-bit boundary")
                        checks += 1
    return checks


def case(label, archive):
    folder = OUT / NAME / "weights" / label
    header = read(folder / "index.json")
    data = blocks(load_fields(folder, header))
    totals = {m: Counter() for m in device.LAYOUTS}
    records = {}
    for entry in header["entries"]:
        z = region(TAG, entry)
        if not z:
            continue
        key = entry["key"]
        shape = tuple(entry["shape"])
        count = math.prod(shape)
        fields = data[key]
        original = mirror_codec.decode_groups(fields, count)
        ready = device.decode_groups(fields, count)
        directions = len(shape) == 3 and entry["name"].endswith(
            (".x_proj_weight", ".dt_projs_weight")
        )
        parts = shape[0] if directions else 1
        source = original["grid"].reshape(parts, -1, original["grid"].shape[-1])
        scales = original["mult"].reshape(parts, -1)
        for i in range(parts):
            record = {
                "region": z,
                "key": key,
                "part": i,
                "multipliers": len(scales[i]),
                "distinct": len(np.unique(scales[i])),
            }
            for mode in device.LAYOUTS:
                s, q, m, span, bits, book = device.codes(
                    ready, shape, i if directions else None, mode
                )
                weight, mult, flipped, extra = restore(q, m, span, bits, book)
                if (
                    weight.size != math.prod(s)
                    or not np.array_equal(weight, source[i])
                    or not np.array_equal(mult, scales[i])
                    or int(ready["shift"].item()) != int(original["shift"].item())
                    or record.setdefault("flipped", flipped) != flipped
                ):
                    raise ValueError(("Different weight", label, mode, key, i))
                kind = KINDS[int(book)]
                record[mode] = {"method": kind, "extra_bytes": extra}
                totals[mode].update(
                    {
                        "products": 1,
                        "coefficients": weight.size,
                        "q_bytes": q.nbytes,
                        "mult_bytes": m.nbytes,
                        "bytes": q.nbytes + m.nbytes,
                        "flipped": flipped,
                        "extra_bytes": extra,
                        kind: 1,
                    }
                )
            records[key + f"_{i}"] = record
    if len(records) != 75 or any(
        r["coefficients"] != TOTAL or r["mult_bytes"] != 256168 for r in totals.values()
    ):
        raise ValueError(("Unaccounted matrix", label))
    auto = totals["auto"]
    if any(
        auto["bytes"] > r["bytes"]
        or auto["bytes"] - auto["extra_bytes"] != r["bytes"] - r["extra_bytes"]
        for r in totals.values()
    ):
        raise ValueError("Inconsistent overhead")
    return {
        "archive": archive,
        "rows": records,
        "totals": {k: dict(v) for k, v in totals.items()},
    }


def verify():
    result = read(DEST / "layout.json")
    if (
        result["sources"] != identity()
        or {k: r["archive"] for k, r in result["cases"].items()} != inventory()
    ):
        raise ValueError("Oriented weight set changed")
    return result


def main():
    torch.set_num_threads(2)
    checks = edges()
    cases = {}
    for label, spec in inventory().items():
        v = case(label, spec)
        cases[label] = v
        print(label, {k: r["bytes"] for k, r in v["totals"].items()}, flush=True)
    receipt(
        DEST / "layout.json",
        {"sources": identity(), "edge_checks": checks, "cases": cases},
    )


if __name__ == "__main__":
    main()
