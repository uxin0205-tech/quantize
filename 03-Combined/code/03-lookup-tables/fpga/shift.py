"""Exact shift versus flip ablation. Use the 16-value layout fixed by the earlier ROM study."""

import csv
import math
import struct
from collections import Counter, defaultdict
from itertools import product

from final06.protocol import read, sha, write

from ..share import DATA, save_table
from . import shapes
from .prepare import SOURCE, data
from .shape_read import BLOCK, LONG, NEGATE, REVERSE, WIDE, Decoder
from .shift_read import FAMILIES_SHIFT, SHIFT, SIGNATURE, START, ShiftReader, with_crc

OUT = shapes.RESULT / "shift"
METHODS = tuple(FAMILIES_SHIFT.values())


def relative(a):
    return tuple(x - a[0] for x in a)


def transforms(d):
    lookup = defaultdict(list)
    for index, p in enumerate(struct.iter_unpack("<16b", d.delta)):
        for k, reverse, neg in product(
            range(4), range(1 + int(d.rev)), range(1 + int(d.neg))
        ):
            vals = tuple(v // (1 << k) for v in (p[::-1] if reverse else p))
            if neg:
                vals = tuple(-v - 1 for v in vals)
            code = (k << SHIFT) | (REVERSE if reverse else 0) | (NEGATE if neg else 0)
            lookup[relative(vals)].append((index, code, vals))
    return lookup


def options(d, oracle):
    lookup = transforms(d)
    cache = {}
    choices = {}
    for i in LONG:
        _, n, ptr, _, _ = d.tables[i]
        for start in range(0, n - 1, 16):
            pos = ptr + start // 16
            if d.lookup[pos][1]:
                continue
            values = oracle[i][start : start + 16]
            if values not in cache:
                valid = {}
                for index, code, v in lookup[relative(values)]:
                    b = values[0] - v[0]
                    if -32768 <= b <= 32767:
                        if not all(a == x + b for a, x in zip(values, v, strict=True)):
                            raise ValueError("Incorrect normalization")
                        valid.setdefault(index, (code, b))
                if not valid:
                    raise ValueError("Missing original representative")
                cache[values] = valid
            choices[pos] = cache[values]
            if d.lookup[pos][2] not in choices[pos]:
                raise ValueError("Missing baseline")
    return choices


def select(choices):
    # Enumerating one candidate per uncovered target is complete: every cover
    # supplies such a choice. Remove duplicates and retain multiplicity only for decoding.
    sets = {tuple(sorted(c)) for c in choices.values()}
    must = {s[0] for s in sets if len(s) == 1}
    rest = sorted(s for s in sets if must.isdisjoint(s))
    count = math.prod(map(len, rest))
    if count > 1_000_000:
        raise ValueError("Exhaustive completion too large")
    best = min(
        (tuple(sorted(set(seq))) for seq in product(*rest)), key=lambda a: (len(a), a)
    )
    keep = sorted(must.union(best))
    if len(keep) > 2048 or any(not set(keep).intersection(c) for c in sets):
        raise ValueError("Incomplete cover")
    return keep, {
        "forced": len(must),
        "remaining_lists": len(rest),
        "combinations": count,
        "additional": len(best),
    }


def pack(blob, d, oracle):
    candidates = options(d, oracle)
    keep, stats = select(candidates)
    new = {v: i for i, v in enumerate(keep)}
    payload = bytearray(blob[:START])
    payload[:4] = SIGNATURE
    struct.pack_into("<I", payload, 12, len(keep))
    used = Counter()
    for pos, (b, field) in enumerate(BLOCK.iter_unpack(d.index)):
        if field & WIDE:
            if field & 0x1800:
                raise ValueError("Unexpected high address")
        else:
            valid = candidates[pos]
            # Prefer the unshifted representation when available.
            _, index, flags, b = min(
                ((v >> SHIFT) & 3, h, v, base)
                for h, (v, base) in valid.items()
                if h in new
            )
            field = flags | new[index]
            used[(field >> SHIFT) & 3] += 1
            used["reversed"] += bool(flags & REVERSE)
            used["inverted"] += bool(flags & NEGATE)
        payload.extend(BLOCK.pack(b, field))
    for k in keep:
        payload.extend(d.delta[16 * k : 16 * (k + 1)])
    payload.extend(d.wide)
    payload.extend(d.fixed)
    stats.update({f"shift_{j}": used[j] for j in range(4)})
    stats.update(
        unique_delta=len(keep), reversed=used["reversed"], negated=used["inverted"]
    )
    return with_crc(payload), stats


def rejections(blob, decoded):
    wide = next(i for i, r in enumerate(decoded.lookup) if r[1])
    broken = bytearray(blob)
    broken[START + 4 * wide + 3] |= 8
    badshift = with_crc(broken)
    broken = bytearray(blob)
    broken[-1] ^= 127
    for x in (blob[:-1], blob + b"0", blob[:24], broken, badshift):
        try:
            ShiftReader(x)
        except ValueError:
            continue
        raise AssertionError("Invalid image was accepted")
    for t, (_, n, *_) in enumerate(decoded.tables):
        for a in (-1, n):
            try:
                decoded.value(t, a)
            except IndexError:
                continue
            raise AssertionError("Invalid address was accepted")
    return 55


def save(b, path):
    if path.exists() and path.read_bytes() != b:
        raise ValueError(("Earlier ROM would change", path))
    if not path.exists():
        path.write_bytes(b)


def build():
    entry = read(DATA / "shapes.json")
    if entry["sweep"] != sha(DATA / "shapes.csv"):
        raise ValueError("Changed control sweep")
    with (DATA / "shapes.csv").open(encoding="utf-8-sig") as f:
        ref = {r["mode"]: r for r in csv.DictReader(f) if r["width"] == "16"}
    OUT.mkdir(exist_ok=True)
    source = [x[3] for x in data()]
    expected = (105143, entry["raw_sha256"])
    records = []
    for mode, tag in FAMILIES_SHIFT.items():
        path = shapes.RESULT / f"{mode}-16.qdr"
        if sha(path) != ref[mode]["sha256"]:
            raise ValueError("Different earlier ROM")
        blob = path.read_bytes()
        d = Decoder(blob)
        if d.family != mode or d.verify(source) != expected or d.shift != 4:
            raise ValueError("Malformed control")
        common = {
            "parent": mode,
            "blocks": len(d.lookup),
            "wide": len(d.wide) // 32,
            "fixed_bytes": len(d.fixed),
            "map_bytes": len(d.index),
            "directory_bytes": START,
            "wide_bytes": len(d.wide),
            "positions": expected[0],
        }
        records.append(
            {
                **common,
                "mode": mode,
                "unique_delta": len(d.delta) // 16,
                "delta_bytes": len(d.delta),
                "bytes": len(blob),
                "sha256": sha(path),
                "reversed": int(ref[mode]["reversed"]),
                "negated": int(ref[mode]["negated"]),
                "shift_0": len(d.lookup) - common["wide"],
                "shift_1": 0,
                "shift_2": 0,
                "shift_3": 0,
            }
        )
        compressed, stats = pack(blob, d, source)
        item = ShiftReader(compressed)
        if (
            item.verify(source) != expected
            or item.mode != tag
            or item.family != d.family
            or item.fixed != d.fixed
            or item.tables != d.tables
            or item.wide != d.wide
            or len(compressed) != len(blob) - len(d.delta) + 16 * stats["unique_delta"]
        ):
            raise ValueError("Shift-decoded data mismatch")
        path = OUT / (tag + ".qds")
        save(compressed, path)
        records.append(
            {
                **common,
                **stats,
                "mode": tag,
                "delta_bytes": len(item.delta),
                "bytes": len(compressed),
                "sha256": sha(path),
                "rejection_tests": rejections(compressed, item),
            }
        )
    ordered = {r["mode"]: r for r in records}
    for r in records:
        base = ordered[r["parent"]]["bytes"]
        r["saved_vs_parent"] = base - r["bytes"]
        r["saved_vs_parent_pct"] = 100 * (1 - r["bytes"] / base)
        print(
            r["mode"],
            r["bytes"],
            r["unique_delta"],
            r.get("forced"),
            r.get("additional"),
            [r[f"shift_{k}"] for k in range(4)],
        )
    save_table(DATA / "shift.csv", records)
    write(
        DATA / "shift.json",
        {
            "experiment": "exploratory, fixed candidate dictionary, 16-value groups",
            "prior": entry["sweep"],
            "raw_sha256": expected[1],
            "verified": expected[0],
            "sources": {
                f: sha(SOURCE / f)
                for f in ("SHIFT.md", "shift.py", "shift_read.py", "shape_read.py")
            },
            "result": sha(DATA / "shift.csv"),
        },
    )


if __name__ == "__main__":
    build()
