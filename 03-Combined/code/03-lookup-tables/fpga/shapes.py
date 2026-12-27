"""Exact residual sharing across the frozen 25 tables. No grid or model modifications."""

import hashlib
import shutil
import struct
import zlib
from collections import defaultdict

from final06.protocol import read, sha, write

from ..control import OUT
from ..narrow_read import verify
from ..share import DATA, save_table
from .prepare import ROM, SOURCE, data
from .shape_read import (
    BLOCK,
    FAMILIES,
    HEAD,
    KINDS,
    LONG,
    MAGIC,
    NEGATE,
    REVERSE,
    TABLE,
    WIDE,
    WORD,
    Decoder,
)

NARROW = OUT / "storage/narrow"
RESULT = OUT / "storage/shared"
HARDWARE = ("literal", "global", "global_xy")
WIDTHS = range(3, 10)
CUT = 4


def canonical(a, reverse, negate, literal=False):
    """Use an INT16 exception when even a centered signed byte would overflow."""
    lo, hi = min(a), max(a)
    r = hi - lo
    if literal or r > 255:
        if reverse and a[::-1] < a:
            return 0, WIDE | REVERSE, a[::-1]
        return 0, WIDE, a
    t = (r + 1) // 2
    b = lo + t
    choices = [(tuple(x - b for x in a), 0, b)]
    if negate and r:
        choices.append((tuple(hi - t - x for x in a), NEGATE, hi - t + 1))
    if reverse:
        choices.extend((v[::-1], k | REVERSE, c) for v, k, c in choices[:])
    v, mask, b = min(choices)
    if not (-32768 <= b <= 32767 and -128 <= min(v) <= max(v) <= 127):
        raise ValueError("Invalid integer width")
    return b, mask, v


def inputs():
    t = data()
    arrays = []
    for model, spec in read(NARROW / "layout.json").items():
        image = (NARROW / (model + "-narrow.bin")).read_bytes()
        verify(image, spec)
        for table in spec["tables"]:
            pos = table["offset"]
            arrays.append(
                (
                    model,
                    table["name"],
                    table["encoding"],
                    image[pos : pos + table["bytes"]],
                )
            )
    # Do not rely on dictionary insertion order.
    fields = {x[:2]: x[2:] for x in arrays}
    fixed = []
    for j, (model, table, width, a, _) in enumerate(t):
        kind, part = fields[(model, table["name"])]
        if j in LONG:
            if width != 16 or len(a) < 4097 or (len(a) - 1) & (len(a) - 2):
                raise ValueError("Unexpected function geometry")
            fixed.append(None)
        else:
            fixed.append((KINDS.index(kind), part))
    return t, fixed


def encode(t, fixed, shift, mode):
    width = 1 << shift
    literal = mode == "literal"
    reverse = mode == "reverse" or mode.endswith("_xy")
    negate = mode == "negate" or mode.endswith("_xy")
    mask = (REVERSE if reverse else 0) | (NEGATE if negate else 0)
    banks = [bytearray(), bytearray()]
    book = [{}, {}]
    index = bytearray()
    small = bytearray()
    ptr = {}
    refs = defaultdict(list)
    stats = defaultdict(int)
    for i in sorted(LONG, key=lambda j: -len(t[j][3])):
        model, _, _, values, _ = t[i]
        count = (len(values) - 1) // width
        ptr[i] = len(index) // (2 if literal else 4)
        if ptr[i] % count:
            raise ValueError("Unaligned segment")
        for j in range(count):
            v = values[j * width : (j + 1) * width]
            b, flags, vector = canonical(v, reverse, negate, literal)
            bank = int(bool(flags & WIDE))
            if mode == "unshared":
                key = (i, j)
            elif mode == "identical":
                key = v
            elif mode.startswith("table"):
                key = (i, vector)
            elif mode.startswith("model"):
                key = (model, vector)
            else:
                key = vector
            if key not in book[bank]:
                book[bank][key] = len(book[bank])
                banks[bank].extend(
                    struct.pack(f"<{width}" + ("h" if bank else "b"), *vector)
                )
            address = book[bank][key]
            if address >= WIDE or (address & mask):
                raise ValueError("Pointer field overflow")
            if literal:
                index.extend(WORD.pack(address))
            else:
                index.extend(BLOCK.pack(b, flags | address))
            info = refs[bank, address]
            constant = int(min(v) == max(v))
            stats["constants"] += constant
            stats["wide"] += bank
            stats["reversed"] += int(bool(flags & REVERSE))
            stats["negated"] += int(bool(flags & NEGATE))
            info.append((i, constant))
    stats["nonconstant_repeated"] = sum(
        len(z) - 1 for z in refs.values() if not z[0][1]
    )
    stats["between_tables"] = sum(len({a for a, _ in z}) > 1 for z in refs.values())
    stats["between_models"] = sum(
        len({a >= 10 for a, _ in z}) > 1 for z in refs.values()
    )
    stats["nonconstant_between_models"] = sum(
        len({a >= 10 for a, _ in z}) > 1 and not z[0][1] for z in refs.values()
    )
    meta = bytearray()
    for i, (_, table, bit, a, _) in enumerate(t):
        raw = struct.pack(f"<{len(a)}" + ("h" if bit == 16 else "i"), *a)
        if hashlib.sha256(raw).hexdigest() != table["raw_sha256"]:
            raise ValueError("Wrong source")
        if i in LONG:
            kind, off, tail = 0, ptr[i], a[-1]
        else:
            kind, part = fixed[i]
            off, tail = len(small), 0
            small.extend(part)
        meta.extend(TABLE.pack(i, kind, len(a), off, tail, 0, zlib.crc32(raw)))
    n = sum(len(v) for v in refs.values())
    header = HEAD.pack(
        MAGIC,
        FAMILIES.index(mode),
        shift,
        len(t),
        0,
        n,
        len(book[0]),
        len(book[1]),
        len(small),
        sum(len(k[3]) for k in t),
        0,
    )
    body = b"".join((meta, index, *banks, small))
    crc = zlib.crc32(header[:-4] + body)
    payload = header[:-4] + struct.pack("<I", crc) + body
    result = {
        "mode": mode,
        "width": width,
        "blocks": n,
        **stats,
        "unique_delta": len(book[0]),
        "unique_wide": len(book[1]),
        "directory_bytes": len(header) + len(meta),
        "map_bytes": len(index),
        "delta_bytes": len(banks[0]),
        "wide_bytes": len(banks[1]),
        "fixed_bytes": len(small),
        "total_bytes": len(payload),
        "saved_vs_selected_pct": 100 * (1 - len(payload) / 145443),
        "saved_vs_narrow_pct": 100 * (1 - len(payload) / 142287),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return payload, result


def stress():
    for n in (0, 1, 2, 127, 128, 254, 255, 256, 32767, 65535):
        for start in (-32768, 32767 - n):
            a = (start, start + n, start + (n // 2), start + n, start, start)
            for reverse in (False, True):
                for negate in (False, True):
                    for v in (a, a[::-1]):
                        b, f, body = canonical(v, reverse, negate)
                        if (n > 255) != bool(f & WIDE):
                            raise ValueError("Bad exception policy")
                        if f & REVERSE:
                            body = body[::-1]
                        recovered = tuple(b + (~x if f & NEGATE else x) for x in body)
                        if recovered != v:
                            raise ValueError("Inexact endpoint")
    return 160


def rejection(image, reference):
    corrupt = bytearray(image)
    corrupt[-1] ^= 1
    for test in (corrupt, image[:-1], image + b"\x00"):
        try:
            Decoder(test)
        except ValueError:
            continue
        raise ValueError("Accepted invalid data")
    for i, a in [
        (-1, 0),
        (25, 0),
        *((j, x) for j in range(25) for x in (-1, len(reference[j]))),
    ]:
        try:
            Decoder(image).value(i, a)
        except IndexError:
            continue
        raise ValueError("Accepted out-of-range address")
    return 55


def main():
    RESULT.mkdir(exist_ok=True, parents=True)
    curves = []
    t, fixed = inputs()
    oracle = [k[3] for k in t]
    hashes = [
        read(ROM / "layout.json")[model]["raw_sha256"] for model in ("s16", "m04")
    ]
    for shift in WIDTHS:
        for mode in FAMILIES:
            payload, result = encode(t, fixed, shift, mode)
            out = RESULT / f"{mode}-{1 << shift}.qdr"
            out.write_bytes(payload)
            d = Decoder(out.read_bytes())
            if d.verify(oracle) != (105143, hashes) or sha(out) != result["sha256"]:
                raise ValueError(mode)
            curves.append(result)
        print(
            1 << shift,
            *[x["total_bytes"] for x in curves[-len(FAMILIES) :]],
            flush=True,
        )
    controls = stress()
    negatives = rejection((RESULT / "global_xy-16.qdr").read_bytes(), oracle)
    shutil.copyfile(SOURCE / "shape_read.py", RESULT / "read.py")
    save_table(DATA / "shapes.csv", curves)
    write(
        DATA / "shapes.json",
        {
            "design": sha(SOURCE / "SHAPES.md"),
            "raw_sha256": hashes,
            "sweep": sha(DATA / "shapes.csv"),
            "cases": len(curves),
            "primary_width": 1 << CUT,
            "hardware": HARDWARE,
            "values": 105143,
            "extreme_checks": controls,
            "rejection_tests": negatives,
            "decoder": sha(RESULT / "read.py"),
            "encoder": sha(SOURCE / "shapes.py"),
        },
    )


if __name__ == "__main__":
    main()
