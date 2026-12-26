"""Read both deployment ROMs without CUDA, training code or the raw tables."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

HEADER = struct.Struct("<HHB3x")


def unpack(blob, entry):
    count, shift = entry["count"], entry["shift"]
    if not entry["header"]:
        if len(blob) != entry["raw_bytes"] or shift:
            raise ValueError("Bad fixed table")
        return blob, None
    if HEADER.unpack_from(blob) != (0, count, shift) or blob[5:8] != bytes(3):
        raise ValueError("Bad table header")
    if not shift:
        if len(blob) != HEADER.size + 2 * count:
            raise ValueError("Invalid uncompressed INT16 table")
        return blob[HEADER.size :], None
    bases = (count + (1 << shift) - 1) >> shift
    first = HEADER.size + bases * 2
    if len(blob) != first + count:
        raise ValueError("Invalid residual table size")
    base = struct.unpack_from(f"<{bases}h", blob, HEADER.size)
    delta = struct.unpack_from(f"<{count}b", blob, first)
    raw = struct.pack(
        f"<{count}h", *(base[i >> shift] + d for i, d in enumerate(delta))
    )
    return raw, (base, delta)


def verify(blob, spec, query=None):
    if hashlib.sha256(blob).hexdigest() != spec["sha256"]:
        raise ValueError("Changed deployment ROM")
    cursor = size = 0
    digest = hashlib.sha256()
    answer = None
    for entry in spec["tables"]:
        if cursor != entry["offset"]:
            raise ValueError("Nonconsecutive addresses")
        part = blob[cursor : cursor + entry["bytes"]]
        raw, pair = unpack(part, entry)
        if (
            len(raw) != entry["raw_bytes"]
            or hashlib.sha256(raw).hexdigest() != entry["raw_sha256"]
        ):
            raise ValueError("Different table " + entry["name"])
        digest.update(raw)
        cursor += len(part)
        size += len(raw)
        if query and entry["name"] == query[0]:
            i, shift = int(query[1]), entry["shift"]
            if not pair or not 0 <= i < entry["count"]:
                raise ValueError("Choose a compressed table and an in-range index")
            b, d = pair[0][i >> shift], pair[1][i]
            answer = f"{entry['name']}[{i}] = base[{i >> shift}] + delta[{i}] = {b} {d:+d} = {b + d}"
    if (
        cursor != len(blob)
        or size != spec["raw_bytes"]
        or digest.hexdigest() != spec["raw_sha256"]
    ):
        raise ValueError("Restored ROM differs from the original")
    if query and not answer:
        raise ValueError("Unknown table")
    return answer or f"{len(spec['tables'])} tables, {cursor} B -> {size} B, SHA256 OK"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookup", nargs=3, metavar=("MODEL", "TABLE", "INDEX"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    layout = json.loads((root / "layout.json").read_text())
    if args.lookup and args.lookup[0] not in layout:
        parser.error("Expected s16 or m04")
    for tag, desc in layout.items():
        image = (root / (tag + "-delta.bin")).read_bytes()
        lookup = args.lookup[1:] if args.lookup and args.lookup[0] == tag else None
        print(tag, verify(image, desc, lookup))
