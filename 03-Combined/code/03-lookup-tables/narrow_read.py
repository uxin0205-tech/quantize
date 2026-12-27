"""Read optional narrow ROMs by address without expanding any table. Standard library."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

HEADER = struct.Struct("<HHB3x")


def value(blob, t, i):
    if not 0 <= i < t["count"]:
        raise IndexError(i)
    off = t["offset"]
    n = t["count"]
    kind = t["encoding"]
    if kind == "int8":
        return struct.unpack_from("<b", blob, off + i)[0]
    if kind == "biased8":
        return blob[off + i] ^ 128
    if kind == "biased16":
        return struct.unpack_from("<H", blob, off + 2 * i)[0] ^ 32768
    if kind == "int16":
        return struct.unpack_from("<h", blob, off + 2 * i)[0]
    if kind == "base_delta":
        shift = t["shift"]
        count = (n + (1 << shift) - 1) >> shift
        base = struct.unpack_from("<h", blob, off + HEADER.size + 2 * (i >> shift))[0]
        diff = struct.unpack_from("<b", blob, off + HEADER.size + 2 * count + i)[0]
        item = base + diff
        if not -32768 <= item <= 32767:
            raise ValueError("Out-of-range sum")
        return item
    if kind == "header16":
        return struct.unpack_from("<h", blob, off + HEADER.size + 2 * i)[0]
    raise ValueError("Unknown table type")


def verify(blob, layout):
    if hashlib.sha256(blob).hexdigest() != layout["sha256"]:
        raise ValueError("Wrong storage contents")
    pos = 0
    digest = hashlib.sha256()
    entries = 0
    for t in layout["tables"]:
        if t["offset"] != pos:
            raise ValueError("Discontinuous addresses")
        n = t["count"]
        kind = t["encoding"]
        if kind in ("base_delta", "header16"):
            shift = t["shift"]
            if (
                HEADER.unpack_from(blob, pos) != (0, n, shift)
                or blob[pos + 5 : pos + 8] != bytes(3)
                or (shift > 0) != (kind == "base_delta")
            ):
                raise ValueError("Invalid function header")
            length = HEADER.size + (
                n + 2 * ((n + (1 << shift) - 1) >> shift) if shift else 2 * n
            )
        else:
            length = n * (1 if kind in ("int8", "biased8") else 2)
        if t["bytes"] != length:
            raise ValueError("Incorrect byte count")
        restored = struct.pack(
            "<" + str(n) + ("h" if t["raw_bytes"] == 2 * n else "i"),
            *(value(blob, t, i) for i in range(n)),
        )
        if (
            hashlib.sha256(restored).hexdigest() != t["raw_sha256"]
            or len(restored) != t["raw_bytes"]
        ):
            raise ValueError("Mismatched table " + t["name"])
        digest.update(restored)
        pos += length
        entries += n
    if pos != len(blob) or digest.hexdigest() != layout["raw_sha256"]:
        raise ValueError("Incomplete recovery")
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent)
    opt = p.parse_args()
    for kind, spec in json.loads((opt.directory / "layout.json").read_bytes()).items():
        blob = (opt.directory / (kind + "-narrow.bin")).read_bytes()
        print(kind, len(blob), "bytes", verify(blob, spec), "exact entries")


if __name__ == "__main__":
    main()
