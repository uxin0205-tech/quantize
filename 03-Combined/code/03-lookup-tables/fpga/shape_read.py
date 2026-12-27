"""Read a complete QDR1 image by (table, address) using the Python standard library."""

import argparse
import hashlib
import struct
import zlib
from pathlib import Path

MAGIC = b"QDR1"
HEAD = struct.Struct("<4s4B6I")
TABLE = struct.Struct("<BBHIhHI")
BLOCK = struct.Struct("<hH")
WORD = struct.Struct("<H")
WIDE = 1 << 15
REVERSE = 1 << 14
NEGATE = 1 << 13
FAMILIES = (
    "literal",
    "unshared",
    "identical",
    "table",
    "model",
    "global",
    "reverse",
    "negate",
    "table_xy",
    "model_xy",
    "global_xy",
)
KINDS = ("tiles", "int16", "int8", "biased8", "biased16")
LONG = (0, 1, *range(10, 20))


class Decoder:
    def __init__(self, blob):
        if len(blob) < HEAD.size:
            raise ValueError("Missing header")
        magic, mode, shift, count, opts, n, nd, nw, nf, total, crc = HEAD.unpack_from(
            blob
        )
        if (
            magic != MAGIC
            or mode >= len(FAMILIES)
            or not 3 <= shift <= 9
            or count != 25
            or opts
            or n != 102400 >> shift
            or nf != 4438
            or total != 105143
            or zlib.crc32(blob[: HEAD.size - 4] + blob[HEAD.size :]) != crc
        ):
            raise ValueError("Malformed QDR1 header or checksum")
        self.family = FAMILIES[mode]
        self.shift = shift
        self.size = 1 << shift
        self.rev = self.family.endswith("_xy") or self.family == "reverse"
        self.neg = self.family.endswith("_xy") or self.family == "negate"
        self.flags = (REVERSE if self.rev else 0) | (NEGATE if self.neg else 0)
        self.literal = not mode
        entry = WORD if self.literal else BLOCK
        data = memoryview(blob)
        start = HEAD.size
        bank = []
        for items, stride in [
            (count, TABLE.size),
            (n, entry.size),
            (nd, self.size),
            (nw, self.size * 2),
            (nf, 1),
        ]:
            end = start + items * stride
            bank.append(data[start:end])
            start = end
        if start != len(blob) or (self.literal and nd):
            raise ValueError("Invalid bank lengths")
        directory, self.index, self.delta, self.wide, self.fixed = bank
        self.tables = []
        self.lookup = []
        chunks = fields = sites = 0
        offsets = []
        for j, (tag, kind, m, ptr, tail, reserved, checksum) in enumerate(
            TABLE.iter_unpack(directory)
        ):
            if (
                tag != j
                or kind >= len(KINDS)
                or reserved
                or not m
                or (j in LONG) != (kind == 0)
            ):
                raise ValueError("Invalid table descriptor")
            if not kind:
                span = (m - 1) >> shift
                if (
                    not span
                    or span & (span - 1)
                    or m != span * self.size + 1
                    or ptr % span
                ):
                    raise ValueError("Invalid aligned block map")
                offsets.append((ptr, span))
                chunks += span
            else:
                if fields != ptr or tail:
                    raise ValueError("Discontinuous fixed table")
                fields += m * (1 if kind in (2, 3) else 2)
            sites += m
            self.tables.append((kind, m, ptr, tail, checksum))
        cursor = 0
        for addr, span in sorted(offsets):
            if addr != cursor:
                raise ValueError("Sparse directory")
            cursor += span
        if (chunks, fields, sites) != (n, nf, total):
            raise ValueError("Different table geometry")
        used = [set(), set()]
        for rec in entry.iter_unpack(self.index):
            if self.literal:
                b, w = 0, rec[0] | WIDE
                if rec[0] >= WIDE:
                    raise ValueError("Invalid literal pointer")
            else:
                b, w = rec
            flip = bool(w & self.flags & REVERSE)
            inv = bool(w & self.flags & NEGATE)
            bank = int(bool(w & WIDE))
            idx = w & ~(WIDE | self.flags)
            if idx >= (nw if bank else nd) or (bank and (b or inv)):
                raise ValueError("Unrepresentable address")
            used[bank].add(idx)
            self.lookup.append((b, bank, idx, flip, inv))
        if len(used[0]) != nd or len(used[1]) != nw:
            raise ValueError("Unreferenced blocks")

    def value(self, table, address):
        if not 0 <= table < len(self.tables):
            raise IndexError(table)
        kind, n, ptr, tail, _ = self.tables[table]
        if not 0 <= address < n:
            raise IndexError(address)
        if kind == 0:
            if address == n - 1:
                return tail
            base, bank, index, flip, inv = self.lookup[ptr | (address >> self.shift)]
            low = address & (self.size - 1)
            if flip:
                low ^= self.size - 1
            addr = index * self.size + low
            if bank:
                return struct.unpack_from("<h", self.wide, addr * 2)[0]
            d = struct.unpack_from("<b", self.delta, addr)[0]
            y = base + (~d if inv else d)
            if not -32768 <= y <= 32767:
                raise ValueError("Overflow")
            return y
        if kind == 1:
            return struct.unpack_from("<h", self.fixed, ptr + address * 2)[0]
        if kind == 2:
            return struct.unpack_from("<b", self.fixed, ptr + address)[0]
        if kind == 3:
            return self.fixed[ptr + address] ^ 128
        return WORD.unpack_from(self.fixed, ptr + address * 2)[0] ^ 32768

    def verify(self, oracle=None):
        digests = [hashlib.sha256(), hashlib.sha256()]
        total = 0
        for j, (kind, n, _, _, crc) in enumerate(self.tables):
            values = tuple(self.value(j, a) for a in range(n))
            raw = struct.pack(f"<{n}" + ("i" if kind >= 2 else "h"), *values)
            if zlib.crc32(raw) != crc or (oracle is not None and values != oracle[j]):
                raise ValueError(("Table mismatch", j))
            digests[j >= 10].update(raw)
            total += n
        return total, [h.hexdigest() for h in digests]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--read", nargs=2, type=int, metavar=("TABLE", "ADDRESS"))
    args = p.parse_args()
    d = Decoder(args.file.read_bytes())
    n, checks = d.verify()
    print(d.family, d.size, n, *checks)
    if args.read:
        print(d.value(*args.read))


if __name__ == "__main__":
    main()
