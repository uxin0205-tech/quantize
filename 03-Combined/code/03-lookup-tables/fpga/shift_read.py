"""Standalone QDS1 decoder. Only the adjacent QDR1 reader and Python standard library are used."""

import argparse
import struct
import zlib
from pathlib import Path

if __package__:
    from .shape_read import BLOCK, FAMILIES, HEAD, LONG, MAGIC, TABLE, WIDE, Decoder
else:
    from shape_read import BLOCK, FAMILIES, HEAD, LONG, MAGIC, TABLE, WIDE, Decoder

START = HEAD.size + TABLE.size * 25
SHIFT = 11
SHIFT_BITS = 3 << SHIFT
SIGNATURE = b"QDS1"
FAMILIES_SHIFT = {"global": "shift", "global_xy": "shift_xy"}


def with_crc(buf):
    crc = zlib.crc32(buf[: HEAD.size - 4] + buf[HEAD.size :])
    struct.pack_into("<I", buf, HEAD.size - 4, crc)
    return bytes(buf)


class ShiftReader(Decoder):
    def __init__(self, blob):
        if len(blob) < START:
            raise ValueError("Missing QDS1 header")
        magic, mode, power, count, reserved, blocks, nd, nw, small, total, crc = (
            HEAD.unpack_from(blob)
        )
        if (
            magic != SIGNATURE
            or mode >= len(FAMILIES)
            or FAMILIES[mode] not in FAMILIES_SHIFT
            or (power, count, reserved, blocks, small, total)
            != (4, 25, 0, 6400, 4438, 105143)
            or nd > 2048
            or nw > 2048
            or not nd
            or not nw
            or len(blob) != START + blocks * 4 + nd * 16 + nw * 32 + small
            or zlib.crc32(blob[: HEAD.size - 4] + blob[HEAD.size :]) != crc
        ):
            raise ValueError("Invalid shift format or checksum")
        end = START + blocks * 4
        self.amount = []
        # Reuse the full structural checks for the common geometry and address fields.
        # Only the tag and two shift bits differ. Restore the original bytes for RTL export.
        common = bytearray(blob)
        common[:4] = MAGIC
        for j, (b, w) in enumerate(BLOCK.iter_unpack(blob[START:end])):
            k = (w & SHIFT_BITS) >> SHIFT
            if k and w & WIDE:
                raise ValueError("Illegal literal shift")
            self.amount.append(k)
            BLOCK.pack_into(common, START + 4 * j, b, w & ~SHIFT_BITS)
        super().__init__(with_crc(common))
        self.index = memoryview(blob)[START:end]
        self.mode = FAMILIES_SHIFT[self.family]

    def value(self, table, address):
        if table not in LONG:
            return super().value(table, address)
        _, n, ptr, last, _ = self.tables[table]
        if not 0 <= address < n:
            raise IndexError(address)
        if address == n - 1:
            return last
        loc = ptr + (address // 16)
        b, wide, code, reverse, neg = self.lookup[loc]
        i = address % 16
        where = 16 * code + (15 - i if reverse else i)
        if wide:
            return struct.unpack_from("<h", self.wide, 2 * where)[0]
        d = struct.unpack_from("<b", self.delta, where)[0] >> self.amount[loc]
        value = b + (~d if neg else d)
        if not -32768 <= value <= 32767:
            raise ValueError("Base plus residual overflow")
        return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    reader = ShiftReader(args.path.read_bytes())
    print(reader.mode, reader.verify())
