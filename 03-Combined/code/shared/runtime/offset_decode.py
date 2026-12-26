"""Reorder the M04 E-1 ROM using row information already present in its directory."""

import lzma
import struct

import numpy as np

LENGTHS = struct.Struct("<5I")
LAYOUT = ((1536, 32), (1152, 16), (1152, 16), (2304, 16))
MAX_BYTES = 8 << 20


def reorder(data, *, encode, delta=True, order="pair", values=True):
    """Keep every field length and use a stable permutation derived from the header."""
    if not LENGTHS.size <= len(data) <= MAX_BYTES:
        raise ValueError("Directory length out of range")
    lengths = LENGTHS.unpack_from(data)
    first = LENGTHS.size + sum(lengths[:3])
    end = first + lengths[3]
    if end > len(data) or end - first < 8192:
        raise ValueError("Incomplete E-1 table")
    raw = bytearray(data)
    if values:
        lut = np.frombuffer(raw, "<u2", 4096, first)
        if encode:
            lut[1:] = np.diff(lut)
        else:
            lut[:] = np.cumsum(lut, dtype=np.uint16)
    p = first + 8192
    for rows, width in LAYOUT:
        head = p + rows + 2 * (rows + 1)
        if head > end:
            raise ValueError("Truncated row offsets")
        starts = np.frombuffer(raw, np.uint8, rows, p)
        offsets = np.frombuffer(raw, "<u2", rows + 1, p + rows)
        if offsets[0]:
            raise ValueError("Nonzero first row offset")
        spans = (
            np.diff(offsets.astype(np.int32))
            if encode or not delta
            else offsets[1:].astype(np.int32)
        )
        size = int(spans.sum())
        if (
            np.any(spans < 0)
            or np.any(starts + spans > width)
            or size > 65535
            or head + size > end
        ):
            raise ValueError("Invalid E-1 row span")
        if delta:
            offsets[1:] = spans if encode else np.cumsum(spans)
        if order:
            if order == "pair":
                key = spans * (width + 1) + starts
            elif order == "length":
                key = spans
            elif order == "position":
                key = starts
            else:
                raise ValueError("Unknown ROM order")
            indices = np.argsort(np.repeat(key, spans), kind="stable")
            codes = np.frombuffer(raw, np.uint8, size, head)
            if encode:
                codes[:] = codes[indices]
            else:
                codes[indices] = codes.copy()
        p = head + size
    return bytes(raw)


def expand(data):
    reader = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=8 << 20)
    try:
        buf = reader.decompress(data, MAX_BYTES + 1)
    except lzma.LZMAError as exc:
        raise ValueError("Invalid XZ stream") from exc
    if not reader.eof or reader.unused_data:
        raise ValueError("Oversized or incomplete directory")
    return reorder(buf, encode=False)
