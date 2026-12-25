"""Scalar oracle for each dynamic header, sign, escape and reconstruction choice."""

from fractions import Fraction

import numpy as np
import torch

from infer import IntegersOnly

from .narrow_codec import MODES, Block


def clamp(x):
    return min(2**31 - 1, max(-(2**31), x))


def scale(a):
    width = max(1, (max(map(abs, a), default=0) + 126) // 127)
    return width if width < 2**15 else -((width + 1023) // 1024)


def ordinary(a):
    h = scale(a)
    unit = -1024 * h if h < 0 else h
    q = [round(Fraction(x, unit)) for x in a]
    return q, h, [clamp(x * unit) for x in q]


def error(a, y):
    return sum((z - v) ** 2 for z, v in zip(a, y, strict=True))


def group(a, kind):
    high = max(map(abs, a))
    if kind == "wide":
        e = max(0, high.bit_length() - 15)
        q = [max(-32767, min(32767, round(Fraction(x, 2**e)))) for x in a]
        return q, [e], [clamp(z * 2**e) for z in q]
    q, h, y = ordinary(a)
    if kind == "g32":
        return q, [h], y
    headers = [h, 0]
    if kind in ("g16", "switch"):
        left, right = (ordinary(v) for v in (a[:16], a[16:]))
        q, headers, y = left[0] + right[0], [left[1], right[1]], left[2] + right[2]
    if kind in ("peak", "switch") and high and sum(abs(x) == high for x in a) == 1:
        i = next(i for i, x in enumerate(a) if abs(x) == high)
        qc, hc, yc = ordinary([x if j != i else 0 for j, x in enumerate(a)])
        e = max(0, high.bit_length() - 11)
        t = round(Fraction(a[i], 2**e))
        yc[i] = clamp(t * 2**e)
        if error(a, yc) < error(a, y):
            code = (e * 1024 + abs(t)) * (1 if t > 0 else -1)
            qc[i] = -128
            return qc, [hc, code], yc
    return q, headers, y


def vectors():
    rng = np.random.default_rng(1225)
    extremes = [
        0,
        1,
        2,
        3,
        126,
        127,
        128,
        253,
        254,
        255,
        1023,
        1024,
        1025,
        2047,
        2048,
        32767,
        32768,
        65535,
        65536,
        32767 * 127,
        32767 * 127 + 1,
        2**31 - 1,
        -(2**31),
    ]
    shapes = (1, 2, 5, 17, 31, 32, 33, 63, 64, 79, 257, 512)
    for size in shapes:
        mat = rng.integers(-255, 256, (48, size), dtype=np.int32)
        mat[0] = 0
        for i, v in enumerate(extremes):
            mat[i, i % size] = v
            if i % 2 == 0 and size > 2:
                mat[i, (i + 1) % size] = v
        for i in range(len(extremes), 48):
            exp = i - 18
            mat[i] = rng.integers(-(2**exp), 2**exp, size)
            if size > 5:
                mat[i, 1:4] = [1, -3, -5]
        yield mat
    edge = []
    for shift in range(1, 32):
        for r in (-2, -1, 0, 1):
            k = min(2**31 - 1, 2**shift + r)
            for sign in (-1, 1):
                edge.append([sign * k, *range(-15, 16)])
                edge.append([0] * 16 + [sign * k] * 16)
    yield np.array(edge, dtype=np.int32)


def check(mat, kind):
    target = []
    stored = []
    headers = []
    for row in mat.tolist():
        values = [group(row[i : i + 32], kind) for i in range(0, len(row), 32)]
        q, h, y = zip(*values, strict=True)
        target.append([value for array in y for value in array])
        stored.append([value for array in q for value in array])
        headers.append(h)
    x = torch.from_numpy(mat).cuda().T.contiguous().T
    with IntegersOnly():
        b = Block(x, kind)
        out = b.restore()
        assert b.codes.dtype in (torch.int16, torch.int8) and b.headers.dtype in (
            torch.int16,
            torch.int8,
        )
        assert out.dtype == torch.int32
        assert b.nbytes == x.numel() * (1 + (kind == "wide")) + len(mat) * (
            (mat.shape[1] + 31) // 32
        ) * {"g32": 2, "wide": 1}.get(kind, 4)
    np.testing.assert_array_equal(b.codes.cpu().numpy(), stored)
    np.testing.assert_array_equal(b.headers.cpu().numpy(), headers)
    np.testing.assert_array_equal(out.cpu().numpy(), target)
    return np.count_nonzero(np.array(stored) == -128)


if __name__ == "__main__":
    for mode in MODES:
        count = peaks = 0
        for a in vectors():
            peaks += check(a, mode)
            count += a.size
        if mode in ("switch", "peak") and not peaks:
            raise AssertionError("No exceptional peaks tested")
        print(
            "Verified", mode, count, "values", peaks, "occurrences of -128", flush=True
        )
