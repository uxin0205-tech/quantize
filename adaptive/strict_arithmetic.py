"""Cross-check exact signed floor division and clipped quotients against Python integers."""

import argparse
import os
import random
from collections import Counter

import torch
import triton
import triton.language as tl

from .machine import require_integer
from .precision import intermediate
from .strict_check import Trace
from .strict_div import bounded, floor_div


@triton.jit
def _limits(X, D, Y, N, W: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + j, j < N, 0)
    d = tl.load(D + j, j < N, 1)
    q = bounded(x, d, W)
    r = 2 * (x - q * d)
    up = ((r > d) | ((r == d) & ((q & 1) != 0))).to(x.dtype)
    tl.store(Y + j, tl.minimum(q + up, (1 << W) - 1), j < N)


def check(t, x, y, counts):
    left = torch.tensor(x, dtype=t, device="cuda")
    right = torch.tensor(y, dtype=t, device="cuda")
    actual = floor_div(left, right)
    if actual.dtype != t or actual.tolist() != [
        a // b for a, b in zip(x, y, strict=True)
    ]:
        raise ValueError(("Wrong signed quotient", t))
    counts["pairwise"] += len(x)
    for n in (1, 3, 7, 32, 192, 255, 32000, 2147483647):
        actual = floor_div(left, n)
        if actual.dtype != t or actual.tolist() != [a // n for a in x]:
            raise ValueError(("Wrong fixed quotient", n, t))
        counts["fixed"] += len(x)
    # Normalization and channel scaling broadcast opposite axes.
    u = left[:203].view(7, 29).t()
    v = right[:29, None]
    for a, b in ((u, v), (u.long(), v.int()), (u.int(), v.long())):
        if (b <= 0).any():
            continue
        out = floor_div(a, b)
        if out.tolist() != [
            [z // d for z in row]
            for row, [d] in zip(a.tolist(), b.tolist(), strict=True)
        ]:
            raise ValueError("Wrong broadcast result")
        counts["broadcast"] += out.numel()


@torch.inference_mode()
def run():
    rng = random.Random(825897)
    counts = Counter()
    for t, w in ((torch.int32, 32), (torch.int64, 64)):
        largest = (1 << (w - 1)) - 1
        numbers = [-largest - 1, largest, 0, -1, 1, 2, -2]
        divisors = [1, 2, 3, 4, 127, 255, 32000, 32767, largest]
        for i in range(1, w - 1):
            for j in [-1, 0, 1]:
                k = (1 << i) + j
                numbers.extend([k, -k])
                divisors.append(k)
        x, y = map(list, zip(*((z, d) for z in numbers for d in divisors), strict=True))
        for _ in range(16391):
            x.append(rng.randrange(-largest - 1, largest + 1))
            y.append(rng.randrange(1, largest + 1))
        check(t, x, y, counts)
        bits = 7 if t == torch.int32 else 15
        pairs = []
        for d in (1, 2, 3, 4, 127, 128, 255, 256, 32766, 32767):
            for q in (
                0,
                1,
                2,
                3,
                6,
                7,
                15,
                30,
                31,
                32,
                126,
                127,
                128,
                1023,
                2047,
                32766,
                32767,
                32768,
            ):
                for r in {0, 1, d // 2 - 1, d // 2, d // 2 + 1, d - 1}:
                    a = q * d + r
                    if 0 <= a <= min(largest, 2**31):
                        pairs.append((a, d))
        for _ in range(16391):
            pairs.append(
                (
                    rng.randrange(1 << 26 if bits == 7 else (1 << 31) + 1),
                    rng.randrange(1, 32768 if bits == 7 else 1 << 25),
                )
            )
        x, d = map(list, zip(*pairs, strict=True))
        v = torch.tensor(x, device="cuda", dtype=t)
        step = torch.tensor(d, device="cuda", dtype=t)
        out = torch.empty_like(v)
        _limits[(triton.cdiv(len(v), 256),)](v, step, out, len(v), bits, 256)

        def even(a, b, bits=bits):
            q, r = divmod(a, b)
            return min((1 << bits) - 1, q + int(r * 2 > b or (r * 2 == b and q % 2)))

        if out.tolist() != [even(a, b) for a, b in pairs]:
            raise ValueError(("Rounding differs", bits))
        counts["bounded_even"] += len(v)
    torch.cuda.synchronize()
    return dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inspect", action="store_true")
    args = p.parse_args()
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    trace = Trace(intermediate)
    with trace.capture():
        print(run(), flush=True)
    if args.inspect:
        data = trace.disassemble()
        print(data["summary"])
        require_integer(data["binaries"])
