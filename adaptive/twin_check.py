"""Independent table decoder and exhaustive tests of the two-dimensional assignments."""

from itertools import product

import numpy as np
import torch

from bitstorage import pack

from .scale6_snap import LEGAL, signed
from .twin_codec import TWIN, decode_groups
from .twin_quant import centers, encode_pair, solve
from .two_check import independent as previous


def independent(fields, count):
    if fields["codec"].item() != TWIN:
        return previous(fields, count)
    fields.pop("codec")
    alpha = fields.pop("alphabet").reshape(4, 4)
    data = fields["mult"]
    addr = data[128:].view(np.uint8).astype(np.int64)
    pair = np.arange(len(addr))
    scales = data[:128].reshape(64, 2)
    fields["mult"] = scales[addr % 64].flatten()
    other = fields.pop("choice").view(np.uint8)
    first = addr // 64
    second = other[pair // 4] // (4 ** (pair % 4)) % 4
    which = np.stack([first, second], axis=1).reshape(-1, 1)
    raw = fields.pop("stream").view(np.uint8)
    p = np.arange(count)
    code = raw[p // 4] // (4 ** (p % 4)) % 4
    return alpha[which, code.reshape(2 * len(addr), -1)]


def test_centers(rng):
    count = 0
    for size in range(2, 12):
        for rank in (1, 2):
            lattice = np.sort(rng.choice(LEGAL, size, replace=False))
            t = rng.integers(1, 2033, (95, 2))
            x = rng.integers(-3, 4, (len(t), rank, 2))
            metric = x.swapaxes(-1, -2) @ x
            metric[0] = 0
            m = metric[:, [0, 0, 1], [0, 1, 1]]
            ids = rng.integers(0, 20, len(t))
            ids[0] = 20
            old = np.full((22, 2), lattice[0])
            best = centers(t, m, ids, old, lattice)
            possible = np.array(list(product(lattice, repeat=2)))
            for j, v in enumerate(best):
                delta = t[ids == j][None] - np.vstack([v, possible])[:, None]
                err = np.einsum("gni,nij,gnj->g", delta, metric[ids == j], delta)
                if err.min() != err[0] or not np.isin(v, lattice).all():
                    raise ArithmeticError(("Better discrete center", size, rank, j))
                count += len(possible)
    print("Exhaustive center checks", count)


def test_stream(rng):
    count = 0
    for n, d in ((1, 3), (11, 16), (257, 1), (513, 9), (1024, 12)):
        idx = rng.integers(0, 4, (2 * n, d), np.uint8)
        which = rng.integers(0, 4, 2 * n, np.uint8)
        alphabet = np.array(
            [
                [-127, -44, 0, 76],
                [-76, 0, 44, 127],
                [-126, -60, 60, 126],
                [-126, -24, 24, 126],
            ],
            dtype=np.int8,
        )
        fields = {
            "stream": pack(idx, 2),
            "alphabet": alphabet.ravel(),
            "mult": np.ones(2 * n, dtype=np.int8),
            "shift": np.array([10], np.int8),
            "choice": pack(which, 2),
            "codec": np.array([98], np.int8),
        }
        table = rng.choice(LEGAL, (64, 2))
        ids = (np.arange(n) % 64).astype(np.uint8)
        raw = encode_pair(fields, table, ids)
        data = decode_groups(raw, idx.size)
        ref = dict(raw)
        q = independent(ref, idx.size)
        goal = alphabet[which[:, None], idx]
        target = signed(table[ids]).flatten()
        if not all(
            np.array_equal(a, b)
            for a, b in (
                (q, goal),
                (data["grid"], goal),
                (ref["mult"], target),
                (data["mult"], target),
            )
        ):
            raise ArithmeticError("Stream error")
        for damaged in (
            dict(raw, mult=raw["mult"][:128]),
            dict(raw, choice=raw["choice"][:-1]),
            dict(raw, stream=raw["stream"][:-1]),
            dict(raw, mult=np.zeros_like(raw["mult"])),
        ):
            try:
                decode_groups(damaged, idx.size)
            except ValueError:
                continue
            raise ValueError("Bad stream accepted")
        count += idx.size
    print("Independent pair decoder", count)


def exhaustive(rng):
    count = 0
    for g, n, b, d in [(1, 71, 3, 3), (3, 15, 4, 4), (1, 80, 1, 5)]:
        c = 2 * b * d
        raw = rng.integers(-7, 8, (g, c, c)).astype(float)
        H = raw @ raw.transpose(0, 2, 1) + np.eye(c)
        q = rng.integers(-120, 121, (g, n, b, 2, d)).astype(float)
        t = rng.choice(LEGAL, (g, n, b, 2)).astype(float)
        args = map(torch.from_numpy, (q.reshape(-1, d), t.ravel(), H))
        choices = {
            k: (table, ids.reshape(g, n, b), r) for k, table, ids, r in solve(*args)
        }
        if (
            choices["m"][2]["local"] > choices["i"][2]["local"] + 1e-9
            or choices["v"][2]["gain_sse"] > choices["i"][2]["gain_sse"]
        ):
            raise ValueError("Lloyd did not improve the target")
        table, start, _ = choices["m"]
        final = choices["x"][1]
        for i, r in np.ndindex(g, n):
            idx = start[i, r].copy()

            def cost(
                indices,
                codes=q[i, r],
                steps=t[i, r],
                palette=table,
                width=c,
                matrix=H[i],
            ):
                e = (codes * (steps - palette[indices])[..., None]).reshape(-1, width)
                return ((e @ matrix) * e).sum(1)

            for turn in range(3):
                for j in range(b) if turn != 1 else reversed(range(b)):
                    pool = np.tile(idx, (64, 1))
                    pool[:, j] = np.arange(64)
                    loss = cost(pool)
                    if loss.min() < loss[idx[j]]:
                        idx[j] = loss.argmin()
                    count += 64
            if cost(idx)[0] != cost(final[i, r])[0]:
                raise ArithmeticError(
                    ("Unexpected row score", i, r, cost(idx), cost(final[i, r]))
                )
    print("Row reassignment proposals", count)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng = np.random.default_rng(1234)
    test_centers(rng)
    test_stream(rng)
    exhaustive(rng)
