"""Independent bit reader, exhaustive lattice centers and row-level error checks."""

from itertools import combinations

import numpy as np
import torch

from bitstorage import pack

from .scale6_codec import JOINT, decode_groups
from .scale6_snap import LEGAL, importance, optimal, pack_byte, project, signed
from .two_check import independent as two_reference


def independent(fields, count):
    if fields["codec"].item() != JOINT:
        return two_reference(fields, count)
    fields.pop("codec")
    tables = fields.pop("alphabet").reshape(4, 4)
    mult = fields["mult"].view(np.uint8)
    table = fields.pop("palette")
    fields["mult"] = table[mult % 64]
    target = np.arange(count)
    stream = fields.pop("stream").view(np.uint8)
    symbols = (stream[target // 4] // (4 ** (target % 4))) % 4
    return tables[(mult // 64)[:, None], symbols.reshape(len(mult), -1)]


def reject(fields, n):
    try:
        decode_groups(fields, n)
    except (TypeError, ValueError):
        return
    raise ValueError("Invalid table accepted")


def check_tables(rng):
    seen = 0
    for K in range(3, 12):
        points = np.sort(rng.choice(LEGAL, K, replace=False))
        for l in range(1, min(K + 1, 6)):
            hist = rng.integers(0, 100, K)
            hist[0] = 0
            actual = optimal(hist, l, points)

            def total(row, points=points, hist=hist):
                return (np.min((points[:, None] - row) ** 2, axis=1) * hist).sum()

            trials = list(combinations(points, l))
            best = min(map(total, trials))
            if total(actual) != best:
                raise ValueError("Discrete partition is not optimal")
            seen += len(trials)
    return seen


def check_rows(rng):
    n = 0
    table = np.sort(rng.choice(LEGAL, 64, replace=False))
    for groups, blocks, d, rows in [
        (1, 1, 7, 9),
        (2, 1, 16, 13),
        (2, 3, 8, 11),
        (4, 7, 3, 7),
    ]:
        c = d * blocks
        q = rng.choice([-126, -35, 0, 35, 126], (groups, rows, blocks, d))
        q[0, 0, 0] = 0
        t = rng.choice(LEGAL, (groups, rows, blocks))
        a = rng.normal(size=(groups, c, c))
        H = a @ a.transpose(0, 2, 1) + np.eye(c) * 0.1
        args = [
            torch.as_tensor(v, dtype=torch.float64)
            for v in (q.reshape(-1, d), t.flatten(), H)
        ]
        weights = importance(*args).numpy().reshape(t.shape)
        expected = np.zeros_like(weights)
        for g, r, b in np.ndindex(t.shape):
            x = q[g, r, b]
            sl = slice(b * d, (b + 1) * d)
            G = H[g, sl, sl]
            expected[g, r, b] = x @ G @ x
        expected /= (expected * t**2).mean()
        if not np.allclose(weights, expected):
            raise ValueError("Mismatched group importance")
        original = np.abs(t[..., None] - table).argmin(-1)
        ids, report = project(*args, table, True)
        result = ids.reshape(t.shape)
        for g, r in np.ndindex(t.shape[:2]):
            z = original[g, r].copy()

            def cost(row=q[g, r], scales=t[g, r], z=z, metric=H[g]):
                diff = (row * (scales - table[z])[:, None]).flatten()
                return diff @ metric @ diff

            for turn in range(3):
                for b in range(blocks) if turn != 1 else reversed(range(blocks)):
                    old = z[b]
                    error = cost()
                    for alt in range(64):
                        z[b] = alt
                        trial = cost()
                        n += 1
                        if trial < error:
                            error, old = trial, alt
                    z[b] = old
            if not np.array_equal(z, result[g, r]):
                raise ValueError(
                    ("Row updates differ from enumeration", z, result[g, r])
                )
        if report["cost"] > report["start"] + 1e-12:
            raise ValueError("Error increased")
    return n


def check_stream(rng):
    tested = 0
    for groups, d in [(1, 7), (3, 13), (17, 18), (256, 16), (261, 27)]:
        table = np.sort(rng.choice(LEGAL, 64, replace=False))
        word = (np.arange(groups) % 256).astype(np.uint8)
        code = rng.integers(4, size=(groups, d), dtype=np.uint8)
        levels = np.array(
            [
                [-126, -55, 0, 91],
                [-91, 0, 55, 126],
                [-126, -37, 37, 126],
                [-126, -35, 35, 126],
            ],
            dtype=np.int8,
        )
        src = {
            "codec": np.array([98], np.int8),
            "alphabet": levels.flatten(),
            "mult": np.ones(groups, np.int8),
            "shift": np.array([7], np.int8),
            "choice": pack(word >> 6, 2),
            "stream": pack(code, 2),
        }
        fields = pack_byte(src, table, word % 64)
        raw = decode_groups(fields, code.size)
        independent_fields = dict(fields)
        view = independent(independent_fields, code.size)
        if (
            not np.array_equal(fields["mult"].view(np.uint8), word)
            or not np.array_equal(raw["grid"], levels[(word >> 6)[:, None], code])
            or not np.array_equal(view, raw["grid"])
            or not np.array_equal(raw["mult"], signed(table)[word % 64])
            or not np.array_equal(independent_fields["mult"], raw["mult"])
        ):
            raise ValueError("Independent unpacking disagrees")
        for name in ("palette", "mult", "stream", "alphabet"):
            reject(dict(fields, **{name: fields[name][:-1]}), code.size)
        reject(dict(fields, palette=fields["palette"][::-1]), code.size)
        for invalid in (0, -128):
            f = fields["palette"].copy()
            f[0] = invalid
            reject(dict(fields, palette=f), code.size)
        tested += code.size
    return tested


if __name__ == "__main__":
    torch.set_num_threads(1)
    gen = np.random.default_rng(1230)
    print(
        "Enumerated centers",
        check_tables(gen),
        "row candidates",
        check_rows(gen),
        "decoded",
        check_stream(gen),
    )
