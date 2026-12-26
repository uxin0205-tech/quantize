"""Independent two-bit decoding plus small full-row and enumeration checks."""

import numpy as np
import torch

from region_audit import reference_grid
from region_fit import int_scale

from .two_codec import TERNARY, TWO, decode_groups
from .two_fit import ORDER, candidates, encoded, solve

BOOKS = {
    n: {"values": v, "unit": u / 126}
    for n, v, u in (
        ("T", [-126, 0, 126], 1.225),
        ("Z", [-126, -53, 0, 68], 1.94),
        ("R", [-68, 0, 53, 126], 1.94),
        ("D", [-126, -37, 37, 126], 1.55),
        ("H", [-126, -22, 22, 126], 2.1),
    )
}


def independent(fields, count):
    """Read the bits MSB-agnostically via little-endian integer masks."""
    if fields["codec"].item() not in (TERNARY, TWO):
        return reference_grid(fields, count)
    tag = fields.pop("codec").item()
    tab = fields.pop("alphabet").reshape(-1, 4)
    n = fields["mult"].size
    raw = fields.pop("stream").view(np.uint8)
    pos = np.arange(count)
    idx = ((raw[pos // 4] >> ((pos % 4) * 2)) & 3).reshape(n, -1)
    if tag == TERNARY and (idx == 3).any():
        raise ValueError("Disallowed fourth symbol")
    if len(tab) > 1:
        selectors = fields.pop("choice").view(np.uint8)
        width = 1 if len(tab) == 2 else 2
        off = np.arange(n) * width
        which = (selectors[off // 8] >> (off % 8)) & (len(tab) - 1)
        return tab[which[:, None], idx]
    return tab[0, idx]


def reject(fields, count):
    try:
        decode_groups(fields, count)
    except (TypeError, ValueError):
        return
    raise ValueError("Invalid packet accepted")


def main():
    torch.manual_seed(1228)
    torch.set_num_threads(1)
    count = checks = 0
    for g, rows, d, k in (
        (1, 17, 3, 1),
        (3, 9, 7, 4),
        (1, 5, 16, 3),
        (2, 11, 4, 1),
        (1, 1, 27, 1),
    ):
        x = torch.randn(g, rows, d * k) * 0.01
        if rows > 1:
            x[0, 0] = 0
        matrix = torch.randn(g, d * k, d * k)
        H = matrix @ matrix.transpose(-1, -2) + torch.eye(d * k)[None] * 0.3
        results = solve(x, H, d, BOOKS)
        for m, (q, mul, step, shift, selection, info) in results.items():
            fields = encoded(m, q, mul, shift, selection, BOOKS)
            reconstructed = independent(dict(fields), x.numel())
            if not np.array_equal(q.numpy(), reconstructed):
                raise ValueError("Two-bit reference mismatch")
            actual = torch.where(mul < 0, -mul.float() / 16, mul.float()) * (
                2.0**-shift
            )
            error = x - (q * actual[:, None]).reshape_as(x)
            cost = ((error @ H) * error).sum(-1).double().sum().item()
            if abs(info["final"] - cost) > 1e-7 or cost > info["first"] + 1e-6:
                raise ArithmeticError("Incorrect objective")
            count += x.numel()
            reject(dict(fields, stream=fields["stream"][:-1]), x.numel())
            reject(dict(fields, mult=np.zeros_like(fields["mult"])), x.numel())
            reject(dict(fields, alphabet=-fields["alphabet"]), x.numel())
            if "choice" in fields:
                reject(dict(fields, choice=fields["choice"][:-1]), x.numel())
                if "choice" in fields and len(selection) % 4:
                    corrupted = fields["choice"].copy()
                    corrupted[-1] |= np.int8(-128)
                    reject(dict(fields, choice=corrupted), x.numel())
            if m == "tri2":
                corrupted = fields["stream"].copy()
                corrupted[0] |= 3
                reject(dict(fields, stream=corrupted), x.numel())
        if k == 1:
            # One block per row. Compare with scalar enumeration over all offered codes.
            q, _, s, shift, *_ = results["adapt2"]
            pool, _ = candidates(x, H, BOOKS, shift)
            pool = pool[:, :, : pool.shape[2] // len(ORDER) * 4]
            for i in range(g):
                for j in range(rows):
                    f = x[i, j]
                    candidates_row = pool[i, j].float()
                    p = candidates_row @ H[i]
                    numerator = (f * p).sum(-1)
                    denom = (candidates_row * p).sum(-1).clamp_min(1e-25)
                    _, a = int_scale((numerator / denom).clamp_min(0), shift)
                    e = f - candidates_row * a[:, None]
                    best = ((e @ H[i]) * e).sum(-1).min()
                    delta = f - (q * s).view_as(x)[i, j]
                    if not torch.allclose(
                        delta @ H[i] @ delta, best, rtol=1e-5, atol=1e-7
                    ):
                        raise ValueError("Incorrect optimal score among proposals")
                    checks += len(a)
    print(
        "Verified",
        count,
        "weights,",
        checks,
        "single-group discrete proposals, directional padding and malformed streams",
    )


if __name__ == "__main__":
    main()
