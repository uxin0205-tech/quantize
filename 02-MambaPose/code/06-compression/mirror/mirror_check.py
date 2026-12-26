"""Compare the local parity repair with exhaustive opposite-parity replacements."""

import numpy as np
import torch

from .mirror_codec import decode_groups
from .mirror_fit import encode, repair, solve


def check(levels, d):
    n = 19
    idx = torch.randint(len(levels), (2, n, d))
    matrix = torch.randn(2, d, d, dtype=torch.float64)
    H = matrix @ matrix.mT + torch.eye(d, dtype=torch.float64) * 0.1
    x = torch.randn(2, n, d, dtype=torch.float64) * 75
    q = levels[idx]
    grad = (x - q) @ H
    checked = 0
    for sign in (1, -1):
        out, conflict = repair(
            q, grad, H.diagonal(dim1=-2, dim2=-1)[:, None, :], levels, sign
        )
        for g in range(2):
            for r in range(n):
                start = q[g, r]
                is_odd = int(idx[g, r].sum()) % 2
                if is_odd == int(sign < 0):
                    assert torch.equal(out[g, r], start) and not conflict[g, r]
                    continue
                alternatives = []
                for j in range(d):
                    raw = levels[1 - int(idx[g, r, j] % 2) :: 2]
                    values = start.expand(len(raw), d).clone()
                    values[:, j] = raw
                    alternatives.append(values)
                error = x[g, r] - torch.cat(alternatives)
                best = ((error @ H[g]) * error).sum(-1).min()
                got = x[g, r] - out[g, r]
                assert torch.allclose(got @ H[g] @ got, best, rtol=1.0e-11, atol=1.0e-8)
                assert conflict[g, r]
                checked += len(error)
    return checked


def codec(b, levels):
    g, n, d, k = 2, 7, 5, 3
    x = torch.randn(g, n, d * k)
    mat = torch.randn(g, d * k, d * k)
    H = mat @ mat.mT + 0.1 * torch.eye(d * k)
    idx = torch.randint(2**b, (g * n * k, d))
    base = levels[idx.numpy()]
    candidates = solve(
        x, torch.from_numpy(base), torch.full((g * n * k, 1), 0.015625), 12, H, levels
    )
    losses = {}
    for k, (q, m, s, r, meta) in candidates.items():
        f = encode(q, m, r, 12, levels, b, k, x.shape)
        raw = int.from_bytes(f["stream"].tobytes(), "little")
        ids = np.array([(raw >> (i * b)) % 2**b for i in range(x.numel())]).reshape(
            q.shape
        )
        signs = np.zeros(len(ids), bool)
        if k == "y":
            signs = ids.sum(1) % 2 != 0
        if k == "x":
            flags = int.from_bytes(f["directions"].tobytes(), "little")
            signs = np.array([bool((flags >> i) & 1) for i in range(len(ids))])
            bad = f["directions"].copy()
            bad[-1] |= 64
            try:
                decode_groups(dict(f, directions=bad), x.numel())
            except ValueError:
                pass
            else:
                raise ValueError("Accepted nonzero tail")
        found = levels[ids] * np.where(signs[:, None], -1, 1)
        assert np.array_equal(found, q.numpy())
        orig = x - (q * s).view_as(x)
        losses[k] = ((orig @ H) * orig).sum(-1)
        assert np.isclose(meta["loss"], float(losses[k].sum()))
    assert (losses["x"] <= torch.minimum(losses["o"], losses["y"]) + 1.0e-5).all()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1220)
    total = 0
    for b in (3, 4):
        levels = (
            np.array([-126, -83, -52, -25, 0, 31, 66, 113], np.int8)
            if b == 3
            else np.arange(-8, 8, dtype=np.int8) * 15
        )
        for d in (1, 9, 24, 27, 32, 48, 64, 72):
            total += check(torch.as_tensor(levels, dtype=torch.float64), d)
        codec(b, levels)
    print("Compared", total, "possible single-coordinate repairs and 6 encoded cases")


if __name__ == "__main__":
    main()
