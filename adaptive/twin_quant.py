"""Joint scale codebooks constrained to legal signed multipliers."""

import numpy as np
import torch

from bitstorage import pack, unpack

from .scale6_snap import LEGAL, optimal, signed, snap
from .twin_codec import TWIN, unpack_pair
from .two_codec import TWO

ITERATIONS = 12


def encode_pair(fields, table, ids):
    n = fields["mult"].size
    if (
        int(fields["codec"].item()) != TWO
        or n % 2
        or ids.shape != (n // 2,)
        or ids.dtype != np.uint8
        or np.any(ids >= 64)
        or table.shape != (64, 2)
        or fields["alphabet"].shape != (16,)
    ):
        raise ValueError("Incompatible paired stream")
    c = unpack(fields["choice"], n, 2).reshape(-1, 2)
    head = signed(table).flatten()
    word = ((c[:, 0] << 6) | ids).view(np.int8)
    result = dict(
        fields,
        codec=np.array([TWIN], np.int8),
        mult=np.r_[head, word],
        choice=pack(c[:, 1], 2),
    )
    restored = unpack_pair(result)
    for k, v in fields.items():
        expect = v if k != "mult" else signed(table[ids]).flatten()
        if not np.array_equal(restored[k], expect):
            raise ArithmeticError(("Reconstruction mismatch", k))
    return result


def scalar(t):
    centers = []
    for data in t.T:
        counts = np.bincount(np.searchsorted(LEGAL, data), minlength=len(LEGAL))
        centers.append(optimal(counts, levels=8))
    return np.stack(np.meshgrid(*centers, indexing="ij"), axis=2).reshape(64, 2)


def closest(t, metric, table):
    # The learned integer scales remain small. Form distances from differences.
    u = t[:, 0, None] - table[None, :, 0]
    v = t[:, 1, None] - table[None, :, 1]
    a, b, c = metric.T
    dist = u * (a[:, None] * u + 2 * b[:, None] * v) + c[:, None] * v * v
    choice = np.argmin(dist, 1)
    return choice.astype(np.uint8), dist[np.arange(len(t)), choice].sum()


def centers(t, metric, ids, old, lattice=LEGAL):
    """Exact 2-D discrete minimization within each currently assigned cluster."""

    def reduce(v):
        return np.bincount(ids, weights=v, minlength=len(old))[:, None]

    a, b, c = metric.T
    x, y = t.T
    d = reduce(a * x + b * y)
    e = reduce(b * x + c * y)
    A, B, C = reduce(a), reduce(b), reduce(c)
    u = lattice[None, :]
    residual = e - B * u
    z = np.divide(residual, C, where=C > 0, out=np.zeros_like(residual))
    v = lattice[snap(z, lattice)]
    cost = (A * u - 2 * d) * u + (C * v - 2 * residual) * v
    i = cost.argmin(1)
    result = np.stack((lattice[i], v[np.arange(len(i)), i]), 1)
    return np.where((A + C) > 0, result, old)


def lloyd(t, metric, initial):
    table = initial
    ids, best = closest(t, metric, table)
    path = [float(best)]
    for _ in range(ITERATIONS):
        new = centers(t, metric, ids, table)
        fresh, cost = closest(t, metric, new)
        if not np.isfinite(cost) or cost > best + 1e-7 * (1 + best):
            raise ArithmeticError(
                ("Pair objective increased", float(best), float(cost))
            )
        if cost < best:
            ids, table, best = fresh, new, cost
        path.append(float(best))
    return table, ids, path


def geometry(q, H):
    # Dimensions are input directions, output rows, parent groups, halves and channels.
    g, c, _ = H.shape
    d = q.shape[1]
    b = c // (2 * d)
    Z = q.view(g, -1, b, 2, d)
    left, right = Z.unbind(3)

    def matrix(i, j):
        return torch.stack(
            [
                H[:, k + i * d : k + (i + 1) * d, k + j * d : k + (j + 1) * d]
                for k in range(0, c, 2 * d)
            ],
            1,
        )

    def cross(x, y, i, j):
        vals = x.transpose(1, 2) @ matrix(i, j)
        return (vals.transpose(1, 2) * y).sum(-1)

    out = torch.stack(
        (cross(left, left, 0, 0), cross(left, right, 0, 1), cross(right, right, 1, 1)),
        -1,
    )
    a, u, c = out.unbind(-1)
    if (
        (a < 0).any()
        or (c < 0).any()
        or (u.square() > a * c * (1 + 1e-7) + 1e-14).any()
    ):
        raise ArithmeticError("Input moment is not positive semidefinite")
    return out


def evaluate(q, t, H, table, ids, metric, correct):
    g, c, _ = H.shape
    d = q.shape[1]
    b = c // (2 * d)
    codes = q.reshape(g, -1, b, 2, d)
    t = t.reshape(g, -1, b, 2)
    start = torch.as_tensor(ids, device=q.device, dtype=torch.long).reshape(g, -1, b)
    palette = torch.as_tensor(table, device=q.device, dtype=torch.double)
    choice = start.clone()

    def err(index):
        return (codes * (t - palette[index])[..., None]).reshape(g, -1, c)

    def penalty(e):
        return ((e @ H) * e).sum(-1)

    base = penalty(err(start))
    if correct:
        for itr in range(3):
            grad = err(choice) @ H
            for j in range(b) if itr != 1 else reversed(range(b)):
                sl = slice(2 * j * d, 2 * (j + 1) * d)
                z = codes[:, :, j]
                gate = (grad[:, :, sl].reshape_as(z) * z).sum(-1)
                h11, h12, h22 = metric[:, :, j].unbind(-1)
                delta = palette - palette[choice[:, :, j]][:, :, None, :]
                u, v = delta.unbind(-1)
                benefit = (
                    2
                    * (
                        gate[:, :, 0:1] * u
                        + gate[:, :, 1:] * v
                        - h12[:, :, None] * u * v
                    )
                    - h11[:, :, None] * u.square()
                    - h22[:, :, None] * v.square()
                )
                gain, best = benefit.max(-1)
                use = gain > 0
                update = palette[best] - palette[choice[:, :, j]]
                diff = (
                    torch.where(use[..., None], update, 0.0)[..., None] * z
                ).flatten(-2)
                grad -= diff @ H[:, sl]
                choice[:, :, j] = torch.where(use, best, choice[:, :, j])
        better = penalty(err(choice)) < base
        choice = torch.where(better[:, :, None], choice, start)
    end = penalty(err(choice))
    energy = penalty((codes * t[..., None]).reshape(g, -1, c)).sum()
    if not torch.isfinite(end).all() or (end > base + 1e-7).any() or energy <= 0:
        raise ArithmeticError("Increased full covariance error")
    z = palette[choice] - t
    x, y = z.unbind(-1)
    a, f, cross = metric.unbind(-1)
    local = (x * (a * x + 2 * f * y) + y * y * cross).sum()
    r = {
        "pairs": ids.size,
        "rows": end.numel(),
        "reassigned": int((choice != start).sum()),
        "improved": int((end < base).sum()),
        "changed": int((z != 0).sum()),
        "gain_sse": int(z.square().sum()),
        "local": float(local / energy),
        "initial": float(base.sum() / energy),
        "relative": float(end.sum() / energy),
        "used": int(torch.unique(choice).numel()),
        "worst": float((end - base).max() / energy),
    }
    return choice.to(torch.uint8).flatten().cpu().numpy(), r


def solve(q, t, H):
    metric = geometry(q, H)
    w = metric.reshape(-1, 3).cpu().numpy()
    a = t.reshape(-1, 2).cpu().numpy().astype(np.int32)
    unweighted = np.broadcast_to([1.0, 0.0, 1.0], w.shape)
    initial = scalar(a)
    independent = closest(a, unweighted, initial)[0]
    plain = lloyd(a, unweighted, initial)
    weighted = lloyd(a, w, initial)
    candidates = {
        "i": (initial, independent, []),
        "v": plain,
        "m": weighted,
        "x": weighted,
    }
    for key, (table, ids, curve) in candidates.items():
        best, report = evaluate(q, t, H, table, ids, metric, key == "x")
        yield key, table, best, {**report, "lloyd": curve}
