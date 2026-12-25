"""Offline per-step multiplier projection, with independent and four-half neighborhoods."""

import torch

from .twin_quant import geometry


def terms(q, H):
    """Return within-pair metrics, left pair indices and adjacent cross terms."""
    m = geometry(q, H)
    g, n, b, _ = m.shape
    d = q.shape[-1]
    local = m.reshape(-1, 3)
    if b < 2:
        return (
            local,
            torch.empty(0, device=q.device, dtype=torch.long),
            q.new_empty((0, 2, 2)),
        )
    v = q.reshape(g, n, b, 2, d)
    left = torch.arange(g * n * b, device=q.device).reshape(g, n, b)[
        ..., : b // 2 * 2 : 2
    ]
    weights = H.reshape(g, b, 2, d, b, 2, d)
    adjacent = torch.stack(
        [weights[:, j, :, :, j + 1] for j in range(0, b - 1, 2)], dim=1
    )
    cross = torch.einsum(
        "gnbid,gbidjk,gnbjk->gnbij", v[:, :, : b // 2 * 2 : 2], adjacent, v[:, :, 1::2]
    )
    return local, left.flatten(), cross.reshape(-1, 2, 2)


def distance(target, table, metric):
    """The table can be shared by multiple pairs or already indexed per row."""
    x = target[:, 0, None] - table[..., 0]
    y = target[:, 1, None] - table[..., 1]
    if metric is None:
        return x.square() + y.square()
    a, b, c = metric.unbind(1)
    return (x * (a[:, None] * x + 2 * b[:, None] * y) + c[:, None] * y * y).clamp_min_(
        0
    )


def candidates(cost, initial, count):
    # Ties keep the initial code where possible, including projections of zero vectors.
    best = cost.argmin(1)
    old = cost.gather(1, initial[:, None])
    best = torch.where(old[:, 0] <= cost.gather(1, best[:, None])[:, 0], initial, best)
    if count == 1:
        return best[:, None]
    work = cost.clone()
    work.scatter_(1, best[:, None], -1.0)
    return torch.argsort(work, dim=1, stable=True)[:, :count].contiguous()


def choose(target, table, initial, metric=None, left=None, cross=None):
    costs = distance(target, table, metric)
    if left is None or not left.numel():
        return candidates(costs, initial, 1)[:, 0]
    shortlist = candidates(costs, initial, 4)
    individual = costs.gather(1, shortlist)
    err = target[:, None, :] - torch.gather(
        table, 1, shortlist[:, :, None].expand(-1, -1, 2)
    )
    # Individual quadratic costs plus twice the cross term for each neighborhood.
    right = left + 1
    scores = (
        individual[left, :, None]
        + individual[right, None, :]
        + 2 * ((err[left] @ cross) @ err[right].transpose(1, 2))
    )
    best = scores.flatten(1).argmin(1)
    out = shortlist[:, 0].clone()
    out[left] = shortlist[left, best // 4]
    out[right] = shortlist[right, best % 4]
    return out


def group_error(target, table, metric, left, cross, selection):
    err = target - table.gather(1, selection[:, None, None].expand(-1, 1, 2))[:, 0]
    a, b, c = metric.unbind(-1)
    x, y = err.unbind(-1)
    diag = a * x.square() + 2 * b * x * y + c * y.square()
    corr = 2 * torch.einsum("bi,bij,bj->b", err[left], cross, err[left + 1])
    return diag.sum() + corr.sum(), diag[left] + diag[left + 1] + corr
