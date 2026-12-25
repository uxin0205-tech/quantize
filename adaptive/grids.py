"""Distribution fitting and quantization on the exact signed integer multiplier lattice."""

import numpy as np
import torch

from bitstorage import TABLE_TAG, pack
from region_fit import int_scale, scale_shift
from region_layout import check_field


def learn_table(distribution, bits, limit=6.0):
    """Weighted one-dimensional Lloyd steps with a fixed zero and integer final levels."""
    centers = (np.arange(len(distribution)) + 0.5) * 2 * limit / len(
        distribution
    ) - limit
    n = 2**bits
    # Fit under the empirical histogram rather than assuming Gaussian weights.
    m = n // 2
    initial = 3.6 if bits > 4 else 3.0
    levels = np.arange(-m, m) * initial / m
    for _ in range(64):
        bins = np.searchsorted((levels[1:] + levels[:-1]) / 2, centers)
        x = np.bincount(bins, weights=distribution * centers, minlength=n)
        total = np.bincount(bins, weights=distribution, minlength=n)
        update = np.divide(x, total, out=levels.copy(), where=total > 0)
        update[m] = 0
        if np.allclose(levels, update, rtol=0, atol=1e-8):
            break
        levels = update
    factor = max(abs(levels)) / 126
    q = np.rint(levels / factor).astype(int)
    q[m] = 0
    for i in range(m - 1, -1, -1):
        q[i] = min(q[i], q[i + 1] - 1)
    for i in range(m + 1, n):
        q[i] = max(q[i], q[i - 1] + 1)
    if np.max(np.abs(q)) > 127 or not (np.diff(q) > 0).all():
        raise ValueError("Codebook quantization")
    return q.astype(np.int8), float(factor)


def normalized_hist(w, d):
    x = w.detach().float().view(-1, d)
    unit = x.square().mean(1, keepdim=True).sqrt().clamp_min(1e-15)
    return (
        torch.histc((x / unit).clamp(-6, 6), bins=4096, min=-6, max=6)
        .double()
        .cpu()
        .numpy()
    )


def transform(x, groups, k):
    return (
        x.reshape(groups, -1, k, x.size(-1))
        .transpose(1, 2)
        .reshape(groups * k, -1, x.size(-1))
    )


def original_shape(x, groups, k):
    return (
        x.reshape(groups, k, -1, x.size(-1))
        .transpose(1, 2)
        .reshape(-1, x.size(-1))
        .contiguous()
    )


def codec(table, bits, device):
    if table is not None:
        levels = torch.from_numpy(table).to(device).float()
        if len(levels) != 2**bits or levels.min() < -127 or levels.max() > 127:
            raise ValueError("Invalid table")
        borders = (levels[1:] + levels[:-1]) / 2

        def snap(points):
            return levels[torch.bucketize(points.contiguous(), borders)]
    else:
        high = 1 << (bits - 1)

        def snap(points):
            return points.round().clamp(max(-high, -127), high - 1)

    return snap


def optimize(
    w,
    q0,
    s0,
    shift,
    H,
    groups,
    bits,
    table=None,
    factor=None,
    joint=True,
    cycles=3,
    warm=None,
):
    """Alternate code updates with the constrained one-scale optimum per group.

    w is the unflattened reference tensor. H is (grouped input blocks, d, d).
    No per-coefficient scales or layer exceptions are introduced.
    """
    k = H.shape[0] // groups
    d = H.shape[-1]
    x = transform(w.view(-1, d), groups, k)
    q = transform(q0.float(), groups, k)
    s = transform(s0.float().view(-1, 1), groups, k)
    nearest = codec(table, bits, x.device)
    diag = H.diagonal(dim1=1, dim2=2)[:, None, :]
    if not torch.isfinite(H).all() or (diag <= 0).any():
        raise ValueError("Covariance")

    def objective(code, step):
        residual = x - code * step
        return ((residual @ H) * residual).sum(-1, keepdim=True)

    before = objective(q, s)
    err = before.clone()

    def take(alt, step):
        nonlocal err, q, s
        loss = objective(alt, step)
        good = (loss < err) & (loss >= 0)
        err = torch.where(good, loss, err)
        s = torch.where(good, step, s)
        q = torch.where(good, alt, q)

    if table is not None:
        if not joint or factor is None:
            raise ValueError("Need a fitted grid")
        base = x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12) * factor
        tail = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / max(
            abs(int(table[0])), int(table[-1])
        )
        shift = scale_shift(torch.minimum(base * 1.15, tail * 1.25).clamp_min(2e-10))
        err = torch.full_like(before, torch.inf)
        for step in (
            base,
            tail,
            base * 0.72,
            base * 0.86,
            base * 1.2,
            tail * 0.88,
            tail * 1.12,
        ):
            _, step = int_scale(step, shift)
            take(nearest(x / step), step)
    elif joint:
        if warm is not None:
            take(transform(warm.float(), groups, k), s)
        # Keep the original optimum from the MSE grid among the alternatives.
        base = s.clone()
        for ratio in (0.9, 0.96, 1.04, 1.1):
            _, step = int_scale(base * ratio, shift)
            take(nearest(x / step), step)
    boundary = err.clone()
    for _ in range(cycles if joint else 1):
        # Conditional optimum of one coefficient, then exact rank-one feedback.
        trial = q.clone()
        residual = x / s - q
        grad = residual @ H
        for _ in range(12 if joint else 16):
            delta = nearest(trial + grad / diag) - trial
            gain = delta * (2 * grad - delta * diag)
            maxgain, idx = gain.max(-1, keepdim=True)
            change = delta.gather(-1, idx) * (maxgain > 0)
            trial.scatter_add_(2, idx, change)
            grad -= change * H.gather(1, idx.expand(-1, -1, d))
        take(trial, s)
        if joint:
            proj = q @ H
            denom = (proj * q).sum(-1, keepdim=True)
            best = torch.where(
                denom > 0, (proj * x).sum(-1, keepdim=True) / denom.clamp_min(1e-26), s
            )
            _, step = int_scale(best.clamp_min(1e-16), shift)
            take(q, step)
    m, replay = int_scale(s, shift)
    if (
        not torch.equal(s, replay)
        or not torch.isfinite(err).all()
        or (err > boundary + 1e-7).any()
    ):
        raise ArithmeticError("Invalid scaled codebook fit")
    q = original_shape(q, groups, k).char()
    m = original_shape(m, groups, k).reshape(-1)
    s = original_shape(s, groups, k)
    return (
        q,
        m,
        s,
        shift,
        {
            "uniform": float(before.sum()),
            "initial": float(boundary.sum()),
            "final": float(err.sum()),
            "changed": int((q != q0).sum()) if table is None else None,
        },
    )


def encode(q, m, shift, w, bits, table=None):
    raw = q.cpu().numpy()
    data = {
        "shift": np.array([shift], np.int8),
        "mult": m.cpu().numpy().reshape(-1).copy(),
    }
    if table is not None:
        lookup = np.full(256, 255, np.uint8)
        lookup[table.view(np.uint8)] = np.arange(len(table), dtype=np.uint8)
        coded = lookup[raw.view(np.uint8)]
        if (coded == 255).any():
            raise ValueError("Unknown codebook entry")
        data["alphabet"] = table
        tag = TABLE_TAG + bits
    else:
        coded = raw
        tag = bits
    data["codec"] = np.asarray([tag], np.int8)
    data["stream"] = pack(coded, bits)
    check_field(data, w.shape, raw)
    return data


def decode(fields, w):
    from bitstorage import decode_groups

    data = decode_groups(fields, w.numel())
    q = torch.from_numpy(data["grid"]).to(w.device)
    mult = torch.from_numpy(data["mult"]).to(w.device).float().view(-1, 1)
    shift = int(data["shift"].item())
    step = torch.where(mult < 0, -mult / 16, mult) * (2.0**-shift)
    return q, step, shift
