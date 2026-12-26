"""Block-coordinate optimization admitting cross-group correlations, at constant storage cost."""

import torch

from region_fit import int_scale

from .grids import codec


def centered(H, mu, d, has_bias, ridge=0.1):
    # Match the damping of the independent groups, including depthwise convolutions.
    if has_bias:
        H = H - mu[:, None, :] * mu[:, :, None]
    H = (H + H.transpose(1, 2)) * 0.5
    diag = H.diagonal(dim1=-1, dim2=-2)
    diag.clamp_min_(0.0)
    level = diag.reshape(-1, d).mean(-1, keepdim=True).clamp_min(1e-10) * ridge
    diag.add_(level.expand(-1, d).reshape_as(diag))
    return H


def refine(w, q0, s0, shift, H, bits, table=None, sweeps=2, inner=8, extra=None):
    """For each block, solve conditional integer changes, then update the full residual.

    extra is an optional linear drive in the same units as (w - q*s) @ H.
    """
    d = q0.shape[1]
    g, c, _ = H.shape
    k = c // d
    q = q0.float().reshape(g, -1, c)
    x = w.view_as(q)
    s = s0.reshape(g, -1, k).clone()
    nearest = codec(table, bits, x.device)

    def residual():
        return x - (q.reshape(g, -1, k, d) * s.unsqueeze(-1)).reshape_as(x)

    before = residual()

    def error(delta):
        value = (delta @ H) * delta
        if extra is not None:
            value += 2 * delta * extra
        return value.sum(-1)

    start = error(before)
    grad = before @ H
    if extra is not None:
        grad.add_(extra)
    for turn in range(sweeps):
        for j in range(k) if turn % 2 == 0 else range(k - 1, -1, -1):
            span = slice(j * d, (j + 1) * d)
            row = H[:, span, :]
            G = row[:, :, span]
            diag = G.diagonal(dim1=1, dim2=2)[:, None, :]
            old = q[:, :, span]
            scale = s[:, :, j : j + 1]
            block = grad[:, :, span]
            u = block / scale
            alt = old.clone()
            for _ in range(inner):
                change = nearest(alt + u / diag) - alt
                gain = change * (2 * u - change * diag)
                peak, idx = gain.max(-1, keepdim=True)
                chosen = change.gather(-1, idx) * (peak > 0)
                alt.scatter_add_(-1, idx, chosen)
                u -= chosen * G.gather(1, idx.expand(-1, -1, d))
            denom = (alt * (alt @ G)).sum(-1, keepdim=True)
            target = scale * (
                1 + (u * alt).sum(-1, keepdim=True) / denom.clamp_min(1e-25)
            )
            target = torch.where(denom > 0, target, scale)
            _, candidate = int_scale(target.clamp_min(0.0), shift)
            delta = alt * candidate - old * scale
            decrease = (delta * (2 * block - delta @ G)).sum(-1, keepdim=True)
            ok = decrease > 0
            step = torch.where(ok, delta, 0.0)
            grad -= step @ row
            old.copy_(torch.where(ok, alt, old))
            scale.copy_(torch.where(ok, candidate, scale))
    end = error(residual())
    # Exact row-level fallback for finite-precision cancellation.
    good = end < start
    q = torch.where(good[:, :, None], q, q0.reshape_as(q)).char().reshape(-1, d)
    s = torch.where(good[:, :, None], s, s0.reshape_as(s)).reshape(-1, 1)
    m, step = int_scale(s, shift)
    if not torch.equal(s, step) or not torch.isfinite(end).all():
        raise ArithmeticError("Step mismatch or nonfinite output")
    return (
        q,
        m.reshape(-1),
        s,
        shift,
        {
            "initial": float(start.sum()),
            "final": float(torch.minimum(start, end).sum()),
            "changed": int((q != q0).sum()),
            "changed_steps": int((s != s0).sum()),
            "improved_rows": int(good.sum()),
        },
    )
