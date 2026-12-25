"""Independent integer oracle for E-1 under variable input, near retention and DC drift."""

from pathlib import Path

import torch

from integer_ops import matmul
from m04_integer import M04, U, scan, sqrt_floor


def reference(u, delta, b, c, skip, bias, curves, softplus):
    groups, length, inner = u.shape[1:]
    table = curves.long().view(groups, inner, -1) + 16384
    if groups == 4:
        left = table[:, :, :1]
    else:
        left = torch.full((groups, inner, 1), 32768, dtype=torch.int64)
    step = 24 * U // table.shape[-1]
    table = torch.cat([left, table], -1)
    s = delta.long() + bias.view(groups, 1, inner)
    pos = (s + 12 * U).clamp(0, 24 * U)
    j = (pos // step).clamp_max(table.shape[-1] - 2)
    f = pos - j * step
    ix = (
        torch.arange(groups).view(groups, 1, 1),
        torch.arange(inner).view(1, 1, inner),
    )
    alpha = (table[*ix, j] * (step - f) + table[*ix, j + 1] * f + step // 2) // step
    z = s.abs().clamp_max(8 * U)
    i = (z // 2048).clamp_max(31)
    r = z - i * 2048
    dt = (
        s.clamp_min(0) + (softplus[i] * (2048 - r) + softplus[i + 1] * r + 4096) // 8192
    )
    raw = ((dt * b[..., None] + 32) // 64 * u + 4096) // U
    prefix = raw.cumsum(2)
    bound = prefix.amax(2).clamp_min(0) - prefix.amin(2).clamp_max(0)
    units = torch.ones_like(bound)
    while (bound >= 32000 * units).any():
        units *= (bound >= 32000 * units).long() + 1
    h = torch.zeros_like(units)
    y = torch.empty_like(raw)
    for t in range(length):
        h = (h * alpha[:, :, t] + 16384) // 32768 + (raw[:, :, t] + units // 2) // units
        assert h.abs().max() <= 32767
        y[:, :, t] = (h * units * c[:, :, t, None] + 524288) // 1048576 + (
            skip.long().view(groups, inner) * u[:, :, t] + 4096
        ) // U
    return y


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(713)
    model = M04(Path("runs/m04/clean_data"))
    for i, order, _, _, skip, bias, curves in model.scans.values():
        g, l = order.shape
        d = curves.shape[0] // g
        rand = lambda n, shape: torch.randint(-n, n + 1, shape, dtype=torch.int32)
        u = rand(5 * U, (2, g, l, d))
        delta = rand(16 * U, u.shape)
        b, c = [rand(3 * U, (2, g, l)) for _ in range(2)]
        u[1] = 2 * U
        b[1] = U
        delta[1, :, :, : d // 2] = -9 * U
        delta[1, :, :, d // 2 :] = 2 * U
        ref = reference(
            u, delta, b, c, skip.cpu(), bias.cpu(), curves.cpu(), model.sp.cpu()
        )
        gpu = scan(
            u.cuda(),
            delta.cuda(),
            b.cuda(),
            c.cuda(),
            skip,
            bias,
            curves,
            model.sp,
            model.counts[i],
        ).cpu()
        if not torch.equal(ref, gpu):
            raise ValueError(i, (ref - gpu).abs().max(), (ref != gpu).sum())
        print("exact", i, gpu.numel(), "states", flush=True)
    for k in (32, 65, 240):
        a, b = rand(150000, (2, 4, 71, k)), rand(80000, (2, 4, k, 33))
        assert torch.equal(a.long() @ b.long(), matmul(a.cuda(), b.cuda()).cpu())
    squares = torch.randint(1, 2**60, (10240,), dtype=torch.int64, device="cuda")
    root = sqrt_floor(squares)
    assert ((root * root <= squares) & ((root + 1) ** 2 > squares)).all()
    assert not model.counts[:, 0].any()
    print("matmul and integer square root verified", model.counts.tolist())


if __name__ == "__main__":
    main()
