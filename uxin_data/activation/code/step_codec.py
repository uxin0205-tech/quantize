"""Signed INT16 step fields. Positive values are literal, negative values use units of 32."""

import act_ops
import range_control
import torch
import triton
import triton.language as tl
from adaptive.strict_div import bounded


@triton.jit
def _pack(
    X,
    Q,
    S,
    COUNT,
    EXTRA,
    N,
    G: tl.constexpr,
    L: tl.constexpr,
    NB: tl.constexpr,
    TOP: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    t = tl.load(X + i, i < N, 0).to(tl.int32)
    t = tl.maximum(-8388607, tl.minimum(8388607, t))
    z = tl.reshape(t, (B // G, G))
    a = tl.abs(z)
    s = tl.maximum(1, (tl.max(a, 1) + L - 1) // L)
    units = tl.minimum(TOP, (s + 31) >> 5)
    step = tl.where(s > 32767, units << 5, s)
    field = tl.where(s > 32767, -units, s)
    d = step[:, None]
    q = bounded(a, d, NB)
    rem = (a - q * d) * 2
    rounded = q + ((rem > d) | ((rem == d) & ((q & 1) != 0))).to(tl.int32)
    val = tl.minimum(rounded, L)
    tl.store(Q + i, tl.reshape(tl.where(z < 0, -val, val), (B,)), i < N)
    j = tl.program_id(0) * (B // G) + tl.arange(0, B // G)
    tl.store(S + j, field, j < N // G)
    large = tl.sum((s > 32767).to(tl.int32))
    tl.atomic_add(EXTRA, large.to(tl.int64), large > 0)
    if tl.program_id(0) == 0:
        tl.atomic_add(COUNT, N.to(tl.int64))
        tl.atomic_add(COUNT + 1, tl.full((), 1, tl.int64))
    for k in tl.static_range(3):
        if k == 0:
            event = a != 0
        elif k == 1:
            event = (a != 0) & (val == 0)
        else:
            event = rounded > L
        total = tl.sum(event.to(tl.int32))
        tl.atomic_add(COUNT + 2 + k, total.to(tl.int64), total > 0)


def encode(x, g, b, count, extra):
    assert x.is_cuda and x.dtype in (torch.int16, torch.int32)
    assert x.shape[-1] % g == 0 and g in (1, 2, 4, 8, 16)
    # At 8 bits the original signed scale already covers the entire reference range.
    if b == 8:
        return act_ops.encode(x, g, b, count, False)
    lim, step = range_control.limit(b)
    units = step // 32
    assert 1024 <= units <= 32767 and lim * units * 32 <= range_control.MAGNITUDE
    x = x.contiguous()
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty(
        (*x.shape[:-1], x.shape[-1] // g), device=x.device, dtype=torch.int16
    )
    _pack[(triton.cdiv(x.numel(), 1024),)](
        x, q, s, count, extra, x.numel(), g, lim, b - 1, units, 1024
    )
    return q, s


def unpack(s):
    if s.dtype == torch.int32:
        return s
    assert s.dtype == torch.int16
    field = s.int()
    return torch.where(field < 0, (-field) << 5, field)


def restore(q, s, g):
    return act_ops.restore(q, unpack(s), g)


def codes(op, a, s):
    return range_control.codes(op, a, unpack(s))


def test():
    import numpy as np

    rng = np.random.default_rng(1230)
    for b in (8, 7, 6, 5, 4):
        lim, top = range_control.limit(b)
        top = top if b == 8 else top // 32 * 32
        data = rng.integers(-5000000, 5000000, size=(193, 16), dtype=np.int32)
        data[:4] = np.resize(
            [0, 1, 3, 5, -1, -3, -5, lim * 2, lim * 2, 1, 3, 5, 1, 3, 5, lim * 2],
            (4, 16),
        )
        for i, v in enumerate((32766, 32767, 32768, 32769, 32800, 32801, top)):
            data[4 + i] = np.array(
                [lim * v - 1, lim * v, v // 2, -v // 2] * 4, dtype=np.int32
            )
        data[11, :4] = [
            -(2**31),
            2**31 - 1,
            lim * top + top // 2,
            lim * top + (top + 1) // 2,
        ]
        x = torch.from_numpy(data).cuda()
        for g in (1, 2, 4, 8, 16):
            counter = torch.zeros(5, device=x.device, dtype=torch.int64)
            extra = torch.zeros((), device=x.device, dtype=torch.int64)
            q, s = encode(x, g, b, counter, extra)
            ref = data.astype(np.int64).reshape(-1, g)
            step = np.maximum(1, (np.abs(ref).max(1) + lim - 1) // lim)
            d = np.minimum(top, np.where(step > 32767, ((step + 31) // 32) * 32, step))
            raw = np.rint(ref / d[:, None])
            ideal = raw.clip(-lim, lim).astype(np.int64)
            np.testing.assert_array_equal(ideal.reshape(data.shape), q.cpu().numpy())
            np.testing.assert_array_equal(unpack(s).cpu().numpy().ravel(), d)
            np.testing.assert_array_equal(
                restore(q, s, g).cpu().numpy(), (ideal * d[:, None]).reshape(data.shape)
            )
            assert s.dtype == torch.int16 and int(extra) == int((d > 32767).sum())
            assert counter.tolist() == [
                data.size,
                1,
                int((ref != 0).sum()),
                int(((ref != 0) & (ideal == 0)).sum()),
                int((np.abs(raw) > lim).sum()),
            ]
    print(
        "Verified 25 two-unit INT16 cases with ties, boundary and saturation counts",
        flush=True,
    )
