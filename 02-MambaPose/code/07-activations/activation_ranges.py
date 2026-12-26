"""A4 extension with a region-wide scale unit, optional least-squares step and shorter groups."""

import copy
import re

import torch
import triton
import triton.language as tl

if __package__:
    from .packed_activations import REGIONS, _nearest, install, multiply, spec
else:
    from packed_activations import REGIONS, _nearest, install, multiply, spec


def describe(label):
    m = re.fullmatch(r"((?:std|full|near|peak|far)4)g(16|8)s([024])(r?)", label)
    if m is None:
        raise ValueError(("Unknown A4 probe", label))
    method, cap, shift, refine = m.groups()
    return method, int(cap), int(shift), bool(refine)


def policy(key):
    parts = dict(zip(REGIONS, key.split("_"), strict=True))
    for f in parts.values():
        describe(f)
    return parts


@triton.jit
def _assign(z, step, D: tl.constexpr):
    q = _nearest(tl.abs(z), step[:, None], 7)
    signed = tl.where(z < 0, -q, q)
    if D:
        signed = tl.where(-2 * z > (7 + D) * step[:, None], -D, signed)
    return signed


@triton.jit
def _solve(z, high, D: tl.constexpr, S: tl.constexpr, REFINE: tl.constexpr):
    if D:
        unit: tl.constexpr = D << S
        raw = (high + unit // 2) // unit
    else:
        div: tl.constexpr = 7 << S
        raw = (high + div - 1) // div
    mul = tl.maximum(1, tl.minimum(raw, 32767))
    q = _assign(z, mul << S, D)
    if REFINE:
        dot = tl.sum(z.to(tl.int64) * q, 1)
        norm = tl.maximum(1, tl.sum(q * q, 1) << S)
        mul = tl.maximum(1, tl.minimum((dot + (norm // 2)) // norm, 32767)).to(tl.int32)
        q = _assign(z, mul << S, D)
    error = (z - q * (mul[:, None] << S)).to(tl.int64)
    loss = tl.sum(error * error, 1)
    return q, mul, loss


@triton.jit
def _pack_range(
    X,
    A,
    M,
    SIZE,
    G: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    REFINE: tl.constexpr,
    B: tl.constexpr,
):
    n = tl.program_id(0)
    idx = n * B + tl.arange(0, B)
    data = tl.load(X + idx, idx < SIZE, 0).to(tl.int32)
    z = tl.reshape(tl.maximum(-67108863, tl.minimum(data, 67108863)), (B // G, G))
    peak = tl.max(tl.abs(z), 1)
    q, step, loss = _solve(z, peak, 0, S, REFINE)
    if D:
        sign = tl.where(tl.max(z, 1) > -tl.min(z, 1), -1, 1)
        aq, am, cost = _solve(z * sign[:, None], peak, D, S, REFINE)
        good = cost < loss
        q = tl.where(good[:, None], tl.where(aq == -D, -8, aq), q)
        step = tl.where(good, am * sign, step)
    j = n * (B // G) + tl.arange(0, B // G)
    tl.store(M + j, step, j < SIZE // G)
    pair = tl.reshape(q & 15, (B // 2, 2))
    byte = tl.sum(pair << (tl.arange(0, 2)[None, :] * 4), 1)
    off = n * (B // 2) + tl.arange(0, B // 2)
    tl.store(A + off, byte, off < (SIZE + 1) // 2)


def pack(x, width, label):
    method, cap, s, update = describe(label)
    _, peak, _ = spec(method)
    if (
        not x.is_cuda
        or x.dtype not in (torch.int16, torch.int32)
        or width not in (1, 2, 4, 8, 16)
        or width > cap
        or x.shape[-1] % width
        or not 0 < x.numel() < 2**30
    ):
        raise ValueError((x.shape, x.dtype, width, label))
    output = torch.empty(((x.numel() + 1) // 2,), device=x.device, dtype=torch.uint8)
    steps = torch.empty(
        (*x.shape[:-1], x.shape[-1] // width), device=x.device, dtype=torch.int16
    )
    _pack_range[(triton.cdiv(x.numel(), 512),)](
        x.contiguous(), output, steps, x.numel(), width, peak, s, update, 512
    )
    return output, steps


class Ranged:
    def __init__(self, wrapped, fmt, observer):
        method, cap, self.unit, _ = describe(fmt)
        self.fmt = fmt
        self.name = wrapped.name
        self.zone = wrapped.zone
        self.peak = spec(method)[1]
        self.original = wrapped.op
        self.observer = observer
        self.op = copy.copy(wrapped.op)
        self.op.g = min(self.op.g, cap)
        # Preserve floor division even for negative biases and all half-way cases.
        if self.op.shift <= self.unit:
            raise ValueError("Insufficient product shift")
        if self.unit:
            self.op.bias = self.op.bias >> self.unit
            self.op.shift -= self.unit

    def __call__(self, x):
        a, m = pack(x, self.op.g, self.fmt)
        y = multiply(self.op, x, a, m, 4, self.peak)
        if self.observer is not None:
            self.observer(self, x, a, m, y)
        return y


def apply(model, key, observer=None):
    formats = policy(key)
    install(model, "std4_std4_std4_std4")

    def convert(wrapper):
        return Ranged(wrapper, formats[wrapper.zone], observer)

    for name, wrapped in model.layers.items():
        model.layers[name] = convert(wrapped)
    for info in model.scans.values():
        paths = info[3]
        for i, (proj, dt) in enumerate(paths):
            paths[i] = (convert(proj), convert(dt))
    return model
