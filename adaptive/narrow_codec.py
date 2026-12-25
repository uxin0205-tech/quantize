"""Small-integer layer outputs. Two INT16 headers can store a split or a peak."""

import torch
import triton
import triton.language as tl

MODES = ("g32", "g16", "peak", "switch", "wide")


@triton.jit
def _log(x):
    # Integer floor log2 for positive magnitudes, with zero mapped to zero.
    result = tl.where(x >= 65536, 16, 0)
    for bit in tl.static_range(4):
        distance = 8 >> bit
        result += tl.where((x >> result) >= (1 << distance), distance, 0)
    return result


@triton.jit
def _even(a, d):
    z = a // d
    twice = (a - z * d) * 2
    return z + ((twice > d) | ((twice == d) & ((z & 1) != 0))).to(tl.int64)


@triton.jit
def _step(v):
    scale = tl.maximum(1, (v + 126) // 127)
    return tl.where(scale > 32767, -((scale + 1023) >> 10), scale)


@triton.jit
def _expand(code):
    return tl.where(code < 0, -code * 1024, code)


@triton.jit
def _bound(x):
    return tl.maximum(-2147483648, tl.minimum(2147483647, x))


@triton.jit
def _unpack_peak(h):
    z = tl.abs(h)
    e = tl.maximum((z >> 10) - 1, 0)
    v = (z - e * 1024) << e
    return tl.where(h < 0, -v, v)


@triton.jit
def _narrow_store(X, Q, H, N, C, G, MODE: tl.constexpr, B: tl.constexpr):
    group = tl.program_id(0) * B + tl.arange(0, B)
    pos = tl.arange(0, 32)
    row = group // G
    j = (group % G)[:, None] * 32 + pos[None, :]
    address = (row * C)[:, None] + j
    valid = (row < N)[:, None] & (j < C)
    x = tl.load(X + address, valid, 0).to(tl.int64)
    a = tl.abs(x)
    hi = tl.max(a, 1)
    if MODE == 4:
        shift = tl.maximum(_log(hi) - 14, 0)
        coeff = tl.minimum(32767, _even(a, (hi * 0 + 1)[:, None] << shift[:, None]))
        tl.store(Q + address, tl.where(x < 0, -coeff, coeff), valid)
        tl.store(H + group, shift, row < N)
    else:
        if MODE == 1 or MODE == 3:
            first = _step(tl.max(tl.where(pos[None, :] < 16, a, 0), 1))
            second = _step(tl.max(tl.where(pos[None, :] >= 16, a, 0), 1))
            d = _expand(tl.where(pos[None, :] < 16, first[:, None], second[:, None]))
        else:
            first = _step(hi)
            second = hi * 0
            d = _expand(first)[:, None]
        q = _even(a, d)
        code = tl.where(x < 0, -q, q)
        if MODE == 2 or MODE == 3:
            peak = (a == hi[:, None]) & valid
            unique = (tl.sum(peak.to(tl.int32), 1) == 1) & (hi != 0)
            rest = tl.where(peak, 0, a)
            alt_step = _step(tl.max(rest, 1))
            alt_d = _expand(alt_step)[:, None]
            other = _even(rest, alt_d)
            other = tl.where(x < 0, -other, other)
            exponent = tl.maximum(_log(hi) - 10, 0)
            peak_code = _even(hi, (hi * 0 + 1) << exponent) + exponent * 1024
            negative = tl.max((peak & (x < 0)).to(tl.int32), 1) > 0
            peak_code = tl.where(negative, -peak_code, peak_code)
            delta = x - _bound(code * d)
            trial = x - _bound(
                tl.where(peak, _unpack_peak(peak_code)[:, None], other * alt_d)
            )
            use = unique & (tl.sum(trial * trial, 1) < tl.sum(delta * delta, 1))
            code = tl.where(use[:, None], tl.where(peak, -128, other), code)
            first = tl.where(use, alt_step, first)
            second = tl.where(use, peak_code, second)
        tl.store(Q + address, code, valid)
        if MODE == 0:
            tl.store(H + group, first, row < N)
        else:
            tl.store(H + group * 2, first, row < N)
            tl.store(H + group * 2 + 1, second, row < N)


@triton.jit
def _narrow_load(Q, H, X, N, C, G, MODE: tl.constexpr, B: tl.constexpr):
    group = tl.program_id(0) * B + tl.arange(0, B)
    pos = tl.arange(0, 32)
    row = group // G
    j = (group % G)[:, None] * 32 + pos[None, :]
    address = (row * C)[:, None] + j
    valid = (row < N)[:, None] & (j < C)
    q = tl.load(Q + address, valid, 0).to(tl.int64)
    if MODE == 4:
        e = tl.load(H + group, row < N, 0).to(tl.int32)
        v = q << e[:, None]
    elif MODE == 0:
        t = tl.load(H + group, row < N, 1).to(tl.int64)
        v = q * _expand(t)[:, None]
    else:
        first = tl.load(H + group * 2, row < N, 1).to(tl.int64)
        second = tl.load(H + group * 2 + 1, row < N, 0).to(tl.int64)
        if MODE == 3:
            has = tl.max((q == -128).to(tl.int32), 1) > 0
            right = tl.where(has, first, second)
        elif MODE == 1:
            right = second
        else:
            right = first
        s = tl.where(pos[None, :] < 16, first[:, None], right[:, None])
        v = q * _expand(s)
        if MODE == 2 or MODE == 3:
            v = tl.where(q == -128, _unpack_peak(second)[:, None], v)
    tl.store(X + address, _bound(v), valid)


class Block:
    """No wide tensor is retained once the producer returns."""

    __slots__ = ("codes", "headers", "mode")

    def __init__(self, x, mode):
        if (
            x.dtype != torch.int32
            or not x.is_cuda
            or x.ndim < 2
            or not 0 < x.numel() < 2**31
        ):
            raise ValueError((x.shape, x.dtype))
        kind = MODES.index(mode)
        n = len(x)
        c = x.numel() // n
        g = triton.cdiv(c, 32)
        x = x.contiguous()
        self.mode = mode
        self.codes = torch.empty_like(x, dtype=torch.int16 if kind == 4 else torch.int8)
        self.headers = torch.empty(
            (n, g, 1 if kind in (0, 4) else 2),
            device=x.device,
            dtype=torch.int8 if kind == 4 else torch.int16,
        )
        _narrow_store[(triton.cdiv(n * g, 8),)](
            x, self.codes, self.headers, n, c, g, kind, 8
        )

    @property
    def nbytes(self):
        return self.codes.nbytes + self.headers.nbytes

    def restore(self):
        n, g, _ = self.headers.shape
        c = self.codes.numel() // n
        x = torch.empty_like(self.codes, dtype=torch.int32)
        _narrow_load[(triton.cdiv(n * g, 16),)](
            self.codes, self.headers, x, n, c, g, MODES.index(self.mode), 16
        )
        return x

    def tokens(self, start, end):
        _, length, channels = self.codes.shape
        if channels % 32 or not 0 <= start < end <= length:
            raise ValueError("Expected whole token groups")
        groups = channels // 32
        result = object.__new__(Block)
        result.mode = self.mode
        result.codes = self.codes[:, start:end].contiguous()
        result.headers = self.headers[:, start * groups : end * groups].contiguous()
        return result
