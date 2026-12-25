"""Integer-only quotient kernels for the fixed-point inference graphs.

The general division uses floor semantics for a positive denominator. In these
graphs, denominators are nonempty channel counts, clamped positive scales,
positive Newton iterates or sums which include a positive maximum term.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def bounded(a, d, BITS: tl.constexpr):
    # Nonnegative magnitude, positive divisor. Greedily reconstruct the top
    # BITS digits of the clipped quotient. d << (BITS-1) fits the caller's type.
    q = a * 0
    r = a
    for i in tl.static_range(BITS):
        scale = d << (BITS - i - 1)
        take = r >= scale
        r = r - tl.where(take, scale, 0)
        q = (q << 1) + take.to(a.dtype)
    return q


@triton.jit
def _quotient(X, Y, OUT, N, CONSTANT: tl.constexpr, W: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + idx, idx < N, 0)
    # floor(-x/d) = ~floor((x-1)/d) for x>0. The one's complement
    # instead of abs() handles the most negative signed integer.
    u = tl.where(x < 0, ~x, x)
    if CONSTANT > 0:
        q = u // CONSTANT
    else:
        d = tl.load(Y + idx, idx < N, 1)
        r = u * 0
        q = u * 0
        for i in range(W - 1):
            r = (r << 1) | ((u >> (W - 2 - i)) & 1)
            take = r >= d
            r = tl.where(take, r - d, r)
            q = (q << 1) + take.to(x.dtype)
    tl.store(OUT + idx, tl.where(x < 0, ~q, q), idx < N)


def floor_div(x, y):
    """Integer tensor floor division for the model's positive divisors."""
    if not x.is_cuda or x.dtype not in (torch.int32, torch.int64):
        raise TypeError((x.device, x.dtype))
    if isinstance(y, int):
        if not 0 < y < 2**31:
            raise ValueError("Invalid fixed divisor")
        d = y
        x = x.contiguous()
        y = x
    else:
        if y.device != x.device or y.dtype not in (
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError((y.device, y.dtype))
        d = 0
        dtype = torch.result_type(x, y)
        x, y = torch.broadcast_tensors(x, y)
        x = x.to(dtype).contiguous()
        y = y.to(dtype).contiguous()
    n = x.numel()
    if not 0 < n < 2**31 - 255:
        raise ValueError(x.shape)
    dst = torch.empty_like(x)
    _quotient[(triton.cdiv(n, 256),)](x, y, dst, n, d, x.element_size() * 8, 256)
    return dst


def coordinates(x, width):
    q = floor_div(x, width)
    return x - q * width, q
