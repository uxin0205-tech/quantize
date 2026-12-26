"""Packed signed A4/A6 inputs for M04 products, grouped like the deployed A8 codec.

The ordinary path keeps a symmetric signed code range. The optional peak path
assigns the otherwise unused negative code to a larger magnitude. A signed
step encodes the polarity so no tag or model-dependent lookup table is needed.
The product kernels below follow integer_ops with in-register input unpacking.
"""

from collections import Counter

import torch
import triton
import triton.language as tl

from integer_ops import Product, _digits, recode

REGIONS = ("backbone", "ss2d", "transformer", "readout")
# Name: (extra magnitude at A4, extra magnitude at A6, flip the peak sign).
METHODS = {
    "std": (0, 0, False),
    "full": (8, 32, True),
    "near": (10, 40, True),
    "peak": (12, 48, True),
    "far": (16, 64, True),
    "neg": (12, 48, False),
}


def spec(name):
    if name == "a8":
        return 8, 0, False
    if name[:-1] not in METHODS or name[-1] not in "46":
        raise ValueError(("Unknown activation code", name))
    bits = int(name[-1])
    first, second, flip = METHODS[name[:-1]]
    return bits, first if bits == 4 else second, flip


def policy(text):
    parts = dict(zip(REGIONS, text.split("_"), strict=True))
    for name in parts.values():
        spec(name)
    return parts


@triton.jit
def _nearest(a, step, MAXQ: tl.constexpr):
    q = a // step
    twice = (a - q * step) * 2
    up = (twice > step) | ((twice == step) & ((q & 1) != 0))
    return tl.minimum(q + up.to(tl.int32), MAXQ)


@triton.jit
def _pack(
    X,
    A,
    S,
    SIZE,
    G: tl.constexpr,
    BITS: tl.constexpr,
    PEAK: tl.constexpr,
    FLIP: tl.constexpr,
    B: tl.constexpr,
):
    n = tl.program_id(0)
    idx = n * B + tl.arange(0, B)
    val = tl.load(X + idx, idx < SIZE, 0).to(tl.int32)
    # The largest representable operand is below 2^22. Bound the loss
    # calculation on pathological inputs to avoid overflow in a 16-term sum.
    z = tl.reshape(tl.maximum(-67108863, tl.minimum(val, 67108863)), (B // G, G))
    high = tl.max(tl.abs(z), 1)
    limit: tl.constexpr = (1 << (BITS - 1)) - 1
    base = tl.minimum(32767, tl.maximum(1, (high + limit - 1) // limit))
    q = _nearest(tl.abs(z), base[:, None], limit)
    q = tl.where(z < 0, -q, q)
    if PEAK:
        alt = tl.minimum(32767, tl.maximum(1, (high + PEAK // 2) // PEAK))
        if FLIP:
            sign = tl.where(tl.max(z, 1) > -tl.min(z, 1), -1, 1)
        else:
            sign = tl.full((B // G,), 1, tl.int32)
        orient = z * sign[:, None]
        qa = _nearest(tl.abs(z), alt[:, None], limit)
        qa = tl.where(orient < 0, -qa, qa)
        outer = -2 * orient > (PEAK + limit) * alt[:, None]
        decoded = tl.where(outer, -PEAK, qa)
        signed = sign * alt
        e0 = (z - q * base[:, None]).to(tl.int64)
        e1 = (z - decoded * signed[:, None]).to(tl.int64)
        use = tl.sum(e1 * e1, 1) < tl.sum(e0 * e0, 1)
        base = tl.where(use, signed, base)
        q = tl.where(use[:, None], tl.where(outer, -limit - 1, qa), q)
    g = n * (B // G) + tl.arange(0, B // G)
    tl.store(S + g, base, g < SIZE // G)

    # Four consecutive scalar codes form two or three bytes in little-endian order.
    group = tl.reshape(q & ((1 << BITS) - 1), (B // 4, 4))
    word = tl.sum(group << (tl.arange(0, 4)[None, :] * BITS), 1)
    for j in tl.static_range(BITS // 2):
        offset = (n * (B // 4) + tl.arange(0, B // 4)) * (BITS // 2) + j
        tl.store(
            A + offset,
            (word >> (j * 8)) & 255,
            offset < ((SIZE + 3) // 4) * (BITS // 2),
        )


def pack(x, width, fmt):
    bits, outer, flip = spec(fmt)
    if bits == 8:
        return recode(x, width)
    if (
        not x.is_cuda
        or x.dtype not in (torch.int16, torch.int32)
        or width not in (1, 2, 4, 8, 16)
        or x.shape[-1] % width
        or x.numel() == 0
        or x.numel() >= 2**30
    ):
        raise ValueError((x.dtype, x.shape, width))
    size = x.numel()
    buf = torch.empty(
        ((size + 3) // 4) * (bits // 2), device=x.device, dtype=torch.uint8
    )
    scales = torch.empty(
        (*x.shape[:-1], x.shape[-1] // width), device=x.device, dtype=torch.int16
    )
    _pack[(triton.cdiv(size, 512),)](
        x.contiguous(), buf, scales, size, width, bits, outer, flip, 512
    )
    return buf, scales


@triton.jit
def _unpack(A, addr, mask, BITS: tl.constexpr, PEAK: tl.constexpr):
    if BITS == 4:
        src = tl.load(A + (addr >> 1), mask, 0).to(tl.int32)
        v = (src >> ((addr & 1) * 4)) & 15
    else:
        phase = (addr & 3) * 6
        base = (addr >> 2) * 3 + (phase >> 3)
        shift = phase & 7
        lo = tl.load(A + base, mask, 0).to(tl.int32)
        hi = tl.load(A + base + 1, mask & (shift > 2), 0).to(tl.int32)
        v = ((lo | (hi << 8)) >> shift) & 63
    half: tl.constexpr = 1 << (BITS - 1)
    val = (v ^ half) - half
    if PEAK:
        val = tl.where(v == half, -PEAK, val)
    return val


@triton.jit
def _packed_product(
    A,
    STEP,
    Q,
    MULT,
    BIAS,
    OUT,
    M,
    N,
    C,
    H,
    W,
    OH,
    OW,
    WG,
    SHIFT,
    G: tl.constexpr,
    BITS: tl.constexpr,
    PEAK: tl.constexpr,
    R: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # NHWC inputs, OIHW grid. Compute K in spatial-major order to coalesce input.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    v0 = tl.full((BM, BN), 0, tl.int32)
    v1 = tl.full((BM, BN), 0, tl.int32)
    v2 = tl.full((BM, BN), 0, tl.int32)
    v3 = tl.full((BM, BN), 0, tl.int32)
    v4 = tl.full((BM, BN), 0, tl.int32)
    K = C * R * R
    for i in range(tl.cdiv(K, BK)):
        k = kk + i * BK
        if R == 1 and STRIDE == 1:
            pos = m[:, None]
            ok = (m[:, None] < M) & (k[None, :] < C)
            addr = m[:, None] * C + k[None, :]
            j = k
        else:
            b = m // (OH * OW)
            y = (m // OW % OH)[:, None] * STRIDE - PAD + (k // (C * R))[None, :]
            x = (m % OW)[:, None] * STRIDE - PAD + (k // C % R)[None, :]
            pos = (b[:, None] * H + y) * W + x
            ok = (
                (m[:, None] < M)
                & (k[None, :] < K)
                & (y >= 0)
                & (x >= 0)
                & (y < H)
                & (x < W)
            )
            addr = pos * C + (k % C)[None, :]
            j = (k % C) * (R * R) + k // C
        a = _unpack(A, addr, ok, BITS, PEAK)
        scale = tl.load(STEP + addr // G, ok, 0).to(tl.int32)
        widx = n[None, :] * K + j[:, None]
        mask = (n[None, :] < N) & (k[:, None] < K)
        w = tl.load(Q + widx, mask, 0).to(tl.int32)
        mult = tl.load(MULT + widx // WG, mask, 0).to(tl.int32)
        a0, a1, a2 = _digits(a * scale)
        b0, b1, b2 = _digits(w * tl.where(mult < 0, -mult, 16 * mult))
        v0 = tl.dot(a0, b0, v0, out_dtype=tl.int32)
        v1 = tl.dot(a0, b1, v1, out_dtype=tl.int32)
        v1 = tl.dot(a1, b0, v1, out_dtype=tl.int32)
        v2 = tl.dot(a0, b2, v2, out_dtype=tl.int32)
        v2 = tl.dot(a1, b1, v2, out_dtype=tl.int32)
        v2 = tl.dot(a2, b0, v2, out_dtype=tl.int32)
        v3 = tl.dot(a1, b2, v3, out_dtype=tl.int32)
        v3 = tl.dot(a2, b1, v3, out_dtype=tl.int32)
        v4 = tl.dot(a2, b2, v4, out_dtype=tl.int32)
    total = v4.to(tl.int64)
    total = (total << 8) + v3
    total = (total << 8) + v2
    total = (total << 8) + v1
    total = (total << 8) + v0
    bias = tl.load(BIAS + n, n < N, 0)
    result = (total + bias[None, :]) >> SHIFT
    tl.store(
        OUT + m[:, None] * N + n[None, :], result, (m[:, None] < M) & (n[None, :] < N)
    )


@triton.jit
def _packed_depth(
    A,
    STEP,
    Q,
    MULT,
    BIAS,
    OUT,
    SIZE,
    C,
    H,
    W,
    OH,
    OW,
    WG,
    SHIFT,
    G: tl.constexpr,
    BITS: tl.constexpr,
    PEAK: tl.constexpr,
    R: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    n = idx % C
    m = idx // C
    batch = m // (OH * OW)
    result = tl.load(BIAS + n).to(tl.int64)
    for tap in tl.static_range(R * R):
        y = (m // OW % OH) * STRIDE - PAD + tap // R
        x = (m % OW) * STRIDE - PAD + tap % R
        addr = ((batch * H + y) * W + x) * C + n
        mask = (idx < SIZE) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        val = _unpack(A, addr, mask, BITS, PEAK)
        val *= tl.load(STEP + addr // G, mask, 0).to(tl.int32)
        widx = n * R * R + tap
        mult = tl.load(MULT + widx // WG).to(tl.int32)
        w = tl.load(Q + widx).to(tl.int32) * tl.where(mult < 0, -mult, mult * 16)
        result += val.to(tl.int64) * w
    tl.store(OUT + idx, result >> SHIFT, idx < SIZE)


def multiply(op, x, code, scales, bits, outer):
    if x.ndim == 4:
        b, h, w, c = x.shape
    else:
        c = x.shape[-1]
        b, h, w = x.numel() // c, 1, 1
    if c != op.c or bits not in (4, 6) or scales.numel() * op.g != x.numel():
        raise ValueError(("Invalid packed operand", c, op.c, bits))
    oh = (h + 2 * op.padding - op.r) // op.stride + 1
    ow = (w + 2 * op.padding - op.r) // op.stride + 1
    shape = (b, oh, ow, op.n) if x.ndim == 4 else (*x.shape[:-1], op.n)
    y = torch.empty(shape, device=x.device, dtype=torch.int32)
    if y.numel() >= 2**30:
        raise OverflowError("Use smaller batches")
    common = (code, scales, op.q, op.mul, op.bias, y)
    args = (
        op.c,
        h,
        w,
        oh,
        ow,
        op.wg,
        op.shift,
        op.g,
        bits,
        outer,
        op.r,
        op.stride,
        op.padding,
    )
    if op.depth:
        _packed_depth[(triton.cdiv(y.numel(), 256),)](*common, y.numel(), *args, 256)
    else:
        bm, bn = 64, 64 if op.n >= 64 else 32
        m = b * oh * ow
        _packed_product[(triton.cdiv(m, bm), triton.cdiv(op.n, bn))](
            *common, m, op.n, *args, bm, bn, 32, num_warps=4
        )
    return y


def zone(name):
    if ".backbone." in name:
        return "ss2d" if ".op." in name and ".op.deploy." not in name else "backbone"
    if ".head.tokenpose." in name:
        return "transformer"
    if name.startswith(("model.model.reader.", "model.student.", "model.project_")):
        return "readout"
    raise ValueError(name)


class Activation:
    def __init__(self, original, name, fmt, observer):
        if not isinstance(original, Product):
            raise TypeError("Expected an unmodified integer product")
        self.op = original
        self.name = name
        self.zone = zone(name)
        self.fmt = fmt
        self.bits, self.peak, _ = spec(fmt)
        self.observer = observer

    def __call__(self, x):
        a, steps = pack(x, self.op.g, self.fmt)
        if self.bits == 8:
            y = self.op.codes(a, steps)
        else:
            y = multiply(self.op, x, a, steps, self.bits, self.peak)
        if self.observer is not None:
            self.observer(self, x, a, steps, y)
        return y


def install(model, key, observer=None):
    """Apply one format per zone, including every reuse of a directional matrix."""
    formats = policy(key)
    names = set()

    def make(op, name):
        names.add(name)
        return Activation(op, name, formats[zone(name)], observer)

    for name, op in model.layers.items():
        model.layers[name] = make(op, name + ".weight")
    for site, info in model.scans.items():
        paths = info[3]
        for i, (a, b) in enumerate(paths):
            paths[i] = (
                make(a, site + ".x_proj_weight"),
                make(b, site + ".dt_projs_weight"),
            )
    counts = Counter(zone(name) for name in names)
    if counts != {"backbone": 17, "ss2d": 21, "transformer": 15, "readout": 10}:
        raise ValueError(("Four-region membership", counts))
    return model
