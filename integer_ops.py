"""Integer-only operators for the two frozen inference graphs.

Tensor-core products operate on signed bytes. The two scale multipliers are
incorporated exactly via balanced base-256 digits, with widened reductions.
The Q-domain tensors between operators represent *accumulators*. Activations
enter dense products as grouped INT8 codes with integer steps.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from bitstorage import decode_groups, load_fields

F = 11
ONE = 1 << F


def rshift(x, bits):
    if bits <= 0:
        return x << -bits
    # nearest with halfway ties toward the more positive value
    return (x + (1 << (bits - 1))) >> bits


def signed_div(x, y):
    return torch.div(x + (y >> 1), y, rounding_mode="floor")


def fixed(data, shape):
    if "grid" in data:
        q, m = data["grid"], data["mult"].astype(np.int32)[:, None]
        if (
            data["tail"].size
            or q.dtype != np.int8
            or np.any(q == -128)
            or np.any((m == 0) | (m == -128))
            or q.shape[0] != len(m)
        ):
            raise ValueError("This kernel requires the no-tail W8 archive")
        n = q.astype(np.int32) * np.where(m < 0, -m, 16 * m)
        return n.reshape(shape), int(data["shift"][0]) + 4
    if "fixed" in data:
        return data["fixed"].reshape(shape).astype(np.int32), int(data["shift"][0])
    for k, offset in (("u8", 128), ("u16", 32768), ("raw", 0)):
        if k in data:
            return data[k].reshape(shape).astype(np.int32) + offset, 0
    raise ValueError("Unknown integer storage")


class Origin:
    """Only integer files are needed. Neither checkpoint nor network import."""

    def __init__(self, path, tag):
        path = Path(path)
        index = json.loads((path / "index.json").read_text())
        if index["model"] != tag or index.get("allow_tail", True):
            raise ValueError("Expected a no-tail grouped archive")
        if tag == "m04" and index.get("format") != 2:
            raise ValueError("M04 requires materialized biases")
        if index.get("packing") == "group_v1":
            if tag == "m04":
                for item in ("sites.json", "tables.npz"):
                    digest = hashlib.sha256((path / item).read_bytes()).hexdigest()
                    if index["table_checksums"][item] != digest:
                        raise ValueError("Corrupt M04 operator table")
            arrays = load_fields(path, index)
        else:
            with np.load(path / "parameters.npz", allow_pickle=False) as source:
                arrays = dict(source)
        if any(v.dtype not in (np.int8, np.int16) for v in arrays.values()):
            raise TypeError("Only INT8 and INT16 archives are supported")
        self.rom = arrays.pop("e1_packed", None)
        self.raw, self.used = {}, set()
        for e in index["entries"]:
            prefix = e["key"] + "_"
            fields = {
                k[len(prefix) :]: arrays.pop(k)
                for k in list(arrays)
                if k.startswith(prefix)
            }
            if index.get("packing") == "group_v1":
                fields = decode_groups(fields, math.prod(e["shape"]))
            if e["name"] in self.raw:
                raise ValueError("Duplicate parameter")
            self.raw[e["name"]] = fields, tuple(e["shape"])
        if arrays:
            raise ValueError("Unmapped storage arrays")

    def take(self, name, frac=None):
        self.used.add(name)
        n, f = fixed(*self.raw[name])
        x = torch.from_numpy(np.asarray(n)).cuda()
        if frac is None:
            return x, f
        return rshift(x.long(), f - frac)

    def constant(self, name, frac=F):
        return self.take(name, frac).int()


@triton.jit
def _recode(X, A, S, SIZE, G: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + idx, idx < SIZE, 0).to(tl.int32)
    z = tl.reshape(x, (B // G, G))
    hi = tl.max(tl.abs(z), 1)
    step = tl.maximum(1, tl.minimum(32767, (hi + 126) // 127))
    a = tl.abs(z)
    q = a // step[:, None]
    twice = (a - q * step[:, None]) * 2
    q += ((twice > step[:, None]) | ((twice == step[:, None]) & ((q & 1) != 0))).to(
        tl.int32
    )
    q = tl.minimum(q, 127)
    codes = tl.reshape(tl.where(z < 0, -q, q), (B,))
    tl.store(A + idx, codes, idx < SIZE)
    i = tl.program_id(0) * (B // G) + tl.arange(0, B // G)
    tl.store(S + i, step, i < SIZE // G)


def recode(x, width):
    if (
        x.dtype not in (torch.int16, torch.int32)
        or x.shape[-1] % width
        or width & (width - 1)
    ):
        raise ValueError((x.dtype, x.shape, width))
    x = x.contiguous()
    out = torch.empty_like(x, dtype=torch.int8)
    steps = torch.empty(
        (*x.shape[:-1], x.shape[-1] // width), device=x.device, dtype=torch.int16
    )
    _recode[(triton.cdiv(x.numel(), 1024),)](x, out, steps, x.numel(), width, 1024)
    return out, steps


@triton.jit
def _digits(z):
    a = z.to(tl.int8)
    higher = (z - a.to(tl.int32)) >> 8
    b = higher.to(tl.int8)
    c = ((higher - b.to(tl.int32)) >> 8).to(tl.int8)
    return a, b, c


@triton.jit
def _product(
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
        a = tl.load(A + addr, ok, 0).to(tl.int32)
        if A.dtype.element_ty == tl.uint8:
            a = (a * 2048 + 127) // 255
            scale = 1
        else:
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
def _depth(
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
        val = tl.load(A + addr, mask, 0).to(tl.int32)
        val *= tl.load(STEP + addr // G, mask, 0).to(tl.int32)
        widx = n * R * R + tap
        mult = tl.load(MULT + widx // WG).to(tl.int32)
        w = tl.load(Q + widx).to(tl.int32) * tl.where(mult < 0, -mult, mult * 16)
        result += val.to(tl.int64) * w
    tl.store(OUT + idx, result >> SHIFT, idx < SIZE)


class Product:
    def __init__(
        self,
        source,
        name,
        width=8,
        stride=1,
        padding=None,
        depth=False,
        in_frac=F,
        out_frac=F,
        bias_name=None,
        wname=None,
        direction=None,
    ):
        key = wname or name + ".weight"
        data, size = source.raw[key]
        source.used.add(key)
        if direction is not None:
            groups, n, c = size
            size = (n, c)
            data = dict(data)
            data["grid"] = data["grid"].reshape(groups, -1, data["grid"].shape[-1])[
                direction
            ]
            data["mult"] = data["mult"].reshape(groups, -1)[direction]
        self.g = width
        self.r = size[-1] if len(size) == 4 else 1
        self.n, self.c = size[:2]
        self.depth = depth
        if depth:
            if self.c != 1:
                raise ValueError(size)
            self.c = self.n
        if self.c % width or (len(size) == 4 and size[2] != size[3]):
            raise ValueError((name, size, width))
        self.stride = stride
        self.padding = self.r // 2 if padding is None else padding
        if (
            data["tail"].size
            or np.any(data["grid"] == -128)
            or not np.all(data["mult"])
        ):
            raise ValueError(name)
        self.q = torch.from_numpy(data["grid"]).cuda()
        self.mul = torch.from_numpy(data["mult"]).cuda()
        self.wg = self.q.shape[-1]
        self.frac = int(data["shift"][0]) + 4
        self.shift = self.frac + in_frac - out_frac
        reduction = (1 if self.depth else self.c) * self.r**2
        if not 0 < self.shift < 55 or reduction > 8192:
            raise ValueError((key, self.shift, size))
        bias_name = bias_name or name + ".bias"
        self.bias = (
            source.take(bias_name, self.frac + in_frac)
            if bias_name in source.raw
            else torch.zeros(self.n, device="cuda", dtype=torch.int64)
        )
        if self.bias.numel() != self.n:
            raise ValueError(bias_name)
        self.bias = self.bias + (1 << (self.shift - 1))

    def __call__(self, x):
        return self.codes(*recode(x, self.g))

    def codes(self, a, step):
        if a.dtype == torch.uint8:
            if (
                self.c != 3
                or self.g != 1
                or self.depth
                or step is not None
                or not a.is_contiguous()
            ):
                raise TypeError("Only the S16 RGB input accepts unsigned bytes")
            step = a
        elif (
            a.dtype != torch.int8
            or step.dtype != torch.int16
            or not a.is_contiguous()
            or not step.is_contiguous()
        ):
            raise TypeError("Expected contiguous INT8 codes and INT16 scales")
        if a.shape[-1] != self.c or step.shape != a.shape[:-1] + (self.c // self.g,):
            raise ValueError((a.shape, step.shape, self.c))
        if a.ndim == 4:
            b, h, w, _ = a.shape
        else:
            b, h, w = a.numel() // self.c, 1, 1
        oh = (h + 2 * self.padding - self.r) // self.stride + 1
        ow = (w + 2 * self.padding - self.r) // self.stride + 1
        shape = (b, oh, ow, self.n) if a.ndim == 4 else (*a.shape[:-1], self.n)
        out = torch.empty(shape, device=a.device, dtype=torch.int32)
        if a.numel() >= 2**31 or out.numel() >= 2**31:
            raise OverflowError("Use smaller batches")
        if self.depth:
            _depth[(triton.cdiv(out.numel(), 256),)](
                a,
                step,
                self.q,
                self.mul,
                self.bias,
                out,
                out.numel(),
                self.c,
                h,
                w,
                oh,
                ow,
                self.wg,
                self.shift,
                self.g,
                self.r,
                self.stride,
                self.padding,
                256,
            )
        else:
            m = b * oh * ow
            bm, bn = 64, 64 if self.n >= 64 else 32
            _product[(triton.cdiv(m, bm), triton.cdiv(self.n, bn))](
                a,
                step,
                self.q,
                self.mul,
                self.bias,
                out,
                m,
                self.n,
                self.c,
                h,
                w,
                oh,
                ow,
                self.wg,
                self.shift,
                self.g,
                self.r,
                self.stride,
                self.padding,
                bm,
                bn,
                32,
                num_warps=4,
            )
        return out


@triton.jit
def _matmul(
    A,
    B,
    C,
    M,
    N,
    K,
    ONE_BYTE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    batch = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    v0 = tl.full((BM, BN), 0, tl.int32)
    v1 = tl.full((BM, BN), 0, tl.int32)
    v2 = tl.full((BM, BN), 0, tl.int32)
    v3 = tl.full((BM, BN), 0, tl.int32)
    v4 = tl.full((BM, BN), 0, tl.int32)
    for i in range(tl.cdiv(K, BK)):
        k = i * BK + tl.arange(0, BK)
        a = tl.load(
            A + (batch * M + m[:, None]) * K + k[None, :],
            (m[:, None] < M) & (k[None, :] < K),
            0,
        )
        b = tl.load(
            B + (batch * K + k[:, None]) * N + n[None, :],
            (n[None, :] < N) & (k[:, None] < K),
            0,
        )
        if ONE_BYTE:
            v0 = tl.dot(a, b, v0, out_dtype=tl.int32)
        else:
            a0, a1, a2 = _digits(a.to(tl.int32))
            b0, b1, b2 = _digits(b.to(tl.int32))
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
    tl.store(
        C + (batch * M + m[:, None]) * N + n[None, :],
        total,
        (m[:, None] < M) & (n[None, :] < N),
    )


def matmul(a, b):
    if a.shape[:-2] != b.shape[:-2] or a.shape[-1] != b.shape[-2] or a.shape[-1] > 8192:
        raise ValueError((a.shape, b.shape))
    m, k = a.shape[-2:]
    n = b.shape[-1]
    byte = a.dtype == b.dtype == torch.int8
    if not byte:
        if a.dtype not in (torch.int16, torch.int32) or b.dtype not in (
            torch.int16,
            torch.int32,
        ):
            raise TypeError((a.dtype, b.dtype))
        # Keep each balanced-radix operand inside three signed digits.
        a = a.clamp(-8323071, 8323071) if a.dtype == torch.int32 else a
        b = b.clamp(-8323071, 8323071) if b.dtype == torch.int32 else b
    y = torch.empty(
        (*a.shape[:-1], n), device=a.device, dtype=torch.int32 if byte else torch.int64
    )
    _matmul[(triton.cdiv(m, 64), triton.cdiv(n, 64), a.numel() // m // k)](
        a.contiguous(), b.contiguous(), y, m, n, k, byte, 64, 64, 32, num_warps=4
    )
    return y


def exp_table(scale, steps, amplitude):
    """Fixed-point recurrence for exp(-i/scale). No host floating arithmetic."""
    base = 1 << 56
    term, decay = base, base
    for i in range(1, 8):
        term //= scale * i
        decay += term if i % 2 == 0 else -term
    y = base
    for _ in range(steps + 1):
        yield (y * amplitude + base // 2) // base
        y = (y * decay + base // 2) // base


def sigmoid_table():
    den = 1 << 36
    levels = [
        min(32767, (32768 * den + (den + e) // 2) // (den + e))
        for e in exp_table(ONE, 16 * ONE, den)
    ]
    return torch.tensor(levels, dtype=torch.int16, device="cuda")


def sigmoid(x, table):
    value = table[x.abs().clamp_max(16 * ONE).long()].int()
    return torch.where(x < 0, 32768 - value, value).short()
