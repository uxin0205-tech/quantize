"""Integer activation quantization shared by the two fixed-weight networks.

Scalars are stored in signed byte containers. Only the requested symmetric
b-bit alphabet is used. The original Product kernels consume these codes.
"""

from collections import Counter

import act_plan as p
import torch
import triton
import triton.language as tl
from adaptive.strict_div import bounded


@triton.jit
def _activation_encode(
    X,
    Q,
    S,
    STATS,
    SIZE,
    G: tl.constexpr,
    BITS: tl.constexpr,
    WIDE: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    z = tl.load(X + i, i < SIZE, 0).to(tl.int32)
    if WIDE:
        z = z.to(tl.int64)
    else:
        # Values beyond this bound saturate even at A8. Clamping the magnitude
        # computation prevents overflow on INT_MIN and in the rounding tests.
        z = tl.maximum(-8388607, tl.minimum(8388607, z))
    z = tl.reshape(z, (B // G, G))
    a = tl.abs(z)
    lim: tl.constexpr = (1 << (BITS - 1)) - 1
    step = tl.maximum(1, (tl.max(a, 1) + lim - 1) // lim)
    if not WIDE:
        step = tl.minimum(step, 32767)
    d = step[:, None]
    q = bounded(a, d, BITS - 1)
    r = (a - q * d) * 2
    up = (r > d) | ((r == d) & ((q & 1) != 0))
    inc = q + up.to(q.dtype)
    value = tl.minimum(lim, inc)
    code = tl.where(z < 0, -value, value)
    tl.store(Q + i, tl.reshape(code, (B,)), i < SIZE)
    j = tl.program_id(0) * (B // G) + tl.arange(0, B // G)
    tl.store(S + j, step, j < SIZE // G)
    # Invalid lanes were loaded as zero and contribute to none of these counts.
    if tl.program_id(0) == 0:
        tl.atomic_add(STATS, SIZE.to(tl.int64))
        tl.atomic_add(STATS + 1, tl.full((), 1, tl.int64))
    for k in tl.static_range(3):
        if k == 0:
            event = a != 0
        elif k == 1:
            event = (a != 0) & (value == 0)
        else:
            event = inc > lim
        total = tl.sum(event.to(tl.int32))
        tl.atomic_add(STATS + 2 + k, total.to(tl.int64), total > 0)


@triton.jit
def _activation_restore(
    Q, S, Y, SIZE, G: tl.constexpr, WIDE: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    q = tl.load(Q + i, i < SIZE, 0).to(tl.int32)
    s = tl.load(S + i // G, i < SIZE, 1).to(tl.int32)
    if WIDE:
        out = tl.maximum(-2147483648, tl.minimum(2147483647, q.to(tl.int64) * s))
    else:
        out = q * s
    tl.store(Y + i, out, i < SIZE)


def encode(x, g, b, stats, wide=False):
    assert x.is_cuda and x.dtype in (torch.int16, torch.int32)
    assert g in (1, 2, 4, 8, 16) and x.shape[-1] % g == 0 and b in p.BITS
    assert 0 < x.numel() < 2**31 - 1024
    x = x.contiguous()
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty(
        (*x.shape[:-1], x.shape[-1] // g),
        device=x.device,
        dtype=torch.int32 if wide else torch.int16,
    )
    _activation_encode[(triton.cdiv(x.numel(), 1024),)](
        x, q, s, stats, x.numel(), g, b, wide, 1024
    )
    return q, s


def restore(q, s, g):
    y = torch.empty_like(q, dtype=torch.int32)
    _activation_restore[(triton.cdiv(q.numel(), 1024),)](
        q, s, y, q.numel(), g, s.dtype == torch.int32, 1024
    )
    return y


def zone(tag, k):
    if tag == "s16":
        i = int(k.partition(".")[0])
        if i <= 10:
            return "backbone"
        if i < 23:
            return "neck"
        assert i == 23 and (".detect_head." in k or ".pose_head." in k)
        return "person" if ".detect_head." in k else "ball_bat"
    from adaptive.packed_activations import zone as m04_zone

    return m04_zone(k + ".weight" if not k.endswith("_weight") else k)


class Quantization:
    def __init__(self, tag, name, observer=None):
        self.tag = tag
        self.name = name
        self.bits = p.bits(tag, name)
        self.observer = observer
        self.sites = {}
        self.stats = torch.zeros((512, 5), device="cuda", dtype=torch.int64)
        self.tensors = self.stats.unbind(0)

    def compress(self, region, key, x, g, kind="input", wide=False):
        b = self.bits[region]
        spec = (kind, region, key, g, b, 32 if wide else 16)
        idx = self.sites.setdefault(spec, len(self.sites))
        q, s = encode(x, g, b, self.tensors[idx], wide)
        if self.observer is not None:
            self.observer(spec, x, q, s)
        return q, s

    def feature(self, region, key, x, g=None, wide=False):
        if g is None:
            limit = 8 if self.tag == "s16" else 16
            g = next(j for j in (16, 8, 4, 2, 1) if j <= limit and x.shape[-1] % j == 0)
        q, s = self.compress(region, key, x, g, "feature", wide)
        return restore(q, s, g)

    def reset(self):
        self.stats.zero_()

    def report(self):
        values = self.stats.cpu().tolist()
        result = []
        for (kind, region, key, g, b, s), i in self.sites.items():
            n, calls, nz, lost, clip = values[i]
            if not n:
                continue
            assert 0 <= lost <= nz <= n and 0 <= clip <= nz and n % g == 0 and calls > 0
            result.append(
                {
                    "kind": kind,
                    "region": region,
                    "site": key,
                    "group": g,
                    "bits": b,
                    "step_bits": s,
                    "calls": calls,
                    "values": n,
                    "nonzero": nz,
                    "to_zero": lost,
                    "clipped": clip,
                }
            )
        assert sum(r["values"] for r in result) == sum(r[0] for r in values)
        return result


class QuantizedProduct:
    def __init__(self, op, key, policy):
        self.op = op
        self.key = key
        self.policy = policy
        self.region = zone(policy.tag, key)

    def __call__(self, x):
        q, s = self.policy.compress(self.region, self.key, x, self.op.g)
        return self.op.codes(q, s)


def install(net, tag, name, observer=None):
    policy = Quantization(tag, name, observer)
    names = set()

    def use(op, k):
        names.add(k)
        return QuantizedProduct(op, k, policy)

    for k, op in net.layers.items():
        if tag == "s16" and k == "0.conv":
            assert op.g == 1 and op.c == 3
            continue
        net.layers[k] = use(op, k)
    if tag == "m04":
        for key, info in net.scans.items():
            for i, (a, b) in enumerate(info[3]):
                info[3][i] = (
                    use(a, key + ".x_proj_weight"),
                    use(b, key + ".dt_projs_weight"),
                )
        counts = Counter(zone(tag, k) for k in names)
        assert counts == {
            "backbone": 17,
            "ss2d": 21,
            "transformer": 15,
            "readout": 10,
        }, counts
    else:
        assert len(names) == len(net.layers) - 1
    if name.startswith("uniform"):
        from boundaries import features

        net = features(net, policy)
    else:
        assert name.startswith("input")
    return net, policy
