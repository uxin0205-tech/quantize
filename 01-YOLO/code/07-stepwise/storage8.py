"""YOLO inter-layer storage. Integer work buffers inside an operator can be wider.

routes stores exactly seven fan-out tensors as signed codes and a step per eight.
full also encodes fused convolution outputs and shortcut endpoints.
signs preserves both sign tests of the Q/K attention projections at their source.
"""

import torch
from integer_ops import matmul, recode, rshift, signed_div


class Codes:
    __slots__ = ("q", "step")

    def __init__(self, q, step):
        if (
            q.dtype != torch.int8
            or step.dtype != torch.int16
            or q.shape[:-1] != step.shape[:-1]
            or step.shape[-1] * 8 != q.shape[-1]
        ):
            raise ValueError("Expected INT8 features, one INT16 step per eight")
        self.q, self.step = q, step

    @property
    def device(self):
        return self.q.device

    @property
    def shape(self):
        return self.q.shape

    @property
    def nbytes(self):
        return self.q.nbytes + self.step.nbytes

    def restore(self):
        a = self.q.reshape(*self.step.shape, 8).int()
        return (a * self.step[..., None].int()).reshape(self.shape)

    def __add__(self, other):
        # The wide sum exists only within this residual operator.
        return encode(self.restore() + other.restore())

    def chunk(self, n, dim):
        if dim != -1 or self.shape[-1] % (n * 8):
            raise ValueError("Split must align with scale groups")
        return tuple(
            Codes(q, s)
            for q, s in zip(self.q.chunk(n, dim), self.step.chunk(n, dim), strict=True)
        )

    def __getitem__(self, index):
        # Sparse B1 geometry crops along N/H/W only.
        if not isinstance(index, tuple) or len(index) > 3:
            raise ValueError("Invalid spatial slice")
        return Codes(self.q[index], self.step[index])

    def masked_fill(self, mask, value):
        if value != 0 or mask.shape[-1] != 1:
            raise ValueError("Only zero padding")
        return Codes(self.q.masked_fill(mask, 0), self.step.masked_fill(mask, 1))

    def up(self):
        def f(t):
            return t.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)

        return Codes(f(self.q), f(self.step))


def encode(x):
    if isinstance(x, Codes):
        return x
    return Codes(*recode(x, 8))


def join(*xs):
    if all(isinstance(x, Codes) for x in xs):
        return Codes(
            torch.cat([x.q for x in xs], -1), torch.cat([x.step for x in xs], -1)
        )
    return torch.cat(xs, -1)


def dual(z):
    """Encode exactly what both bipolar products consume before any rounding."""
    from s16_integer import hadamard

    return (z >= 0).char() | ((hadamard(z) >= 0).char() << 1)


def bipolar(code, i):
    return (((code >> i) & 1) << 1) - 1


class Storage8:
    audit = None
    mode = None

    def store(self, key, x, *, route=False):
        if self.mode == "routes" and not route:
            return x
        out = encode(x)
        if self.audit is not None:
            self.audit.append(
                {
                    "name": key,
                    "route": route,
                    "shape": list(out.shape),
                    "codes": out.q.nbytes,
                    "scales": out.step.nbytes,
                    "wide": 4 * out.q.numel(),
                }
            )
        return out

    def linear(self, name, x):
        if not isinstance(x, Codes):
            if self.mode != "routes":
                raise TypeError(("Unencoded hidden input", name))
            return super().linear(name, x)
        self.used.add(name)
        return self.layers[name].codes(x.q.contiguous(), x.step.contiguous())

    def cv(self, name, x, act=True):
        return self.store(name, super().cv(name, x, act))

    def down(self, name, x):
        inner = name + ".conv.spatial"
        y = self.store(inner, self.linear(inner, x))
        return self.store(name, self.silu(self.linear(name + ".conv.expand", y)))

    def c3(self, name, x):
        a, b = self.cv(name + ".cv1", x).chunk(2, -1)
        mid = name + ".m.0"
        if name == "22":
            y = self.psa(mid + ".1", self.bottleneck(mid + ".0", b))
        else:
            y = self.cv(mid + ".cv1", b)
            for i in range(2):
                y = self.bottleneck(mid + ".m." + str(i), y)
            y = self.cv(mid + ".cv3", join(y, self.cv(mid + ".cv2", b)))
        return self.cv(name + ".cv2", join(a, b, y))

    def attention(self, name, x):
        if self.mode == "routes":
            return super().attention(name, x)
        from s16_integer import hadamard

        try:
            from strict_div import coordinates
        except ImportError:
            from adaptive.strict_div import coordinates

        batch, height, width, _ = x.shape
        if height > 32 or width > 32:
            raise ValueError("Attention dimensions")
        count = height * width

        def heads(z):
            return z.reshape(batch, count, 4, -1).transpose(1, 2)

        def projection(key):
            layer = name + ".qkv." + key
            if self.mode == "signs":
                y = dual(heads(self.linear(layer + ".conv", x)))
                if self.audit is not None:
                    self.audit.append(
                        {
                            "name": layer,
                            "route": False,
                            "shape": list(y.shape),
                            "codes": y.nbytes,
                            "scales": 0,
                            "wide": 4 * y.numel(),
                            "signs": True,
                        }
                    )
                return y
            return self.cv(layer, x, False)

        q, k = projection("q"), projection("k")
        v = self.cv(name + ".qkv.v", x, False)
        prefix = name + ".score.affine.cached_"
        scale = self.tables[prefix + "scale_codes"]

        def operand(t, i):
            if self.mode == "signs":
                return bipolar(t, i)
            a = heads(t.restore())
            a = hadamard(a) if i else a
            return ((a >= 0).char() << 1) - 1

        def term(i):
            return (
                matmul(operand(q, i), operand(k, i).transpose(-2, -1))
                * scale[None, :, i, None, None]
            )

        score = term(0) + term(1)
        z = torch.arange(count, device=x.device)
        for axis, coord in zip(("x", "y"), coordinates(z, width), strict=True):
            delta = coord[:, None] - coord[None, :] + 31
            score += self.tables[prefix + "bias_" + axis][:, delta]
        u = rshift(score - score.amax(-1, keepdim=True), 2).clamp(-2560, 0) + 2560
        lut = self.tables[name + ".normalizer.exp.endpoint_table"]
        j = (u >> 7).clamp_max(19)
        lo = lut[j]
        weights = lo + (((lut[j + 1] - lo) * (u - (j << 7))) >> 7)
        mix = signed_div(
            matmul(weights, heads(v.restore())), weights.sum(-1, keepdim=True)
        ).int()
        pos = self.cv(name + ".pe", v, False)
        merged = mix.transpose(1, 2).reshape(x.shape) + pos.restore()
        return self.cv(name + ".proj", self.store(name + ".merge", merged), False)

    def trunk(self, pixels):
        from s16_integer import max5

        if (
            self.mode not in ("routes", "full", "signs")
            or pixels.ndim != 4
            or pixels.shape[1] != 3
            or pixels.dtype != torch.uint8
            or pixels.shape[2] % 32
            or pixels.shape[3] % 32
            or not pixels.is_cuda
        ):
            raise ValueError("Expected NCHW RGB bytes and a known storage mode")
        self.used.add("0.conv")
        raw = self.layers["0.conv"].codes(pixels.permute(0, 2, 3, 1).contiguous(), None)
        x = self.cv("1", self.store("0", self.silu(raw)))
        del raw
        c3 = self.store("C3", self.c3("4", self.cv("3", self.c3("2", x))), route=True)
        c4 = self.store("C4", self.c3("6", self.down("5", c3)), route=True)
        c5 = self.c3("8", self.down("7", c4))
        stack = [self.cv("9.cv1", c5, False)]
        for i in range(3):
            last = stack[-1]
            z = max5(last.restore() if isinstance(last, Codes) else last)
            stack.append(self.store("pool" + str(i), z))
        x = self.cv("9.cv2", join(*stack)) + c5
        del stack, z, last, c5
        left, right = self.cv("10.cv1", x).chunk(2, -1)
        p5 = self.store(
            "P5", self.cv("10.cv2", join(left, self.psa("10.m.0", right))), route=True
        )
        p4 = self.store("P4", self.c3("13", join(p5.up(), c4)), route=True)
        p3 = self.store("P3", self.c3("16", join(p4.up(), c3)), route=True)
        m4 = self.store(
            "M4", self.c3("19", join(encode(self.down("17", p3)), p4)), route=True
        )
        m5 = self.store(
            "M5", self.c3("22", join(encode(self.down("20", m4)), p5)), route=True
        )
        return p3, m4, m5


def install(net, mode, audit=None):
    if mode not in ("routes", "full", "signs") or isinstance(net, Storage8):
        raise ValueError(mode)
    net.__class__ = type("StoredS16", (Storage8, type(net)), {"mode": mode})
    net.audit = audit
    return net
