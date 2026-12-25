"""S16 standalone, fixed point CUDA graph. No source model and no floating tensors."""

import torch
import triton
import triton.language as tl

from integer_ops import (
    ONE,
    F,
    Origin,
    Product,
    matmul,
    rshift,
    sigmoid,
    sigmoid_table,
    signed_div,
)


def spline_table():
    # int16 residual relative to ReLU, derived from the four S16 qSiLU segments
    u = torch.arange(8 * ONE + 1, dtype=torch.int64)
    j = (u >= ONE).long() + (u >= 2 * ONE).long() + (u >= 4 * ONE).long()
    a, b, c = (
        torch.tensor(values, dtype=torch.int64)[j]
        for values in ((228, 92, -22, -5), (0, 272, 728, 592), (0, -136, -592, -320))
    )
    table = rshift(a * u * u + (b - 512) * u * ONE + c * ONE * ONE, 10 + F)
    if table[-1] != 0 or table.abs().max() > 32767:
        raise ValueError("Invalid qSiLU table")
    return table.short().cuda()


@triton.jit
def _silu(X, Y, TABLE, N, B: tl.constexpr):
    k = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + k, k < N, 0)
    h = tl.load(TABLE + tl.minimum(tl.abs(x), 16384))
    tl.store(Y + k, tl.maximum(x, 0) + h.to(tl.int32), k < N)


def hadamard(x):
    for span in (1, 2, 4, 8, 16):
        a, b = x.reshape(*x.shape[:-1], -1, 2, span).unbind(-2)
        x = torch.cat((a + b, a - b), -1).reshape_as(x)
    return x


def xnor(q, k):
    a = ((q >= 0).char() << 1) - 1
    b = ((k >= 0).char() << 1) - 1
    return matmul(a, b.transpose(-2, -1))


def max5(z):
    x = z.permute(0, 3, 1, 2)
    p = torch.nn.functional.pad(x, (2, 2, 2, 2), value=-2147483648)
    return p.unfold(2, 5, 1).unfold(3, 5, 1).amax((-1, -2)).permute(0, 2, 3, 1)


def enlarge(x):
    return x.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)


def cat(*xs):
    return torch.cat(xs, -1)


class S16:
    def __init__(self, path):
        src = self.src = Origin(path, "s16")
        self.layers = {}
        self.spline = spline_table()
        self.logistic = sigmoid_table()
        self.tables = {}
        for key, (data, shape) in src.raw.items():
            short = key.removeprefix("graph.model.")
            if key.endswith(".weight") and len(shape) == 4:
                name = short.removesuffix(".weight")
                down = name in ("0.conv", "1.conv", "3.conv") or name.endswith(
                    ".spatial"
                )
                self.layers[name] = Product(
                    src,
                    key.removesuffix(".weight"),
                    1 if name == "0.conv" else 8,
                    stride=2 if down else 1,
                    depth=shape[1] == 1,
                )
            if ".cached_" in key or key.endswith(".endpoint_table"):
                self.tables[short] = src.constant(key, 0)
            if key.endswith(".stride") and src.constant(key, 0).tolist() != [8, 16, 32]:
                raise ValueError("Invalid geometry")
        self.used = set()
        unused = set(src.raw) - src.used
        if any(
            not n.endswith(
                (
                    ".anchors",
                    ".strides",
                    ".proxy.knots",
                    ".proxy.values",
                    ".reciprocal.table",
                    ".coefficients",
                    ".table_x",
                    ".table_y",
                )
            )
            for n in unused
        ):
            raise ValueError(sorted(unused))
        self.unused = sorted(unused)

    def silu(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        _silu[(triton.cdiv(x.numel(), 1024),)](x, y, self.spline, x.numel(), 1024)
        return y

    def linear(self, name, x):
        self.used.add(name)
        return self.layers[name](x)

    def cv(self, name, x, act=True):
        y = self.linear(name + ".conv", x)
        return self.silu(y) if act else y

    def down(self, name, x):
        inner = self.linear(name + ".conv.spatial", x)
        return self.silu(self.linear(name + ".conv.expand", inner))

    def bottleneck(self, name, x):
        return x + self.cv(name + ".cv2", self.cv(name + ".cv1", x))

    def c3(self, name, x):
        a, b = self.cv(name + ".cv1", x).chunk(2, -1)
        mid = name + ".m.0"
        if name == "22":
            y = self.psa(mid + ".1", self.bottleneck(mid + ".0", b))
        else:
            y = self.cv(mid + ".cv1", b)
            for i in range(2):
                y = self.bottleneck(mid + ".m." + str(i), y)
            y = self.cv(mid + ".cv3", cat(y, self.cv(mid + ".cv2", b)))
        return self.cv(name + ".cv2", cat(a, b, y))

    def attention(self, name, x):
        batch, height, width, _ = x.shape
        if height > 32 or width > 32:
            raise ValueError("Attention bias table supports at most 32 x 32 positions")
        count = height * width

        def projection(key):
            return (
                self.cv(name + ".qkv." + key, x, False)
                .reshape(batch, count, 4, -1)
                .transpose(1, 2)
            )

        q, k, v = (projection(key) for key in ("q", "k", "v"))
        prefix = name + ".score.affine.cached_"
        scale = self.tables[prefix + "scale_codes"]
        score = xnor(q, k) * scale[None, :, 0, None, None]
        score += xnor(hadamard(q), hadamard(k)) * scale[None, :, 1, None, None]
        z = torch.arange(count, device=x.device)
        for axis, coord in (("x", z % width), ("y", z // width)):
            delta = coord[:, None] - coord[None, :] + 31
            score += self.tables[prefix + "bias_" + axis][:, delta]
        # S16 Q10 relative score, 20 linear segments, exact integer division.
        u = rshift(score - score.amax(-1, keepdim=True), 2).clamp(-2560, 0) + 2560
        lut = self.tables[name + ".normalizer.exp.endpoint_table"]
        j = (u >> 7).clamp_max(19)
        lo = lut[j]
        weights = lo + (((lut[j + 1] - lo) * (u - (j << 7))) >> 7)
        mix = signed_div(matmul(weights, v), weights.sum(-1, keepdim=True)).int()
        pos = self.cv(name + ".pe", v.transpose(1, 2).reshape_as(x), False)
        return self.cv(name + ".proj", mix.transpose(1, 2).reshape_as(x) + pos, False)

    def psa(self, key, x):
        y = x + self.attention(key + ".attn", x)
        return y + self.cv(key + ".ffn.1", self.cv(key + ".ffn.0", y), False)

    def trunk(self, pixels):
        if (
            pixels.ndim != 4
            or pixels.shape[1] != 3
            or pixels.dtype != torch.uint8
            or pixels.shape[2] % 32
            or pixels.shape[3] % 32
            or not pixels.is_cuda
        ):
            raise ValueError(
                "Expected a CUDA BCHW byte batch with dimensions divisible by 32"
            )
        # One pixel code is retained per byte, including 255. No input normalization table.
        self.used.add("0.conv")
        x = self.layers["0.conv"].codes(pixels.permute(0, 2, 3, 1).contiguous(), None)
        x = self.cv("1", self.silu(x))
        c3 = self.c3("4", self.cv("3", self.c3("2", x)))
        c4 = self.c3("6", self.down("5", c3))
        c5 = self.c3("8", self.down("7", c4))
        stack = [self.cv("9.cv1", c5, False)]
        for _ in range(3):
            stack.append(max5(stack[-1]))
        x = self.cv("9.cv2", cat(*stack)) + c5
        left, right = self.cv("10.cv1", x).chunk(2, -1)
        p5 = self.cv("10.cv2", cat(left, self.psa("10.m.0", right)))
        p4 = self.c3("13", cat(enlarge(p5), c4))
        p3 = self.c3("16", cat(enlarge(p4), c3))
        m4 = self.c3("19", cat(self.down("17", p3), p4))
        m5 = self.c3("22", cat(self.down("20", m4), p5))
        return p3, m4, m5

    def head(self, levels, task):
        if task not in ("detect", "pose"):
            raise ValueError(task)
        key = f"23.{task}_head.one2one_cv"
        bb, logits, points = [], [], []
        for i, (z, stride) in enumerate(zip(levels, (8, 16, 32), strict=True)):
            n, h, w, _ = z.shape

            def pair(p, z=z):
                return self.cv(p + ".1", self.cv(p + ".0", z))

            p = key + "2." + str(i)
            box = self.linear(p + ".2", pair(p)).view(n, -1, 4)
            p = key + "3." + str(i)
            cls = z
            for seq in ("0.0", "0.1", "1.0", "1.1"):
                cls = self.cv(p + "." + seq, cls)
            logits.append(self.linear(p + ".2", cls).flatten(1, 2))
            idx = torch.arange(h * w, dtype=torch.int32, device=z.device)
            center = torch.stack((idx % w, idx // w), -1) * ONE + ONE // 2
            pos = cat(center - box[..., :2], center + box[..., 2:])
            bb.append(rshift(pos * stride, F - 4).clamp(-32768, 32767).short())
            if task == "pose":
                kp = self.linear(
                    key + "4_kpts." + str(i), pair(key + "4." + str(i))
                ).reshape(n, -1, 2, 3)
                xy = rshift((kp[..., :2] + center[:, None]) * stride, F - 4).clamp(
                    -32768, 32767
                )
                points.append(
                    cat(xy.short(), sigmoid(kp[..., 2:], self.logistic)).flatten(-2)
                )
        raw = torch.cat(logits, 1)
        count = min(300, raw.shape[1])
        scores, index = raw.flatten(1).topk(count, 1)
        cls = (index % raw.shape[2]).short()
        sites = index // raw.shape[2]

        def take(rows):
            y = torch.cat(rows, 1)
            return y.gather(1, sites[..., None].expand(-1, -1, y.shape[-1]))

        parts = [take(bb), sigmoid(scores[..., None], self.logistic), cls[..., None]]
        if points:
            parts.append(take(points))
        return cat(*parts)

    def __call__(self, pixels, tasks=("detect", "pose")):
        features = self.trunk(pixels)
        result = {name: self.head(features, name) for name in tasks}
        if set(tasks) == {"detect", "pose"} and self.used != set(self.layers):
            raise AssertionError(sorted(set(self.layers) - self.used))
        return result
