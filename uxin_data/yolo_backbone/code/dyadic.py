"""Generalise SD4 to more exponent bits without rounding the smallest powers to INT8."""

from collections import defaultdict
from types import MethodType, SimpleNamespace

import numpy as np
import torch
import triton
from adaptive import grids
from integer_ops import _depth, _product
from measure import compare_prior, inputs, optimize, save
from region_fit import coded, int_scale, original, scale_shift
from stepwise.calibration import put


def levels(x, b):
    top = (1 << (b - 1)) - 1
    pos = x.new_tensor([2.0**-j for j in range(top)])
    return torch.cat((-pos, x.new_zeros(1), pos.flip(0)))


def signed_exponent(values):
    # Sign and one-based negative exponent. Integer zero represents exactly zero.
    code = (1 - values.abs().clamp_min(2.0**-62).log2()).round() * values.sign()
    assert torch.equal(values, code.sign() * torch.exp2(1 - code.abs()))
    return code.char()


def fit_level(qat, fmt, x, energy, b):
    grid = levels(x, b)
    edges = (grid[1:] + grid[:-1]) * 0.5

    def nearest(v):
        return grid[torch.bucketize(v, edges)]

    # Use the same top-to-scale ratio and multiplier rounding as the SD4 archive.
    maximum = x.abs().amax(1, keepdim=True)
    start = torch.where(maximum > 0, maximum, torch.ones_like(maximum))
    scale = start
    best = torch.full_like(scale, torch.inf)
    for frac in (1.0, 0.98, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5):
        cand = start * frac
        err = (x - nearest(x / cand) * cand).square().mean(1, keepdim=True)
        scale = torch.where(err < best, cand, scale)
        best = torch.minimum(best, err)
    init = torch.where(maximum > 0, scale, torch.full_like(scale, 2e-8)).flatten()
    shift = scale_shift(init / 64)

    def snap(scale):
        m, s = int_scale(scale.reshape(-1, 1) / 64, shift)
        v = nearest(x / (64 * s))
        return ((x - v * (64 * s)).square() * energy).sum(1, keepdim=True), v, m, s

    class Projector(qat.TrainableWeightFakeQuantizer):
        def _uniform(self, weight, scale):
            v = weight / scale
            return (v + (nearest(v) - v).detach()) * scale

    _, v, m, s = snap(init)
    yield "sd", v, m, s, shift, {}
    trainer = SimpleNamespace(TrainableWeightFakeQuantizer=Projector)
    v, m, s, info = optimize(trainer, fmt.UniformWeightSpec(b), x, energy, init, snap)
    yield "lssd", v, m, s, shift, info


@torch.no_grad()
def dyadic(bank, old, named, stats):
    fmt, qat, sd = original()
    store, diag = defaultdict(dict), defaultdict(dict)
    methods = ["b" + f + str(b) for b in (5, 6, 7) for f in ("sd", "lssd")]
    if all((bank.store / m).is_dir() for m in methods):
        return methods
    for key, name, w, x, e, mu, g in inputs(bank, named, stats):
        for b in (4, 5, 6, 7):
            for family, v, m, s, shift, info in fit_level(qat, fmt, x, e, b):
                method = "b" + family + str(b)
                if b == 4:
                    fields, approx = coded(
                        w, ((v * 64).char(), m, shift, s), method[1:], sd
                    )
                else:
                    index = signed_exponent(v)
                    assert int(index.abs().max()) < (1 << (b - 1))
                    fields = grids.encode(index, m.flatten(), shift, w, b)
                    approx = (v * (64 * s)).view_as(w)
                    info.update(
                        max_abs_index=int(index.abs().max()), zeros=int((v == 0).sum())
                    )
                put(
                    bank,
                    named,
                    key,
                    name,
                    method,
                    fields,
                    approx,
                    mu,
                    g,
                    store,
                    diag,
                    info,
                )
    for f in ("sd4", "lssd4"):
        compare_prior(old, f, store["b" + f])
    for method in methods:
        if not (bank.store / method).exists():
            save(
                bank,
                method,
                int(method[-1]),
                store,
                diag,
                code="0 or sign(i)*2**(1-abs(i))*64*step",
                learned=method.startswith("blssd"),
            )
    return methods


# A 12-exponent band has max 2048 * (16 * 127). All three signed radix-256
# digits fit the existing integer kernel. Combine lower bands before rounding.
def product(layer, a, step):
    if a.dtype == torch.uint8:
        assert layer.c == 3 and not layer.depth and step is None
        step = a
    else:
        assert a.dtype == torch.int8 and step.dtype == torch.int16
    batch, h, w, _ = a.shape
    oh = (h + 2 * layer.padding - layer.r) // layer.stride + 1
    ow = (w + 2 * layer.padding - layer.r) // layer.stride + 1
    m = batch * oh * ow
    carry = None
    for index in reversed(range(len(layer.planes))):
        plane = layer.planes[index]
        out = torch.empty((batch, oh, ow, layer.n), device=a.device, dtype=torch.int64)
        bias = layer.bzero if index else layer.bhigh
        if layer.depth:
            _depth[(triton.cdiv(out.numel(), 256),)](
                a,
                step,
                plane,
                layer.mul,
                bias,
                out,
                out.numel(),
                layer.c,
                h,
                w,
                oh,
                ow,
                layer.wg,
                0,
                layer.g,
                layer.r,
                layer.stride,
                layer.padding,
                256,
            )
        else:
            bn = 64 if layer.n >= 64 else 32
            _product[(triton.cdiv(m, 64), triton.cdiv(layer.n, bn))](
                a,
                step,
                plane,
                layer.mul,
                bias,
                out,
                m,
                layer.n,
                layer.c,
                h,
                w,
                oh,
                ow,
                layer.wg,
                0,
                layer.g,
                layer.r,
                layer.stride,
                layer.padding,
                64,
                bn,
                32,
                num_warps=4,
            )
        if carry is not None:
            out.add_(carry)
        carry = out.bitwise_right_shift_(12 if index else layer.shift + 5)
    return carry.int()


def verify_product(layer):
    # Compare the actual A8 kernel with a Python integer sum at the top-left
    # output, including the output row with the smallest nonzero coefficient.
    c = layer.c
    rgb = c == 3
    h = w = 3
    z = torch.arange(h * w * c, device="cuda").reshape(1, h, w, c)
    if rgb:
        a = ((z * 43 + 11) % 256).byte()
        s = None
        ref = ((a.int() * 2048 + 127) // 255)[0]
    else:
        a = ((z * 23) % 253 - 126).char()
        s = (1 + (z[..., :: layer.g] // layer.g) % 18).short().contiguous()
        ref = (a.int() * s.repeat_interleave(layer.g, -1))[0]
    y = layer.codes(a, s)[0, 0, 0].cpu().tolist()
    patch = (
        torch.nn.functional.pad(ref, (0, 0, layer.padding, 0, layer.padding, 0))[
            : layer.r, : layer.r
        ]
        .permute(2, 0, 1)
        .reshape(c, -1)
        .cpu()
        .tolist()
    )
    grid = layer.q.view(layer.n, -1).cpu().numpy()
    mult = layer.mul.view(layer.n, -1).cpu().numpy()
    bias = layer.bias.cpu().tolist()
    for j in {
        0,
        layer.n // 2,
        layer.n - 1,
        int(np.abs(grid).argmax() // grid.shape[1]),
    }:
        vals = patch[j] if layer.depth else [p for channel in patch for p in channel]
        assert len(vals) == grid.shape[1]
        accum = bias[j] << 56
        for i, (v, code) in enumerate(zip(vals, grid[j].tolist())):
            if code:
                mult0 = int(mult[j, i // layer.wg])
                num = 16 * mult0 if mult0 > 0 else -mult0
                accum += (v * num * (1 if code > 0 else -1)) << (63 - abs(code))
        expected = accum >> (layer.shift + 56)
        assert expected == y[j], (expected, y[j], layer.n, j)


def prepare(net, method, bank):
    assert bank.info(method)["recipe"]["code"].startswith("0 or sign")
    count = 0
    for key, z in bank.matrices.items():
        if z != "backbone":
            continue
        name = (
            bank.entries[key]["name"]
            .removeprefix("graph.model.")
            .removesuffix(".weight")
        )
        layer = net.layers[name]
        q = layer.q.int()
        e = q.abs() - 1
        top = int(e.max())
        assert top < (1 << (int(method[-1]) - 1)) - 1
        layer.planes = []
        for k in range(0, max(0, top) + 1, 12):
            digit = torch.where(
                (e >= k) & (e < k + 12), q.sign() << (11 + k - e).clamp(0, 11), 0
            )
            layer.planes.append(digit.short().contiguous())
        layer.bzero = torch.zeros_like(layer.bias)
        layer.bhigh = layer.bias << 5
        layer.codes = MethodType(product, layer)
        verify_product(layer)
        count += 1
    assert count == 54
    print("Verified signed dyadic products on", count, "layers", flush=True)
