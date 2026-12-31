"""Match the MambaPose A8 magnitude range at every width as a saturation control.

All additional scale storage is counted. This is separate from the field-width
comparison. Original activations, weights, multipliers and shifts are immutable.
"""

import argparse
import os
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import act_plan as p
import local_groups
import numpy as np
import sweep_extra as extra
import sweep_groups
import variants as v
from sweep_pose import dest

MAGNITUDE = 127 * 32767


def limit(b):
    bound = (1 << (b - 1)) - 1
    return bound, MAGNITUDE // bound


def pairs(scope="range"):
    assert scope == "range"
    return [(f"uniform{b}", f"range{b}") for b in p.BITS]


def plan(scope="range"):
    assert scope == "range"
    return {
        **sweep_groups.plan(),
        "ordinary_magnitude": MAGNITUDE,
        "range_script": p.sha(Path(__file__)),
        "products": p.sha(p.ENGINE / "integer_ops.py"),
    }


def codes(self, a, step):
    # Invoke the original integer kernels with a wider pointer type for STEP.
    # Every product input is bounded by 127*32767 (same as the A8 Product).
    import torch
    import triton
    from integer_ops import _depth, _product

    assert a.dtype == torch.int8 and step.dtype == torch.int32
    assert a.is_contiguous() and step.is_contiguous() and a.shape[-1] == self.c
    assert step.shape == a.shape[:-1] + (self.c // self.g,)
    batch, h, w = a.shape[:-1] if a.ndim == 4 else (a.numel() // self.c, 1, 1)
    oh, ow = [(z + 2 * self.padding - self.r) // self.stride + 1 for z in (h, w)]
    shape = (batch, oh, ow, self.n) if a.ndim == 4 else (*a.shape[:-1], self.n)
    out = torch.empty(shape, device=a.device, dtype=torch.int32)
    assert max(a.numel(), out.numel()) < 2**31
    tensors = (a, step, self.q, self.mul, self.bias, out)
    args = (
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
    )
    if self.depth:
        _depth[(triton.cdiv(out.numel(), 256),)](*tensors, out.numel(), *args, 256)
    else:
        m = batch * oh * ow
        bn = 64 if self.n >= 64 else 32
        _product[(triton.cdiv(m, 64), triton.cdiv(self.n, bn))](
            *tensors, m, self.n, *args, 64, bn, 32, num_warps=4
        )
    return out


def consume(layer, x):
    import boundaries as graph
    import triton

    if not isinstance(x, graph.Feature):
        return layer(x)
    if x.g != layer.op.g:
        return layer(x.restore())
    q, s = x.codes.contiguous(), x.step.contiguous()
    policy = layer.policy
    assert x.bits == policy.bits[layer.region] and layer.key in policy.shared
    spec = ("input", layer.region, layer.key + " [stored]", x.g, x.bits, 32)
    tid = policy.sites.setdefault(spec, len(policy.sites))
    graph._consume[(triton.cdiv(q.numel(), 1024),)](
        q, policy.tensors[tid], q.numel(), 1024
    )
    return layer.op.codes(q, s)


def encode(x, g, b, count):
    import act_ops
    import torch

    # Clamping the source to the largest representable multiple gives the same
    # rounded codes as clamping the step, including nearest-even ties.
    qmax, step = limit(b)
    upper = qmax * step
    threshold = upper + (step + 1) // 2
    if x.dtype == torch.int16:
        return act_ops.encode(x, g, b, count, True)
    # qmax is odd, hence the first half-way tie above it rounds out of range.
    count[4].add_(((x >= threshold) | (x <= -threshold)).sum())
    return act_ops.encode(x.clamp(-upper, upper), g, b, count, True)


def compress(policy, region, key, x, g, kind="input", wide=False):
    import act_ops

    if wide:
        assert kind == "feature"
        return act_ops.Quantization.compress(policy, region, key, x, g, kind, True)
    b = policy.bits[region]
    spec = (kind, region, key, g, b, 32)
    idx = policy.sites.setdefault(spec, len(policy.sites))
    return encode(x, g, b, policy.tensors[idx])


def install(base, b, widen=True, promote=()):
    assert widen and not promote
    config = plan()["grouping"]
    net, pol = local_groups.install(base, b, config)
    products = list(net.net.layers.values())
    for desc in net.net.scans.values():
        for left, right in desc[3]:
            products.extend([left, right])
    for layer in products:
        layer.op.codes = MethodType(codes, layer.op)
    ref = p.read(dest("uniform8", "grouped8"))["sites"]
    pol.shared = {
        r["site"].removesuffix(" [stored]")
        for r in ref
        if r["site"].endswith(" [stored]")
    }
    pol.compress = MethodType(compress, pol)
    return net, pol


def check(rows, b, widen=True, promote=()):
    assert widen and not promote
    ref = p.read(dest(f"uniform{b}", f"grouped{b}"))["sites"]
    fields = ("kind", "region", "site", "group", "bits", "calls", "values")

    def manifest(items):
        return sorted(tuple(r[c] for c in fields) for r in items)

    assert manifest(rows) == manifest(ref) and {r["step_bits"] for r in rows} == {32}
    if b >= 7:
        assert rows == [{**r, "step_bits": 32} for r in ref]
    return {v.sid(r): r for r in v.unique_sites(rows)}


def test_codec():
    import torch

    for b in p.BITS:
        qmax, maxstep = limit(b)
        cap = qmax * maxstep
        values = [
            0,
            1,
            -1,
            cap - 1,
            cap,
            cap + 1,
            cap + maxstep // 2,
            cap + (maxstep + 1) // 2,
            2**31 - 1,
            -(2**31),
        ]
        data = np.resize(np.array(values, np.int32), (25, 16))
        data[1:12] *= np.where(data[1:12] == -(2**31), 1, -1).astype(np.int32)
        z = data.astype(np.int64)
        for g in (1, 2, 4, 8, 16):
            counts = torch.zeros(5, device="cuda", dtype=torch.int64)
            q, s = encode(torch.from_numpy(data).cuda(), g, b, counts)
            arr = z.reshape(-1, g)
            true_s = np.clip((np.abs(arr).max(1) + qmax - 1) // qmax, 1, maxstep)
            code = np.rint(arr / true_s[:, None])
            np.testing.assert_array_equal(s.cpu().numpy().ravel(), true_s)
            np.testing.assert_array_equal(
                q.cpu().numpy(), np.clip(code, -qmax, qmax).reshape(z.shape)
            )
            assert counts.tolist()[4] == np.count_nonzero(np.abs(code) > qmax)
    print("Verified 25 A8-range boundary and saturation cases", flush=True)


def main():
    import boundaries as graph

    test_codec()
    policy = SimpleNamespace(
        __file__=v.__file__, install=install, check=check, PRE_NORM=v.PRE_NORM
    )
    with (
        patch.multiple(extra, plan=plan, pairs=pairs, v=policy),
        patch.object(graph, "product", consume),
        patch.dict(os.environ, ACT_EXTRA="range"),
    ):
        extra.main()
    for y, m in pairs()[:2]:
        with (
            np.load(dest(y, m).with_suffix(".npz")) as z,
            np.load(dest(y, "grouped" + m[-1]).with_suffix(".npz")) as ref,
        ):
            assert z.files == ref.files
            for k in ref.files:
                np.testing.assert_array_equal(z[k], ref[k])
        print(y, m, "identical integer poses to main", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--score", action="store_true")
        cli.add_argument("--follow", action="store_true")
        opt = cli.parse_args()
        p.jobs()
        if opt.score:
            import pose_scores

            with patch.object(pose_scores, "pairs", pairs):
                pose_scores.main("range", opt.follow, 4)
            raise SystemExit(0)
    p.queue(__file__, "pose-range", [dest(*key) for key in pairs()], main)
