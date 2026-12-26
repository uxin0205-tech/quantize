"""Independent full-scale reconstruction of the ranged A4 path at original bias precision."""

from collections import Counter

import numpy as np
import torch

from infer import IntegersOnly, example, network
from infer import digest as output_digest
from region_layout import read

from .act_check import unpack
from .act_study import ROOT, all_regions, reference
from .activation_ranges import apply, describe, pack
from .data import study
from .m04_data import TAG, receipt
from .m04_trace import patches
from .packed_activations import spec


def scalar(x, width, label):
    method, _, shift, fit = describe(label)
    d = spec(method)[1]
    v = x.astype(np.int64).reshape(-1, width).clip(-67108863, 67108863)
    hi = np.abs(v).max(1, keepdims=True)
    factor = 1 << shift

    def solve(u, outer):
        base = (outer or 7) * factor
        mul = ((hi + (base // 2 if outer else base - 1)) // base).clip(1, 32767)
        for i in range(2 if fit else 1):
            scale = mul * factor
            mag = np.abs(u)
            q, r = np.divmod(mag, scale)
            up = (2 * r > scale) | ((2 * r == scale) & (q % 2 == 1))
            q = np.minimum(q + up, 7) * np.sign(u)
            if outer:
                q = np.where(
                    np.abs(u + outer * scale) < np.abs(u - scale * q), -outer, q
                )
            if fit and i == 0:
                numerator = (q * u).sum(1, keepdims=True)
                denom = np.maximum(1, factor * (q * q).sum(1, keepdims=True))
                mul = ((2 * numerator + denom) // (2 * denom)).clip(1, 32767)
        return q, mul, ((u - mul * factor * q) ** 2).sum(1, keepdims=True)

    q, m, err = solve(v, 0)
    if d:
        sign = np.where(v.max(1, keepdims=True) + v.min(1, keepdims=True) > 0, -1, 1)
        a, b, c = solve(v * sign, d)
        q = np.where(c < err, a, q)
        m = np.where(c < err, b * sign, m)
    idx = np.maximum(-8, q).ravel()
    return idx, m.flatten(), q.astype(np.int8).reshape(x.shape)


def replay(x, width, fmt, buf, steps):
    ref, m, q = scalar(x.cpu().numpy(), width, fmt)
    codes = unpack(buf.cpu().numpy(), x.numel(), 4)
    if (
        not np.array_equal(codes, ref)
        or not np.array_equal(steps.cpu().numpy().ravel(), m)
        or steps.dtype != torch.int16
        or buf.dtype != torch.uint8
        or buf.numel() != (x.numel() + 1) // 2
    ):
        raise ValueError(("Ranged encoding", fmt, x.shape))
    return torch.from_numpy(q).to(x.device)


def original_bias(layer, q, steps, y):
    op = layer.original
    # Unpack a few positions, with the original shift and original bias. The
    # multiplication includes the full step, which may exceed the 16-bit field.
    full = (q.int().view(-1, layer.op.g) * steps.int().reshape(-1, 1)).reshape(
        q.shape
    ) << layer.unit
    if full.ndim == 4:
        size = y.shape[1] * y.shape[2]
        pos = torch.tensor([[0, size // 2, size - 1]], device=y.device)
        obs = patches(full, y, op, pos, True)
        data = obs.x[:, 0]
        values = obs.y[:, 0]
    else:
        data = full.view(1, -1, op.c)[:, :3]
        values = y.view(1, -1, op.n)[:, :3]
    g = len(data)
    m = op.mul.long().reshape(-1, 1)
    weight = (op.q.long() * torch.where(m < 0, -m, 16 * m)).view(g, op.n // g, -1)
    product = (data.long()[:, :, None, :] * weight[:, None]).sum(-1)
    expected = (product + op.bias.view(g, 1, -1)) >> op.shift
    if not torch.equal(values.long(), expected):
        raise ValueError(("Original-scale mismatch", layer.name, layer.fmt))
    return values.numel()


class RangeAudit:
    def __init__(self):
        self.stats = Counter()
        self.by_zone = {}
        self.largest = 0
        self.seen = set()

    def __call__(self, layer, x, buf, step, y):
        q = replay(x, layer.op.g, layer.fmt, buf, step)
        if not torch.equal(layer.op.codes(q, step), y):
            raise ValueError(("Ranged packed multiplication", layer.name))
        n = original_bias(layer, q, step, y)
        self.seen.add(layer.name)
        self.largest = max(self.largest, buf.nbytes + step.nbytes)
        data = {
            "bytes": buf.nbytes + step.nbytes,
            "inputs": x.numel(),
            "steps": step.numel(),
            "outputs": y.numel(),
            "checked_original_bias": n,
            "calls": 1,
        }
        self.by_zone.setdefault(layer.zone, Counter()).update(data)
        self.stats.update(data)


@torch.inference_mode()
def main():
    root = study(TAG)
    identity = reference()[0]
    rng = np.random.default_rng(1220)
    tested = 0
    vals = np.concatenate(
        [
            np.arange(-400, 401),
            rng.integers(-1800000, 1800001, 1555),
            [0, -2147483648, 2147483647],
        ]
    )
    for label in ("std4g16s0", "peak4g16s2", "near4g8s4r", "far4g16s4r", "full4g8s0r"):
        for g in (1, 2, 4, 8, 16):
            if g > describe(label)[1]:
                continue
            x = (
                torch.from_numpy(vals[: len(vals) // g * g].astype(np.int32))
                .reshape(-1, g)
                .cuda()
            )
            replay(x, g, label, *pack(x, g, label))
            tested += x.numel()
    print("Independent ranged probe", tested, flush=True)
    doc = {"identity": identity, "cases": {}, "probe_values": tested}
    before = read(ROOT / "verified.json")
    for label in (
        "std4g16s0",
        "peak4g16s0",
        "std4g16s2",
        "peak4g16s4r",
        "peak4g8s2r",
        "far4g8s4",
    ):
        fmt = all_regions(label)
        audit = RangeAudit()
        model = network(root / "packed" / identity["key"])[1]
        with IntegersOnly() as guard:
            pred = apply(model, fmt, audit)(example(TAG))
        row = {
            "total": audit.stats,
            "zones": audit.by_zone,
            "largest": audit.largest,
            "hash": output_digest(pred),
            "types": sorted(guard.types),
        }
        if label in ("std4g16s0", "peak4g16s0"):
            prior = before["cases"][all_regions(label.split("g")[0])]
            if prior["output"] != row["hash"]:
                raise ValueError(("A4 control changed", label))
        if len(audit.seen) != 63 or audit.stats["calls"] != 78:
            raise ValueError("Missing ranged operands")
        doc["cases"][fmt] = row
        print(label, row["total"], flush=True)
    receipt(ROOT / "range" / "verified.json", doc)


if __name__ == "__main__":
    main()
