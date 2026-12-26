"""Requantize backbone multipliers into a 6-bit lattice without moving any selector."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from bitstorage import unpack
from region_layout import read

from .data import digest
from .feedback import centered
from .grids import original_shape, transform
from .m04_data import prepare, receipt
from .m04_fit import Moments, block_diagonal, mixture
from .scale6_codec import JOINT, decode_groups, values
from .scale6_data import ROOT, ScaleBank, child, compressed
from .scale6_design import ARCHIVE, SIZES
from .scale6_fit import verify_fit
from .two_codec import TWO

LEGAL = np.r_[1:128, 128:2033:16]


def signed(table):
    if not np.isin(table, LEGAL).all():
        raise ValueError("Not a representable step")
    return np.where(table <= 127, -table, table // 16).astype(np.int8)


def snap(t, table):
    return np.searchsorted((table[1:] + table[:-1]) * 0.5, t)


def optimal(hist, levels=64, lattice=LEGAL):
    """Exact 1D partitions with centers restricted to the discrete legal multiplier grid."""
    if (
        hist.shape != lattice.shape
        or not np.isfinite(hist).all()
        or (hist < 0).any()
        or not 1 <= levels <= len(lattice)
    ):
        raise ValueError("Invalid scale distribution")
    positive = hist > 0
    x = lattice[positive].astype(np.float64)
    n = len(x)
    if n <= levels:
        return np.sort(np.r_[lattice[positive], lattice[~positive][: levels - n]])
    w = hist[positive].astype(np.float64)

    def total(v):
        a = np.r_[0.0, v.cumsum()]
        return a[None, 1:] - a[:-1, None]

    mass = total(w)
    linear = total(w * x)
    square = total(w * x * x)
    i, j = np.triu_indices(n)
    if (mass[i, j] <= 0).any():
        raise ValueError("Underflow in weighted partition")
    centers = lattice[snap(linear[i, j] / mass[i, j], lattice)]
    C = np.full((n, n), np.inf)
    C[i, j] = np.maximum(
        0, square[i, j] + centers * (centers * mass[i, j] - 2 * linear[i, j])
    )
    table = np.zeros((n, n), np.int32)
    table[i, j] = centers
    # dp[j] covers exactly the first j observed values with the previous number of centers.
    dp = np.full(n + 1, np.inf)
    dp[0] = 0
    steps = []
    for _ in range(levels):
        cost = dp[:-1, None] + C
        pred = cost.argmin(0)
        steps.append(pred)
        dp[1:] = cost[pred, np.arange(n)]
        dp[0] = np.inf
    cols = []
    j = n
    for p in steps[::-1]:
        i = int(p[j - 1])
        cols.append(table[i, j - 1])
        j = i
    result = np.array(cols[::-1], dtype=np.int32)
    actual = (w * (x - result[snap(x, result)]) ** 2).sum()
    if (
        j
        or np.any(np.diff(result) <= 0)
        or abs(actual - dp[-1]) > 1e-7 * (1 + abs(actual))
    ):
        raise ArithmeticError((actual, dp[-1], result))
    return result


def inputs(bank, stats, parent, k, device):
    fields = parent[k]
    shape = bank.entries[k]["shape"]
    name = bank.entries[k]["name"]
    if fields["codec"].item() != TWO or fields["alphabet"].size != 16:
        raise ValueError("Missing four codebooks")
    raw, mu = mixture(stats.gather(k), "flat")
    bias = name.endswith(".weight") and name[:-6] + "bias" in bank.names
    q = torch.from_numpy(decode_groups(fields, math.prod(shape))["grid"]).to(
        device=device, dtype=torch.float64
    )
    t = torch.from_numpy(values(fields["mult"])).to(device=device, dtype=torch.float64)
    H = centered(raw, mu, q.shape[1], bias).to(device=device, dtype=torch.float64)
    return q, t, H


def importance(q, t, H):
    g, c, _ = H.shape
    d = q.shape[1]
    x = transform(q, g, c // d)
    weight = ((x @ block_diagonal(H, d)) * x).sum(-1, keepdim=True)
    w = original_shape(weight, g, c // d).reshape(-1)
    energy = (w * t.square()).mean()
    if energy <= 0 or (w < 0).any() or not torch.isfinite(w).all():
        raise ArithmeticError("Invalid reference energy")
    # 2**(-2*(shift+4)) is the same in numerator and denominator for a matrix.
    return w / energy


def learn(bank, stats, parent, keys, device):
    counts = np.zeros(len(LEGAL))
    hist = np.zeros_like(counts)
    for k in keys:
        q, t, H = inputs(bank, stats, parent, k, device)
        importance_w = importance(q, t, H)
        ids = np.searchsorted(LEGAL, t.cpu().numpy())
        counts += np.bincount(ids, minlength=len(LEGAL))
        hist += np.bincount(
            ids, weights=importance_w.cpu().numpy(), minlength=len(LEGAL)
        )
    u = LEGAL[snap(np.linspace(1, 2032, 64), LEGAL)]
    c = optimal(counts)
    s = optimal(hist)
    if counts.sum() != 452976 or len(np.unique(u)) != 64:
        raise ValueError("Unexpected distribution")
    return {"u": u, "c": c, "s": s, "x": s}, {
        "counts": counts.tolist(),
        "sensitivity": hist.tolist(),
    }


def project(q, t, H, palette, cross):
    """Minimize the error to the original, trained row under the calibration second moment."""
    g, c, _ = H.shape
    d = q.shape[1]
    b = c // d
    table = torch.as_tensor(palette, device=t.device, dtype=t.dtype)
    midpoint = (table[1:] + table[:-1]) * 0.5
    q = q.view(g, -1, b, d)
    t = t.view(g, -1, b)
    start = table[torch.bucketize(t, midpoint)]
    choice = start.clone()

    def penalty(x):
        e = (q * (t - x)[..., None]).reshape(g, -1, c)
        return ((e @ H) * e).sum(-1)

    initial = penalty(start)
    if cross:
        for turn in range(3):
            err = (q * (t - choice)[..., None]).reshape(g, -1, c)
            grad = err @ H
            for j in range(b) if turn != 1 else reversed(range(b)):
                loc = slice(j * d, j * d + d)
                row = H[:, loc, :]
                weights = q[:, :, j]
                norm = ((weights @ row[:, :, loc]) * weights).sum(-1)
                gain = (grad[:, :, loc] * weights).sum(-1)
                old = choice[:, :, j]
                target = old + gain / norm.clamp_min(1e-30)
                alt = table[torch.bucketize(target.contiguous(), midpoint)]
                step = alt - old
                keep = (norm > 0) & (step * (2 * gain - step * norm) > 0)
                update = torch.where(keep, step, 0.0)
                grad -= (update[:, :, None] * weights) @ row
                old.add_(update)
        better = penalty(choice) < initial
        choice = torch.where(better[:, :, None], choice, start)
    cost = penalty(choice)
    energy = penalty(torch.zeros_like(t))
    if (
        not torch.isfinite(cost).all()
        or (cost > initial + 1e-8).any()
        or energy.sum() <= 0
    ):
        raise ArithmeticError("Cross-group calibration worsened the error")
    delta = choice - t
    report = {
        "groups": t.numel(),
        "changed": int((choice != t).sum()),
        "reassigned": int((choice != start).sum()),
        "improved_rows": int((cost < initial).sum()),
        "scale_sse": float(delta.square().sum()),
        "start": float(initial.sum() / energy.sum()),
        "cost": float(cost.sum() / energy.sum()),
    }
    ids = torch.bucketize(choice.flatten(), midpoint)
    return ids.cpu().numpy().astype(np.uint8), report


def pack_byte(fields, table, ids):
    n = fields["mult"].size
    if (
        ids.shape != (n,)
        or ids.dtype != np.uint8
        or (ids >= 64).any()
        or table.shape != (64,)
    ):
        raise ValueError("Scale ID mismatch")
    choice = unpack(fields["choice"], n, 2)
    data = dict(fields)
    del data["choice"]
    data["palette"] = signed(table)
    data["mult"] = ((choice << 6) | ids).view(np.int8)
    data["codec"] = np.array([JOINT], np.int8)
    return data


def compress(bank, stats, prefix):
    before = child(prefix).split("_")[0]
    source = bank.data(before)
    keys = [k for k, z in bank.matrices.items() if z == "backbone"]
    tables, distribution = learn(bank, stats, source, keys, "cuda")
    methods = ARCHIVE[prefix]
    docs = defaultdict(dict)
    fields = {m: dict(source) for m in methods}
    for k in keys:
        q, t, H = inputs(bank, stats, source, k, "cuda")
        for m in methods:
            ids, report = project(q, t, H, tables[m], m == "x")
            r = pack_byte(source[k], tables[m], ids)
            grid = decode_groups(r, q.numel())
            if not np.array_equal(grid["grid"], q.cpu().numpy()) or not np.array_equal(
                values(grid["mult"]), tables[m][ids]
            ):
                raise ValueError("Unexpected re-encoding")
            docs[m][k] = report
            fields[m][k] = r
    names = {}
    for m in methods:
        name = compressed(prefix, m).split("_")[0]
        recipe = {
            "origin": before,
            "sha256": bank.info(before)["sha256"],
            "method": m,
            "table": tables[m].tolist(),
            "source": digest(Path(__file__)),
        }
        if not (bank.store / name).exists():
            bank.save(name, 2, fields[m], recipe, docs[m], regions=["backbone"])
        if recipe != bank.info(name)["recipe"]:
            raise ValueError("Different table recipe")
        names[m] = bank.info(name)["sha256"]
        print(
            prefix,
            m,
            sum(v["changed"] for v in docs[m].values()),
            sum(v["reassigned"] for v in docs[m].values()),
            np.mean([v["cost"] for v in docs[m].values()]),
            flush=True,
        )
    receipt(ROOT / f"table_{prefix}.json", {"histogram": distribution, "hashes": names})


@torch.no_grad()
def main(size):
    verify_fit()
    if (ROOT / "finalists.json").exists():
        raise ValueError("Calibration closed")
    prepare()
    bank = ScaleBank()
    stats = Moments(bank)
    jobs = read(ROOT / f"tuned_{size}.json")
    for prefix in ARCHIVE:
        if prefix in jobs:
            compress(bank, stats, prefix)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=tuple(SIZES))
    main(p.parse_args().size)
