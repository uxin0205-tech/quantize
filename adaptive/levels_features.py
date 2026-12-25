"""Signed residual statistics for changing the values of an existing 2-bit table.

Calibration runs on CPU. Keep the complete integer payload fixed when collecting
statistics. Each symbol is a pair of (original selector, coefficient index).
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from bitstorage import unpack
from region_layout import ROOT as PROJECT
from region_layout import read

from .data import digest, study
from .feedback import centered
from .m04_data import TAG, receipt
from .m04_fit import Moments, mixture
from .routing_data import PARENT, RoutingBank
from .scale6_codec import values
from .two_codec import decode_groups
from .two_data import ZONES

ROOT = study(TAG) / "levels"


def entry_ids(row, n):
    ids = unpack(row["stream"], n, 2)
    size = len(row["mult"])
    which = unpack(row["choice"], size, 2)
    addresses = which[:, None] * 4 + ids.reshape(size, -1)
    if not np.array_equal(row["alphabet"][addresses], decode_groups(row, n)["grid"]):
        raise ValueError("Weight symbol alignment")
    return addresses


def matrix(fields, codes):
    step = torch.from_numpy(values(fields["mult"])).double().view(-1, 1)
    return (
        torch.from_numpy(codes).double()
        * step
        * (2.0 ** (-int(fields["shift"][0]) - 4))
    )


def signals(P, R, H, addresses):
    """Return gradient at zero, diagonal scaling and a directional difference test."""
    g, c, _ = H.shape
    x = P.reshape(g, -1, c)
    e = R.reshape_as(x)
    grad = e @ H
    diag = H.diagonal(dim1=1, dim2=2)[:, None]

    def aggregate(u):
        return np.bincount(addresses.ravel(), weights=u.numpy().ravel(), minlength=16)

    energy = x.square()
    norm = aggregate(energy)
    den = aggregate(energy * diag)
    num = aggregate(x * grad)
    active = norm > 0
    if not np.all(den[active] > 0):
        raise ValueError("Zero input energy after damping")
    w = np.divide(aggregate(x * e), norm, out=np.zeros(16), where=active)
    a = np.divide(num, den, out=np.zeros(16), where=active)
    # Independent two-sided loss difference. This uses the whole matrix, so
    # transpositions, missed directional rows and cross-symbol terms are visible.
    direction = np.sin(np.arange(16, dtype=np.float64) + 0.25)
    z = x * torch.from_numpy(direction[addresses]).reshape_as(x)

    def loss(r):
        return float(((r @ H) * r).sum())

    eps = 1 / 32
    check = (loss(e - eps * z) - loss(e + eps * z)) / (2 * eps)
    oracle = -2 * float(direction @ num)
    error = abs(oracle - check) / (1 + abs(oracle) + abs(check))
    if not np.isfinite(error) or error > 1e-7:
        raise ArithmeticError(("Directional derivative failed", oracle, check, error))
    return {
        "w": w.tolist(),
        "x": a.tolist(),
        "occupancy": aggregate(torch.ones_like(x)).astype(np.int64).tolist(),
        "active": active.tolist(),
        "derivative_error": error,
    }


def standardize(features, active):
    count = active.sum(axis=0, keepdims=True).clip(min=1)
    mean = (features * active).sum(axis=0, keepdims=True) / count
    center = (features - mean) * active
    std = np.sqrt((center**2).sum(axis=0, keepdims=True) / count)
    return np.tanh(center / np.maximum(std, 1e-8))


def score_maps(rows):
    output = {rule: {} for rule in "cwxp"}
    for z in ZONES:
        group = sorted(k for k, r in rows.items() if r["zone"] == z)
        active = np.array([rows[k]["active"] for k in group])
        output["c"].update({k: [0.0] * 16 for k in group})
        for rule in ("w", "x"):
            x = standardize(np.array([rows[k][rule] for k in group]), active)
            if not np.isfinite(x).all() or (abs(x) > 1).any():
                raise ValueError("Invalid codebook features")
            output[rule].update(dict(zip(group, x.tolist(), strict=True)))
        # Move the whole vector, not its coordinates. Every element of the
        # empirical distribution is retained, but no tensor keeps its vector.
        output["p"].update({k: output["x"][group[i - 1]] for i, k in enumerate(group)})
    return output


def identity(bank):
    return {
        "teacher": bank.hashes["w8"],
        "parent": bank.hashes[PARENT],
        "expanded": bank.hashes["yplain"],
        "stats": digest(bank.root / "moments_1220/summary.json"),
        "source": digest(Path(__file__)),
        "protocol": digest(PROJECT / "docs/m04-levels-plan.md"),
    }


def verified(bank):
    doc = read(ROOT / "features.json")
    if doc["identity"] != identity(bank) or doc["features"] != score_maps(doc["rows"]):
        raise ValueError("Inconsistent conditional code values")
    return doc


def on_cpu(arrays, k):
    x = torch.from_numpy(arrays[k])
    e = torch.from_numpy(arrays[k + "_e"]).int()
    return torch.ldexp(x.float(), -e.view(-1, *([1] * (x.ndim - 1))))


@torch.no_grad()
def compute(bank):
    stats = Moments(bank)
    reference = bank.data("w8")
    start = bank.data("yplain")
    rows = {}
    for k, z in bank.matrices.items():
        if z not in ZONES:
            continue
        shape = bank.entries[k]["shape"]
        name = bank.entries[k]["name"]
        d = stats.meta["weights"][name]["span"]
        with patch("adaptive.m04_fit.unpack", on_cpu):
            raw, mu = mixture(stats.gather(k), "flat")
        has_bias = name.endswith(".weight") and name[:-6] + "bias" in bank.names
        H = centered(raw, mu, d, has_bias).double()
        old = start[k]
        ids = entry_ids(old, math.prod(shape))
        pred = matrix(old, old["alphabet"][ids])
        target = matrix(reference[k], reference[k]["grid"]).reshape_as(pred)
        data = signals(pred, target - pred, H, ids)
        rows[k] = {"zone": z, "name": name, "group_width": ids.shape[1], **data}
        if sum(data["occupancy"]) != math.prod(shape):
            raise ValueError("Missing weight coefficient")
    if len(rows) != 53:
        raise ValueError("Incomplete upstream model")
    print(len(rows), max(v["derivative_error"] for v in rows.values()))
    return {"identity": identity(bank), "rows": rows, "features": score_maps(rows)}


if __name__ == "__main__":
    bank = RoutingBank()
    if (ROOT / "features.json").exists():
        verified(bank)
    else:
        receipt(ROOT / "features.json", compute(bank))
