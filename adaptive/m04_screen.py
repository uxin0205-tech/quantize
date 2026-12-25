"""Rank existing four-region M04 candidates using calibration moments and integer weights."""

import math
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from bitstorage import decode_groups
from integer_ops import fixed
from region_layout import REGIONS
from region_layout import ROOT as PROJECT

from .data import digest, study
from .dev import BASE
from .levels_features import on_cpu
from .m04_data import TAG, receipt
from .m04_fit import Moments, mixture
from .selection import validated
from .storage import Bank

ROOT = study(TAG)
REGION = tuple(REGIONS[TAG])
METRICS = ("W", "Dg", "X", "B", "F", "R")
METHODS = {"flat": "B", "focus": "F", "roll": "R"}


def identity():
    return {
        "source": digest(Path(__file__)),
        "plan": digest(PROJECT / "docs/m04-screen-plan.md"),
        "moments": digest(ROOT / "moments_1220/summary.json"),
        "lock": digest(ROOT / "locked.json"),
    }


def value(bank, raw, key):
    shape = tuple(bank.entries[key]["shape"])
    fields = decode_groups(raw[key], math.prod(shape))
    code, shift = fixed(fields, shape)
    return np.ldexp(code.astype(np.float64), -shift)


def energy(w, b, stats):
    """Sum over output rows within a matrix before normalization."""
    data = {"W": float(np.sum(w * w))}
    for name, (h, mu) in stats.items():
        plain = float(np.sum((w @ h) * w))
        if name == "B":
            data["Dg"] = float(
                np.sum(w * w * np.diagonal(h, axis1=-1, axis2=-2)[:, None, :])
            )
            data["X"] = plain
        data[name] = plain + float((2 * (w @ mu[..., None])[..., 0] * b + b * b).sum())
    if any(x < 0 or not math.isfinite(x) for x in data.values()):
        raise ValueError(("Indefinite local statistic", data))
    return data


def check_energy():
    """Independent matrix products on samples with offsets and multiple directions."""
    rng = np.random.default_rng(1220)
    given = []
    for ng, n, c in [(1, 1, 1), (4, 12, 37), (48, 1, 9), (1, 64, 256)]:
        w = rng.normal(size=(ng, n, c))
        b = rng.normal(size=(ng, n))
        table = {}
        target = {"W": float(np.linalg.norm(w) ** 2)}
        for label in METHODS.values():
            x = rng.normal(size=(ng, 117, c)) + rng.normal(size=(ng, 1, c))
            prob = rng.random(size=(ng, 117))
            prob /= prob.sum(1, keepdims=True)
            h = x.transpose(0, 2, 1) @ (x * prob[..., None])
            table[label] = (h, (x * prob[..., None]).sum(1))
            proj = x @ w.transpose(0, 2, 1)
            target[label] = float(np.sum(prob[..., None] * (proj + b[:, None, :]) ** 2))
            if label == "B":
                target["X"] = float(np.sum(prob[..., None] * proj**2))
                target["Dg"] = float(np.einsum("gs,gsc,goc->", prob, x * x, w * w))
        actual = energy(w, b, table)
        given.extend(abs(actual[m] - v) / v for m, v in target.items())
    if max(given) > 2e-12:
        raise ArithmeticError("Direct and moment-based estimates differ")
    return {"comparisons": len(given), "max_relative_error": max(given)}


def inputs(bank):
    dev = validated(bank)
    confirm = validated(bank, "confirmation")
    if not set(confirm) <= set(dev) or BASE not in confirm:
        raise ValueError("Missing development observations")
    for k, v in confirm.items():
        if any(
            v[key] != dev[k][key] for key in ("payload_sha256", "model_bytes", "policy")
        ):
            raise ValueError(("Different confirmation payload", k))
    return dev, confirm


def members(dev):
    return {z: sorted({row["policy"][z] for row in dev.values()}) for z in REGION}


def assess(bank, ref, moments, matrix, methods):
    z = bank.matrices[matrix]
    spec = bank.entries[matrix]
    name = spec["name"]
    with patch("adaptive.m04_fit.unpack", on_cpu):
        fields = moments.gather(matrix)
    stats = {
        label: tuple(t.double().numpy() for t in mixture(fields, mode))
        for mode, label in METHODS.items()
    }
    g, _, c = stats["B"][0].shape
    w = value(bank, ref, matrix).reshape(g, -1, c)
    key = bank.names.get(name[:-6] + "bias") if name.endswith(".weight") else None
    b = np.zeros(w.shape[:2])
    if key:
        if bank.owners.get(key) != z:
            raise ValueError(("Bias in different region", matrix, key))
        b = value(bank, ref, key).reshape(b.shape)
    base = energy(w, b, stats)
    if min(base.values()) <= 0 or w.size != moments.meta["weights"][name]["count"]:
        raise ValueError(("Unexpected reference energy or shape", name, base))
    scores = {}
    for m in methods:
        candidate = bank.data(m)
        if z not in bank.info(m)["regions"] or matrix not in candidate:
            raise ValueError(("Inconsistent zone", m, matrix))
        weight = value(bank, candidate, matrix).reshape(w.shape)
        bias = value(bank, candidate, key).reshape(b.shape) if key in candidate else b
        try:
            loss = energy(weight - w, bias - b, stats)
        except ValueError as e:
            raise ValueError((m, name)) from e
        scores[m] = {v: loss[v] / base[v] for v in METRICS}
    if any(scores["w8"].values()):
        raise ValueError("Nonzero reconstruction error for W8")
    return {
        "name": name,
        "region": z,
        "shape": list(w.shape),
        "bias": key,
        "energy": base,
        "relative": scores,
    }


def regional(data):
    by = defaultdict(list)
    for item in data.values():
        by[item["region"]].append(item["relative"])
    rows = {}
    for z in REGION:
        entries = by[z]
        labels = entries[0].keys()
        if any(q.keys() != labels for q in entries):
            raise ValueError("Mismatched regional inventories")
        rows[z] = {
            m: {k: math.fsum(r[m][k] for r in entries) / len(data) for k in METRICS}
            for m in labels
        }
    return rows


def compute():
    torch.set_num_threads(3)
    check = check_energy()
    bank = Bank(TAG)
    dev, _ = inputs(bank)
    choices = members(dev)
    moments = Moments(bank)
    ref = bank.data("w8")
    all_scores = {}
    for j, (k, z) in enumerate(bank.matrices.items(), 1):
        all_scores[k] = assess(bank, ref, moments, k, choices[z])
        if j % 5 == 0:
            print("Calibrated", j, len(bank.matrices), flush=True)
    if (
        len(all_scores) != 63
        or sum(math.prod(r["shape"]) for r in all_scores.values()) != 13077468
    ):
        raise ValueError("Incomplete candidate model")
    regional(all_scores)
    hashes = {m: bank.hashes[m] for ms in choices.values() for m in ms}
    out = {
        "identity": identity(),
        "check": check,
        "methods": choices,
        "hashes": hashes,
        "matrices": all_scores,
    }
    receipt(ROOT / "screen.json", out)
    print(
        "Stored", len(all_scores), "matrices", len(hashes), "methods", check, flush=True
    )


if __name__ == "__main__":
    compute()
