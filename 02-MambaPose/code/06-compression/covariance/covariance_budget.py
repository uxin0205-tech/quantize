"""Allocate a fixed calibration-file budget among three M04 matrix regions."""

import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from region_layout import ROOT as PROJECT
from region_layout import read, write

from . import covariance as cov
from .covariance import ROOT, TAG, ZONES, Bank, Moments, metadata, read_block
from .data import digest
from .levels_features import on_cpu
from .m04_fit import mixture
from .m04_screen import value

GRID = (0, 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64)
TARGET = ROOT / "budget"


def sources():
    return {
        "source": digest(Path(__file__)),
        "plan": digest(PROJECT / "docs/m04-covariance-budget-plan.md"),
        "base": digest(ROOT / "data.json"),
    }


def dense_c(bank, stat, k, bias):
    with patch("adaptive.m04_fit.unpack", on_cpu):
        raw, mu = mixture(stat.gather(k), "flat")
    a = raw.double().numpy()
    b = mu.double().numpy()
    c = (a + a.transpose(0, 2, 1)) * 0.5
    if bias:
        c -= b[:, :, None] * b[:, None, :]
    g, _, n = c.shape
    err = (value(bank, bank.data("w3"), k) - value(bank, bank.data("w8"), k)).reshape(
        g, -1, n
    )
    return c, err


def projected(c, err):
    g, n, _ = c.shape
    std = np.sqrt(np.maximum(0, np.diagonal(c, axis1=1, axis2=2)))
    inv = np.divide(1.0, std, where=std > 0, out=np.zeros_like(std))
    rank = max(i for i in GRID if i * n < n * (n - 1) // 2)
    mat, _ = cov.columns(c, err, "c", rank)
    return cov.encoded(mat * inv[:, :, None]).reshape(g, n, rank)


def limited(full, mat, r):
    n = mat.shape[1]
    return (
        full
        if r * n >= n * (n - 1) // 2
        else {**full, "directions": mat[:, :, :r].copy()}
    )


def norm(x, y):
    return float(np.einsum("gij,gij->", x, y))


def test_grid(doc):
    stats = Moments(Bank(TAG))
    bank = Bank(TAG)
    totals = {}
    choices = {}
    for k, ref in doc["matrices"].items():
        c, e = dense_c(bank, stats, k, ref["bias"])
        with np.load(ROOT / "covall.npz", allow_pickle=False) as f:
            full = read_block(f, k)
        mat = projected(c, e)
        gram = e.transpose(0, 2, 1) @ e
        nom, den = norm(c, c), norm(c, gram)
        if min(nom, den) <= 0:
            raise ValueError("Unidentifiable calibration matrix")
        options = {}
        for r in GRID:
            block = limited(full, mat, r)
            if r in cov.DEPTHS:
                label = f"covc{r:02}"
                with np.load(ROOT / (label + ".npz"), allow_pickle=False) as z:
                    if any(
                        not np.array_equal(v, z[k + "_" + s]) for s, v in block.items()
                    ):
                        raise ValueError(("Different greedy prefix", k, r))
            diff = cov.decode(block)[0] - c
            options[r] = {
                "bytes": sum(v.nbytes for v in block.values()),
                "h": norm(diff, diff) / nom,
                "w": abs(norm(diff, gram)) / den,
            }
        choices[k] = (full, mat)
        totals[k] = options
        print(k, ref["region"], flush=True)
    return totals, choices


def allocate(doc, totals):
    costs = {}
    for z in ZONES:
        subset = [k for k, ref in doc["matrices"].items() if ref["region"] == z]
        costs[z] = {}
        for r in GRID:
            row = [totals[k][r] for k in subset]
            costs[z][str(r)] = {
                "bytes": sum(x["bytes"] for x in row),
                **{m: math.fsum(x[m] for x in row) for m in ("h", "w")},
            }
    overhead = doc["files"]["covdia"]["bytes"] - sum(
        t[0]["bytes"] for t in totals.values()
    )
    ranks = list(product(GRID, repeat=3))
    table = {}
    for idx in ranks:
        row = [costs[z][str(r)] for z, r in zip(ZONES, idx, strict=True)]
        table[idx] = (
            overhead + sum(x["bytes"] for x in row),
            math.fsum(x["h"] for x in row),
            math.fsum(x["w"] for x in row),
        )
    winners = {}
    taken = {(i, i, i): f"covc{i:02}" for i in cov.DEPTHS}
    for r in cov.DEPTHS:
        budget = doc["files"][f"covc{r:02}"]["bytes"]
        if table[r, r, r][0] != budget:
            raise ValueError("Inconsistent file budget")
        feasible = {k: v for k, v in table.items() if v[0] <= budget}
        for j, target in enumerate(("h", "w"), 1):
            error, size, pick = min((v[j], v[0], k) for k, v in feasible.items())
            key = f"cov{target}{r:02}"
            chosen = taken.setdefault(pick, key)
            winners[key] = {
                "model": chosen,
                "objective": target,
                "feasible": len(feasible),
                "ranks": list(pick),
                "limit": budget,
                "bytes": size,
                "score": error,
                "equal_score": table[r, r, r][j],
            }
    return costs, winners, overhead


def generate():
    torch.set_num_threads(2)
    doc = metadata()
    totals, choices = test_grid(doc)
    costs, winners, overhead = allocate(doc, totals)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        files = {}
        hashes = {row["sha256"] for row in doc["files"].values()}
        for key, q in winners.items():
            if q["model"] != key:
                continue
            buf = {}
            for k, ref in doc["matrices"].items():
                i = ZONES.index(ref["region"])
                block = limited(*choices[k], q["ranks"][i])
                buf.update({k + "_" + f: v for f, v in block.items()})
            file = stage / (key + ".npz")
            np.savez(file, **buf)
            sha = digest(file)
            if sha in hashes or file.stat().st_size != q["bytes"]:
                raise ValueError(("Duplicate or wrong size", key))
            hashes.add(sha)
            files[key] = {"sha256": sha, "bytes": q["bytes"]}
        write(
            stage / "plan.json",
            {
                "identity": sources(),
                "grid": list(GRID),
                "combos": len(GRID) ** 3,
                "overhead": overhead,
                "regional": costs,
                "picks": winners,
                "files": files,
            },
        )
        if TARGET.exists():
            raise FileExistsError(TARGET)
        stage.rename(TARGET)
    print(winners)


def plan():
    result = read(TARGET / "plan.json")
    if result["identity"] != sources():
        raise ValueError("Different allocation sources")
    for label, ref in result["files"].items():
        if digest(TARGET / (label + ".npz")) != ref["sha256"]:
            raise ValueError("Changed auxiliary file")
    return result


if __name__ == "__main__":
    generate()
