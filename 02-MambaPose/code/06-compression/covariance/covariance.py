"""Offline integer storage of calibration correlations for M04. No change at deployment."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from region_layout import ROOT as PROJECT
from region_layout import read, write

from .data import digest, study
from .levels_features import on_cpu
from .m04_data import TAG
from .m04_fit import Moments, mixture
from .m04_screen import value
from .storage import Bank

MAIN = study(TAG)
ROOT = MAIN / "covariance"
ZONES = ("backbone", "ss2d", "transformer")
MODES = ("v", "c", "e", "p")
DEPTHS = (8, 32)
METHODS = ("covdia", "covall", *(f"cov{x}{r:02}" for r in DEPTHS for x in MODES))
CONTROLS = {"w8": "w8_w8_w8_w8", "n3": "n3_n3_n3_w8", "t3": "t3_t3_t3_w8"}
FACTOR = 32767


def labels():
    return {m: "_".join([m] * 3 + ["w8"]) for m in METHODS}


def identity():
    return {
        "source": digest(Path(__file__)),
        "plan": digest(PROJECT / "docs/m04-covariance-plan.md"),
        "cache": digest(MAIN / "moments_1220/summary.json"),
        "lock": digest(MAIN / "locked.json"),
    }


def scale(x):
    top = np.max(np.abs(x), axis=1, keepdims=True)
    exp = np.floor(np.log2(FACTOR / np.where(top > 0, top, 1))).astype(np.int16)
    v = np.rint(np.ldexp(x, exp))
    if not np.isfinite(v).all() or np.abs(v).max() > FACTOR:
        raise ValueError("Invalid integer exponent")
    return v.astype(np.int16), exp


def decode(arrays):
    if set(arrays) != {"mean", "rms", "exponents", "directions"} or any(
        v.dtype != np.int16 for v in arrays.values()
    ):
        raise ValueError("Invalid statistic fields")
    exp = arrays["exponents"]
    mu = np.ldexp(arrays["mean"].astype(np.float64), -exp[:, :1])
    std = np.ldexp(arrays["rms"].astype(np.float64), -exp[:, 1:])
    g, n = std.shape
    values = arrays["directions"].astype(np.float64) / FACTOR
    if values.ndim == 2:
        C = np.zeros((g, n, n))
        row, col = np.tril_indices(n, -1)
        C[:, row, col] = C[:, col, row] = values
    elif values.ndim == 3 and values.shape[:2] == (g, n):
        norm = np.sqrt((values**2).sum(-1, keepdims=True))
        values /= np.maximum(norm, 1)
        C = values @ values.transpose(0, 2, 1)
    else:
        raise ValueError("Group dimensions")
    C[:, np.arange(n), np.arange(n)] = 1
    C *= std[:, None, :]
    C *= std[:, :, None]
    return C, mu


def columns(cov, delta, mode, rank):
    """Compute the same greedy columns as dense residual updates, with rank-one updates to E R."""
    if mode not in MODES:
        raise ValueError(mode)
    g, c, _ = cov.shape
    if mode == "p":
        delta = np.roll(delta, c // 2, axis=2)
    if mode == "c":
        drive = cov.copy()
    elif mode == "v":
        drive = None
    else:
        drive = delta @ cov
    diag = np.diagonal(cov, axis1=1, axis2=2).copy()
    threshold = np.maximum(0, diag.max(axis=1, keepdims=True) * 2**-18)
    values = np.zeros((g, c, rank))
    pivots = np.full((g, rank), -1, dtype=np.int32)
    ids = np.arange(g)
    for i in range(rank):
        ok = diag > threshold
        if not ok.any():
            break
        if drive is None:
            score = diag
        else:
            score = np.einsum("gij,gij->gj", drive, drive) / np.where(ok, diag, 1)
        col = np.where(ok, score, -1).argmax(1)
        active = ok.any(1)
        pivots[active, i] = col[active]
        root = np.sqrt(np.where(active, diag[ids, col], 1))
        v = cov[ids, :, col].copy()
        if i:
            v -= np.einsum("gci,gi->gc", values[:, :, :i], values[ids, col, :i])
        v /= root[:, None]
        v[~active] = 0
        values[:, :, i] = v
        if drive is not None:
            # The chosen column before updating the residual gives E l.
            gain = drive[ids, :, col] / root[:, None]
            drive -= gain[:, :, None] * v[:, None, :]
        diag -= v * v
        diag[ids, col] = 0
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite direction")
    return values, pivots


def common(cov, mu):
    sigma = np.sqrt(np.maximum(0, np.diagonal(cov, axis1=1, axis2=2)))
    mean, e = scale(mu)
    rms, f = scale(sigma)
    return {"mean": mean, "rms": rms, "exponents": np.hstack((e, f))}, sigma


def encoded(values):
    if not np.isfinite(values).all():
        raise ValueError("Invalid correlation")
    return np.rint(np.clip(values, -1, 1) * FACTOR).astype(np.int16)


def variants(cov, mu, err):
    g, n, _ = cov.shape
    shared, s = common(cov, mu)
    inv = np.divide(1, s, out=np.zeros_like(s), where=s > 0)
    r, c = np.tril_indices(n, -1)
    packed = {**shared, "directions": encoded(cov[:, r, c] * inv[:, r] * inv[:, c])}
    yield "covall", packed
    yield "covdia", {**shared, "directions": np.zeros((g, n, 0), np.int16)}
    for mode in MODES:
        limits = [i for i in DEPTHS if i * n < len(r)]
        if limits:
            factors, _ = columns(cov, err, mode, max(limits))
        for i in DEPTHS:
            method = f"cov{mode}{i:02}"
            if i not in limits:
                yield method, packed
            else:
                yield (
                    method,
                    {
                        **shared,
                        "directions": encoded(factors[:, :, :i] * inv[:, :, None]),
                    },
                )


def selftest():
    rng = np.random.default_rng(452)
    count = 0
    largest = 0.0
    for g, c, samples in ((3, 27, 10), (1, 73, 91), (2, 18, 800), (1, 3, 12)):
        x = rng.normal(size=(g, c, samples))
        x[0, 0, :] = 0
        h = x @ x.transpose(0, 2, 1) / samples
        errors = rng.normal(size=(g, 7, c))
        for mode in MODES:
            factor, j = columns(h, errors, mode, 8)
            for i in range(g):
                residual = h[i].copy()
                e = errors[i]
                if mode == "p":
                    e = np.roll(e, c // 2, axis=1)
                for step, pivot in enumerate(j[i]):
                    diag = np.diag(residual)
                    if pivot == -1:
                        if diag.max() > np.diag(h[i]).max() * 2**-18 + 1e-10:
                            raise ValueError("Early termination")
                        break
                    lower = np.diag(h[i]).max() * 2**-18

                    def direct(k, mode=mode, residual=residual, e=e, threshold=lower):
                        if residual[k, k] <= threshold:
                            return -1.0
                        v = residual[:, k] / np.sqrt(residual[k, k])
                        if mode == "v":
                            return residual[k, k]
                        return float(np.linalg.norm(v if mode == "c" else e @ v) ** 2)

                    available = [direct(k) for k in range(c)]
                    if available[pivot] < max(available) - 1e-9:
                        raise ValueError("Suboptimal greedy step")
                    vec = factor[i, :, step]
                    test = residual[:, pivot] / np.sqrt(diag[pivot])
                    largest = max(largest, float(np.max(np.abs(test - vec))))
                    residual -= np.outer(vec, vec)
                    count += 1
        for m, block in variants(h, x.mean(-1), errors):
            a, u = decode(block)
            if (
                np.abs(u - x.mean(-1)).max() > 1e-4
                or np.max(np.abs(np.diagonal(a - h, axis1=-1, axis2=-2))) > 3e-4
            ):
                raise ArithmeticError(m)
            if m == "covdia" and np.count_nonzero(a[:, *np.tril_indices(c, -1)]):
                raise ArithmeticError("Unexpected off diagonal")
            if m == "covall" and np.abs(a - h).max() > 4e-4:
                raise ArithmeticError("Unexpected full-matrix error")
    if largest > 1e-8:
        raise ArithmeticError("Recurrence mismatch")
    return {"checked": count, "max_difference": largest}


def metadata():
    doc = read(ROOT / "data.json")
    if doc["identity"] != identity() or set(doc["files"]) != set(METHODS):
        raise ValueError("Changed moment study")
    for m, ref in doc["files"].items():
        path = ROOT / (m + ".npz")
        if digest(path) != ref["sha256"] or path.stat().st_size != ref["bytes"]:
            raise ValueError("Corrupt calibration file")
    return doc


def read_block(a, k):
    return {s: a[k + "_" + s] for s in ("mean", "rms", "exponents", "directions")}


def capture():
    torch.set_num_threads(2)
    checks = selftest()
    bank = Bank(TAG)
    moments = Moments(bank)
    ref = bank.data("w8")
    low = bank.data("w3")
    buffers = {m: {} for m in METHODS}
    data = {}
    for k, z in bank.matrices.items():
        if z not in ZONES:
            continue
        with patch("adaptive.m04_fit.unpack", on_cpu):
            a, b = mixture(moments.gather(k), "flat")
        raw = a.double().numpy()
        mu = b.double().numpy()
        g, n, _ = raw.shape
        name = bank.entries[k]["name"]
        bias = name.endswith(".weight") and name[:-6] + "bias" in bank.names
        cov = (raw + raw.transpose(0, 2, 1)) * 0.5
        if bias:
            cov -= mu[:, :, None] * mu[:, None, :]
        err = (value(bank, low, k) - value(bank, ref, k)).reshape(g, -1, n)
        stats = {
            "region": z,
            "name": name,
            "shape": [g, n],
            "bias": bias,
            "methods": {},
        }
        norm = float(np.einsum("gij,gij->", cov, cov))
        for m, block in variants(cov, mu, err):
            buf = {k + "_" + suffix: v for suffix, v in block.items()}
            buffers[m].update(buf)
            rebuilt, _ = decode(block)
            dist = rebuilt - cov
            stats["methods"][m] = {
                "elements": sum(x.size for x in buf.values()),
                "triangular": block["directions"].ndim == 2,
                "relative": float(np.einsum("gij,gij->", dist, dist)) / norm,
            }
        data[k] = stats
        print(k, name, g, n, flush=True)
    if len(data) != 53:
        raise ValueError("Missing weights")
    ROOT.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        files = {}
        for m, buf in buffers.items():
            path = stage / (m + ".npz")
            np.savez(path, **buf)
            with np.load(path, allow_pickle=False) as f:
                if set(f.files) != set(buf) or any(
                    not np.array_equal(f[k], v) or f[k].dtype != np.int16
                    for k, v in buf.items()
                ):
                    raise ValueError("Mismatched calibration archive")
            files[m] = {"bytes": path.stat().st_size, "sha256": digest(path)}
        for r in DEPTHS:
            if len({files[f"cov{m}{r:02}"]["bytes"] for m in MODES}) != 1:
                raise ValueError("Unequal matched candidates")
        write(
            stage / "data.json",
            {
                "identity": identity(),
                "checks": checks,
                "matrices": data,
                "files": files,
            },
        )
        if ROOT.exists():
            raise FileExistsError(ROOT)
        stage.rename(ROOT)
    print(checks, {m: v["bytes"] for m, v in files.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "capture", "verify"))
    a = parser.parse_args()
    if a.action == "capture":
        capture()
    elif a.action == "verify":
        print(metadata()["files"])
    else:
        print(selftest())
