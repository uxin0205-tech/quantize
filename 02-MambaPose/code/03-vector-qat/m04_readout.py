"""Calibrate the existing M04 reader with the integer teacher and fixed student features."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from infer import network
from m04_integer import RD, U, interp
from region_layout import source
from weight_grid import encode_adaptive

from .dev import BASE
from .feedback import refine
from .grids import decode
from .m04_data import TAG, fit_crops, prepare, receipt
from .m04_trace import Capture
from .storage import Bank

QUERY = "model.project_query"
LOCAL = "model.student.delta"
CELL = "model.project_cell"
LAYERS = (QUERY, LOCAL, CELL)
CONFIG = {
    # components, weights, strength, ridge
    "a": ("qv", "flat", 0.5, 0.10),
    "b": ("qv", "flat", 1.0, 0.10),
    "q": ("q", "flat", 0.5, 0.10),
    "v": ("v", "flat", 0.5, 0.10),
    "m": ("qv", "margin", 0.5, 0.10),
    "h": ("qv", "margin", 1.0, 0.10),
    "w": ("qv", "margin", 0.25, 0.10),
    "r": ("qv", "margin", 0.5, 0.50),
    "s": ("qv", "margin", 0.5, 0.02),
}


def load(bank, key):
    if key == BASE:
        return network(source(TAG))[1]
    with TemporaryDirectory(dir=bank.root) as tmp:
        folder = Path(tmp) / "model"
        bank.export(key, folder)
        return network(folder)[1]


def sample(bank, net, batches, student):
    result = defaultdict(list)
    with Capture(
        net, bank, outputs=True, sensitivity=False, regions=["readout"]
    ) as tap:
        for rgb in batches:
            out = tap.run(rgb.cuda())
            x = {name: tap.rows[name + ".weight"][0] for name in LAYERS}
            raw = (
                tap.rows[RD + "selector.2.weight"][0].y[0, :, :, 0].reshape(-1, 17, 48)
            )
            mass = raw.clamp_min(0) + interp(raw, net.lut["mass_softplus"], 4096) + 2
            if not torch.equal(mass.argmax(-1), out["selected"].long()):
                raise ValueError("Selection mismatch")
            result["mass"].append(mass)
            for field in ("xy", "selected", "score"):
                result[field].append(out[field])
            result["q"].append(x[QUERY].y[0] + x[LOCAL].y[0])
            result["v"].append(x[CELL].y[0])
            if student:
                for name, row in x.items():
                    result[name].append(row.x[0])
    if int(net.counts[:, 0].sum()):
        raise ValueError("SS2D clip")
    return {k: torch.cat(v) for k, v in result.items()}


def fields(bank):
    return {k: v for k, v in bank.data("w8").items() if bank.owners.get(k) == "readout"}


def original(bank, name):
    key = bank.names[name]
    part = bank.data("w8")[key]
    shape = bank.entries[key]["shape"]
    if "fixed" in part:
        return torch.from_numpy(part["fixed"]).cuda().float().view(shape) * 2.0 ** -int(
            part["shift"].item()
        )
    q, s, _ = decode(part, torch.empty(shape, device="cuda"))
    return (q * s).reshape(shape)


def integer(t, name, H=None):
    parts, _ = encode_adaptive(t, name, TAG, permit_tail=False)
    output = {k: v for k, v in parts.items() if k != "tail"}
    q, s, shift = decode(output, t)
    if H is not None:
        q, m, s, shift, _ = refine(t, q, s, shift, H[None], 8)
        output = {
            "grid": q.cpu().numpy(),
            "mult": m.cpu().numpy(),
            "shift": np.array([shift], np.int8),
        }
    return output, (q * s).view_as(t)


def weighting(reference, student, kind):
    scores = reference["score"].float() / 32768
    if kind == "flat":
        return {
            "q": torch.ones_like(scores),
            "v": torch.ones_like(reference["v"][..., 0], dtype=torch.float),
        }
    if kind != "margin":
        raise ValueError(kind)
    top, index = reference["mass"].float().topk(2, -1)
    # Ambiguous high-confidence joints, but never zero out other joints.
    uncertain = (top[..., 1] / top[..., 0]).square()
    changed = (reference["selected"] != student["selected"]).float()
    joints = 0.25 + scores * (1 + 3 * uncertain + changed)
    cells = (
        torch.nn.functional.one_hot(index, 48).sum(-2).float() * joints[..., None]
    ).sum(1)
    return {"q": joints, "v": 0.25 + cells}


def regression(x, e, weights, ridge):
    x = x.flatten(0, 1).double()
    e = e.flatten(0, 1).double()
    f = weights.reshape(-1, 1).double()
    f = f / f.sum()
    mx = x.T @ f
    me = e.T @ f
    x = x - mx.T
    e = e - me.T
    H = x.T @ (x * f)
    diag = H.diagonal()
    diag.add_(ridge * (0.5 * diag + 0.5 * diag.mean()).clamp_min(1e-12))
    D = x.T @ (e * f)
    direction = torch.linalg.solve(H, D)
    if not torch.isfinite(direction).all():
        raise ArithmeticError("Nonfinite teacher projection")
    return (
        H.float(),
        mx[:, 0].float(),
        me[:, 0].float(),
        direction.T.contiguous().float(),
    )


def apply(bank, matrices, fit, gain, output):
    H, mx, me, direction = fit
    actual = []
    sizes = [original(bank, k + ".weight").shape[1] for k in matrices]
    start = 0
    for name, size in zip(matrices, sizes, strict=True):
        span = slice(start, start + size)
        param = name + ".weight"
        current = original(bank, param)
        desired = current + direction[:, span] * gain
        output[bank.names[param]], rounded = integer(
            desired.contiguous(), param, H[span, span].contiguous()
        )
        actual.append(rounded - current)
        start += size
    if start != len(mx):
        raise ValueError("Regression dimensions")
    delta = torch.cat(actual, 1)
    param = matrices[0] + ".bias"
    bias = original(bank, param) + gain * me - delta @ mx
    output[bank.names[param]], _ = integer(bias, param)
    return {
        "continuous_norm": float((direction * gain).norm()),
        "actual_norm": float(delta.norm()),
        "rounding_gap": float((delta - gain * direction).norm()),
    }


def build(bank, teacher, student, prefix, key, record, options):
    if key.split("_")[-1] != "w8":
        raise ValueError("Initialize with the same W8 readout")
    fitted = {}
    base = fields(bank)
    out = {}
    for label in options:
        recipe = CONFIG[label]
        tag = prefix + label
        parts = list(key.split("_"))
        parts[-1] = tag
        out[label] = "_".join(parts)
        if (bank.store / tag).exists():
            meta = bank.info(tag)["recipe"]
            if (
                meta["student"] != key
                or meta["input"] != record["input_sha256"]
                or meta["configuration"] != list(recipe)
            ):
                raise ValueError(("Changed calibration", tag))
            continue
        selection, kind, gain, ridge = recipe
        result = base.copy()
        weights = weighting(teacher, student, kind)
        notes = {}
        for mode in selection:
            layers = [QUERY, LOCAL] if mode == "q" else [CELL]
            index = mode, kind, ridge
            if index not in fitted:
                x = torch.cat([student[k] for k in layers], -1).float() / U
                delta = (teacher[mode] - student[mode]).float() / U
                fitted[index] = regression(x, delta, weights[mode], ridge)
            notes[mode] = apply(bank, layers, fitted[index], gain, result)
        meta = {
            "student": key,
            "parent": "w8",
            "input": record["input_sha256"],
            "configuration": list(recipe),
            "seed": record["seed"],
            "crops": record["crops"],
            "teacher": bank.hashes["w8"],
        }
        bank.save(tag, 8, result, meta, notes, regions=["readout"])
    return out


@torch.no_grad()
def main(keys, job, options, n, seed):
    bank = Bank(TAG)
    if (
        (bank.root / "locked.json").exists()
        or not job.isalpha()
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Frozen or invalid experiment")
    if set(options) - set(CONFIG):
        raise ValueError(options)
    prepare()
    batches, record = fit_crops(n, seed, True)
    reference = sample(bank, load(bank, BASE), batches, False)
    reports = {}
    for i, key in enumerate(keys):
        student = sample(bank, load(bank, key), batches, True)
        cases = build(bank, reference, student, f"{job}{i}", key, record, options)
        gap = (reference["selected"] != student["selected"]).sum()
        reports[key] = {"cases": cases, "changed_cells_before": int(gap)}
        print(
            key,
            len(cases),
            "changed cells",
            int(gap),
            "of",
            reference["selected"].numel(),
            flush=True,
        )
        del student
    receipt(bank.root / f"reader_{job}.json", reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", required=True)
    p.add_argument("--options", default="abqvmhwrs")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1221)
    a = p.parse_args()
    main(a.keys, a.job, a.options, a.n, a.seed)
