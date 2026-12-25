"""Repair integer Transformer projections using residuals from the W8 deployment graph."""

import argparse
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch

from integer_ops import recode
from m04_integer import TP, U
from weight_grid import encode_adaptive

from .dev import BASE
from .feedback import refine
from .grids import decode, encode
from .m04_data import TAG, fit_crops, prepare, receipt
from .m04_readout import load
from .m04_trace import effective
from .restore import bias_of
from .storage import Bank

PATCH = TP + "patch_to_embedding"
LAYERS = TP + "transformer.layers."
MEM = LAYERS + "1.1.fn.fn.net.3"
OUT = LAYERS + "2.1.fn.fn.net.3"
SITES = (PATCH, MEM, OUT)

# set, target, repair strength, update bias
MODES = {
    "a": ("p", "local", 0.5, True),
    "b": ("p", "local", 1.0, True),
    "c": ("p", "local", 0.5, False),
    "d": ("mo", "local", 0.5, True),
    "e": ("mo", "post", 0.5, True),
    "f": ("o", "post", 0.5, True),
    "g": ("pmo", "post", 0.5, True),
    "h": ("pmo", "local", 0.5, True),
    "i": ("pmo", "post", 1.0, True),
    "j": ("m", "post", 0.5, True),
}


@contextmanager
def taps(net, save_x):
    """Hook exactly four calls. Capture the shared FFN output twice in order."""
    records = defaultdict(list)
    initial_norm = net.norm
    initial_affine = net.affine
    cached = None

    def norm(name, x):
        nonlocal cached
        if name.startswith(LAYERS) and name.endswith(".1.fn.norm"):
            cached = x
        return initial_norm(name, x)

    def affine(name, x):
        y = initial_affine(name, x)
        if name in SITES:
            raw = None
            if save_x:
                width = net.layers[name].g
                raw = effective(*recode(x, width), width)
            post = y + cached if name != PATCH else y
            records[name].append((raw, y, post))
        return y

    net.norm = norm
    net.affine = affine
    try:
        yield records
    finally:
        del net.norm, net.affine


def capture(net, crops, student):
    arrays = defaultdict(list)
    with taps(net, student) as records:
        for pixel in crops:
            records.clear()
            net(pixel.cuda())
            for name, count in zip(SITES, (1, 1, 2), strict=True):
                if len(records[name]) != count:
                    raise ValueError((name, "call count"))
                for j in range(0 if student else 1, 2 if name == PATCH else 3):
                    arrays[name, j].append(
                        torch.cat([row[j] for row in records[name]], 1)
                    )
    if int(net.counts[:, 0].sum()):
        raise ValueError("Saturated scan")
    return {k: torch.cat(v) for k, v in arrays.items()}


def moments(x, e, mask):
    # FP64 offline reduction keeps small cross-moments accurate after centering.
    X = x[mask].flatten(0, 1).double() / U
    E = e[mask].flatten(0, 1).double() / U
    mx = X.mean(0)
    me = E.mean(0)
    X -= mx
    E -= me
    return tuple(v.float() for v in (X.T @ X / len(X), E.T @ X / len(X), mx, me))


def quant_bias(b, name):
    bits, _ = encode_adaptive(b, name, TAG, permit_tail=False)
    del bits["tail"]
    grid, s, _ = decode(bits, b)
    return bits, (grid * s).reshape(-1)


def repair(bank, fields, name, bits, train, check, gain, bias_update):
    H, C, mx, me = train
    Hv, Cv, xv, ev = check
    key = bank.names[name + ".weight"]
    initial = fields[key]
    table = initial.get("alphabet")
    params = torch.empty(bank.entries[key]["shape"], device="cuda")
    q0, s0, shift = decode(initial, params)
    w = (q0 * s0).view_as(params)
    bias_key, b = bias_of(bank, fields, name + ".bias")
    if not bias_update:
        H = H + torch.outer(mx, mx)
        C = C + torch.outer(me, mx)
    H = H.clone()
    level = H.diagonal().mean().clamp_min(1e-12)
    H.diagonal().add_(0.1 * level)
    q, m, s, _, detail = refine(
        w, q0, s0, shift, H[None], bits, table, sweeps=3, extra=gain * C[None]
    )
    delta = (q * s).view_as(w) - w
    proposed = gain * me - delta @ mx if bias_update else torch.zeros_like(me)

    def score(mat, change):
        d = mat @ xv + change
        return (mat * (2 * Cv - mat @ Hv)).sum(-1) + d * (2 * ev - d)

    ok = score(delta, proposed) > 0
    keep = ok.repeat_interleave(len(q) // len(ok))
    q = torch.where(keep[:, None], q, q0)
    m = torch.where(keep, m, torch.from_numpy(initial["mult"]).cuda())
    s = torch.where(keep[:, None], s, s0)
    gap = (q * s).view_as(w) - w
    if bits == 8:
        if table is not None:
            raise ValueError("Unexpected W8 codebook")
        matrix = {
            "grid": q.cpu().numpy(),
            "mult": m.cpu().numpy(),
            "shift": np.array([shift], np.int8),
        }
    else:
        matrix = encode(q, m, shift, w, bits, table)
    if bias_update:
        bias, actual = quant_bias(b + torch.where(ok, proposed, 0.0), name + ".bias")
    else:
        bias, actual = fields[bias_key], b
    result = score(gap, actual - b)
    if result.sum() <= 0 or not torch.isfinite(result).all():
        return {}, {"accepted": False}
    details = {
        "accepted": True,
        "kept": int(ok.sum()),
        "rows": len(ok),
        "improved_after_bias_encoding": int((result > 0).sum()),
        "decrease": float(result.sum()),
        "detail": detail,
    }
    return {key: matrix, bias_key: bias}, details


def build(bank, teacher, student, key, job, record, options):
    n = record["crops"]
    groups = record["image_ids"]
    seen = set(groups[: n * 3 // 4])
    train = torch.tensor([g in seen for g in groups], device="cuda")
    if int((~train).sum()) < n // 5:
        raise ValueError("Insufficient holdback")
    parent = key.split("_")[2]
    base = {
        k: v
        for k, v in bank.components(key).items()
        if bank.owners.get(k) == "transformer"
    }
    bits = bank.info(parent)["bits"]
    cached = {}
    stats = {}
    for site in SITES:
        x = student[site, 0]
        for mode, idx in (("local", 1), ("post", 2)):
            if site == PATCH and idx == 2:
                continue
            error = teacher[site, idx] - student[site, idx]
            stats[site, mode] = [moments(x, error, mask) for mask in (train, ~train)]
    results = {}
    for option in options:
        sites, mode, gain, update_bias = MODES[option]
        tag = job + option
        cfg = key.split("_")
        cfg[2] = tag
        results[option] = "_".join(cfg)
        recipe = {
            "student": key,
            "parent": parent,
            "source": record["input_sha256"],
            "teacher": bank.hashes["w8"],
            "settings": list(MODES[option]),
            "fit": int(train.sum()),
            "check": int((~train).sum()),
        }
        if (bank.store / tag).exists():
            if bank.info(tag)["recipe"] != recipe:
                raise ValueError("Changed repair")
            continue
        new = base.copy()
        diagnostics = {}
        for k, site in zip("pmo", SITES, strict=True):
            if k not in sites:
                continue
            view = "local" if site == PATCH else mode
            label = site, view, gain, update_bias
            if label not in cached:
                cached[label] = repair(
                    bank, base, site, bits, *stats[site, view], gain, update_bias
                )
            changes, diag = cached[label]
            new.update(changes)
            diagnostics[site] = diag
        bank.save(tag, bits, new, recipe, diagnostics, regions=["transformer"])
    return results


@torch.no_grad()
def main(keys, job, options, n, seed):
    prepare()
    bank = Bank(TAG)
    if (
        (bank.root / "locked.json").exists()
        or not job.isalpha()
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Frozen or invalid experiment")
    crops, record = fit_crops(n, seed, True)
    source = capture(load(bank, BASE), crops, False)
    all_results = {}
    for i, k in enumerate(keys):
        student = capture(load(bank, k), crops, True)
        results = build(bank, source, student, k, job + str(i), record, options)
        all_results[k] = {"cases": results}
        print(k, len(results), torch.cuda.max_memory_allocated(), flush=True)
        del student
    receipt(bank.root / f"bridge_{job}.json", all_results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", required=True)
    p.add_argument("--options", default="abcdefghij")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1221)
    args = p.parse_args()
    main(args.keys, args.job, args.options, args.n, args.seed)
