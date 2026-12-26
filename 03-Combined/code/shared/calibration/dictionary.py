"""Fit a shared integer codebook to correlated activations under fixed storage costs."""

import argparse

import numpy as np
import torch

from archive import setup_env
from pack_model import fold_norms, release

from .data import SEED, study
from .feedback import refine
from .fit import Moments, correct_bias, mix
from .grids import decode, encode, original_shape, transform
from .storage import Bank


def lookup(q, values):
    numbers = torch.as_tensor(values, device=q.device, dtype=q.dtype)
    return torch.searchsorted(numbers, q.contiguous())


def quadratic(w, q, s, table, H):
    """Normal equations for the dictionary, with the scale of each group fixed."""
    g, r, d = q.shape
    count = len(table)
    ids = lookup(q, table)
    basis = torch.eye(count, device=q.device)
    gram = torch.zeros(count, count, dtype=torch.float64, device=q.device)
    cross = gram[0].clone()
    signal = gram[0, 0].clone()
    ymax = max(1, 8_000_000 // (g * d * count))
    for j in range(0, r, ymax):
        idx = ids[:, j : j + ymax]
        raw = w[:, j : j + ymax]
        design = basis[idx] * s[:, j : j + ymax, :, None]
        rhs = raw @ H
        signal += (raw * rhs).sum()
        m = design.transpose(2, 3).reshape(g, -1, d)
        y = (m @ H).view(g, -1, count, d).transpose(2, 3).reshape(-1, count)
        flat = design.reshape(-1, count)
        gram += flat.T @ y
        cross += flat.T @ rhs.reshape(-1)
    # Prevent the units of one output from dominating the whole codebook.
    importance = w.numel() / signal.clamp_min(1e-24)
    return gram * importance, cross * importance, signal * importance


def solve(G, b, start):
    a = start.astype(np.float64)
    zero = int(np.flatnonzero(a == 0)[0])
    G = (G + G.T) * 0.5
    for _ in range(48):
        changed = False
        for i in range(len(a)):
            if i == zero or G[i, i] < 1e-20:
                continue
            change = (b[i] - G[i] @ a) / G[i, i]
            new = np.clip(
                np.rint(a[i] + change),
                a[i - 1] + 1 if i else -127,
                a[i + 1] - 1 if i + 1 < len(a) else 127,
            )
            if new != a[i]:
                a[i] = new
                changed = True
        if not changed:
            break
    if (
        2 * b @ (a - start) < (a @ G @ a - start @ G @ start) - 1e-7
        or np.any(a[1:] <= a[:-1])
        or a[zero] != 0
    ):
        raise ArithmeticError("Invalid table update")
    return a.astype(np.int8)


def improve(w, q, s, old, new, shift, H, g, depth):
    k = H.shape[0] // g
    d = q.size(-1)
    if not np.array_equal(old, new):
        targets = torch.as_tensor(new, device=q.device)
        q = targets[lookup(q, old)]
    init = transform(q, g, k)
    step = transform(s, g, k)
    vec = transform(w.reshape(-1, d), g, k)
    qn, m, ss, _, _ = refine(
        vec,
        init.reshape(-1, d),
        step.reshape(-1, 1),
        shift,
        H,
        depth,
        new,
        sweeps=2,
        inner=10,
    )
    return (
        original_shape(qn.view_as(init), g, k),
        original_shape(ss.view_as(step), g, k),
        original_shape(m.view_as(step), g, k).flatten(),
    )


def fit_zone(bank, depth, zone, stats, named, rounds, methods):
    base = "n" + str(depth)
    items = {}
    for k, z in bank.matrices.items():
        if z != zone:
            continue
        name = bank.entries[k]["name"]
        w = named[name].detach().float().contiguous()
        center = name[:-6] + "bias" in named
        views, g = stats.gather(k)
        H, mu = mix(views, "mixed", center)
        q, s, shift = decode(bank.data(base)[k], w)
        items[k] = [name, w, center, H, mu, g, q, s, shift]
    initial = np.asarray(bank.info(base)["codebook"][zone], dtype=np.int8)
    values, logs = {}, {}
    for method in methods:
        moving = method == "a"
        table = initial
        track = []
        state = {k: (t[6], t[7], None) for k, t in items.items()}
        for _ in range(rounds):
            updated = table
            G, vec, energy = 0.0, 0.0, 0.0
            if moving:
                for k, (_, w, _, H, mu, g, *_) in items.items():
                    q, s, _ = state[k]
                    blocks = H.size(0) // g
                    h, b, e = quadratic(
                        transform(w.view_as(q), g, blocks),
                        transform(q, g, blocks),
                        transform(s, g, blocks),
                        table,
                        H,
                    )
                    G, vec, energy = G + h, vec + b, energy + e
                G, vec, energy = G.cpu().numpy(), vec.cpu().numpy(), float(energy)
                updated = solve(G, vec, table)
                track.append(
                    {
                        "start": table.tolist(),
                        "new": updated.tolist(),
                        "before": float(energy + table @ G @ table - 2 * vec @ table),
                        "after": float(
                            energy + updated @ G @ updated - 2 * vec @ updated
                        ),
                    }
                )
            for k, (_, w, _, H, _, g, _, _, shift) in items.items():
                q, s, _ = state[k]
                state[k] = improve(w, q, s, table, updated, shift, H, g, depth)
            table = updated
        arrays = {}
        for k, (name, w, center, H, mu, g, _, _, shift) in items.items():
            q, s, m = state[k]
            arrays[k] = encode(q, m, shift, w, depth, table)
            if center:
                bk, fields = correct_bias(
                    bank, name, named, w - (q * s).view_as(w), mu, g, "s16"
                )
                arrays[bk] = fields
        values[method] = arrays
        logs[method] = {
            "levels": table.tolist(),
            "history": track,
            "moved": int(np.sum(initial != table)),
        }
        print(zone, method, depth, "changed levels", logs[method]["moved"], flush=True)
    return values, logs


@torch.no_grad()
def main(depths):
    setup_env("s16")
    bank = Bank("s16")
    torch.manual_seed(SEED)
    stats = Moments(study("s16") / f"moments_{SEED}")
    model, sha, _ = release("s16")
    if sha != stats.report["source"] or fold_norms(model) != bank.header["folded_bn"]:
        raise ValueError("Reference")
    named = dict(model.named_parameters())
    rounds = 4
    for depth in depths:
        methods = [
            v for v in ("a", "e") if not (bank.store / (v + str(depth))).exists()
        ]
        if not methods:
            continue
        vals = {v: {} for v in methods}
        reports = {v: {} for v in methods}
        for zone in bank.counts:
            values, logs = fit_zone(bank, depth, zone, stats, named, rounds, methods)
            for m in methods:
                vals[m].update(values[m])
                reports[m][zone] = logs[m]
        for m in methods:
            spec = {
                "seed": SEED,
                "parent": "n" + str(depth),
                "images": stats.report["input_hash"],
                "rounds": rounds,
                "optimize_table": m == "a",
                "metric": "mixed",
            }
            bank.save(m + str(depth), depth, vals[m], spec, reports[m])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bits", nargs="+", choices=(3, 4, 5), type=int)
    main(p.parse_args().bits)
