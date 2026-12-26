"""Fit one asymmetric table and two possible orientations without adding per-weight bits."""

import argparse
from collections import defaultdict

import numpy as np
import torch

from bitstorage import TABLE_TAG, pack
from region_fit import int_scale

from .data import digest
from .feedback import centered
from .fit import correct_bias
from .grids import decode, transform
from .m04_data import TAG, prepare, receipt
from .m04_fit import Moments, block_diagonal, mixture, original_weights
from .mirror_codec import EXPLICIT, IMPLICIT
from .mirror_data import ROOT, ZONES, MirrorBank, check_matrix, identity

RATIOS = (1.0, 0.92, 1.08, 0.78, 1.22)
INNER = 9
PASSES = 3


def nearest(t, levels):
    return levels[torch.bucketize(t.contiguous(), (levels[1:] + levels[:-1]) * 0.5)]


def repair(q, grad, diag, levels, sign):
    """Choose the best one-coordinate parity change at fixed step, including uphill moves."""
    ids = torch.searchsorted(levels, q.contiguous())
    odd = (ids & 1).bool()
    conflict = (ids.sum(-1, keepdim=True) & 1) != int(sign < 0)
    point = q + grad / diag
    other = torch.where(odd, nearest(point, levels[::2]), nearest(point, levels[1::2]))
    delta = other - q
    change = delta * (2 * grad - delta * diag)
    best = change.argmax(-1, keepdim=True)
    adjusted = q.scatter(-1, best, other.gather(-1, best))
    return torch.where(conflict, adjusted, q), conflict


def proposals(x, original, s0, shift, G, levels):
    """Common pool for O, X, and Y. O cannot invert, Y must meet the parity constraint."""
    diag = G.diagonal(dim1=1, dim2=2)[:, None, :]
    if not torch.isfinite(G).all() or (diag <= 0).any():
        raise ValueError("Invalid calibration statistics")
    codes, directions, feasible = [], [], []

    def add(q, sign, grad):
        fixed, conflict = repair(q, grad, diag, levels, sign)
        codes.extend((q.char() * sign, fixed.char() * sign))
        directions.extend((sign < 0, sign < 0))
        feasible.extend((~conflict, torch.ones_like(conflict)))

    add(original, 1, (x / s0 - original) @ G)
    for sign in (1, -1):
        for ratio in RATIOS:
            _, s = int_scale(s0 * ratio, shift)
            target = x * sign / s
            q = nearest(target, levels)
            grad = (target - q) @ G
            for _ in range(INNER):
                candidate = nearest(q + grad / diag, levels)
                step = candidate - q
                gain = step * (2 * grad - step * diag)
                best, slot = gain.max(-1, keepdim=True)
                update = (best > 0) * step.gather(-1, slot)
                q = q.scatter(-1, slot, q.gather(-1, slot) + update)
                grad -= update * G.gather(1, slot.expand(-1, -1, G.shape[-1]))
            add(q, sign, (target - q) @ G)
    values = torch.stack(codes, 2)
    reverse = torch.tensor(directions, device=x.device, dtype=torch.bool)
    allowed = torch.cat(feasible, -1)
    return values, reverse, allowed


def solve(w, original, step0, shift, H, table):
    g, c, _ = H.shape
    d = original.shape[1]
    blocks = c // d
    x = w.reshape(g, -1, c)
    rows = x.shape[1]
    G = block_diagonal(H, d)
    levels = torch.tensor(table, device=x.device, dtype=x.dtype)
    pool, flip, valid = proposals(
        transform(w.view(-1, d), g, blocks),
        transform(original.float(), g, blocks),
        transform(step0, g, blocks),
        shift,
        G,
        levels,
    )
    n = pool.shape[2]
    flat = pool.float().reshape(g * blocks, rows * n, d)
    power = ((flat @ G) * flat).sum(-1).reshape(g, blocks, rows, n)
    if not torch.isfinite(power).all() or (power < 0).any():
        raise ValueError("Non-positive weight metric")
    del flat
    pool = pool.reshape(g, blocks, rows, n, d)
    valid = valid.reshape(g, blocks, rows, n)
    q0 = original.view(g, rows, blocks, d).char()
    s0 = step0.view(g, rows, blocks, 1)
    initial = (q0, s0, torch.zeros_like(s0, dtype=torch.bool))

    def residual(state):
        q, s, _ = state
        return x - (q * s).reshape_as(x)

    def energy(state):
        e = residual(state)
        return ((e @ H) * e).sum(-1)

    def better(a, b):
        take = (energy(a) < energy(b))[:, :, None, None]
        return tuple(torch.where(take, u, v) for u, v in zip(a, b, strict=True))

    def run(mode):
        q, s, rev = (v.clone() for v in initial)
        grad = residual((q, s, rev)) @ H
        for turn in range(PASSES):
            order = range(blocks) if turn % 2 == 0 else reversed(range(blocks))
            for j in order:
                span = slice(j * d, (j + 1) * d)
                row = H[:, span, :]
                old = q[:, :, j] * s[:, :, j]
                # Conditional optimum given the current codes in every other group.
                target = grad[:, :, span] + old @ row[:, :, span]
                codes = pool[:, j]
                dot = (codes * target[:, :, None, :]).sum(-1)
                gram = power[:, j]
                _, scale = int_scale((dot / gram.clamp_min(1e-25)).clamp_min(0), shift)
                gain = (2 * dot - gram * scale) * scale
                if mode == "o":
                    gain.masked_fill_(flip, -torch.inf)
                if mode == "y":
                    gain.masked_fill_(~valid[:, j], -torch.inf)
                best, idx = gain.max(-1, keepdim=True)
                trial = codes.gather(2, idx[..., None].expand(-1, -1, 1, d)).squeeze(2)
                mul = scale.gather(-1, idx)
                delta = trial * mul - old
                change = (delta * (2 * grad[:, :, span] - delta @ row[:, :, span])).sum(
                    -1, keepdim=True
                )
                take = (
                    torch.ones_like(best, dtype=torch.bool)
                    if mode == "y" and not turn
                    else change > 0
                )
                grad -= torch.where(take, delta, 0.0) @ row
                q[:, :, j] = torch.where(take, trial, q[:, :, j])
                s[:, :, j] = torch.where(take, mul, s[:, :, j])
                rev[:, :, j] = torch.where(take, flip[idx], rev[:, :, j])
            grad = residual((q, s, rev)) @ H
        return q, s, rev

    plain = better(run("o"), initial)
    parity = run("y")
    # Both restricted formats are legal X bitstreams. Use the best complete row.
    explicit = better(run("x"), better(plain, parity))
    answer = {}
    baseline = energy(initial)
    for mode, state in (("o", plain), ("x", explicit), ("y", parity)):
        q, s, rev = state
        err = energy(state)
        m, exact = int_scale(s, shift)
        if not torch.equal(exact, s) or not torch.isfinite(err).all():
            raise ValueError("Invalid selected multiplier")
        info = {
            "initial": float(baseline.double().sum()),
            "loss": float(err.double().sum()),
            "groups": s.numel(),
            "reverse": int(rev.sum()),
            "rows": err.numel(),
            "worse": int((err > baseline).sum()),
            "changed_codes": int((q != q0).sum()),
            "changed_scales": int((s != s0).sum()),
        }
        answer[mode] = (
            q.reshape(-1, d),
            m.flatten(),
            s.reshape(-1, 1),
            rev.flatten(),
            info,
        )
    return answer


def encode(q, m, rev, shift, table, b, mode, shape):
    sign = rev.cpu().numpy()
    decoded = q.cpu().numpy()
    oriented = decoded.copy()
    oriented[sign] *= -1
    idx = np.searchsorted(table, oriented).astype(np.uint8)
    if idx.max() >= len(table) or not np.array_equal(table[idx], oriented):
        raise ArithmeticError("Index not in signed alphabet")
    data = {
        "alphabet": table,
        "mult": m.cpu().numpy().copy(),
        "shift": np.array([shift], np.int8),
        "stream": pack(idx, b),
        "codec": np.array(
            [{"o": TABLE_TAG, "x": EXPLICIT, "y": IMPLICIT}[mode] + b], np.int8
        ),
    }
    if mode == "x":
        data["directions"] = np.packbits(sign, bitorder="little").view(np.int8)
    if mode == "y" and not np.array_equal((idx.sum(1) & 1).astype(bool), sign):
        raise ArithmeticError("Wrong index parity")
    if mode == "o" and sign.any():
        raise ValueError("Ordinary table cannot flip")
    actual = check_matrix(data, b, shape)
    if not np.array_equal(actual["grid"], decoded):
        raise ArithmeticError("Orientation roundtrip")
    return data


def train(bank, stats, named, b):
    parent = "t" + str(b)
    methods = {k: k + str(b) for k in "oxy"}
    values = defaultdict(dict)
    log = defaultdict(dict)
    areas = [(k, z) for k, z in bank.matrices.items() if z in ZONES]
    for i, (k, z) in enumerate(areas):
        name = bank.entries[k]["name"]
        w = named[name].detach().float().contiguous()
        fields = bank.data(parent)[k]
        q, start, shift = decode(fields, w)
        d = q.shape[1]
        raw, mu = mixture(stats.gather(k), "flat")
        has_bias = name.endswith(".weight") and name[:-6] + "bias" in named
        H = centered(raw, mu, d, has_bias)
        if d != stats.meta["weights"][name]["span"] or len(fields["alphabet"]) != 2**b:
            raise ValueError("Inconsistent starting model")
        payloads = solve(w, q, start, shift, H, fields["alphabet"])
        for mode, (codes, m, s, reverse, record) in payloads.items():
            encoded = encode(
                codes, m, reverse, shift, fields["alphabet"], b, mode, w.shape
            )
            if has_bias:
                bias, corrected = correct_bias(
                    bank,
                    name,
                    named,
                    w - (codes * s).view_as(w),
                    mu.reshape(-1, d),
                    H.size(0),
                    TAG,
                )
                values[mode][bias] = corrected
            values[mode][k] = encoded
            # Inspect whether flips track heavier positive or negative tails.
            raw_groups = w.view_as(codes)
            positive = raw_groups.amax(-1) > -raw_groups.amin(-1)
            record.update(
                positive=int(positive.sum()),
                reverse_positive=int((positive & reverse).sum()),
                region=z,
                span=d,
                directions_bytes=encoded["directions"].nbytes if mode == "x" else 0,
            )
            log[mode][name] = record
        if i % 8 == 0 or i + 1 == len(areas):
            print(
                "W",
                b,
                i + 1,
                len(areas),
                name,
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    info = identity()
    for mode, method in methods.items():
        recipe = {
            "parent": parent,
            "mode": mode,
            "ratios": list(RATIOS),
            "sweeps": PASSES,
            "inner": INNER,
            "identity": info,
        }
        if (bank.store / method).exists():
            if bank.info(method)["recipe"] != recipe:
                raise ValueError("Proposal recipe changed")
            continue
        bank.save(method, b, values[mode], recipe, log[mode], regions=ZONES)
        print(
            method,
            len(log[mode]),
            sum(x["reverse"] for x in log[mode].values()),
            flush=True,
        )


@torch.no_grad()
def main(bits):
    if (ROOT / "locked.json").exists():
        raise ValueError("Study locked")
    prepare()
    torch.manual_seed(1220)
    bank = MirrorBank()
    stats = Moments(bank, 1220)
    named = original_weights(bank)
    for b in bits:
        train(bank, stats, named, b)
        receipt(
            ROOT / f"fit{b}.json",
            {
                "identity": identity(),
                "parameters": {
                    s: digest(bank.store / s / "ints.npz")
                    for s in [m + str(b) for m in "oxy"]
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bits", nargs="+", type=int, choices=(3, 4))
    main(parser.parse_args().bits)
