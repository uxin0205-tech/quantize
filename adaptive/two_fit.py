"""Fit an input-aware choice between zero-inclusive and symmetric 2-bit weight grids."""

from collections import defaultdict

import numpy as np
import torch

from bitstorage import pack
from region_fit import int_scale, scale_shift

from .data import digest
from .feedback import centered
from .fit import correct_bias
from .grids import learn_table, transform
from .m04_data import TAG, prepare, receipt
from .m04_fit import Moments, block_diagonal, mixture, original_weights
from .two_codec import TERNARY, TWO, decode_groups
from .two_data import METHODS, ROOT, ZONES, TwoBank, identity

RATIOS = (0.68, 0.86, 1.0, 1.17, 1.40)
INNER = 12
SWEEPS = 3
ORDER = "ZRDHT"


def balanced_table(hist):
    # Absolute-value Lloyd iterations are equivalent to fitting a symmetric histogram.
    centers = np.abs((np.arange(hist.size) + 0.5) * 12 / hist.size - 6)
    means = np.array([0.44, 1.54])
    for _ in range(64):
        codes = (centers > means.mean()).astype(int)
        total = np.bincount(codes, weights=hist, minlength=2)
        if (total <= 0).any():
            raise ValueError("Missing magnitude cluster")
        update = np.bincount(codes, weights=hist * centers, minlength=2) / total
        if np.allclose(update, means, rtol=0, atol=1e-9):
            break
        means = update
    small = max(1, min(125, int(np.rint(126 * means[0] / means[1]))))
    return [-126, -small, small, 126], float(means[1] / 126)


def calibrate(bank, named, spans):
    full = {z: np.zeros(4096, dtype=np.float64) for z in ZONES}
    tail = {z: np.zeros(4096, dtype=np.float64) for z in ZONES}
    count = {z: {"groups": 0, "tail_groups": 0} for z in ZONES}
    for k, z in bank.matrices.items():
        if z not in ZONES:
            continue
        name = bank.entries[k]["name"]
        w = named[name].detach().float().cpu().reshape(-1, spans[name]).numpy()
        x = w / np.maximum(np.sqrt((w * w).mean(axis=1, keepdims=True)), 1e-15)
        mask = np.abs(x).max(1) >= 3
        count[z]["groups"] += len(x)
        count[z]["tail_groups"] += int(mask.sum())
        full[z] += np.histogram(np.clip(x, -6, 6), bins=4096, range=(-6, 6))[0]
        tail[z] += np.histogram(np.clip(x[mask], -6, 6), bins=4096, range=(-6, 6))[0]
    source = {}
    for z in ZONES:
        zero, unit = learn_table(full[z], 2)
        dense = balanced_table(full[z])
        heavy = balanced_table(tail[z])
        if dense[0] == heavy[0]:
            raise ValueError("Tail grid does not differ")
        book = {
            "T": ([-126, 0, 126], 1.225 / 126),
            "Z": (zero.tolist(), unit),
            "R": ((-zero[::-1]).tolist(), unit),
            "D": dense,
            "H": heavy,
        }
        source[z] = {
            **count[z],
            "books": {m: {"values": q, "unit": float(s)} for m, (q, s) in book.items()},
        }
    return source


def candidates(x, G, books, shift):
    """For each table and initial scale, use coordinate gains at a fixed legal scale."""
    diag = G.diagonal(dim1=-1, dim2=-2)[:, None, :]
    if not torch.isfinite(G).all() or (diag <= 0).any():
        raise ValueError("Invalid input covariance")
    rms = x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-15)
    pool = []
    prior = []
    for name in ORDER:
        table = torch.tensor(books[name]["values"], device=x.device, dtype=x.dtype)
        boundaries = 0.5 * (table[1:] + table[:-1])
        scores = []
        for ratio in RATIOS:
            _, s = int_scale(rms * (books[name]["unit"] * ratio), shift)
            target = x / s
            q = table[torch.bucketize(target.contiguous(), boundaries)]
            # Only the Euclidean selector sees these scores. It cannot inspect G.
            scores.append((x - q * s).square().sum(-1))
            grad = (target - q) @ G
            for _ in range(INNER):
                alt = table[torch.bucketize((q + grad / diag).contiguous(), boundaries)]
                diff = alt - q
                delta = diff * (2 * grad - diff * diag)
                peak, slot = delta.max(-1, keepdim=True)
                step = diff.gather(2, slot) * (peak > 0)
                q.scatter_add_(2, slot, step)
                grad -= step * G.gather(1, slot.expand(-1, -1, G.shape[-1]))
            pool.append(q.char())
        prior.append(torch.stack(scores, 2).amin(2))
    raw = torch.stack(prior[:4], 2).argmin(2)
    return torch.stack(pool, 2), raw


def solve(w, H, d, books):
    """Use the same discrete proposals in every branch, changing only eligibility."""
    groups, c, _ = H.shape
    blocks = c // d
    x = w.view(groups, -1, c)
    rows = x.shape[1]
    y = transform(w.view(-1, d), groups, blocks)
    # Same exponent for every method on the matrix. All scale proposals are signed bytes.
    shift = scale_shift((y.square().mean(-1).sqrt() * (1.95 / 126)).clamp_min(2e-10))
    G = block_diagonal(H, d)
    pool, raw = candidates(y, G, books, shift)
    total = pool.shape[2]
    flat = pool.float().reshape(groups * blocks, -1, d)
    norms = ((flat @ G) * flat).sum(-1).reshape(groups, blocks, rows, total)
    if not torch.isfinite(norms).all() or (norms < 0).any():
        raise ValueError("Invalid code energy")
    del flat
    pool = pool.reshape(groups, blocks, rows, total, d)
    raw = raw.reshape(groups, blocks, rows)
    kinds = torch.arange(total, device=x.device) // len(RATIOS)
    order = range(blocks)
    result = {}
    for method, eligible in METHODS.items():
        valid = torch.tensor(
            [ORDER[i // len(RATIOS)] in eligible for i in range(total)], device=x.device
        )
        values = torch.zeros(
            (groups, rows, blocks, d), dtype=torch.int8, device=x.device
        )
        amount = torch.zeros((groups, rows, blocks, 1), dtype=x.dtype, device=x.device)
        chosen = torch.zeros_like(amount, dtype=torch.int64)

        def residual(q=values, s=amount):
            return x - (q * s).view_as(x)

        def energy(e):
            return ((e @ H) * e).sum(-1)

        grad = x @ H
        for turn in range(SWEEPS):
            for j in order if turn % 2 == 0 else reversed(order):
                segment = slice(j * d, (j + 1) * d)
                row = H[:, segment]
                old = values[:, :, j] * amount[:, :, j]
                target = grad[:, :, segment] + old @ row[:, :, segment]
                q = pool[:, j]
                cross = (q * target[:, :, None, :]).sum(-1)
                norm = norms[:, j]
                _, step = int_scale((cross / norm.clamp_min(1e-25)).clamp_min(0), shift)
                gain = step * (2 * cross - step * norm)
                gain.masked_fill_(~valid, -torch.inf)
                if method == "raw2":
                    gain.masked_fill_(kinds != raw[:, j, :, None], -torch.inf)
                best = gain.argmax(-1, keepdim=True)
                cand = q.gather(2, best[..., None].expand(-1, -1, 1, d)).squeeze(2)
                scale = step.gather(2, best)
                delta = cand * scale - old
                decrease = (
                    delta * (2 * grad[:, :, segment] - delta @ row[:, :, segment])
                ).sum(-1, keepdim=True)
                use = (
                    torch.ones_like(best, dtype=torch.bool)
                    if turn == 0
                    else decrease > 0
                )
                grad -= torch.where(use, delta, 0.0) @ row
                values[:, :, j] = torch.where(use, cand, values[:, :, j])
                amount[:, :, j] = torch.where(use, scale, amount[:, :, j])
                chosen[:, :, j] = torch.where(use, kinds[best], chosen[:, :, j])
            error = residual()
            grad = error @ H
            if turn == 0:
                first = energy(error)
                state = (values.clone(), amount.clone(), chosen.clone())
        loss = energy(error)
        better = (loss < first)[:, :, None, None]
        selected = [
            torch.where(better, v, u)
            for v, u in zip((values, amount, chosen), state, strict=True)
        ]
        q, s, which = selected
        final = energy(residual(q, s))
        m, step = int_scale(s, shift)
        if (
            not torch.equal(s, step)
            or not torch.isfinite(final).all()
            or (final > first + 1e-6).any()
        ):
            raise ArithmeticError("Invalid multiplier or inconsistent final objective")
        ids = which.flatten()
        if method == "raw2" and not torch.equal(ids, raw.transpose(1, 2).reshape(-1)):
            raise ValueError("The weight-only selector changed")
        mapping = torch.tensor(
            [eligible.find(k) for k in ORDER], device=x.device, dtype=torch.int64
        )
        local = mapping[ids]
        if local.min() < 0:
            raise ValueError("Illegal table")
        result[method] = (
            q.view(-1, d),
            m.flatten(),
            s.view(-1, 1),
            shift,
            local.cpu().numpy(),
            {
                "first": float(first.double().sum()),
                "final": float(final.double().sum()),
                "rows": first.numel(),
                "improved": int(better.sum()),
            },
        )
    return result


def encoded(method, q, m, shift, choice, books):
    raw = q.cpu().numpy()
    eligible = METHODS[method]
    levels = [books[k]["values"] for k in eligible]
    if eligible == "T":
        levels = [levels[0] + [127]]
    tab = np.array(levels, dtype=np.int8)
    lookup = np.full((len(tab), 256), 255, np.uint8)
    for i, v in enumerate(tab):
        lookup[i, v.view(np.uint8)] = np.arange(4)
    ids = lookup[choice[:, None], raw.view(np.uint8)]
    if (ids > 3).any():
        raise ValueError("Weight outside selected table")
    fields = {
        "codec": np.array([TERNARY if eligible == "T" else TWO], np.int8),
        "alphabet": tab.reshape(-1),
        "stream": pack(ids, 2),
        "shift": np.array([shift], np.int8),
        "mult": m.cpu().numpy().copy(),
    }
    if len(tab) > 1:
        selectors = (
            np.packbits(choice, bitorder="little").view(np.int8)
            if len(tab) == 2
            else pack(choice.astype(np.uint8), 2)
        )
        fields["choice"] = selectors
    if not np.array_equal(decode_groups(fields, raw.size)["grid"], raw):
        raise ValueError("Two-bit reconstruction changed")
    return fields


def conditions(w, d):
    raw = w.view(-1, d).cpu().numpy()
    x = raw / np.maximum(np.sqrt((raw * raw).mean(1, keepdims=True)), 1e-15)
    fraction = (np.abs(x) < 0.25).mean(1)
    peak = np.abs(x).max(1)
    return {
        "all": np.ones(len(x), bool),
        "tail": peak >= 3,
        "ordinary": peak < 3,
        "near_zero": fraction >= 0.3,
        "few_zeros": fraction < 0.1,
        "positive": x.max(1) > -x.min(1),
        "negative_or_tie": x.max(1) <= -x.min(1),
    }


@torch.no_grad()
def main():
    if (ROOT / "finalists.json").exists():
        raise ValueError("Study already closed")
    prepare()
    torch.manual_seed(1220)
    bank = TwoBank()
    stats = Moments(bank)
    named = original_weights(bank)
    spans = {n: row["span"] for n, row in stats.meta["weights"].items()}
    source = calibrate(bank, named, spans)
    print("Four values", source, flush=True)
    signature = identity()
    recipe = {
        "identity": signature,
        "histograms": source,
        "ratios": list(RATIOS),
        "inner": INNER,
        "sweeps": SWEEPS,
    }
    pending = [m for m in METHODS if not (bank.store / m).exists()]
    fields = defaultdict(dict)
    diagnostics = defaultdict(dict)
    if pending:
        for n, (k, z) in enumerate(
            [(k, z) for k, z in bank.matrices.items() if z in ZONES]
        ):
            name = bank.entries[k]["name"]
            w = named[name].detach().float().contiguous()
            d = spans[name]
            has_bias = name.endswith(".weight") and name[:-6] + "bias" in named
            raw, mu = mixture(stats.gather(k), "flat")
            H = centered(raw, mu, d, has_bias)
            samples = conditions(w, d)
            trials = solve(w, H, d, source[z]["books"])
            for method in pending:
                q, m, s, expo, idx, info = trials[method]
                data = encoded(method, q, m, expo, idx, source[z]["books"])
                fields[method][k] = data
                if has_bias:
                    key, val = correct_bias(
                        bank,
                        name,
                        named,
                        w - (q * s).view_as(w),
                        mu.reshape(-1, d),
                        len(raw),
                        TAG,
                    )
                    fields[method][key] = val
                summaries = {
                    cond: dict(
                        zip(
                            METHODS[method],
                            np.bincount(
                                idx[mask], minlength=len(METHODS[method])
                            ).tolist(),
                            strict=True,
                        )
                    )
                    for cond, mask in samples.items()
                }
                diagnostics[method][name] = {
                    **info,
                    "region": z,
                    "span": d,
                    "choices": summaries,
                    "selector_bytes": data["choice"].nbytes if "choice" in data else 0,
                    "zero_coefficients": int((q == 0).sum()),
                    "coefficients": q.numel(),
                }
            if (n + 1) % 5 == 0 or n == 52:
                print(
                    "Matrices",
                    n + 1,
                    "of 53",
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        for m in pending:
            bank.save(
                m,
                2,
                fields[m],
                {**recipe, "available": METHODS[m]},
                diagnostics[m],
                regions=ZONES,
            )
    for m in METHODS:
        if (
            bank.info(m)["recipe"] != {**recipe, "available": METHODS[m]}
            or digest(bank.store / m / "ints.npz") != bank.info(m)["sha256"]
        ):
            raise ValueError("Modified calibration")
    receipt(
        ROOT / "fit.json",
        {**recipe, "hashes": {m: bank.info(m)["sha256"] for m in METHODS}},
    )


if __name__ == "__main__":
    main()
