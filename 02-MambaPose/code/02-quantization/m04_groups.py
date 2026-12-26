"""Trade code width for group scale density at a fixed total deployment budget."""

import argparse
from collections import defaultdict

import torch

from archive import setup_env
from region_fit import grid_options, original
from region_layout import REGIONS

from .feedback import centered, refine
from .fit import correct_bias, tables
from .grids import encode, optimize
from .m04_data import TAG
from .m04_fit import Moments, block_diagonal, mixture, original_weights
from .storage import Bank


def size(shape, initial, cap):
    taps = shape[-1] ** 2 if len(shape) == 4 else 1
    n = initial // taps
    if cap >= 64:
        n = shape[1] if len(shape) == 4 else shape[-1]
    limit = cap if taps == 1 else max(1, cap // 8)
    return taps * max(k for k in range(1, min(n, limit) + 1) if n % k == 0)


def train(bank, named, stats, fmt, cap, bits, methods):
    todo = [m for m in methods if not (bank.store / f"{m}{cap}g{bits}").is_dir()]
    if not todo:
        return
    widths = {
        name: size(named[name].shape, v["span"], cap)
        for name, v in stats.meta["weights"].items()
    }
    cpu = {k: named[k].detach().cpu() for k in widths}
    grids = tables(bank, cpu, widths, REGIONS[TAG], [bits])
    result = defaultdict(dict)
    diagnostics = defaultdict(dict)
    for i, (k, z) in enumerate(bank.matrices.items()):
        name = bank.entries[k]["name"]
        w = named[name].detach().float().contiguous()
        bias = name.endswith(".weight") and name[:-6] + "bias" in named
        raw, mu = mixture(stats.gather(k), "flat")
        g = len(raw)
        d = widths[name]
        H = centered(raw, mu, d, bias)
        diag = block_diagonal(H, d)
        x = w.reshape(-1, d)
        _, (q0, m0, shift, s0), _ = next(
            grid_options(fmt, None, None, x, torch.ones_like(x), bits, 0)
        )
        for method in todo:
            record = {"span": d, "scales": len(m0)}
            table, factor = grids[z, bits] if method == "t" else (None, None)
            if method == "w":
                q, m, step, expo = q0, m0, s0, shift
            else:
                q, m, step, expo, info = optimize(
                    w, q0, s0, shift, diag, g, bits, table, factor, joint=method != "c"
                )
                record["group"] = info
                if method != "c":
                    q, m, step, expo, full = refine(w, q, step, expo, H, bits, table)
                    record["full"] = full
            result[method][k] = encode(q, m, expo, w, bits, table)
            if bias:
                bk, fields = correct_bias(
                    bank,
                    name,
                    named,
                    w - (q * step).view_as(w),
                    mu.reshape(-1, d),
                    g,
                    TAG,
                )
                result[method][bk] = fields
            diagnostics[method][k] = record
        if (i + 1) % 24 == 0:
            print(
                cap,
                bits,
                "matrices",
                i + 1,
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    for method in todo:
        tag = f"{method}{cap}g{bits}"
        recipe = {
            "method": method,
            "group_cap": cap,
            "moments": "flat",
            "seed": stats.meta["seed"],
            "ridge": 0.1,
            "cache": {k: v["sha256"] for k, v in stats.meta["data"].items()},
        }
        bank.save(tag, bits, result[method], recipe, diagnostics[method])
        print(
            tag, sum(row["scales"] for row in diagnostics[method].values()), flush=True
        )


@torch.no_grad()
def main(settings, methods):
    setup_env(TAG)
    bank = Bank(TAG)
    if (bank.root / "locked.json").exists() or set(methods) - set("wcht"):
        raise ValueError("Frozen or invalid method")
    stats = Moments(bank)
    named = original_weights(bank)
    fmt, _, _ = original()
    for item in settings:
        cap, bits = map(int, item.split("g"))
        if cap not in (4, 8, 16, 32, 64, 96, 128, 192, 256) or bits not in range(3, 7):
            raise ValueError(item)
        train(bank, named, stats, fmt, cap, bits, methods)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("settings", nargs="+")
    p.add_argument("--methods", default="wcht")
    args = p.parse_args()
    main(args.settings, args.methods)
