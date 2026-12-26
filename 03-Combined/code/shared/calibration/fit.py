"""S16 paired distribution, foreground, multiplier and learned-alphabet experiments."""

import argparse
import time
from collections import defaultdict

import numpy as np
import torch

from archive import setup_env
from pack_model import fold_norms, release
from region_layout import REGIONS, read
from weight_grid import encode_adaptive, span

from .data import SEED, digest, study
from .grids import (
    decode,
    encode,
    learn_table,
    normalized_hist,
    optimize,
    original_shape,
    transform,
)
from .storage import Bank
from .survey import unpack

METHODS = {
    "b": ("bbat", "fixed"),
    "g": ("global", "fixed"),
    "f": ("mixed", "fixed"),
    "d": ("diagonal", "joint"),
    "j": ("mixed", "joint"),
    "r": ("balanced", "joint"),
    "n": ("mixed", "table"),
}


class Moments:
    def __init__(self, path):
        self.report = read(path / "summary.json")
        self.data = {}
        for d, record in self.report["data"].items():
            file = path / (d + ".npz")
            if digest(file) != record["sha256"]:
                raise ValueError("Bad moment cache")
            with np.load(file, allow_pickle=False) as f:
                self.data[d] = dict(f)

    def gather(self, k):
        views = {}
        for domain, source in self.data.items():
            groups = int(source[k + "_groups"].item())
            for view in ("global", "roi"):
                name = k + "_" + view
                H = unpack(source, name + "_H")
                mu = unpack(source, name + "_mu")
                views[domain, view] = (H, mu)
        return views, groups


def mix(stats, kind, center=True, ridge=0.1, custom=None):
    domains = list(dict.fromkeys(k[0] for k in stats))
    weights = {}
    if custom is not None:
        weights = custom
    elif kind == "bbat":
        weights["bbat", "global"] = 1.0
    elif kind == "global":
        for d in domains:
            weights[d, "global"] = 1.0
    elif kind in ("mixed", "diagonal", "balanced"):
        weights = {key: 1.0 for key in stats}
    else:
        raise ValueError(kind)
    if kind == "balanced":
        energy = {
            k: x[0].diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-14)
            for k, x in stats.items()
        }
        default = sum(energy.values()) / len(energy)
        weights = {k: a / (0.9 * energy[k] + 0.1 * default) for k, a in weights.items()}
    total = sum(weights.values())
    H = mu = 0.0
    for name, weight in weights.items():
        a = weight / total
        x, y = stats[name]
        if torch.is_tensor(a):
            a = a.unsqueeze(-1)
        mu = mu + a * y
        H = H + (a.unsqueeze(-1) if torch.is_tensor(a) else a) * x
    if center:
        H = H - mu[:, None, :] * mu[:, :, None]
    H = (H + H.transpose(1, 2)) * 0.5
    diag = H.diagonal(dim1=1, dim2=2)
    diag.clamp_min_(0.0)
    diag.add_(diag.mean(-1, keepdim=True).clamp_min(1e-10) * ridge)
    if kind == "diagonal":
        H = torch.diag_embed(diag)
    return H, mu


def correct_bias(bank, name, named, delta, mu, g, tag):
    bias = name[:-6] + "bias"
    d = mu.size(-1)
    blocks = mu.shape[0] // g
    diff = transform(delta.reshape(-1, d), g, blocks)
    values = original_shape(diff * mu[:, None, :], g, blocks)
    corrected = named[bias].detach().float() + values.view(len(named[bias]), -1).sum(-1)
    arrays, _ = encode_adaptive(corrected, bias, tag, permit_tail=False)
    return bank.names[bias], {k: v for k, v in arrays.items() if k != "tail"}


def tables(bank, named, widths, regions, bins):
    hist = defaultdict(lambda: np.zeros(4096))
    for key, z in bank.matrices.items():
        if z in regions:
            name = bank.entries[key]["name"]
            hist[z] += normalized_hist(named[name], widths[name])
    return {
        (zone, b): learn_table(data, b) for zone, data in hist.items() for b in bins
    }


@torch.no_grad()
def main(requests, seed):
    tag = "s16"
    setup_env(tag)
    torch.manual_seed(seed)
    bank = Bank(tag)
    for m in requests:
        if len(m) != 2 or m[0] not in METHODS or m[1] not in "34567":
            raise ValueError(m)
    pending = [m for m in dict.fromkeys(requests) if not (bank.store / m).is_dir()]
    if not pending:
        return
    stats = Moments(study(tag) / f"moments_{seed}")
    model, sha, _ = release(tag)
    if sha != stats.report["source"] or fold_norms(model) != bank.header["folded_bn"]:
        raise ValueError("Parent mismatch")
    named = dict(model.named_parameters())
    ids = bank.matrices
    widths = {
        e["name"]: span(named[e["name"]], e["name"], tag)
        for k, e in bank.entries.items()
        if k in ids
    }
    bins = sorted({int(m[1]) for m in pending if METHODS[m[0]][1] == "table"})
    books = tables(bank, named, widths, REGIONS[tag], bins) if bins else {}
    print(
        "S16",
        sha[:12],
        "pending",
        pending,
        "tables",
        {str(k): v[0].tolist() for k, v in books.items() if k[1] == 4},
        flush=True,
    )
    for b in sorted({m[1] for m in pending}):
        bank.data("w" + b)
    stages = [pending[i : i + 8] for i in range(0, len(pending), 8)]
    for jobs in stages:
        values = {m: {} for m in jobs}
        log = {m: {} for m in jobs}
        start = time.monotonic()
        for i, (key, z) in enumerate(ids.items()):
            name = bank.entries[key]["name"]
            w = named[name].detach().float().contiguous()
            center = name[:-6] + "bias" in named
            views, g = stats.gather(key)
            profiles = {
                kind: mix(views, kind, center)
                for kind in {METHODS[m[0]][0] for m in jobs}
            }
            base = {b: decode(bank.data("w" + b)[key], w) for b in {m[1] for m in jobs}}
            for m in jobs:
                kind, style = METHODS[m[0]]
                bits = int(m[1])
                init, s, shift = base[m[1]]
                H, mu = profiles[kind]
                table, factor = books[z, bits] if style == "table" else (None, None)
                q, mult, step, expo, details = optimize(
                    w, init, s, shift, H, g, bits, table, factor, style != "fixed"
                )
                values[m][key] = encode(q, mult, expo, w, bits, table)
                if center:
                    bias, arrays = correct_bias(
                        bank, name, named, w - (q * step).view_as(w), mu, g, tag
                    )
                    values[m][bias] = arrays
                log[m][name] = details
            if (i + 1) % 50 == 0:
                print(
                    jobs,
                    i + 1,
                    "of",
                    len(ids),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        for m in jobs:
            kind, style = METHODS[m[0]]
            recipe = {
                "moments": kind,
                "scale": style,
                "seed": seed,
                "images": stats.report["input_hash"],
                "ridge": 0.1,
            }
            bank.save(m, int(m[1]), values[m], recipe, log[m])
            raw = sum(r["uniform"] for r in log[m].values())
            final = sum(r["final"] for r in log[m].values())
            print(
                "Saved",
                m,
                "reconstruction reduction",
                round(100 * (1 - final / raw), 3),
                "peak allocation",
                torch.cuda.max_memory_allocated(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.methods, args.seed)
