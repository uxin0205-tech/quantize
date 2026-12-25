"""Learn a single alphabet per M04 zone with optionally role-sensitive moments."""

import argparse
from collections import defaultdict

import numpy as np
import torch

from archive import setup_env
from pack_model import materialize_m04, release
from region_layout import REGIONS, read
from weight_grid import span

from .data import digest
from .feedback import centered, refine
from .fit import correct_bias, tables
from .grids import decode, encode, optimize
from .m04_data import TAG
from .storage import Bank
from .survey import unpack

# calibration, use nonuniform book, conditional updates across groups
METHODS = {
    "j": ("flat", False, False),
    "n": ("flat", True, False),
    "h": ("flat", False, True),
    "t": ("flat", True, True),
    "a": ("aug", True, True),
    "p": ("plain", True, True),
    "f": ("focus", True, True),
    "r": ("roll", True, True),
    "q": ("qkv", True, True),
    "g": ("focus", False, True),
    "k": ("qkv", False, True),
    "v": ("roll", False, True),
    "i": ("isolated", True, True),
}


class Moments:
    def __init__(self, bank, seed=1220):
        directory = bank.root / f"moments_{seed}"
        self.meta = read(directory / "summary.json")
        if (
            self.meta["teacher"] != bank.hashes["w8"]
            or self.meta["source"] != bank.origin.meta["source_sha256"]
        ):
            raise ValueError("Provenance")
        self.data = {}
        for label, row in self.meta["data"].items():
            p = directory / (label + ".npz")
            if digest(p) != row["sha256"]:
                raise ValueError("Changed calibration cache")
            with np.load(p, allow_pickle=False) as archive:
                self.data[label] = dict(archive)

    def gather(self, key):
        fields = {}
        for label, data in self.data.items():
            for kind in ("flat", "focus", "roll"):
                stem = f"{key}_{kind}"
                fields[label, kind] = (
                    unpack(data, stem + "_H"),
                    unpack(data, stem + "_mu"),
                )
            if key + "_qkv" in data:
                fields[label, "qkv"] = unpack(data, key + "_qkv")
        return fields


def mixture(fields, mode):
    if mode in ("aug", "plain"):
        return fields[mode, "flat"]
    flat = tuple(
        (a + b) * 0.5
        for a, b in zip(fields["aug", "flat"], fields["plain", "flat"], strict=True)
    )
    if mode == "flat":
        return flat
    has_qkv = ("aug", "qkv") in fields
    if mode == "isolated" and not has_qkv:
        return flat
    if mode in ("qkv", "isolated") and has_qkv:
        role = fields["aug", "qkv"] + fields["plain", "qkv"]
        level = role.diagonal(dim1=-2, dim2=-1).sum(1)
        if (level <= 0).any():
            raise ValueError("Dead projection")
        h, mu = flat
        scale = h.diagonal(dim1=-2, dim2=-1).sum() / level
        return 0.35 * h + 0.65 * role * scale[:, None, None], mu.expand(3, -1)
    kind = "focus" if mode == "qkv" else mode
    focus = tuple(
        (a + b) * 0.5
        for a, b in zip(fields["aug", kind], fields["plain", kind], strict=True)
    )
    return tuple(a * 0.25 + b * 0.75 for a, b in zip(flat, focus, strict=True))


def block_diagonal(H, d):
    g, c, _ = H.shape
    k = c // d
    return (
        H.reshape(g, k, d, k, d)
        .diagonal(dim1=1, dim2=3)
        .permute(0, 3, 1, 2)
        .reshape(-1, d, d)
    )


def original_weights(bank):
    model, sha, _ = release(TAG)
    if sha != bank.origin.meta["source_sha256"]:
        raise ValueError("M04 weights have changed")
    materialize_m04(model)
    return dict(model.named_parameters())


def train(bank, stats, named, requests, seed):
    values = defaultdict(dict)
    outputs = defaultdict(dict)
    bits = {int(m[1]) for m in requests}
    bins = sorted({int(m[1]) for m in requests if METHODS[m[0]][1]})
    widths = {name: r["span"] for name, r in stats.meta["weights"].items()}
    # Upstream M04 enforces deterministic algorithms. CUDA histc is not
    # deterministic in its PyTorch version, so count the weight bins on CPU.
    offline = {k: named[k].detach().cpu() for k in widths}
    books = tables(bank, offline, widths, REGIONS[TAG], bins)
    methods = {m: (*METHODS[m[0]], int(m[1])) for m in requests}
    for b in bits:
        bank.data("w" + str(b))
    for i, (key, z) in enumerate(bank.matrices.items()):
        todo = [m for m in requests if m[0] not in "qki" or z == "transformer"]
        if not todo:
            continue
        name = bank.entries[key]["name"]
        w = named[name].detach().float().contiguous()
        has_bias = name.endswith(".weight") and name[:-6] + "bias" in named
        d = widths[name]
        if d != span(w, name, TAG):
            raise ValueError("Width")
        fields = stats.gather(key)
        base = {b: decode(bank.data(f"w{b}")[key], w) for b in bits}
        for mode in sorted({methods[m][0] for m in todo}):
            raw, mu = mixture(fields, mode)
            groups = raw.size(0)
            if (groups != 1 and has_bias and len(w) != groups) or w.numel() % (
                groups * raw.size(-1)
            ):
                raise ValueError(("Projection grouping", key, groups))
            H = centered(raw, mu, d, has_bias)
            diag = block_diagonal(H, d)
            local = {}
            for m in [v for v in todo if methods[v][0] == mode]:
                _, book, feedback, b = methods[m]
                table, factor = books[z, b] if book else (None, None)
                if (book, b) not in local:
                    local[book, b] = optimize(
                        w, *base[b], diag, groups, b, table, factor
                    )
                q, mult, step, shift, detail = local[book, b]
                record = {"group": detail}
                if feedback:
                    q, mult, step, shift, extra = refine(w, q, step, shift, H, b, table)
                    record["full"] = extra
                values[m][key] = encode(q, mult, shift, w, b, table)
                if has_bias:
                    bias, array = correct_bias(
                        bank,
                        name,
                        named,
                        w - (q * step).view_as(w),
                        mu.reshape(-1, d),
                        groups,
                        TAG,
                    )
                    values[m][bias] = array
                outputs[m][name] = record
        if (i + 1) % 10 == 0:
            print(
                "Matrices",
                i + 1,
                len(bank.matrices),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    for m in requests:
        mode, book, full, b = methods[m]
        spec = {
            "moments": mode,
            "seed": seed,
            "ridge": 0.1,
            "nonuniform": book,
            "cross_groups": full,
            "reference": stats.meta["source"],
            "data": {k: r["sha256"] for k, r in stats.meta["data"].items()},
        }
        zones = ["transformer"] if m[0] in "qki" else None
        bank.save(m, b, values[m], spec, outputs[m], regions=zones)
        print("Saved", m, len(outputs[m]), flush=True)


@torch.no_grad()
def main(requests, seed):
    setup_env(TAG)
    torch.manual_seed(seed)
    bank = Bank(TAG)
    if (bank.root / "locked.json").exists():
        raise ValueError("Locked")
    if any(len(m) != 2 or m[0] not in METHODS or m[1] not in "34567" for m in requests):
        raise ValueError(requests)
    pending = [m for m in dict.fromkeys(requests) if not (bank.store / m).exists()]
    if not pending:
        return
    stats = Moments(bank, seed)
    named = original_weights(bank)
    for i in range(0, len(pending), 12):
        subset = pending[i : i + 12]
        print("Fitting", subset, flush=True)
        train(bank, stats, named, subset, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("methods", nargs="+")
    p.add_argument("--seed", type=int, default=1220)
    args = p.parse_args()
    main(args.methods, args.seed)
