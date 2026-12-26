"""Fit M04 3/3/3/8 models from the frozen integer calibration files alone."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from archive import setup_env
from region_layout import read
from weight_grid import span

from . import covariance as cov
from . import covariance_budget as budget
from .covariance import MAIN, ROOT, TAG, ZONES
from .data import digest
from .feedback import centered, refine
from .fit import correct_bias, tables
from .grids import decode, encode, optimize
from .m04_data import receipt
from .m04_fit import Moments, block_diagonal, mixture, original_weights
from .storage import Bank


def projected_bank():
    bank = Bank(TAG)
    # W3 is the existing main study's fitted uniform grid.
    bank.data("w3")
    bank.store = ROOT / "bank"
    bank.store.mkdir(exist_ok=True)
    return bank


def sources():
    files = cov.metadata()["files"]
    extra = budget.plan()["files"]
    return {
        k: ((ROOT if k in files else budget.TARGET) / (k + ".npz"), ref)
        for k, ref in {**files, **extra}.items()
    }


def spec(bank, meta, k, ref):
    return {
        "id": k,
        "archive": ref,
        "ridge": 0.1,
        "alignment": "flat",
        "three_bit_start": bank.info("w3")["sha256"],
        "weight_source": meta["source"],
        "fit": digest(Path(__file__)),
        "projection": {
            s: digest(Path(__file__).with_name(s + ".py"))
            for s in ("m04_fit", "grids", "feedback", "fit")
        },
    }


def inventory():
    bank = projected_bank()
    meta = read(MAIN / "moments_1220/summary.json")
    books = Bank(TAG).info("t3")["codebook"]
    wanted = {z: books[z] for z in ZONES}
    checks = {}
    for k, (_, ref) in sources().items():
        info = bank.info(k)
        if (
            info["codebook"] != wanted
            or info["regions"] != list(ZONES)
            or info["bits"] != 3
            or info["recipe"] != spec(bank, meta, k, ref)
        ):
            raise ValueError(("Changed projected model", k))
        bank.data(k)
        checks[k] = {
            "spec": digest(bank.store / k / "spec.json"),
            "weights": bank.hashes[k],
            "file": ref["sha256"],
        }
    return checks


def verify():
    info = read(ROOT / "fit.json")
    if info != inventory():
        raise ValueError("Changed covariance projection")
    return info


def project(bank, named, key, w, d, bias, base, book, values, raw, mu):
    # Centering has already been performed, before integer serialization.
    h = centered(raw, mu, d, False)
    g, _, n = h.shape
    if n % d or (g != 1 and bias and len(w) != g) or w.numel() % (g * n):
        raise ValueError(("Projection grouping", key, g, n))
    table, factor = book
    q, _, step, shift, group = optimize(
        w, *base, block_diagonal(h, d), g, 3, table, factor
    )
    q, mult, step, shift, extra = refine(w, q, step, shift, h, 3, table)
    values[key] = encode(q, mult, shift, w, 3, table)
    if bias:
        name = bank.entries[key]["name"]
        k, array = correct_bias(
            bank, name, named, w - (q * step).view_as(w), mu.reshape(-1, d), g, TAG
        )
        values[k] = array
    return {"group": group, "full": extra}


def compare_reference(bank, named, widths, books, info):
    # Test one matrix per (region, presence of bias) against the original T3.
    ref = Bank(TAG)
    parent = ref.data("t3")
    stats = Moments(ref)
    groups = defaultdict(list)
    for k, v in info.items():
        groups[v["region"], v["bias"]].append((named[v["name"]].numel(), k))
    proof = {}
    for (z, bias), group in groups.items():
        size, k = sorted(group)[len(group) // 2]
        name = info[k]["name"]
        w = named[name].detach().float().contiguous()
        raw, mu = mixture(stats.gather(k), "flat")
        if bias:
            raw = raw - mu[:, None, :] * mu[:, :, None]
        result = {}
        project(
            bank,
            named,
            k,
            w,
            widths[name],
            bias,
            decode(bank.data("w3")[k], w),
            books[z, 3],
            result,
            raw,
            mu,
        )
        for key, current in result.items():
            old = parent[key]
            if current.keys() != old.keys() or any(
                v.dtype != old[s].dtype or not np.array_equal(v, old[s])
                for s, v in current.items()
            ):
                raise ValueError(("Changed T3 projection", k, key))
        proof[k] = {
            "region": z,
            "bias": bias,
            "weight_count": size,
            "verified": sorted(result),
        }
    if len(proof) != 5:
        raise ValueError("Unexpected layer combinations")
    receipt(ROOT / "reference.json", {"t3": ref.hashes["t3"], "tested": proof})
    print("Original T3 reproduced", proof, flush=True)


@torch.no_grad()
def fit(check=False):
    files = sources()
    bank = projected_bank()
    pending = [k for k in files if not (bank.store / k).exists()]
    if not pending and not check:
        receipt(ROOT / "fit.json", inventory())
        return
    if not check and (ROOT / "finalists.json").exists():
        raise ValueError("Frozen experiment")
    setup_env(TAG)
    torch.manual_seed(1220)
    torch.set_num_threads(2)
    meta = read(MAIN / "moments_1220/summary.json")
    if (
        meta["teacher"] != bank.hashes["w8"]
        or meta["source"] != bank.origin.meta["source_sha256"]
    ):
        raise ValueError("Changed original model")
    named = original_weights(bank)
    widths = {name: r["span"] for name, r in meta["weights"].items()}
    offline = {k: named[k].detach().cpu() for k in widths}
    books = tables(bank, offline, widths, ZONES, [3])
    expected = Bank(TAG).info("t3")["codebook"]
    if any(books[z, 3][0].tolist() != expected[z] for z in ZONES):
        raise ValueError("Different region codebooks")
    info = cov.metadata()["matrices"]
    if {k for k, z in bank.matrices.items() if z in ZONES} != set(info):
        raise ValueError("Missing matrix")
    if check:
        compare_reference(bank, named, widths, books, info)
        return
    print("Regions", list(ZONES), "fitting", pending, flush=True)
    with ExitStack() as stack:
        arrays = {
            m: stack.enter_context(np.load(files[m][0], allow_pickle=False))
            for m in pending
        }
        values, records = defaultdict(dict), defaultdict(dict)
        for i, (k, r) in enumerate(info.items(), start=1):
            z = bank.matrices[k]
            name = bank.entries[k]["name"]
            w = named[name].detach().float().contiguous()
            d = widths[name]
            bias = name.endswith(".weight") and name[:-6] + "bias" in named
            if d != span(w, name, TAG) or (z, name, bias) != (
                r["region"],
                r["name"],
                r["bias"],
            ):
                raise ValueError(("Changed layer", k))
            base = decode(bank.data("w3")[k], w)
            for m, a in arrays.items():
                C, mu = (
                    torch.as_tensor(x, device=w.device, dtype=torch.float32)
                    for x in cov.decode(cov.read_block(a, k))
                )
                if list(mu.shape) != r["shape"]:
                    raise ValueError(("Calibration axes", m, k))
                records[m][name] = project(
                    bank, named, k, w, d, bias, base, books[z, 3], values[m], C, mu
                )
            if i % 4 == 0 or i == len(info):
                print(
                    "Matrices",
                    i,
                    len(info),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
    for m in pending:
        bank.save(
            m,
            3,
            values[m],
            spec(bank, meta, m, files[m][1]),
            records[m],
            regions=list(ZONES),
        )
        print("Saved", m, len(records[m]), flush=True)
    receipt(ROOT / "fit.json", inventory())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-reference", action="store_true")
    fit(parser.parse_args().compare_reference)
