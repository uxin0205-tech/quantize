"""Eight-epoch large-pool controls for the paired-index experiments."""

from unittest.mock import patch

import numpy as np
import torch

from region_layout import read

from . import m04_qat
from .m04_data import fit_crops, prepare, receipt
from .m04_local import teacher
from .routing_data import FIXED, PARENT, ROOT, START, RoutingBank, base
from .twin_codec import HEAD, unpack_pair
from .twin_data import decoding, model
from .twin_tune import Shared, is_twin
from .two_data import ZONES, trained

STARTS = {"rs": model("same2"), "rh": model("half2"), "rt": START}


def saved(bank):
    keys = [m for p in FIXED for m in trained(p).split("_")[:3]] + ["rtx2"]
    for k in keys:
        bank.data(k)
    return {"base": base(), "hashes": {k: bank.hashes[k] for k in keys}}


def check(bank):
    if saved(bank) != read(ROOT / "baseline.json"):
        raise ValueError("Changed large-pool controls")


def fold(bank):
    parent = bank.data(PARENT)
    result = bank.components(trained("rt"))
    final = {}
    counts = {}
    for k, raw in parent.items():
        row = result[k]
        if not is_twin(raw):
            final[k] = row
            continue
        table = raw["mult"][:HEAD].copy().reshape(64, 2)
        words = raw["mult"][HEAD:]
        ids = words.view(np.uint8) & 63
        used, first = np.unique(ids, return_index=True)
        table[used] = row["mult"].reshape(-1, 2)[first]
        final[k] = dict(raw, mult=np.r_[table.flatten(), words])
        expanded = unpack_pair(final[k])
        if expanded.keys() != row.keys() or any(
            not np.array_equal(expanded[f], row[f]) for f in row
        ):
            raise ValueError(("Shared parameter mismatch", k))
        counts[k] = {
            "used": len(used),
            "changed": int((table.ravel() != raw["mult"][:HEAD]).sum()),
        }
    recipe = {"paired": PARENT, "source": bank.hashes[PARENT], "learned": trained("rt")}
    if not (bank.store / "rtx2").exists():
        bank.save("rtx2", 2, final, recipe, counts, regions=list(ZONES))
    if bank.info("rtx2")["recipe"] != recipe:
        raise ValueError("Different tied recipe")


def data(bank, n):
    samples, info = fit_crops(n, 1221, True)
    if info != read(bank.root / f"fit_1221_{n}_plain.json"):
        raise ValueError("Expected the previous training split")
    return torch.cat(samples).cuda(), teacher(bank, samples), info


def main():
    prepare()
    bank = RoutingBank()
    if (ROOT / "baseline.json").exists():
        check(bank)
        return
    receipt(ROOT / "parents.json", base())
    pixels, target, info = data(bank, 8192)
    with decoding():
        for p in FIXED:
            opt = Shared if p == "rt" else m04_qat.Student
            with patch.object(m04_qat, "Student", opt):
                child = m04_qat.optimize(
                    bank, STARTS[p], p, "v", 8, pixels, target, info, 32
                )
            if child != trained(p):
                raise ValueError("Unexpected calibration")
            print("Retained", p, child, flush=True)
    fold(bank)
    receipt(ROOT / "baseline.json", saved(bank))


if __name__ == "__main__":
    main()
