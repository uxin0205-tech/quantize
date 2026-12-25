"""Compress the independent large-pool control using the unchanged paired algorithm."""

from pathlib import Path

import torch

from region_layout import read

from .data import digest
from .m04_data import receipt
from .m04_fit import Moments
from .routing_baseline import check
from .routing_data import PREVIOUS, ROOT, RoutingBank, labels
from .routing_tune import directions
from .scale6_codec import values
from .twin_quant import encode_pair, solve
from .two_data import ZONES


def record(bank):
    bank.data("rlx2")
    return {
        "baseline": digest(ROOT / "baseline.json"),
        "recipe": digest(Path(__file__)),
        "hash": bank.hashes["rlx2"],
    }


def validate(bank):
    if record(bank) != read(ROOT / "snap.json"):
        raise ValueError("Different large-pool projection")


@torch.no_grad()
def main():
    bank = RoutingBank()
    check(bank)
    if (ROOT / "snap.json").exists():
        validate(bank)
        return
    source = labels()["half_large"]
    parts = {
        k: v for k, v in bank.components(source).items() if bank.owners.get(k) in ZONES
    }
    meta = read(PREVIOUS / "bank/half2/diagnostics.json")
    stats = Moments(bank)
    reports = {}
    for k, row in meta.items():
        if not row["pairs"]:
            reports[k] = {"pairs": 0, "region": row["region"]}
            continue
        q, H = directions(bank, stats, k, parts[k], row["original"])
        t = torch.from_numpy(values(parts[k]["mult"])).cuda().double()
        options = {m: (palette, ids, r) for m, palette, ids, r in solve(q, t, H)}
        palette, ids, r = options["x"]
        parts[k] = encode_pair(parts[k], palette, ids)
        reports[k] = {**r, "region": row["region"]}
        print(k, r["reassigned"], round(r["relative"], 9), flush=True)
    method = labels()["half_large_x"].split("_")[0]
    spec = {"source": source, "mode": "x", "large": digest(ROOT / "baseline.json")}
    if not (bank.store / method).exists():
        bank.save(method, 2, parts, spec, reports, regions=list(ZONES))
    if bank.info(method)["recipe"] != spec:
        raise ValueError("Wrong large-pool source")
    receipt(ROOT / "snap.json", record(bank))
    print(record(bank))


if __name__ == "__main__":
    main()
