"""Compress both new half multipliers back into ten bits per parent group."""

import argparse
import math
from pathlib import Path

import torch

from region_layout import read

from .data import digest
from .feedback import centered
from .m04_data import receipt
from .m04_fit import Moments, mixture
from .scale6_codec import values
from .twin_data import ROOT, TwinBank, labels
from .twin_fit import verified
from .twin_quant import encode_pair, solve
from .two_codec import decode_groups
from .two_data import ZONES

MODES = {"half": "", "qh": "qh_"}


def outputs(mode):
    return {m: labels()[MODES[mode] + m].split("_")[0] for m in "ivmx"}


def record(mode, bank):
    return {
        "source": labels()[mode],
        "headers": digest(ROOT / "fit.json"),
        "scripts": {
            n: digest(Path(__file__).with_name("twin_" + n + ".py"))
            for n in ("snap", "quant")
        },
        "hashes": {k: bank.info(k)["sha256"] for k in outputs(mode).values()},
    }


def check(mode, bank):
    report = read(ROOT / f"codebooks_{mode}.json")
    if report != record(mode, bank):
        raise ValueError("Wrong step experiment")
    for k in report["hashes"]:
        bank.data(k)
    return report


@torch.no_grad()
def main(mode):
    bank = TwinBank()
    verified(bank)
    if (ROOT / f"codebooks_{mode}.json").exists():
        print(check(mode, bank))
        return
    parent = labels()[mode]
    weights = bank.components(parent)
    parts = {k: v for k, v in weights.items() if bank.owners.get(k) in ZONES}
    meta = read(ROOT / "bank/half2/diagnostics.json")
    stats = Moments(bank)
    methods = outputs(mode)
    derived = {m: dict(parts) for m in methods}
    reports = {m: {} for m in methods}
    for k, row in meta.items():
        if not row["pairs"]:
            for m in methods:
                reports[m][k] = {"pairs": 0, "region": row["region"]}
            continue
        fields = parts[k]
        shape = bank.entries[k]["shape"]
        name = bank.entries[k]["name"]
        raw, mu = mixture(stats.gather(k), "flat")
        bias = name.endswith(".weight") and name[:-6] + "bias" in bank.names
        H = centered(raw, mu, row["original"], bias).cuda().double()
        q = (
            torch.from_numpy(decode_groups(fields, math.prod(shape))["grid"])
            .cuda()
            .double()
        )
        t = torch.from_numpy(values(fields["mult"])).cuda().double()
        if (
            q.shape[1] * 2 != row["original"]
            or q.shape[0] != row["groups"]
            or t.numel() != q.shape[0]
        ):
            raise ValueError("Unexpected half resolution")
        for m, palette, ids, report in solve(q, t, H):
            derived[m][k] = encode_pair(fields, palette, ids)
            reports[m][k] = {**report, "region": row["region"]}
        print(
            mode,
            name,
            *(round(reports[m][k]["relative"], 7) for m in methods),
            flush=True,
        )
    for m, method in methods.items():
        recipe = {
            "source": parent,
            "mode": m,
            "parents": {v: bank.info(v)["sha256"] for v in parent.split("_")[:3]},
        }
        if not (bank.store / method).exists():
            bank.save(method, 2, derived[m], recipe, reports[m], regions=list(ZONES))
        if bank.info(method)["recipe"] != recipe:
            raise ValueError("Changed pair experiment")
    receipt(ROOT / f"codebooks_{mode}.json", record(mode, bank))
    print(check(mode, bank))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=tuple(MODES))
    main(p.parse_args().mode)
