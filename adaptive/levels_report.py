"""Audit code-level changes, their effects and the exact storage and inference costs."""

import argparse
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read

from .levels_data import BATCHES, CONTROLS, PARENT, ROOT, LevelsBank
from .levels_features import entry_ids
from .levels_measure import options
from .levels_package import NAME, bundle
from .levels_paired import experiment, pairs
from .levels_study import records, verify
from .levels_transfer import collect
from .low_report import coupled, publish
from .paired_results import hardware, publish_results, summary
from .routing_data import START
from .twin_codec import HEAD, unpack_pair
from .twin_tune import is_twin
from .two_data import ZONES, trained


def training(bank, p):
    bank.validate_run(p)
    method = p + "x2"
    child = bank.data(method)
    old = bank.data(PARENT)
    unrolled = bank.components(trained(p))
    size = 2048 if p in BATCHES["small"] else 8192
    people, steps = (1558, 392) if size == 2048 else (7619, 1912)
    detail = read(ROOT / "bank" / method / "diagnostics.json")
    measurements = {}
    for k, row in child.items():
        if k not in bank.matrices:
            continue
        ref = old[k]
        after = unpack_pair(row) if is_twin(row) else row
        if unrolled[k].keys() != after.keys() or any(
            not np.array_equal(x, unrolled[k][key]) for key, x in after.items()
        ):
            raise ValueError(("Different hard graph after storage", p, k))
        first = ref["alphabet"]
        last = row["alphabet"]
        ids = entry_ids(after, int(np.prod(bank.entries[k]["shape"])))
        item = {
            "zone": bank.matrices[k],
            "size": ids.size,
            "changed_levels": int((first != last).sum()),
            "changed_coefficients": int((first[ids] != last[ids]).sum()),
        }
        if is_twin(row):
            a = ref["mult"][HEAD:]
            b = row["mult"][HEAD:]
            item.update(pairs=len(a), changed_pairs=int((a != b).sum()))
        if detail["layers"][k] != item:
            raise ValueError(("Discrepant training diagnostics", p, k))
        measurements[k] = {
            **item,
            "first": first.tolist(),
            "last": last.tolist(),
            "changed_gains": int(
                (bank.data("yplain")[k]["mult"] != after["mult"]).sum()
            ),
            "gains": after["mult"].size,
        }
    if (
        len(measurements) != 53
        or sum(r.get("pairs", 0) for r in measurements.values()) != 251456
    ):
        raise ValueError("Incomplete matrix coverage")
    history = []
    by_zone = {}
    for z, m in zip(ZONES, trained(p).split("_")[:3], strict=True):
        recipe = bank.info(m)["recipe"]
        stat = read(ROOT / "bank" / m / "diagnostics.json")
        vals = [r for r in measurements.values() if r["zone"] == z]
        totals = {
            k: sum(v.get(k, 0) for v in vals)
            for k in (
                "size",
                "gains",
                "changed_gains",
                "pairs",
                "changed_pairs",
                "changed_coefficients",
                "changed_levels",
            )
        }
        by_zone[z] = {**totals, "tables": len(vals)}
        if (
            recipe["zone"],
            recipe["student"],
            recipe["mode"],
            recipe["batch"],
            stat["fit"],
            stat["check"],
            stat["per_epoch"],
            stat["distinct_people"],
            stat["optimizer_steps"],
            stat["policy"],
            stat["eligible"],
            stat["changed"],
        ) != (
            z,
            START,
            "v",
            32,
            people,
            490,
            people,
            people,
            steps,
            p[1],
            totals["gains"],
            totals["changed_gains"],
        ):
            raise ValueError(("Changed optimization", p, z))
        if len(stat["scans"]) != 4 or any(
            a or b <= 0 for a, b in stat["scans"].values()
        ):
            raise ValueError("Missing scans or saturation")
        history.append((stat["retained"], stat["epochs"]))
    chosen, curve = history[0]
    if (
        not history[0] == history[1] == history[2]
        or len(curve) != 9
        or chosen != min(range(9), key=lambda i: curve[i]["objective"])
    ):
        raise ValueError("Invalid epoch")
    return {
        "pool": size,
        "epochs": curve,
        "retained": chosen,
        "variables": 506128 + (48 if p[1] == "c" else 96),
        "layers": measurements,
        "by_zone": by_zone,
        "rule": bank.info(method)["regional_rule"],
    }


def inventory():
    lock = verify()
    bank = LevelsBank()
    logs = {p: training(bank, p) for ps in BATCHES.values() for p in ps}
    if len({v["epochs"][0]["objective"] for v in logs.values()}) != 1:
        raise ValueError("Different starting scores")
    return {
        **summary(lock, records("holdout"), bundle, CONTROLS),
        "training": logs,
        "probe": read(ROOT / "probe.json"),
        "features": read(ROOT / "features.json"),
    }


def export(out):
    report = inventory()
    report["device"] = hardware(bundle, options)
    replay = collect()
    publish_results(out, report, experiment, NAME)
    matched = coupled(replay, out, (("levels", NAME),), len(pairs()))
    publish(out, "levels-cross", replay, matched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
