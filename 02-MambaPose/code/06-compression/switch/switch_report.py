"""Audit adjacent choices, their effects and the exact storage and inference costs."""

import argparse
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read

from .low_report import coupled, publish
from .paired_results import hardware, publish_results, summary
from .routing_data import START
from .switch_data import BATCHES, CONTROLS, PARENT, ROOT, THRESHOLD, SwitchBank
from .switch_measure import options
from .switch_package import NAME, bundle
from .switch_paired import experiment, pairs
from .switch_study import records, verify
from .switch_transfer import collect
from .twin_codec import HEAD, unpack_pair
from .twin_tune import is_twin
from .two_data import ZONES, trained


def training(bank, p):
    bank.validate_run(p)
    label = p + "x2"
    child = bank.data(label)
    parent = bank.data(PARENT)
    unrolled = bank.components(trained(p))
    small = p in BATCHES["small"]
    people, steps = (1558, 392) if small else (7619, 1912)
    log = read(ROOT / "bank" / label / "diagnostics.json")
    params = bank.info(label)["recipe"]
    if (params["policy"], params["expanded"], params["threshold"], params["input"]) != (
        p[1],
        trained(p),
        THRESHOLD,
        bank.hashes[PARENT],
    ):
        raise ValueError("Incorrect switch teacher or policy")
    layers = bank.check(label, child, ZONES)
    if (
        layers != log["indices"]
        or sum(v["changed"] for v in layers.values()) != log["changed"]
    ):
        raise ValueError("Different archived switch policy")
    for k, row in child.items():
        if k not in bank.matrices:
            continue
        current = unpack_pair(row) if is_twin(row) else row
        if current.keys() != unrolled[k].keys() or any(
            not np.array_equal(v, unrolled[k][f]) for f, v in current.items()
        ):
            raise ValueError("Different coefficients on disk")
        if is_twin(row):
            old = parent[k]["mult"][HEAD:]
            val = row["mult"][HEAD:]
            layers[k].update(pairs=len(val), changed_pairs=int((val != old).sum()))
        layers[k]["changed_gains"] = int(
            (current["mult"] != bank.data("yplain")[k]["mult"]).sum()
        )
    if (
        len(layers),
        sum(v.get("pairs", 0) for v in layers.values()),
        sum(v["groups"] for v in layers.values()),
        sum(v["size"] for v in layers.values()),
    ) != (53, 251456, 506128, 12994160):
        raise ValueError("Missing hard grid")
    by_zone = {}
    history = []
    for z, m in zip(ZONES, trained(p).split("_")[:3], strict=True):
        recipe = bank.info(m)["recipe"]
        stat = read(ROOT / "bank" / m / "diagnostics.json")
        zone = [v for v in layers.values() if v["zone"] == z]
        totals = {
            k: sum(v.get(k, 0) for v in zone)
            for k in (
                "groups",
                "size",
                "changed",
                "up",
                "down",
                "pairs",
                "changed_pairs",
                "changed_gains",
            )
        }
        by_zone[z] = totals
        if (
            recipe["zone"],
            recipe["student"],
            recipe["mode"],
            recipe["batch"],
            recipe["threshold"],
            recipe["policy"],
            stat["fit"],
            stat["check"],
            stat["per_epoch"],
            stat["distinct_people"],
            stat["optimizer_steps"],
            stat["eligible"],
            stat["changed"],
        ) != (
            z,
            START,
            "v",
            32,
            THRESHOLD,
            p[1],
            people,
            490,
            people,
            people,
            steps,
            totals["groups"],
            totals["changed_gains"],
        ):
            raise ValueError(("Changed switch training", p, z))
        if len(stat["scans"]) != 4 or any(
            a or b <= 0 for a, b in stat["scans"].values()
        ):
            raise ValueError("Missing SS2D updates or saturated state")
        history.append((stat["retained"], stat["epochs"]))
    chosen, curve = history[0]
    if (
        not history[0] == history[1] == history[2]
        or len(curve) != 9
        or chosen != min(range(9), key=lambda i: curve[i]["objective"])
    ):
        raise ValueError("Different selection rule")
    return {
        "pool": 2048 if small else 8192,
        "variables": 1012256,
        "epochs": curve,
        "retained": chosen,
        "by_zone": by_zone,
        "layers": layers,
    }


def inventory():
    lock = verify()
    bank = SwitchBank()
    logs = {p: training(bank, p) for ps in BATCHES.values() for p in ps}
    if len({v["epochs"][0]["objective"] for v in logs.values()}) != 1:
        raise ValueError("Different starting scores")
    return {
        **summary(lock, records("holdout"), bundle, CONTROLS),
        "training": logs,
        "probe": read(ROOT / "probe.json"),
        "candidates": read(ROOT / "candidates.json"),
    }


def export(out):
    report = inventory()
    report["device"] = hardware(bundle, options)
    replay = collect()
    publish_results(out, report, experiment, NAME)
    matched = coupled(replay, out, (("switch", NAME),), len(pairs()))
    publish(out, "switch-cross", replay, matched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
