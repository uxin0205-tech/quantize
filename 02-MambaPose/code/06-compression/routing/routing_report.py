"""Recalculate changes in six-bit pair assignments and couple them to measured accuracy."""

import argparse
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read

from .low_report import coupled, publish
from .paired_results import hardware, publish_results, summary
from .routing_baseline import STARTS
from .routing_data import BATCHES, CONTROLS, FIXED, ROOT, START, RoutingBank, labels
from .routing_measure import options
from .routing_package import NAME, bundle
from .routing_paired import experiment, pairs
from .routing_study import records, verify
from .routing_transfer import collect
from .scale6_report import adjustments
from .twin_codec import HEAD
from .twin_report import expanded
from .twin_tune import is_twin
from .two_data import trained


def training(bank, p):
    initial = STARTS.get(p, START)
    old = bank.components(initial)
    output = trained(p)
    data = bank.components(output)
    changes = adjustments(old, data, bank)
    small = p in BATCHES["small"]
    people = 1558 if small else 7619
    variables = sum(v["groups"] for v in changes.values())
    logs = []
    for z, m in zip(changes, output.split("_")[:3], strict=True):
        meta = bank.info(m)["recipe"]
        d = read(ROOT / "bank" / m / "diagnostics.json")
        if (
            meta["student"],
            meta["zone"],
            meta["mode"],
            meta["batch"],
            d["eligible"],
            d["changed"],
            d.get("projection"),
        ) != (
            initial,
            z,
            "v",
            32,
            changes[z]["groups"],
            changes[z]["changed"],
            None if p in FIXED else p[1],
        ):
            raise ValueError(("Unexpected optimization", p, z))
        if (
            (
                d["fit"],
                d["check"],
                d["per_epoch"],
                d["optimizer_steps"],
                d["distinct_people"],
            )
            != (people, 490, people, 392 if small else 1912, people)
            or len(d["scans"]) != 4
            or any(a or b <= 0 for a, b in d["scans"].values())
        ):
            raise ValueError(("Different training schedule or saturation", p))
        logs.append((d["epochs"], d["retained"]))
    curve, retained = logs[0]
    if (
        not logs[0] == logs[1] == logs[2]
        or len(curve) != 9
        or retained != min(range(9), key=lambda i: curve[i]["objective"])
    ):
        raise ValueError("Different retained epoch")
    report = {
        "parent": initial,
        "key": output,
        "counts": changes,
        "variables": variables,
        "fit": people,
        "steps": d["optimizer_steps"],
        "curve": curve,
        "retained": retained,
    }
    if initial != START:
        return report
    k = p + "x2"
    candidate = "_".join([k] * 3 + ["w8"])
    ref = bank.components(CONTROLS["qh_x"])
    now = bank.components(candidate)
    if any(v["changed"] for v in adjustments(data, expanded(now), bank).values()):
        raise ValueError("Training and deployment differ")
    diagnostic = read(ROOT / "bank" / k / "diagnostics.json")
    layers = {}
    for key, raw in ref.items():
        if not is_twin(raw):
            continue
        before = raw["mult"]
        after = now[key]["mult"]
        tab = int((before[:HEAD] != after[:HEAD]).sum())
        words = before[HEAD:].view(np.uint8)
        new = after[HEAD:].view(np.uint8)
        if np.any((words ^ new) & 192):
            raise ValueError("Unexpected weight table switch")
        diff = int((words != new).sum())
        use = int(np.unique(new & 63).size)
        if p == "rt":
            if diff or diagnostic[key] != {"used": use, "changed": tab}:
                raise ValueError("Changed a shared assignment")
        elif tab or diagnostic["layers"][key] != {
            "pairs": len(words),
            "changed": diff,
            "used": use,
        }:
            raise ValueError("Different six-bit reassignments")
        layers[key] = {
            "zone": bank.matrices[key],
            "used": use,
            "pairs": len(words),
            "changed_indices": diff,
            "changed_table": tab,
        }
    if (
        len(layers) != 46
        or sum(r["pairs"] for r in layers.values()) != 251456
        or variables != 506128
    ):
        raise ValueError("Incorrect table coverage")
    if p == "rt":
        report["variables"] = variables - 2 * 251456 + HEAD * len(layers)
    else:
        v = diagnostic["projection"]
        if (
            v["blocks"] != 123424
            or not 0 <= v["improved"] <= v["blocks"]
            or not 0 <= v["coupled"] <= v["separate"] + 1e-5
            or not 0 <= v["changed_indices"] <= 2 * v["blocks"]
        ):
            raise ValueError("Check coupled four-half error")
        report["local_cost"] = v
    report.update(key=candidate, layers=layers)
    return report


def compressed(bank):
    x = labels()["half_large_x"]
    parent = bank.components(labels()["half_large"])
    data = bank.components(x)
    changes = adjustments(parent, expanded(data), bank)
    log = read(ROOT / "bank/rlx2/diagnostics.json")
    for key, d in log.items():
        if not d["pairs"]:
            if not np.array_equal(parent[key]["mult"], data[key]["mult"]):
                raise ValueError("Changed unsplittable entry")
            continue
        ids = data[key]["mult"][HEAD:] & 63
        if (
            (d["pairs"], d["used"]) != (len(ids), np.unique(ids).size)
            or d["worst"] > 0
            or d["relative"] > d["initial"] + 1e-14
            or np.any(np.diff(d["lloyd"]) > 0)
        ):
            raise ValueError("Cross-group search failed")
    if sum(r["changed"] for r in changes.values()) != sum(
        d.get("changed", 0) for d in log.values()
    ):
        raise ValueError("Multiplier count changed")
    return log


def inventory():
    lock = verify()
    bank = RoutingBank()
    plans = (*FIXED, *BATCHES["small"], *BATCHES["large"])
    logs = {p: training(bank, p) for p in plans}
    if set(labels().values()) != {v["key"] for v in logs.values()} | {
        labels()["half_large_x"]
    }:
        raise ValueError("Different published training arms")
    if (
        len(
            {
                logs[p]["curve"][0]["objective"]
                for p in plans
                if logs[p]["parent"] == START
            }
        )
        != 1
    ):
        raise ValueError("Initial forward pass changed")
    return {
        **summary(lock, records("holdout"), bundle, CONTROLS),
        "training": logs,
        "quantization": compressed(bank),
        "probe": read(ROOT / "probe.json"),
    }


def export(out):
    report = inventory()
    report["device"] = hardware(bundle, options)
    replay = collect()
    publish_results(out, report, experiment, NAME)
    matched = coupled(replay, out, (("routing", NAME),), len(pairs()))
    publish(out, "routing-cross", replay, matched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
