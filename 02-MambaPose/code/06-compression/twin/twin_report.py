"""Verify scale-code reconstruction, shared gradients and actual packed model size."""

import argparse
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read

from .paired_results import hardware, publish_results, summary
from .scale6_report import adjustments
from .twin_codec import HEAD, unpack_pair
from .twin_data import CONTROLS, ROOT, TUNES, TwinBank, labels
from .twin_measure import options
from .twin_package import NAME, bundle
from .twin_paired import experiment
from .twin_study import records, verify
from .twin_tune import SHARED, is_twin
from .two_data import trained


def expanded(rows):
    return {k: unpack_pair(f) if is_twin(f) else f for k, f in rows.items()}


def training(bank, prefix):
    base = labels()[TUNES[prefix]]
    out = trained(prefix)
    initial = bank.components(base)
    data = bank.components(out)
    changes = adjustments(expanded(initial), data, bank)
    layers = {}
    vars_count = 0
    candidate = out
    if prefix in SHARED:
        candidate = labels()[SHARED[prefix][1]]
        published = bank.components(candidate)
        check = adjustments(data, expanded(published), bank)
        if any(v["changed"] for v in check.values()):
            raise ValueError("Loss from folding shared table")
        for k, v in initial.items():
            if not is_twin(v):
                continue
            n = published[k]
            if not np.array_equal(v["mult"][HEAD:], n["mult"][HEAD:]):
                raise ValueError("Table entries reassigned in QAT")
            layers[k] = {
                "used": int(np.unique(n["mult"][HEAD:] & 63).size),
                "changed": int((v["mult"][:HEAD] != n["mult"][:HEAD]).sum()),
            }
    for k, v in initial.items():
        if bank.matrices.get(k) in changes:
            vars_count += HEAD if is_twin(v) else v["mult"].size
    logs = []
    for z, m in zip(changes, out.split("_")[:3], strict=True):
        diag = read(ROOT / "bank" / m / "diagnostics.json")
        if (
            diag["fit"],
            diag["check"],
            diag["optimizer_steps"],
            diag["distinct_people"],
            diag["eligible"],
            diag["changed"],
        ) != (1558, 490, 392, 1558, changes[z]["groups"], changes[z]["changed"]):
            raise ValueError(("Different optimization", prefix, z))
        logs.append((diag["epochs"], diag["retained"]))
    curve, retained = logs[0]
    if not logs[0] == logs[1] == logs[2] or retained != min(
        range(9), key=lambda i: curve[i]["objective"]
    ):
        raise ValueError("Different training curve")
    return {
        "key": candidate,
        "parent": base,
        "retained": retained,
        "curve": curve,
        "variables": vars_count,
        "counts": changes,
        "table_entries": layers,
    }


def calibration():
    s, h = (read(ROOT / "bank" / m / "diagnostics.json") for m in ("same2", "half2"))
    for k, row in h.items():
        left = s[k]
        if (
            row["parent"] != left["final"]
            or row["width"] * (1 + row["pairs"]) != left["width"]
            or row["groups"] != left["groups"] * (1 + row["pairs"])
            or any(
                v["final"] > v["parent"] or v["worst_increase"] > 0 for v in (left, row)
            )
        ):
            raise ValueError(("Invalid group split", k))
    return {"same": s, "half": h}


def encoding(bank, prefix):
    parent = bank.components(labels()["qh" if prefix else "half"])
    reports = {}
    for key in "ivmx":
        ref = labels()[prefix + key]
        selected = bank.components(ref)
        stats = read(ROOT / "bank" / ref.split("_")[0] / "diagnostics.json")
        changes = adjustments(parent, expanded(selected), bank)
        altered = 0
        for k, meta in stats.items():
            if not meta["pairs"]:
                if not np.array_equal(selected[k]["mult"], parent[k]["mult"]):
                    raise ValueError("Odd group exemption changed")
                continue
            ids = selected[k]["mult"][HEAD:] & 63
            if (
                ids.size != meta["pairs"]
                or np.unique(ids).size != meta["used"]
                or meta["worst"] > 0
                or meta["relative"] > meta["initial"] + 1e-14
                or np.any(np.diff(meta["lloyd"]) > 0)
            ):
                raise ValueError(("Wrong paired scale data", k))
            if key == "x":
                ref_m = bank.components(labels()[prefix + "m"])[k]["mult"]
                if (
                    not np.array_equal(ref_m[:HEAD], selected[k]["mult"][:HEAD])
                    or int((ids != (ref_m[HEAD:] & 63)).sum()) != meta["reassigned"]
                ):
                    raise ValueError("Cross-row refinement changed a center")
            altered += meta["changed"]
        if altered != sum(x["changed"] for x in changes.values()):
            raise ValueError("Changed scale count mismatch")
        reports[key] = stats
    return reports


def inventory():
    lock = verify()
    bank = TwinBank()
    hold = records("holdout")
    return {
        **summary(lock, hold, bundle, CONTROLS),
        "calibration": calibration(),
        "quantization": {"ptq": encoding(bank, ""), "qat": encoding(bank, "qh_")},
        "training": {p: training(bank, p) for p in TUNES},
    }


def export(out):
    report = inventory()
    report["device"] = hardware(bundle, options)
    publish_results(out, report, experiment, NAME)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
