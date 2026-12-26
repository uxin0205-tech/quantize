"""Verify four-value condition counts, frozen integer data, AP pairing and CUDA costs."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from bitstorage import load_fields, unpack
from region_layout import ROOT as PROJECT
from region_layout import read, write

from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .package import verify_bundle
from .resident_report import assemble, layout_bytes, partitions_for
from .storage import blocks
from .two_data import (
    METHODS,
    ROOT,
    ZONES,
    TwoBank,
    initial,
    labels,
    singles,
    trained,
    tuning,
)
from .two_measure import options
from .two_package import NAME, OUT, check
from .two_paired import EXTRA, compare, get
from .two_study import calibration, read_data, result, verify


def selector_summary():
    fit = calibration()
    bank = TwoBank()
    summary = {}
    for m, opts in METHODS.items():
        records = read(ROOT / "bank" / m / "diagnostics.json")
        fields = bank.data(m)
        entries = {z: [] for z in ZONES}
        for k, z in bank.matrices.items():
            if z not in entries:
                continue
            r = records[bank.entries[k]["name"]]
            value = fields[k]
            count = value["mult"].size
            n = len(opts)
            labels_local = (
                unpack(value["choice"], count, n.bit_length() - 1)
                if n > 1
                else np.zeros(count, dtype=int)
            )
            which = r["choices"]
            if (
                list(which["all"].values())
                != np.bincount(labels_local, minlength=n).tolist()
                or r["coefficients"] != count * r["span"]
                or r["selector_bytes"] != (count * (n.bit_length() - 1) + 7) // 8
            ):
                raise ValueError("Table selection differs from the fitted stream")
            if r["region"] != z or r["final"] > r["first"] + 1e-6:
                raise ValueError("Calibration quality mismatch")
            for a, b in (("positive", "negative_or_tie"), ("tail", "ordinary")):
                if Counter(which[a]) + Counter(which[b]) != Counter(which["all"]):
                    raise ValueError("Invalid partitions")
            entries[z].append(r)
        fields_total = {}
        for z, rows in entries.items():
            totals = {
                f: sum(r[f] for r in rows)
                for f in (
                    "coefficients",
                    "zero_coefficients",
                    "selector_bytes",
                    "rows",
                    "improved",
                )
            }
            totals["matrices"] = len(rows)
            totals["conditions"] = {
                name: {j: sum(r["choices"][name][j] for r in rows) for j in opts}
                for name in rows[0]["choices"]
            }
            totals["groups"] = sum(totals["conditions"]["all"].values())
            fields_total[z] = totals
        if [
            sum(q[t] for q in fields_total.values())
            for t in ("groups", "coefficients", "matrices")
        ] != [254672, 12994160, 53]:
            raise ValueError("Missing parameters")
        summary[m] = fields_total
    base = read(ROOT / "bank/dense2/diagnostics.json")
    for m, method in summary.items():
        records = read(ROOT / "bank" / m / "diagnostics.json")
        for z, totals in method.items():
            rel = [
                100 * (records[k]["final"] / r["final"] - 1)
                for k, r in base.items()
                if r["region"] == z
            ]
            totals["mean_relative_error_vs_dense2_pct"] = float(np.mean(rel))
    return {"book_statistics": fit["histograms"], "choices": summary}


def matrices(k):
    path = ROOT / "packed" / k
    return blocks(load_fields(path, read(path / "index.json")))


def tuning_audit():
    bank = TwoBank()
    out = {}
    for prefix, name in tuning().items():
        parent = initial()[name]
        child = trained(prefix)
        a, b = matrices(parent), matrices(child)
        if a.keys() != b.keys():
            raise ValueError("Different fields")
        counts = {z: {"changed": 0, "total": 0} for z in ZONES}
        for key, fields in a.items():
            if fields.keys() != b[key].keys():
                raise ValueError("New fields")
            for field, x in fields.items():
                y = b[key][field]
                if x.dtype != y.dtype or x.shape != y.shape:
                    raise ValueError("Precision changed during calibration")
                z = bank.matrices.get(key)
                if z in counts and field == "mult":
                    counts[z]["total"] += x.size
                    counts[z]["changed"] += int((x != y).sum())
                elif not np.array_equal(x, y):
                    raise ValueError(
                        (
                            "Changed index, table, selector or non-matrix field",
                            key,
                            field,
                        )
                    )
        for z, m in zip(ZONES, child.split("_")[:3], strict=True):
            rep = read(ROOT / "bank" / m / "diagnostics.json")
            spec = read(ROOT / "bank" / m / "spec.json")["recipe"]
            if counts[z] != {"changed": rep["changed"], "total": rep["eligible"]} or (
                spec["student"],
                spec["zone"],
                spec["mode"],
                spec["epochs"],
                rep["fit"],
                rep["check"],
            ) != (parent, z, "v", 8, 1558, 490):
                raise ValueError("Wrong scale tuning data")
        out[name] = {
            "parent": parent,
            "child": child,
            "multipliers": counts,
            "retained": rep["retained"],
            "epochs": rep["epochs"],
        }
    return out


def selector_bytes(index, fields):
    """Match two_device.take, which packs the last byte of each direction separately."""
    total = 0
    for entry in index["entries"]:
        data = fields.get(entry["key"], {})
        if "choice" not in data:
            continue
        parts = partitions_for(entry)
        groups = data["mult"].size
        bits = {8: 1, 16: 2}[data["alphabet"].size]
        if groups % parts or data["choice"].nbytes != (groups * bits + 7) // 8:
            raise ValueError(("Invalid selector layout", entry["name"]))
        total += parts * ((groups // parts * bits + 7) // 8)
    return total


def device():
    lock = verify()
    check(OUT / NAME, lock)
    archive = verify_bundle(NAME, OUT)
    doc = read(ROOT / "verified.json")
    if (
        (doc["batch"], doc["real"], doc["rgb"])
        != (4, 11, read(study(TAG) / "secondary/cli.json")["rgb_sha256"])
        or set(doc["cases"]) != set(labels())
        or doc["package"] != digest(OUT / NAME / "SHA256SUMS")
    ):
        raise ValueError("Unexpected two-bit deployment")
    if any(v["floating_operand_types"] for v in doc["triton_cubin"].values()):
        raise ValueError("Review kernel arithmetic")
    for k, name in labels().items():
        r = doc["cases"][k]
        w = r["weights"]
        size, head = layout_bytes(TAG, OUT / NAME, k)
        index = read(OUT / NAME / "weights" / k / "index.json")
        side = selector_bytes(index, matrices(name))
        if (
            (r["key"], r["probe"]["product_calls"], r["probe"]["product_outputs"])
            != (name, 78, 4 * 7010824)
            or (w["device_bytes"], w["book_bytes"], w["selector_bytes"])
            != (size + head + side, head, side)
            or any(a for a, _ in r["scans"])
        ):
            raise ValueError(("Device layout mismatch", k))
    return assemble(doc, read(ROOT / "benchmark.json"), options(), archive)


def inventory():
    lock = verify()
    dev = read_data("dev", [*labels().values(), *singles().values()])
    hold = read_data("holdout", labels().values())
    reference = read(study(TAG) / "dev" / (BASE + ".json"))["model_bytes"]
    rows = {}
    for name, k in {**labels(), **singles()}.items():
        r = dev[k]
        rows[name] = {
            "name": name,
            "key": k,
            "model_bytes": r["model_bytes"],
            "reduction_vs_w8_pct": 100 * (1 - r["model_bytes"] / reference),
            "mean_index_bits": r["matrix_mean_bits"],
            "dev_AP": r["metrics"]["AP"],
            "holdout_AP": hold[k]["metrics"]["AP"] if k in hold else None,
            "dev_saturations": r["saturations"],
            "holdout_saturations": hold[k]["saturations"] if k in hold else None,
            "payload_sha256": r["payload_sha256"],
        }
    return {
        "lock": digest(ROOT / "locked.json"),
        "models": lock["models"],
        "sample": {
            "dev": next(iter(dev.values()))["data"],
            "holdout": next(iter(hold.values()))["data"],
        },
        "calibration": selector_summary(),
        "training": tuning_audit(),
        "rows": rows,
    }


def export(out):
    doc = inventory()
    doc["device"] = device()
    matched = read(ROOT / "paired.json")
    if matched != compare({k: get(k) for k in [*labels().values(), *EXTRA.values()]}):
        raise ValueError("Paired AP changed")
    doc["paired"] = matched
    for name, r in doc["rows"].items():
        d = result(r["key"]) if name in labels() else None
        scores = d["scores"] if d else {}
        for field, key in (
            ("AP", "AP"),
            ("AP50", "AP .5"),
            ("AP75", "AP .75"),
            ("AP_M", "AP (M)"),
            ("AP_L", "AP (L)"),
            ("AR", "AR"),
        ):
            r[field] = scores.get(key)
        r["saturations"] = (
            sum(x[0] for x in d["scan_saturations_updates"]) if d else None
        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "m04-two-bit-results.json", doc)
    pairs = [
        {
            "name": name,
            "candidate": r.get("candidate") or " + ".join(r["plus"]),
            "control": r.get("control") or " + ".join(r["minus"]),
            "delta": r["delta"],
            "low95": r["paired_percentile_95"][0],
            "high95": r["paired_percentile_95"][1],
        }
        for typ in ("differences", "interactions")
        for name, r in matched[typ].items()
    ]
    for label, items in (
        ("scores", list(doc["rows"].values())),
        ("contrasts", pairs),
        ("device", doc["device"]["rows"]),
    ):
        with (out / f"m04-two-bit-{label}.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    print(
        "Verified",
        len(doc["rows"]),
        "development settings,",
        len(labels()),
        "packaged models,",
        len(pairs),
        "contrasts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
