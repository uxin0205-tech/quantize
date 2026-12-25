"""Reconcile calibration, packed matrices, transfer-ready models and paired COCO AP."""

import argparse
import csv
from pathlib import Path

import numpy as np

from bitstorage import load_fields
from region_layout import ROOT as PROJECT
from region_layout import read, write

from .data import digest, study
from .m04_data import TAG
from .mirror_data import ROOT, ZONES, MirrorBank, identity, key, primary, singles, tuned
from .mirror_package import NAME, OUT, check_files, variants
from .mirror_paired import compare, get
from .mirror_study import read_data, result, verify
from .package import verify_bundle
from .storage import blocks


def packed(k):
    path = ROOT / "packed" / k
    return blocks(load_fields(path, read(path / "index.json")))


def fit_metrics(bank):
    stats = {}
    for b in (3, 4):
        fit = read(ROOT / f"fit{b}.json")
        if fit["identity"] != identity():
            raise ValueError("Changed fit inputs")
        for mode in "oxy":
            m = mode + str(b)
            path = ROOT / "bank" / m
            if fit["parameters"][m] != digest(path / "ints.npz"):
                raise ValueError("Changed training payload")
            diag = read(path / "diagnostics.json")
            data = packed(key(mode, b))
            if set(diag) != {
                bank.entries[t]["name"] for t, z in bank.matrices.items() if z in ZONES
            }:
                raise ValueError("Incomplete diagnostics")
            groups = {}
            for region in ZONES:
                rows = []
                for t, z in bank.matrices.items():
                    if z != region:
                        continue
                    r = diag[bank.entries[t]["name"]]
                    q = data[t]
                    size = q["mult"].size
                    if (r["region"], r["groups"], r["directions_bytes"]) != (
                        z,
                        size,
                        q["directions"].nbytes if "directions" in q else 0,
                    ):
                        raise ValueError("Direction count mismatch")
                    if mode == "x":
                        count = int(
                            np.unpackbits(
                                q["directions"].view(np.uint8), bitorder="little"
                            )[:size].sum()
                        )
                    elif mode == "y":
                        # The low bit of each little-endian index decides the parity.
                        low = np.unpackbits(
                            q["stream"].view(np.uint8), bitorder="little"
                        )[: size * r["span"] * b : b]
                        count = int((low.reshape(size, -1).sum(1) % 2).sum())
                    else:
                        count = 0
                    if r["reverse"] != count:
                        raise ValueError(
                            "Direction statistics differ from the delivered indices"
                        )
                    rows.append(r)
                sums = {
                    k: sum(r[k] for r in rows)
                    for k in (
                        "groups",
                        "reverse",
                        "positive",
                        "reverse_positive",
                        "rows",
                        "worse",
                        "changed_codes",
                        "changed_scales",
                        "directions_bytes",
                    )
                }
                groups[region] = {
                    "matrices": len(rows),
                    "coefficients": sum(r["groups"] * r["span"] for r in rows),
                    **sums,
                    "mean_relative_loss_pct": float(
                        np.mean([100 * (r["loss"] / r["initial"] - 1) for r in rows])
                    ),
                    "reverse_pct": 100 * sums["reverse"] / sums["groups"],
                    "reverse_given_positive_pct": 100
                    * sums["reverse_positive"]
                    / sums["positive"],
                    "reverse_other_pct": 100
                    * (sums["reverse"] - sums["reverse_positive"])
                    / (sums["groups"] - sums["positive"]),
                }
            if [
                sum(g[q] for g in groups.values())
                for q in ("matrices", "groups", "coefficients", "directions_bytes")
            ] != [53, 254672, 12994160, 31834 if mode == "x" else 0]:
                raise ValueError("Invalid calibration sizes")
            stats[m] = groups
    return stats


def changed(bank):
    """Only the multipliers in the first three zones are eligible for tuning."""
    summary = {}
    for m in "toxy":
        original, trained = key(m, 3), tuned(m)
        source, target = packed(original), packed(trained)
        if set(source) != set(target):
            raise ValueError("Different matrix inventory")
        counts = {z: {"changed": 0, "total": 0} for z in ZONES}
        for k, fields in source.items():
            if fields.keys() != target[k].keys():
                raise ValueError("Different field names")
            for field, v in fields.items():
                dst = target[k][field]
                if v.dtype != dst.dtype or v.shape != dst.shape:
                    raise ValueError("Representation changed")
                z = bank.matrices.get(k)
                if z in counts and field == "mult":
                    counts[z]["changed"] += int((v != dst).sum())
                    counts[z]["total"] += v.size
                elif not np.array_equal(v, dst):
                    raise ValueError(("Non-multiplier changed", k, field))
        root = study(TAG) if m == "t" else ROOT
        for z, method in zip(ZONES, trained.split("_")[:3], strict=True):
            d = root / "bank" / method
            spec = read(d / "spec.json")["recipe"]
            log = read(d / "diagnostics.json")
            if (
                spec["student"],
                spec["seed"],
                spec["epochs"],
                spec["mode"],
                spec["zone"],
            ) != (original, 1221, 8, "v", z) or (log["changed"], log["eligible"]) != (
                counts[z]["changed"],
                counts[z]["total"],
            ):
                raise ValueError("Inconsistent tuning records")
        if sum(v["total"] for v in counts.values()) != 254672:
            raise ValueError("Missing multipliers")
        summary[trained] = {
            "parent": original,
            "by_region": counts,
            "history": {k: log[k] for k in ("retained", "fit", "check", "epochs")},
        }
    return summary


def inventory():
    lock = verify()
    records = read_data("dev", primary() + list(singles()))
    confirm = read_data("holdout", primary())
    bank = MirrorBank()
    digest_zip = verify_bundle(NAME, OUT)
    check_files(OUT / NAME, lock["records"])
    audit = read(ROOT / "precision.json")
    if set(audit["cases"]) != set(variants()) or any(
        v["floating_operand_types"] for v in audit["triton_cubin"].values()
    ):
        raise ValueError("Incomplete precision test")
    for profile, k in variants().items():
        test = audit["cases"][profile]
        if (
            test["payload_sha256"] != records[k]["payload_sha256"]
            or not test["first_equals_fixture"]
            or any(a[0] for a in test["scans"])
            or not set(test["kernels"]) <= set(audit["triton_cubin"])
        ):
            raise ValueError("Precision audit does not match")
    names = {k: name for name, k in variants().items()}
    rows = {
        k: {
            "key": k,
            "profile": names.get(k),
            "model_bytes": r["model_bytes"],
            "mean_index_bits": r["matrix_mean_bits"],
            "dev_AP": r["metrics"]["AP"],
            "holdout_AP": confirm[k]["metrics"]["AP"] if k in confirm else None,
            "dev_saturations": r["saturations"],
            "holdout_saturations": confirm[k]["saturations"] if k in confirm else None,
            "payload_sha256": r["payload_sha256"],
        }
        for k, r in records.items()
    }
    first = primary()[0]
    return {
        "source": {
            "lock": digest(ROOT / "locked.json"),
            "archive": digest_zip,
            "identity": identity(),
        },
        "sample": {
            "development": records[first]["data"],
            "holdout": confirm[first]["data"],
        },
        "calibration": fit_metrics(bank),
        "training": changed(bank),
        "profiles": variants(),
        "precision": audit,
        "rows": rows,
    }


def export(out):
    doc = inventory()
    paired = read(ROOT / "paired.json")
    if compare({k: get(k) for k in primary()}) != paired:
        raise ValueError("Different image-paired results")
    doc["paired"] = paired
    for k, row in doc["rows"].items():
        final = result(k) if k in doc["profiles"].values() else None
        metrics = final["scores"] if final else {}
        for field, metric in (
            ("AP", "AP"),
            ("AP50", "AP .5"),
            ("AP75", "AP .75"),
            ("AP_M", "AP (M)"),
            ("AP_L", "AP (L)"),
            ("AR", "AR"),
        ):
            row[field] = metrics.get(metric)
        row["saturations"] = (
            sum(v[0] for v in final["scan_saturations_updates"]) if final else None
        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "m04-mirror-results.json", doc)
    contrasts = [
        {
            "comparison": name,
            "candidate": r["candidate"],
            "control": r["control"],
            "delta": r["delta"],
            "low95": r["paired_percentile_95"][0],
            "high95": r["paired_percentile_95"][1],
        }
        for name, r in paired["differences"].items()
    ]
    for name, items in (
        ("scores", list(doc["rows"].values())),
        ("contrasts", contrasts),
    ):
        with (out / f"m04-mirror-{name}.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    print(
        "Verified",
        len(doc["rows"]),
        "development settings,",
        len(doc["profiles"]),
        "packaged models,",
        len(contrasts),
        "paired contrasts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
