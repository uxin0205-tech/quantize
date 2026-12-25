"""Shared bookkeeping for compact, paired multiplier layouts."""

import csv

import numpy as np

from bitstorage import load_fields
from region_layout import read, write

from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .package import verify_bundle
from .resident_build import OUT
from .resident_report import assemble, layout_bytes, partitions_for
from .storage import blocks
from .twin_codec import HEAD
from .twin_tune import is_twin
from .two_study import result


def summary(lock, hold, bundle, controls):
    dev = lock["records"]
    rows = {}
    for name, k in {**bundle.labels(), **controls}.items():
        x, y = dev[k], hold[k]
        rows[name] = {
            "name": name,
            "key": k,
            "study": "original" if name in controls else bundle.root.name,
            "model_bytes": x["model_bytes"],
            "under_4_MB": x["model_bytes"] <= 4000000,
            "saved_pct": 100 * (1 - x["model_bytes"] / dev[BASE]["model_bytes"]),
            "mean_index_bits": x["matrix_mean_bits"],
            "development_AP": x["metrics"]["AP"],
            "holdout_AP": y["metrics"]["AP"],
            "development_clips": x["saturations"],
            "holdout_clips": y["saturations"],
            "payload_sha256": x["payload_sha256"],
        }
    return {
        "lock": digest(bundle.root / "locked.json"),
        "development": dev[BASE]["data"],
        "holdout": hold[BASE]["data"],
        "models": bundle.labels(),
        "controls": controls,
        "rows": rows,
    }


def hardware(bundle, timed):
    bundle.check(OUT / bundle.name, bundle.verify())
    archive = verify_bundle(bundle.name, OUT)
    verified = read(bundle.root / "verified.json")
    if (
        (verified["batch"], verified["real"], verified["rgb"])
        != (4, 11, read(study(TAG) / "secondary/cli.json")["rgb_sha256"])
        or set(verified["cases"]) != set(bundle.labels())
        or verified["package"] != digest(OUT / bundle.name / "SHA256SUMS")
    ):
        raise ValueError("Different device experiment")
    if any(v["floating_operand_types"] for v in verified["triton_cubin"].values()):
        raise ValueError("Review device precision")
    for label, name in bundle.labels().items():
        r = verified["cases"][label]
        w = r["weights"]
        folder = bundle.root / "packed" / name
        raw = blocks(load_fields(folder, read(folder / "index.json")))
        idx = read(OUT / bundle.name / "weights" / label / "index.json")
        paths = {e["key"]: partitions_for(e) for e in idx["entries"]}
        size, head = layout_bytes(TAG, OUT / bundle.name, label)
        head += sum(HEAD * paths[q] for q, v in raw.items() if is_twin(v))
        side = sum(x.get("choice", np.empty(0)).size for x in raw.values())
        # The device counter is only emitted when decoding two-bit products.
        measured_side = w.get(
            "selector_bytes", 0 if "2" not in w["counts_by_bits"] else None
        )
        if (
            (r["key"], r["probe"]["product_calls"], r["probe"]["product_outputs"])
            != (name, 78, 4 * 7010824)
            or (w["device_bytes"], w["book_bytes"], measured_side)
            != (size + head + side, head, side)
            or any(a for a, _ in r["scans"])
        ):
            raise ValueError(("Joint byte cost mismatch", label))
    return assemble(verified, read(bundle.root / "benchmark.json"), timed(), archive)


def publish_results(out, report, query, name_base):
    matched = read(query.root / "paired.json")
    lock = query.verify()
    if matched != query.compare({k: query.get(k) for k in lock["records"]}, lock):
        raise ValueError("Recomputed paired AP differs")
    report["paired"] = matched
    for name, row in report["rows"].items():
        k = row["key"]
        r = (
            result(k, root=query.source(k))
            if k not in report["controls"].values()
            else read(query.source(k) / "formal" / k / "coco/scores.json")["results"]
        )
        for field, label in (
            ("AP", "AP"),
            ("AP50", "AP .5"),
            ("AP75", "AP .75"),
            ("AP_M", "AP (M)"),
            ("AP_L", "AP (L)"),
            ("AR", "AR"),
        ):
            row[field] = r["scores"][label]
        row["formal_clips"] = sum(x[0] for x in r["scan_saturations_updates"])
    out.mkdir(exist_ok=True, parents=True)
    write(out / f"{name_base}-results.json", report)
    pairs = [
        {
            "name": k,
            "candidate": r["candidate"],
            "control": r["control"],
            "delta": r["delta"],
            "low95": r["paired_percentile_95"][0],
            "high95": r["paired_percentile_95"][1],
        }
        for k, r in matched["differences"].items()
    ]
    for name, items in (
        ("scores", list(report["rows"].values())),
        ("contrasts", pairs),
    ):
        with (out / f"{name_base}-{name}.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    print(
        "Verified",
        len(report["rows"]),
        "cases and",
        len(pairs),
        "paired AP differences",
    )
