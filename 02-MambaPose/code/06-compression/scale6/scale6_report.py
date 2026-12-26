"""Verify the 5 MB experiment, the nested ablation and the measured device costs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from bitstorage import load_fields
from region_layout import ROOT as PROJECT
from region_layout import read, write

from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .package import verify_bundle
from .resident_build import OUT
from .resident_report import assemble, layout_bytes
from .scale6_codec import unpack_byte, values
from .scale6_data import PARENTS, ROOT, ScaleBank, child, compressed, origin
from .scale6_design import ARCHIVE, SIZES, jobs, labels, primary
from .scale6_measure import options
from .scale6_nested import INHERIT
from .scale6_package import NAME, bundle
from .scale6_paired import compare, get
from .scale6_snap import LEGAL, optimal, snap
from .scale6_study import confirm, verify
from .storage import blocks
from .two_study import result


def matrices(k):
    path = origin(k) / "packed" / k
    return blocks(load_fields(path, read(path / "index.json")))


def adjustments(a, b, bank, compressed=False):
    z = {v: {"groups": 0, "changed": 0} for v in ("backbone", "ss2d", "transformer")}
    if a.keys() != b.keys():
        raise ValueError("Tensor names differ")
    for k, v in a.items():
        r = b[k]
        zone = bank.matrices.get(k)
        if compressed and zone == "backbone":
            r = unpack_byte(r)
        if r.keys() != v.keys():
            raise ValueError("Unexpected fields")
        for name, x in v.items():
            y = r[name]
            if x.dtype != y.dtype or x.shape != y.shape:
                raise ValueError("Array shape changed")
            if zone in z and name == "mult":
                z[zone]["changed"] += int((x != y).sum())
                z[zone]["groups"] += len(x)
                if compressed and zone != "backbone" and (x != y).any():
                    raise ValueError("Changed another zone")
            elif not np.array_equal(x, y):
                raise ValueError(("Changed non-scale value", k, name))
    return z


def training(bank, size):
    doc = {}
    for prefix, initial in jobs(size).items():
        k = child(prefix)
        counts = adjustments(matrices(initial), matrices(k), bank)
        large = size == "large"
        logs = []
        for zone, m in zip(counts, k.split("_")[:3], strict=True):
            r = read(ROOT / "bank" / m / "diagnostics.json")
            meta = read(ROOT / "bank" / m / "spec.json")["recipe"]
            if (
                meta["student"],
                meta["zone"],
                meta["mode"],
                "auxiliary" in meta,
                r["eligible"],
                r["changed"],
            ) != (
                initial,
                zone,
                "v",
                prefix == "qr",
                counts[zone]["groups"],
                counts[zone]["changed"],
            ):
                raise ValueError(("Different trained multipliers", k, m))
            if (r["check"], r["fit"], r["optimizer_steps"], r["distinct_people"]) != (
                490,
                7619 if large else 1558,
                1912 if large else 392,
                7619 if large else 1558,
            ):
                raise ValueError("Different optimization setup")
            logs.append(r["epochs"])
        if not logs[0] == logs[1] == logs[2] or r["retained"] != min(
            range(9), key=lambda i: logs[0][i]["objective"]
        ):
            raise ValueError("Changed epoch selection")
        doc[prefix] = {
            "source": initial,
            "counts": counts,
            "fit": r["fit"],
            "check": r["check"],
            "steps": r["optimizer_steps"],
            "retained": r["retained"],
            "curve": logs[0],
            "auxiliary": meta.get("auxiliary"),
        }
    return doc


def tables(bank, prefix):
    parent = matrices(child(prefix))
    docs = {}
    hist = read(ROOT / f"table_{prefix}.json")["histogram"]
    original = np.array(hist["counts"])
    focus = np.array(hist["sensitivity"])
    for letter in ARCHIVE[prefix]:
        k = compressed(prefix, letter)
        path = ROOT / "bank" / k.split("_")[0]
        raw = matrices(k)
        changed = adjustments(parent, raw, bank, True)
        diag = read(path / "diagnostics.json")
        table = np.array(read(path / "spec.json")["recipe"]["table"])
        if letter == "u":
            expected = LEGAL[snap(np.linspace(1, 2032, 64), LEGAL)]
        else:
            expected = optimal(original if letter == "c" else focus)
        if not np.array_equal(table, expected) or len(diag) != 17:
            raise ValueError("Wrong 64 entry palette")
        for name, r in diag.items():
            v = raw[name]
            if (
                not np.array_equal(values(v["palette"]), table)
                or r["cost"] > r["start"] + 1e-10
            ):
                raise ValueError("Bad lattice or residual")
        counts = {
            k: sum(r[k] for r in diag.values())
            for k in ("groups", "changed", "scale_sse", "reassigned", "improved_rows")
        }
        if (
            counts["groups"] != 452976
            or counts["changed"] != changed["backbone"]["changed"]
        ):
            raise ValueError("Multiplier counts differ")
        docs[letter] = {
            **counts,
            "palette": table.tolist(),
            "mean_relative_error": float(np.mean([r["cost"] for r in diag.values()])),
            "parent": child(prefix),
            "key": k,
            "per_matrix": diag,
        }
    return docs


def nested(bank):
    original = matrices(PARENTS["original"])
    diagnostics = {}
    for method, m in INHERIT.items():
        rows = read(ROOT / "bank" / m / "diagnostics.json")
        packet = matrices(labels()[method])
        if len(rows) != 17 or sum(r["groups"] for r in rows.values()) != 452976:
            raise ValueError("Nested group count")
        for k, r in rows.items():
            if (
                r["worst_increase"] > 0
                or r["final"] > r["parent"]
                or r["original"] % r["span"]
                or not np.array_equal(packet[k]["shift"], original[k]["shift"])
            ):
                raise ValueError("Lost the parent reconstruction")
            if (
                method == "feedback"
                and r["final"] > diagnostics["proposal"]["per_matrix"][k]["final"]
            ):
                raise ValueError("Changed a row for the worse")
            if not np.array_equal(original[k]["alphabet"], packet[k]["alphabet"]):
                raise ValueError("Changed region codebook")
            if method == "scale" and (
                r["grid_updates"]
                or r["selector_updates"]
                or not np.array_equal(packet[k]["stream"], original[k]["stream"])
            ):
                raise ValueError("Changed the scale-only control")
        counts = {
            k: sum(r[k] for r in rows.values())
            for k in (
                "rows",
                "improved",
                "groups",
                "scale_updates",
                "grid_updates",
                "selector_updates",
            )
        }
        diagnostics[method] = {
            **counts,
            "mean_matrix_reduction_pct": float(
                np.mean([100 * (1 - r["final"] / r["parent"]) for r in rows.values()])
            ),
            "per_matrix": {
                k: {**r, "name": bank.entries[k]["name"]} for k, r in rows.items()
            },
        }
    return diagnostics


def inventory():
    lock = verify()
    dev = lock["records"]
    hold = confirm()
    b = ScaleBank()
    training_results = {}
    for size in SIZES:
        training_results.update(training(b, size))
    reductions = {k: tables(b, k) for k in ARCHIVE}
    rows = {}
    for name, k in {**labels(), **PARENTS}.items():
        r = dev[k]
        rows[name] = {
            "name": name,
            "key": k,
            "study": "original"
            if name in PARENTS
            else "scale"
            if name in primary()
            else "nested",
            "model_bytes": r["model_bytes"],
            "under_5_MB": r["model_bytes"] <= 5_000_000,
            "saved_pct": 100 * (1 - r["model_bytes"] / dev[BASE]["model_bytes"]),
            "mean_index_bits": r["matrix_mean_bits"],
            "development_AP": r["metrics"]["AP"],
            "holdout_AP": hold[k]["metrics"]["AP"],
            "development_clips": r["saturations"],
            "holdout_clips": hold[k]["saturations"],
            "payload_sha256": r["payload_sha256"],
        }
    return {
        "lock": digest(ROOT / "locked.json"),
        "development": dev[BASE]["data"],
        "holdout": hold[BASE]["data"],
        "models": lock["models"],
        "controls": PARENTS,
        "rows": rows,
        "training": training_results,
        "quantization": reductions,
        "nested": nested(b),
    }


def hardware():
    bundle.check(OUT / NAME, verify())
    archive = verify_bundle(NAME, OUT)
    verified = read(ROOT / "verified.json")
    if (
        (verified["batch"], verified["real"], verified["rgb"])
        != (4, 11, read(study(TAG) / "secondary/cli.json")["rgb_sha256"])
        or set(verified["cases"]) != set(labels())
        or verified["package"] != digest(OUT / NAME / "SHA256SUMS")
    ):
        raise ValueError("Different device experiment")
    if any(v["floating_operand_types"] for v in verified["triton_cubin"].values()):
        raise ValueError("Review device precision")
    for label, name in labels().items():
        r = verified["cases"][label]
        w = r["weights"]
        raw = matrices(name)
        size, head = layout_bytes(TAG, OUT / NAME, label)
        side = sum(x.get("choice", np.empty(0)).size for x in raw.values())
        head += sum(x.get("palette", np.empty(0)).size for x in raw.values())
        if (
            (r["key"], r["probe"]["product_calls"], r["probe"]["product_outputs"])
            != (name, 78, 4 * 7010824)
            or (w["device_bytes"], w["book_bytes"], w["selector_bytes"])
            != (size + head + side, head, side)
            or any(a for a, _ in r["scans"])
        ):
            raise ValueError(("Joint byte cost mismatch", label))
    return assemble(verified, read(ROOT / "benchmark.json"), options(), archive)


def export(out):
    report = inventory()
    report["device"] = hardware()
    matched = read(ROOT / "paired.json")
    lock = verify()
    if matched != compare({k: get(k) for k in lock["records"]}, lock):
        raise ValueError("Recomputed paired AP differs")
    report["paired"] = matched
    for name, row in report["rows"].items():
        k = row["key"]
        r = (
            result(k, root=origin(k))
            if k not in PARENTS.values()
            else read(origin(k) / "formal" / k / "coco/scores.json")["results"]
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
    write(out / "m04-scale6-results.json", report)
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
        with (out / f"m04-scale6-{name}.csv").open(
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
