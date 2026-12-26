"""Check GPU bitstream tests, reconcile released fixtures, and tabulate CUDA allocations."""

import argparse
import csv
import hashlib
from math import prod
from pathlib import Path

import numpy as np

from region_layout import ROOT, read, region, write

from .data import digest, study
from .package import verify_bundle
from .resident_build import OUT, stage, verify_files
from .resident_measure import choices


def compare_real(root, rows, rgb):
    cli = read(root / "secondary/cli.json")
    if cli["rgb_sha256"] != rgb:
        raise ValueError("Unexpected real-crop sample")
    for is_input in (False, True):
        base = root / ("secondary/video" if is_input else "transfer_video")
        if read(base / "results.json")["prediction_digest"] != digest(
            base / "predictions.npz"
        ):
            raise ValueError("Reference changed")
        with np.load(base / "predictions.npz", allow_pickle=False) as values:
            for name, row in rows.items():
                if name.startswith("inputs_") != is_input:
                    continue
                profile = name.removeprefix("inputs_") if is_input else row["key"]
                reference = {
                    d: hashlib.sha256(
                        values[profile + "__" + d][cli["locations"]].tobytes()
                    ).hexdigest()
                    for d in ("xy", "score", "selected")
                }
                if reference != row["real"]["outputs"]:
                    raise ValueError(("Stored predictions differ", name))


def partitions_for(entry):
    if entry["name"].endswith((".x_proj_weight", ".dt_projs_weight")):
        return entry["shape"][0]
    return 1


def layout_bytes(tag, root, name):
    """Count byte tails separately for the physical matrix or direction."""
    idx = read(root / "weights" / name / "index.json")
    arrays = {field: prod(shape) for field, _, shape in idx["arrays"]}
    size = book = 0
    for e in idx["entries"]:
        if region(tag, e) is None:
            continue
        prefix = e["key"] + "_"
        partitions = partitions_for(e)
        amount = arrays.get(prefix + "stream", arrays.get(prefix + "grid"))
        if amount is None or amount % partitions:
            raise ValueError(("Review directional byte boundaries", prefix))
        size += amount
        book += partitions * arrays.get(prefix + "alphabet", 0)
    return size, book


def checked(tag):
    root = study(tag)
    test = read(root / "resident/verified.json")
    source = stage(tag)
    if (
        test["package"] != digest(source / "SHA256SUMS")
        or (test["batch"], test["real"]) != (4, 11)
        or test["synthetic"]["rejected"] != 30
    ):
        raise ValueError("Stale packed-weight audit")
    options = choices(tag, source)
    prior = read(root / "precision.json")["cases"]
    keymap = {"balanced": tag + "/balanced", "compact": tag + "/compact"}
    if tag == "m04":
        keymap.update(
            small="m04/small",
            t3="m04-3338/base",
            qa="m04-3338/initial",
            qb="m04-3338/mixed",
        )
        other = read(root / "activation/precision.json")["cases"]
        keymap.update({"inputs_" + k: "inputs_" + k for k in other})
        prior.update({"inputs_" + k: v for k, v in other.items()})
        compare_real(root, test["cases"], test["rgb"])
    else:
        keymap.update(research="s16-6656/mixed")
    if set(test["cases"]) != set(options) or set(keymap) != (set(options) - {"w8"}):
        raise ValueError("Different packaged models")
    supported = {
        "torch." + k for k in ("bool", "uint8", "int8", "int16", "int32", "int64")
    }
    for k, v in test["cases"].items():
        name, key, act = options[k]
        w = v["weights"]
        bits = w["counts_by_bits"]
        count = sum(bits.values())
        if (
            (v["model"], v["key"], v["activation"]) != (name, key, act)
            or not set(v["torch_types"]) <= supported
            or not set(v["kernels"]) <= test["triton_cubin"].keys()
        ):
            raise ValueError("Mismatched verification record")
        if (
            count != w["coefficients"]
            or count != {"s16": 19835200, "m04": 13077468}[tag]
            or (w["device_bytes"] - w["book_bytes"], w["book_bytes"])
            != layout_bytes(tag, source, name)
            or (w["device_bytes"] - w["book_bytes"]) * 8
            < sum(int(b) * n for b, n in bits.items())
        ):
            raise ValueError("Unexplained device storage")
        if k != "w8" and (
            w["device_bytes"] >= count
            or v["probe"]["outputs"] != prior[keymap[k]]["output_hashes"]
        ):
            raise ValueError(("Output mismatch or missing storage benefit", k))
        if (w["products"], v["probe"]["product_calls"]) != {
            "s16": (153, 153),
            "m04": (75, 78),
        }[tag]:
            raise ValueError("Incomplete intermediate checks")
        if tag == "m04" and (
            v["probe"]["product_outputs"] != 4 * 7010824
            or any(c for c, _ in v["scans"])
        ):
            raise ValueError("Incomplete or saturated M04 trace")
    if any(v["floating_operand_types"] for v in test["triton_cubin"].values()):
        raise ValueError("Floating types in the compiled program")
    return test


def results(tag):
    doc = checked(tag)
    label = tag + "-resident"
    verify_files(tag, OUT / label)
    archive = verify_bundle(label, OUT)
    results = read(study(tag) / "resident/benchmark.json")
    if (
        results["package"] != doc["package"]
        or digest(OUT / label / "SHA256SUMS") != doc["package"]
        or (results["warmup"], results["samples"]) != (6, 48)
    ):
        raise ValueError("Benchmark did not use the published version")
    return assemble(doc, results, choices(tag, OUT / label), archive)


def assemble(doc, results, options, archive):
    if results["package"] != doc["package"] or (
        results["warmup"],
        results["samples"],
    ) != (6, 48):
        raise ValueError("Benchmark mismatch")
    rows = []
    data = results["models"]
    if set(data) != {
        k + mode for k in options for mode in ("_packed", "_expanded")
    } or set(options) != set(doc["cases"]):
        raise ValueError("Not all verified profiles were timed")
    for name in options:
        a, b = data[name + "_expanded"], data[name + "_packed"]
        w = doc["cases"][name]["weights"]
        if (a["grid_bytes"], b["grid_bytes"]) != (w["coefficients"], w["device_bytes"]):
            raise ValueError("Grid byte count mismatch")
        for batch in ("1", "8"):

            def stats(v):
                times = v["samples_ms"]
                if (
                    len(times) != 48
                    or min(times) <= 0
                    or v["additional_peak_bytes"] <= 0
                    or not np.allclose(
                        np.percentile(times, [10, 50, 90]),
                        [v["p10_ms"], v["median_ms"], v["p90_ms"]],
                        rtol=0,
                        atol=1e-12,
                    )
                ):
                    raise ValueError("Incomplete timing series")
                return v["median_ms"]

            ta, tb = stats(a[batch]), stats(b[batch])
            paired = np.asarray(b[batch]["samples_ms"]) - a[batch]["samples_ms"]
            rows.append(
                {
                    "profile": name,
                    "weight": options[name][1],
                    "activation": options[name][2] or "a8",
                    "batch": int(batch),
                    "expanded_grid_bytes": a["grid_bytes"],
                    "packed_grid_bytes": b["grid_bytes"],
                    "book_bytes": w["book_bytes"],
                    "expanded_resident_bytes": a["resident_bytes"],
                    "packed_resident_bytes": b["resident_bytes"],
                    "resident_saved_pct": 100
                    * (1 - b["resident_bytes"] / a["resident_bytes"]),
                    "expanded_additional_peak_bytes": a[batch]["additional_peak_bytes"],
                    "packed_additional_peak_bytes": b[batch]["additional_peak_bytes"],
                    "expanded_ms": ta,
                    "packed_ms": tb,
                    "time_change_pct": 100 * (tb / ta - 1),
                    "paired_median_ms": float(np.median(paired)),
                }
            )
    return {
        "verified": doc,
        "benchmark": results,
        "rows": rows,
        "archive_sha256": archive,
    }


def export(tag, dest):
    doc = results(tag)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / (tag + "-resident.json"), doc)
    with (dest / (tag + "-resident.csv")).open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(doc["rows"][0]))
        writer.writeheader()
        writer.writerows(doc["rows"])
    print(
        "Verified",
        len(doc["verified"]["cases"]),
        "profiles and",
        len(doc["rows"]),
        "timing pairs",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("s16", "m04"))
    p.add_argument("--out", type=Path, default=ROOT / "docs")
    args = p.parse_args()
    export(args.tag, args.out)
