"""Tie changing-input CUDA graph measurements to the same strict kernel ledger."""

import argparse
import csv
from pathlib import Path

import numpy as np

from region_layout import ROOT, read, write

from .data import digest
from .graph_measure import row_id
from .integer_report import compiler
from .machine import require_integer
from .strict_source import path, validated


def compare(tag):
    base = path(tag)
    directory = base / "graph"
    tests = read(directory / "checks.json")
    timing = read(directory / "timing.json")
    proof = read(base / "verified.json")
    identity = tests["identity"]
    original_m04 = (
        tag == "m04"
        and digest(directory / "checks.json")
        == "a7f772bfc9c8ff126956eb2659495aede0bd68e2a9b02a4fc6e7edecb8470f1a"
    )
    if (
        identity != timing["identity"]
        or identity["strict"] != validated(tag)
        or identity["standard"] != proof["parent"]
        or identity["proof"] != digest(base / "verified.json")
        or identity["runtime"] != digest(Path(__file__).with_name("graph_replay.py"))
        or (
            not original_m04
            and identity["experiment"]
            != digest(Path(__file__).with_name("graph_measure.py"))
        )
        or timing["checks"] != digest(directory / "checks.json")
        or (timing["warmup"], timing["samples"]) != (6, 48)
    ):
        raise ValueError("Different graph identity or benchmark procedure")
    rows = []
    all_entries = set()
    compiled = set()
    integer = set()
    for name, profile in proof["cases"].items():
        for n in (1, 8):
            original = None
            for strict in (True, False):
                key = row_id(name, strict, n)
                all_entries.add(key)
                tested = tests["profiles"][key]
                result = timing["profiles"][key]
                count = tested["passes"]
                codes = set(tested["kernels"])
                compiled.update(codes)
                if strict:
                    extra = tested.get("additional", {})
                    if codes - set(profile["kernels"]) != set(extra):
                        raise ValueError("Different strict graph machine code")
                    if extra:
                        if (
                            tag != "s16"
                            or n != 1
                            or tested["canvases"]
                            != [[1, 3, 384, 640], [1, 3, 384, 672]]
                        ):
                            raise ValueError("Unexpected additional graph")
                        require_integer(extra)
                    integer.update(codes)
                if (
                    not codes
                    or tested["batch"] != n
                    or tested["capture_ops"] <= 0
                    or tested["output_elements"] <= 0
                    or count != (7 if n == 1 else 5)
                    or len(tested["digest"]) != count
                    or tested["digest"][0] != tested["digest"][-1]
                    or (n == 1 and tested["digest"][0] != profile["outputs"]["one"])
                    or any(q or r < 1 for q, r in tested["scans"])
                ):
                    raise ValueError(("Incomplete graph trial", key))
                if original is not None and original != tested["digest"]:
                    raise ValueError("Different results")
                original = tested["digest"]
                record = {
                    "profile": name,
                    "strict": strict,
                    "batch": n,
                    "capture_ms": result["graph_ms_to_capture"],
                    "persistent_bytes": result["pool_allocated"],
                    "output_elements": tested["output_elements"],
                }
                for m in ("eager", "graph"):
                    t = result[m]
                    a = np.array(t["samples_ms"])
                    if (
                        len(a) != 48
                        or not np.isfinite(a).all()
                        or min(a) <= 0
                        or np.median(a) != t["median_ms"]
                        or t["transient"] <= 0
                    ):
                        raise ValueError("Timing mismatch")
                    record[m + "_ms"] = t["median_ms"]
                    record[m + "_extra_bytes"] = t["transient"]
                    record[m + "_p10_ms"], record[m + "_p90_ms"] = map(
                        float, np.percentile(a, [10, 90])
                    )
                record["ratio"] = record["eager_ms"] / record["graph_ms"]
                diff = np.array(result["eager"]["samples_ms"]) - np.array(
                    result["graph"]["samples_ms"]
                )
                record["paired_median_ms"] = float(np.median(diff))
                record["faster_pairs"] = int(np.count_nonzero(diff > 0))
                rows.append(record)
    if (
        all_entries != set(tests["profiles"])
        or all_entries != set(timing["profiles"])
        or compiled != set(tests["triton_cubin"])
    ):
        raise ValueError("Unexpected graph entries")
    return {
        "identity": identity,
        "rows": rows,
        "strict_kernels": len(integer),
        "compiler": compiler(tests["triton_cubin"]),
        "timing": timing,
        "verification": tests,
    }


def export(tag, out):
    report = compare(tag)
    out.mkdir(parents=True, exist_ok=True)
    write(out / (tag + "-graph.json"), report)
    with (out / (tag + "-graph.csv")).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=report["rows"][0].keys())
        w.writeheader()
        w.writerows(report["rows"])
    print(tag, len(report["rows"]), "graph timing comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("m04", "s16"))
    p.add_argument("--out", type=Path, default=ROOT / "docs")
    a = p.parse_args()
    export(a.tag, a.out)
