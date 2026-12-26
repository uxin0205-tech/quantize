"""Check every stream size and time byte-exact CPU restoration independently of GPU latency."""

import argparse
import csv
import platform
import statistics
import time
import zlib
from pathlib import Path

import numpy as np

from region_layout import ROOT, read, write

from .m04_data import receipt
from .package import verify_bundle
from .resident_build import OUT
from .stream_decode import recover
from .stream_fit import read_model, sources
from .stream_package import base, summary, verified


def measured(tag, name, trial):
    original = read_model(sources(tag)[name])
    stream = (base(tag) / name / "model.qms").read_bytes()
    label = summary(tag, name)
    if trial != label["bytes"] or len(stream) != trial:
        raise ValueError("Changed stream")
    if recover(stream) != original:
        raise ValueError("Warmup mismatch")
    times = []
    for _ in range(7):
        start = time.perf_counter_ns()
        files = recover(stream)
        times.append(time.perf_counter_ns() - start)
        if files != original:
            raise ValueError("Model bytes changed")
        del files
    return {"bytes": trial, "sha256": label["sha256"], "times_ns": times}


def bench(tag):
    name = tag + "-stream"
    package = verify_bundle(name, OUT)
    folder = OUT / name
    verified(tag, folder)
    timings = {}
    for label in sources(tag):
        size = (folder / "models" / (label + ".qms")).stat().st_size
        row = measured(tag, label, size)
        print(
            label, size, round(statistics.median(row["times_ns"]) / 1e6, 2), flush=True
        )
        timings[label] = row
    receipt(
        base(tag) / "timing.json",
        {
            "package": package,
            "cpu": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "zlib": zlib.ZLIB_RUNTIME_VERSION,
            "models": timings,
        },
    )


def report(tag):
    name = tag + "-stream"
    folder = OUT / name
    package = verify_bundle(name, OUT)
    book = verified(tag, folder)
    t = read(base(tag) / "timing.json")
    if t["package"] != package or set(t["models"]) != set(sources(tag)):
        raise ValueError("Missing timing results")
    records = {}
    rows = []
    w8 = summary(tag, "w8")
    for label, source in sources(tag).items():
        record = summary(tag, label)
        detail = record["rows"][record["choice"]]
        timing = t["models"][label]
        original = read_model(source)
        values = timing["times_ns"]
        if (
            timing["bytes"] != record["bytes"]
            or timing["sha256"] != record["sha256"]
            or len(values) != 7
            or min(values) <= 0
            or sum(map(len, original.values())) != record["original"]
        ):
            raise ValueError(("Changed reference or costs", label))
        for series in record["rows"].values():
            if (
                sum(series[k] for k in ("metadata", "code_stream", "scale_stream"))
                != series["total"]
            ):
                raise ValueError("Unexplained overhead")
        data = read(source / "index.json")
        rows.append(
            {
                "name": label,
                "key": "_".join(data["region_policy"].values()),
                "raw": record["original"],
                "deflate_separate": sum(
                    len(zlib.compress(v, 9)) for v in original.values()
                ),
                "qms": record["bytes"],
                "metadata": detail["metadata"],
                "scale_stream": detail["scale_stream"],
                "code_stream": detail["code_stream"],
                "choice": record["choice"],
                "reduction_pct": 100 * (1 - record["bytes"] / record["original"]),
                "vs_origin_w8_pct": 100 * (1 - record["bytes"] / w8["original"]),
                "vs_encoded_w8_pct": 100 * (1 - record["bytes"] / w8["bytes"]),
                "restore_ms": statistics.median(values) / 1e6,
                "sha256": record["sha256"],
                "restored_sha256": data["payload_sha256"],
            }
        )
        records[label] = record
    return {
        "tag": tag,
        "manifest": book,
        "archive": package,
        "rows": rows,
        "timing": t,
        "experiments": records,
        "verified": read(base(tag) / "verified.json"),
    }


def export(tag, out):
    d = report(tag)
    out.mkdir(exist_ok=True, parents=True)
    write(out / (tag + "-stream.json"), d)
    with (out / (tag + "-stream.csv")).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=d["rows"][0].keys())
        w.writeheader()
        w.writerows(d["rows"])
    print(tag, len(d["rows"]), len(d["verified"]["profiles"]), "profiles")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("m04", "s16"))
    p.add_argument("--out", type=Path, default=ROOT / "docs")
    p.add_argument("--bench", action="store_true")
    a = p.parse_args()
    if a.bench:
        bench(a.tag)
    else:
        export(a.tag, a.out)
