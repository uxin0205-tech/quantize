"""Verify reconstructed model bytes and compare container sizes and CPU restoration times."""

import argparse
import csv
import platform
import time
import zlib
from pathlib import Path

import numpy as np

from region_layout import ROOT, read, write

from .ans_decoder import recover
from .ans_fit import cases
from .ans_package import OUT, inspect
from .data import digest, study
from .m04_data import receipt
from .package import verify_bundle


def measure(tag):
    study_root = study(tag)
    name = tag + "-ans"
    archive = verify_bundle(name, OUT)
    scores = {t: read(study_root / "ans" / t / "scores.json") for t in cases(tag)}
    inspect(tag, OUT / name, scores)
    path = study_root / "ans" / "timing.json"
    if path.exists():
        record = read(path)
        if record["zip"] != archive or set(record["rows"]) != set(scores):
            raise ValueError("Timing record from another archive")
        return scores, record
    rows = {}
    for tier, score in scores.items():
        folder = OUT / name / "weights" / tier
        header = read(folder / "index.json")
        original = (study_root / "packed" / score["key"] / "weights.bin").read_bytes()
        coded = (folder / "weights.ans").read_bytes()
        direct = zlib.compress(original, 9)
        if (
            len(direct) != score["deflate_bytes"]
            or digest(folder / "weights.ans")
            != score["cases"][score["best"]]["encoded_sha256"]
        ):
            raise ValueError("Changed codec or payload")
        readers = {
            "rans": lambda h=header, b=coded: recover(b, h),
            "deflate": lambda b=direct: zlib.decompress(b),
        }
        timings = {method: [] for method in readers}
        for j in range(8):
            for label in list(readers) if j % 2 else list(readers)[::-1]:
                start = time.perf_counter_ns()
                body = readers[label]()
                stop = time.perf_counter_ns()
                if body != original:
                    raise ValueError("Code stream could not be restored")
                del body
                if j:
                    timings[label].append(stop - start)
        rows[tier] = timings
        print(
            "CPU restore",
            tier,
            *(round(np.median(v) / 1e6, 2) for v in timings.values()),
            flush=True,
        )
    out = {
        "zip": archive,
        "machine": platform.machine(),
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "rows": rows,
    }
    receipt(path, out)
    return scores, out


def export(tag, directory):
    scores, log = measure(tag)

    def size(t):
        return scores[t]["cases"][scores[t]["best"]]["model_bytes"]

    rows = []
    for tier, rec in scores.items():
        actual = size(tier)
        reference = rec["model_bytes"]
        sample = log["rows"][tier]
        for method in ("rans", "deflate"):
            if len(sample[method]) != 7 or min(sample[method]) <= 0:
                raise ValueError("Incomplete timing series")
        rows.append(
            {
                "profile": tier,
                "key": rec["key"],
                "model_bytes": reference,
                "direct_deflate_bytes": reference - rec["raw"] + rec["deflate_bytes"],
                "single_context_bytes": rec["cases"]["c1"]["model_bytes"],
                "scale_conditioned_bytes": rec["cases"]["c4"]["model_bytes"],
                "best": rec["best"],
                "selected_bytes": actual,
                "incremental_reduction_pct": 100 * (1 - actual / reference),
                "reduction_vs_w8_pct": 100 * (1 - actual / scores["w8"]["model_bytes"]),
                "reduction_vs_recoded_w8_pct": 100 * (1 - actual / size("w8")),
                "decode_median_ms": float(np.median(sample["rans"])) / 1e6,
                "deflate_decode_median_ms": float(np.median(sample["deflate"])) / 1e6,
                "original_sha256": rec["frozen"],
                "restored_identical": True,
            }
        )
    directory.mkdir(exist_ok=True, parents=True)
    write(
        directory / f"{tag}-storage.json",
        {"rows": rows, "timing": log, "details": scores},
    )
    with (directory / f"{tag}-storage.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(tag, "identical byte sequences", len(rows), "profiles")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=["s16", "m04"])
    p.add_argument("--out", default=ROOT / "docs", type=Path)
    args = p.parse_args()
    export(args.tag, args.out)
