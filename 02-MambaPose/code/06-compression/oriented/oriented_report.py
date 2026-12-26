"""Collect the measured CPU, GPU and prediction evidence for the direction bit."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from infer import example
from region_layout import ROOT as PROJECT
from region_layout import read, write

from .data import digest
from .integer_report import audit_summary, compiler
from .m04_data import TAG, receipt
from .mirror_data import ROOT
from .oriented_coco import BUNDLE, confirm
from .oriented_measure import checked, settings
from .oriented_package import DEST, NAME, OUT, variants
from .package import verify_bundle
from .precision import intermediate
from .strict_audit import active
from .strict_check import Trace


@torch.inference_mode()
def fixture_trace():
    # The deployed CLI also compiles a quotient to construct example pixels.
    # The matrix audit takes its input bytes from the expanded reference.
    trace = Trace(intermediate)
    original = example(TAG)
    with trace.capture(), active(OUT / NAME, True) as runtime, runtime.IntegersOnly():
        pixels = runtime.example(TAG)
    if not torch.equal(original, pixels) or not trace.calls["_quotient"]:
        raise ValueError("Different generated input")
    machine = trace.disassemble()
    audit_summary(machine, strict=True)
    receipt(
        DEST / "fixture.json",
        {
            "manifest": digest(OUT / NAME / "SHA256SUMS"),
            "machine": machine,
            "triton_cubin": trace.ir,
        },
    )


def timings(archive, rows):
    result = read(DEST / "benchmark.json")
    if (result["package"], result["warmup"], result["samples"]) != (archive, 6, 48):
        raise ValueError("Incorrect signed timing setup")
    expected = {
        name
        for name, (label, mode) in settings().items()
        if label.startswith("qa_") or label == "mixed"
    }
    if result["models"].keys() != expected:
        raise ValueError("Wrong timing comparison")
    for name, r in result["models"].items():
        if r["resident_bytes"] < rows[name]["bytes"]:
            raise ValueError("Impossible device layout")
        rows[name]["resident_bytes"] = r["resident_bytes"]
        for batch in ("1", "8"):
            t = r[batch]
            x = np.asarray(t["samples_ms"])
            if (
                x.shape != (48,)
                or not np.isfinite(x).all()
                or min(x) <= 0
                or any(
                    np.percentile(x, v) != t[k]
                    for k, v in [("p10_ms", 10), ("p90_ms", 90), ("median_ms", 50)]
                )
            ):
                raise ValueError("Latency series changed")
            for field in ("median_ms", "p10_ms", "p90_ms", "peak_allocated_above_idle"):
                rows[name][f"batch{batch}_" + field] = t[field]
    return result


def collect():
    archive = verify_bundle(NAME, OUT)
    audit = checked(OUT / NAME)
    cli = read(DEST / "verified.json")
    replay = confirm()
    if replay != read(BUNDLE / "evidence.json"):
        raise ValueError("Different COCO rerun")
    layout = read(DEST / "layout.json")
    if layout["edge_checks"] != 594:
        raise ValueError("Missing signed-step checks")
    fixture = read(DEST / "fixture.json")
    if (
        fixture["manifest"] != audit["manifest"]
        or fixture["triton_cubin"].keys() != fixture["machine"]["binaries"].keys()
    ):
        raise ValueError("Different input fixture")
    audit_summary(fixture["machine"], strict=True)
    extras = fixture["machine"]["binaries"]
    for label, r in cli["profiles"].items():
        keys = set(audit["cases"][label + "_auto"]["kernels"]) | set(extras)
        if set(r["kernels"]) - keys:
            raise ValueError(("Unexpected independent kernels", label))
    standalone = cli["machine"]["binaries"]
    measured = {**audit["machine"]["binaries"], **extras}
    if (
        standalone != {k: measured[k] for k in standalone}
        or extras.keys() - standalone.keys()
    ):
        raise ValueError("Different one-crop instruction sequence")
    rows = {}
    for name, (label, mode) in settings().items():
        src = layout["cases"][label]["archive"]
        a = audit["cases"][name]
        folder = ROOT.parent if label.endswith("_t") else ROOT
        path = folder / "formal" / variants()[label] / "coco/scores.json"
        score = read(path)
        if (
            score["payload_sha256"]
            != read(OUT / "m04-mirror" / "weights" / label / "fixture.json")[
                "payload_sha256"
            ]
            or score["results"]["crops"] != 104125
            or score["split"] != "val"
        ):
            raise ValueError("Different orientation baseline")
        w = a["weights"]
        rows[name] = {
            "profile": label,
            "layout": mode,
            "AP": score["results"]["scores"]["AP"],
            "score_sha256": digest(path),
            "qms_sha256": src["sha256"],
            "original": src["original"],
            "qms": src["bytes"],
            **{
                k: w.get(k, 0)
                for k in (
                    "coefficients",
                    "products",
                    "uniform",
                    "shared",
                    "bitmap",
                    "positive",
                    "table",
                    "q_bytes",
                    "mult_bytes",
                    "extra_bytes",
                    "bytes",
                    "flipped",
                )
            },
            "calls": a["products"],
            "compared": a["product_outputs"],
            "state_updates": sum(z[1] for z in a["scans"]),
        }
    timing = timings(archive, rows)
    return {
        "archive": archive,
        "replay": replay,
        "edge_checks": layout["edge_checks"],
        "source": layout["sources"],
        "audit_sha256": digest(DEST / "audit.json"),
        "independent": audit_summary(cli["machine"], True),
        "input_generation": fixture,
        "machine": audit_summary(audit["machine"], True),
        "compiler": compiler(audit["triton_cubin"]),
        "validation": {
            k: v for k, v in audit.items() if k not in ("triton_cubin", "machine")
        },
        "layout": layout["cases"],
        "results": rows,
        "timing": timing,
    }


def export(out):
    data = collect()
    out.mkdir(exist_ok=True, parents=True)
    rows = list(data["results"].values())
    keys = list(dict.fromkeys(key for r in rows for key in r))
    with (out / "m04-mirror-device.csv").open("x", newline="") as f:
        csvfile = csv.DictWriter(f, fieldnames=keys)
        csvfile.writeheader()
        csvfile.writerows(rows)
    write(out / "m04-mirror-device.json", data)
    print(
        len(rows), data["machine"]["kernels"], data["replay"]["results"]["scores"]["AP"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    p.add_argument("--fixture", action="store_true")
    args = p.parse_args()
    if args.fixture:
        fixture_trace()
    else:
        export(args.out)
