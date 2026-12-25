"""Reconcile combined integer execution, formal metrics, transfer and device measurements."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read, write

from .combined_data import MAIN, NAME, NAMES, ROOT, metadata
from .combined_package import verified
from .combined_paired import compare, differences, get
from .combined_study import records, result, verify
from .combined_transfer import checks, models, validate
from .data import digest
from .dev import BASE
from .low_report import coupled, publish, summarize


def inventory():
    verify()
    archive = verified()
    dev, hold = records("dev"), records("holdout")
    baseline = read(MAIN / "dev" / (BASE + ".json"))["model_bytes"]
    rows = {}
    for k in NAMES:
        config = metadata(k)
        parent = config.pop("key")
        rows[k] = {
            "name": k,
            "key": k,
            "weight_key": parent,
            "mode": k.split("_")[1],
            **config,
            "saved_pct": 100 * (1 - config["model_bytes"] / baseline),
            "dev_AP": dev[k]["metrics"]["AP"],
            "holdout_AP": hold[k]["metrics"]["AP"],
            "dev_clips": dev[k]["saturations"],
            "holdout_clips": hold[k]["saturations"],
        }
    first = NAMES[0]
    return {
        "lock": digest(ROOT / "locked.json"),
        "archive_sha256": archive,
        "development": dev[first]["data"],
        "holdout": hold[first]["data"],
        "verification": read(ROOT / "verified.json"),
        "rows": rows,
    }


def hardware(report):
    timing = read(ROOT / "benchmark.json")
    if (timing["warmup"], timing["samples"], timing["package"]) != (
        6,
        48,
        report["archive_sha256"],
    ):
        raise ValueError("Incompatible benchmark")
    for k, row in report["rows"].items():
        t = timing["models"][k]
        w = report["verification"]["cases"][k]["weights"]
        if (t["grid_bytes"], t["gain_bytes"]) != (
            w["device_bytes"],
            w["multipliers"],
        ) or any(t[f] != v for f, v in metadata(k).items()):
            raise ValueError("Different measured weights")
        for field in ("grid_bytes", "gain_bytes", "resident_bytes"):
            row[field] = t[field]
        for batch in ("1", "8"):
            v = t[batch]
            times = v["samples_ms"]
            if (
                len(times) != 48
                or min(times) <= 0
                or v["peak_allocated_above_idle"] <= 0
                or not np.allclose(
                    np.percentile(times, [10, 50, 90]),
                    [v["p10_ms"], v["median_ms"], v["p90_ms"]],
                    rtol=0,
                    atol=1e-12,
                )
            ):
                raise ValueError("Invalid latency series")
            row["batch" + batch + "_ms"] = v["median_ms"]
            row["batch" + batch + "_extra_bytes"] = v["peak_allocated_above_idle"]
    report["benchmark"] = timing


def collect():
    sums = checks()
    docs = {}
    for split in ("video", "val", "test"):
        d = validate(split, sums, True)
        docs[split] = {k: v for k, v in d.items() if k != "examples"}
    return summarize(models(), **docs)


def export(folder):
    report = inventory()
    hardware(report)
    matched = read(ROOT / "paired.json")
    if matched != compare({k: get(k) for k in (BASE, *NAMES)}):
        raise ValueError("Unreproducible AP comparison")
    report["paired"] = matched
    data = collect()
    for k, row in report["rows"].items():
        d = result(k)["results"]
        for field, label in (
            ("AP", "AP"),
            ("AP50", "AP .5"),
            ("AP75", "AP .75"),
            ("AP_M", "AP (M)"),
            ("AP_L", "AP (L)"),
            ("AR", "AR"),
        ):
            row[field] = d["scores"][label]
        row["formal_clips"] = sum(x[0] for x in d["scan_saturations_updates"])
        z = data["summary"][k]
        for field in (
            "val_PCK10",
            "test_PCK10",
            "test_arms_PCK10",
            "arm_p95_px",
            "arm_over10",
        ):
            row[field] = z[field]
        a = data["video"]["arms"][k]
        row["arm_p95_base"] = a["p95"]
        row["arm_over10_base"] = a["over10"]
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp)
        write(out / "m04-combined-results.json", report)
        joint = coupled(data, out, (("combined", NAME),), len(differences()))
        publish(out, "combined", data, joint)
        interactions = []
        for weight, r in matched["interactions"].items():
            row = {"weight": weight}
            for lab, v in (
                ("AP", r),
                ("val_PCK10", data["val"]["interactions"][weight]),
                ("test_PCK10", data["test"]["interactions"][weight]),
            ):
                if (r["plus"], r["minus"]) != (v["plus"], v["minus"]):
                    raise ValueError("Different interaction definition")
                row[lab + "_delta"] = v["delta"]
                row[lab + "_low95"], row[lab + "_high95"] = v["paired_percentile_95"]
            interactions.append(row)
        for label, items in (
            ("scores", list(report["rows"].values())),
            ("interactions", interactions),
        ):
            with (out / ("m04-combined-" + label + ".csv")).open(
                "x", encoding="utf-8-sig", newline=""
            ) as f:
                writer = csv.DictWriter(f, fieldnames=list(items[0]))
                writer.writeheader()
                writer.writerows(items)
        if any((folder / f.name).exists() for f in out.iterdir()):
            raise FileExistsError("Existing combined reports")
        for f in out.iterdir():
            (folder / f.name).hardlink_to(f)
    print(
        "Verified",
        len(report["rows"]),
        "complete profiles and",
        len(interactions),
        "interaction contrasts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
