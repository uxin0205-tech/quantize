"""Check the integer transfer outputs and couple their contrasts to the two COCO studies."""

import argparse
import csv
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read, write

from .data import digest, study
from .dev import BASE
from .low_transfer import (
    ROOT,
    SIX_PACK,
    TWO_PACK,
    compare_samples,
    configs,
    hashes,
    pairs,
    validate,
)
from .m04_data import TAG
from .m04_external import DRAWS, ORIGIN, SEED


def checked(split, models, sums):
    doc = validate(split, sums, models)
    ref = read(study(TAG) / ("transfer_" + split) / "results.json")
    if doc["source"] != digest(ORIGIN / "transfer.py"):
        raise ValueError("Changed transfer reference")
    if any(s for v in doc["scan_saturations_updates"].values() for s, _ in v):
        raise ValueError("Review SS2D clipping")
    if split == "video":
        with np.load(ROOT / split / "predictions.npz", allow_pickle=False) as samples:
            compare_samples(samples, models)
        if doc["reference"] != ref["reference"] or any(
            (r["arm_points"], r["confident_arm_points"])
            != (4828, ref["drift"]["w8"][BASE]["confident_arm_points"])
            for r in doc["drift"]["w8"].values()
        ):
            raise ValueError("Unexpected arm reference")
    else:
        if (doc["images"], doc["seed"], doc["draws"], doc["annotations"]) != (
            ref["images"],
            SEED,
            DRAWS,
            ref["annotations"],
        ):
            raise ValueError("Different CrowdPose evaluation")
        if set(doc["groups"]) != set(ref["groups"]):
            raise ValueError("Missing transfer subgroup")
        all_points = doc["groups"]["all"]
        for k, pair in doc["paired"].items():
            a, b = pair["candidate"], pair["control"]
            delta = all_points["scores"][a]["PCK10"] - all_points["scores"][b]["PCK10"]
            if (
                k != a + "_minus_" + b
                or abs(delta - pair["delta"]) > 1e-8
                or abs(
                    100 * (pair["gained"] - pair["lost"]) / all_points["points"] - delta
                )
                > 1e-8
            ):
                raise ValueError(("Mismatched hit counts", k))
    return {k: v for k, v in doc.items() if k != "examples"}


def collect():
    models, sums = configs(), hashes()
    video, val, test = (
        checked(split, models, sums) for split in ("video", "val", "test")
    )
    return summarize(models, video, val, test)


def summarize(models, video, val, test):
    brief = {}
    for label, (bundle, profile, k) in models.items():
        stats = test["groups"]["all"]["scores"][label]
        lower, upper = stats["interval10"]
        arm = video["drift"]["w8"][label]
        brief[label] = {
            "name": label,
            "key": k,
            "bundle": bundle,
            "profile": profile,
            "val_PCK10": val["groups"]["all"]["scores"][label]["PCK10"],
            "test_PCK10": stats["PCK10"],
            "test_PCK05": stats["PCK05"],
            "delta_W8": stats["delta10"],
            "low95_W8": lower,
            "high95_W8": upper,
            **{
                "test_" + group + "_PCK10": v["scores"][label]["PCK10"]
                for group, v in test["groups"].items()
                if group != "all"
            },
            "switch_pct": stats["switch_pct"],
            **{
                f: arm[f]
                for f in (
                    "arm_p95_px",
                    "arm_over10",
                    "arm_points",
                    "confident_arm_over10",
                    "confident_arm_points",
                    "wrist_over10",
                )
            },
            "arm_p95_original": video["drift"]["original"][label]["arm_p95_px"],
        }
    return {"video": video, "val": val, "test": test, "summary": brief}


def coupled(data, folder, sources=None, count=None):
    if sources is None:
        sources = (("two-bit", TWO_PACK), ("scale6", SIX_PACK))
    if count is None:
        count = len(pairs(configs()))
    rows = data["summary"]
    by_key = {r["key"]: label for label, r in rows.items()}
    ap = {}
    for prefix, bundle in sources:
        doc = read(folder / ("m04-" + prefix + "-results.json"))
        for r in doc["paired"]["differences"].values():
            a, b = r["candidate"], r["control"]
            name = by_key[a] + "_minus_" + by_key[b]
            if (
                name in ap
                or abs(
                    doc["paired"]["points"][a] - doc["paired"]["points"][b] - r["delta"]
                )
                > 1e-8
            ):
                raise ValueError("Ambiguous contrast")
            ap[name] = r
        for label, row in rows.items():
            lookup = row["key"] if prefix == "narrow" else label
            if row["bundle"] == bundle and (
                doc["rows"][lookup]["key"] != row["key"]
                or abs(doc["rows"][lookup]["AP"] - doc["paired"]["points"][row["key"]])
                > 1e-8
            ):
                raise ValueError("Mismatched candidate")
    if set(ap) != set(data["test"]["paired"]) or len(ap) != count:
        raise ValueError("Unmatched COCO contrast")
    matched = []
    for name, r in ap.items():
        lo, hi = r["paired_percentile_95"]
        item = {
            "name": name,
            "candidate": by_key[r["candidate"]],
            "control": by_key[r["control"]],
            "AP_delta": r["delta"],
            "AP_low95": lo,
            "AP_high95": hi,
        }
        for split in ("val", "test"):
            p = data[split]["paired"][name]
            l, h = p["paired_percentile_95"]
            item.update(
                {
                    split + "_PCK10_delta": p["delta"],
                    split + "_PCK10_low95": l,
                    split + "_PCK10_high95": h,
                }
            )
        matched.append(item)
    return matched


def export(folder):
    data = collect()
    matched = coupled(data, folder)
    publish(folder, "low", data, matched)


def publish(folder, kind, data, matched):
    write(folder / ("m04-" + kind + "-transfer.json"), data)
    for name, rows in (
        ("transfer", list(data["summary"].values())),
        ("contrasts", matched),
    ):
        with (folder / ("m04-" + kind + "-" + name + ".csv")).open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(
        "Verified",
        len(data["summary"]),
        "profiles and",
        len(matched),
        "cross-dataset comparisons",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
