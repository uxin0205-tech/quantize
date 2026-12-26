"""Verify shared transfer predictions, confirm CLI outputs and publish compact tables."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read, write

from .act_package import OUT, profiles
from .data import digest, study
from .dev import BASE
from .m04_cli_check import CHECKS
from .m04_data import TAG
from .m04_external import DRAWS, ORIGIN, SEED
from .m04_secondary import BASELINES, INPUTS, MIRROR, ROOT, controls, validate
from .package import verify_bundle


def check_cli(doc):
    cli = read(ROOT / "cli.json")
    if cli["locations"] != np.linspace(
        0, doc["people"] - 1, 11, dtype=int
    ).tolist() or set(cli["outputs"]) != {k for _, _, _, k in CHECKS}:
        raise ValueError("Real-crop check incomplete")
    with np.load(ROOT / "video/predictions.npz", allow_pickle=False) as ref:
        for folder, _, flags, k in CHECKS:
            observed = {
                field: hashlib.sha256(
                    ref[k + "__" + field][cli["locations"]].tobytes()
                ).hexdigest()
                for field in ("xy", "selected", "score")
            }
            if cli["outputs"][k] != {
                "folder": folder,
                "flags": list(flags),
                "checks": observed,
            }:
                raise ValueError(("CLI output mismatch", k))
    return cli


def split_report(split, hashes):
    doc = validate(split, hashes)
    if doc["source"] != digest(ORIGIN / "transfer.py"):
        raise ValueError("Transfer reference script changed")
    configs = {BASE, *doc["settings"]}
    previous = read(study(TAG) / ("transfer_" + split) / "results.json")
    if any(r[0] for s in doc["scan_saturations_updates"].values() for r in s):
        raise ValueError("Review SS2D clipping")
    if split == "video":
        if (
            doc["frames"] != 294
            or set(doc["drift"]["w8"]) != configs
            or set(doc["arm_pairs"]) != set(controls())
        ):
            raise ValueError("Wrong video population")
        for k, base in BASELINES.items():
            if doc["drift"]["w8"][k] != previous["drift"]["w8"][base]:
                raise ValueError(("Video reference differs", k))
        for k, ref in controls().items():
            row = doc["arm_pairs"][k]
            if (row["control"], row["points"]) != (
                ref,
                4 * doc["people"],
            ) or not 0 <= row["confident_over10"] <= min(
                row["over10"], row["confident_points"]
            ):
                raise ValueError("Invalid drift counts")
    else:
        if (doc["images"], doc["draws"], doc["seed"], doc["annotations"]) != (
            previous["images"],
            DRAWS,
            SEED,
            previous["annotations"],
        ):
            raise ValueError("CrowdPose protocol changed")
        for g, group in doc["groups"].items():
            scores = group["scores"]
            if (
                set(scores) != configs
                or previous["groups"][g]["points"] != group["points"]
            ):
                raise ValueError(("Different subgroup", g))
            for k, base in BASELINES.items():
                if scores[k] != previous["groups"][g]["scores"][base]:
                    raise ValueError(("Different baseline", k, g))
            for v in scores.values():
                diff = 100 * (v["gained"] - v["lost"]) / group["points"]
                if (
                    abs(v["PCK10"] - scores[BASE]["PCK10"] - diff) > 1e-8
                    or abs(v["delta10"] - diff) > 1e-8
                ):
                    raise ValueError("Inconsistent PCK details")
        scores = doc["groups"]["all"]["scores"]
        for k, v in doc["paired"].items():
            lhs, rhs = v["candidate"], v["control"]
            diff = 100 * (v["gained"] - v["lost"]) / doc["groups"]["all"]["points"]
            if (
                k != lhs + "_minus_" + rhs
                or abs(v["delta"] - diff) > 1e-8
                or abs(scores[lhs]["PCK10"] - scores[rhs]["PCK10"] - diff) > 1e-8
            ):
                raise ValueError(("Invalid paired difference", k))
    return {k: v for k, v in doc.items() if k != "examples"}


def collect():
    hashes = {k: verify_bundle(k, OUT) for k in (INPUTS, MIRROR)}
    video, val, test = (
        split_report(split, hashes) for split in ("video", "val", "test")
    )
    names = profiles()
    references = controls()
    result = {}
    for k in [BASE, *video["settings"]]:
        parent = references.get(k, BASE)
        scores = test["groups"]["all"]["scores"][k]
        drift = video["drift"]["w8"][k]
        pair = test["paired"].get(k + "_minus_" + parent)
        secondary = video["arm_pairs"].get(k)
        ci = pair["paired_percentile_95"] if pair else scores["interval10"]
        result[k] = {
            "profile": k,
            "study": "baseline" if k == BASE else "inputs" if k in names else "mirror",
            "weight": BASELINES["a8"] if k in names else video["settings"].get(k, BASE),
            "input": names.get(k, names["a8"]),
            "val_PCK10": val["groups"]["all"]["scores"][k]["PCK10"],
            "test_PCK10": scores["PCK10"],
            "test_PCK05": scores["PCK05"],
            **{
                "test_" + g + "_PCK10": s["scores"][k]["PCK10"]
                for g, s in test["groups"].items()
                if g != "all"
            },
            "delta_W8": scores["delta10"],
            "low95_W8": scores["interval10"][0],
            "high95_W8": scores["interval10"][1],
            "control": parent,
            "delta_control": pair["delta"] if pair else scores["delta10"],
            "low95_control": ci[0],
            "high95_control": ci[1],
            "arm_p95_W8": drift["arm_p95_px"],
            "arm_over10_W8": drift["arm_over10"],
            "arm_p95_control": secondary["p95"] if secondary else drift["arm_p95_px"],
            "arm_over10_control": secondary["over10"]
            if secondary
            else drift["arm_over10"],
            "confident_over10_control": secondary["confident_over10"]
            if secondary
            else drift["confident_arm_over10"],
            "confident_points_control": secondary["confident_points"]
            if secondary
            else drift["confident_arm_points"],
        }
    return {
        "summary": result,
        "video": video,
        "val": val,
        "test": test,
        "cli": check_cli(video),
    }


def export(directory):
    doc = collect()
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / "m04-secondary-results.json", doc)
    rows = doc["summary"]
    with (directory / "m04-secondary.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[BASE]))
        writer.writeheader()
        writer.writerows(rows.values())
    print(
        "Verified",
        len(rows),
        "profiles across all splits,",
        len(doc["test"]["paired"]),
        "matched PCK contrasts,",
        len(doc["cli"]["outputs"]),
        "independent CLI results",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=PROJECT / "docs", type=Path)
    export(parser.parse_args().out)
