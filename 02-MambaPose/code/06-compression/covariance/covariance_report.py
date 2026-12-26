"""Check full-moment local errors and image-paired confidence for M04 calibration storage."""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from region_layout import ROOT as PROJECT
from region_layout import read, write

from . import covariance_budget as budget
from . import covariance_fit, covariance_study
from .act_paired import contrast
from .covariance import CONTROLS, DEPTHS, MAIN, ROOT, ZONES, metadata
from .covariance_study import COUNT, labels, records
from .data import digest
from .m04_data import TAG, receipt
from .m04_fit import Moments
from .m04_paired import DRAWS, SEED
from .m04_screen import METRICS, assess
from .storage import Bank


def components():
    """Express diagonal, cross-channel, and bias terms in the same units."""
    raw = read(MAIN / "screen.json")
    if raw["identity"]["moments"] != digest(MAIN / "moments_1220/summary.json"):
        raise ValueError("Changed W8 input statistics")
    out = {}
    for k, item in raw["matrices"].items():
        if item["region"] not in ZONES:
            continue
        energy = item["energy"]
        row = {}
        for name in ("w3", "e3", "n3", "t3", "f3", "a3"):
            err = item["relative"][name]
            diagonal, full, total = (
                err[m] * energy[m] / energy["B"] for m in ("Dg", "X", "B")
            )
            row[name] = {
                "diagonal": diagonal,
                "cross": full - diagonal,
                "bias": total - full,
                "total": total,
            }
            if not math.isclose(
                diagonal + row[name]["cross"] + row[name]["bias"],
                err["B"],
                rel_tol=1e-12,
                abs_tol=1e-14,
            ):
                raise ValueError(("Inconsistent decomposition", k))
        out[k] = {"region": item["region"], "name": item["name"], "relative": row}
    if set(out) != set(metadata()["matrices"]):
        raise ValueError("Different layer membership")
    return out


def local():
    torch.set_num_threads(2)
    covariance_fit.verify()
    parent = Bank(TAG)
    bank = covariance_fit.projected_bank()
    moments = Moments(bank)
    ref = bank.data("w8")
    for k in ("t3", "n3"):
        bank.cache[k] = parent.data(k)
        bank.meta[k] = parent.info(k)
    earlier = read(MAIN / "screen.json")
    methods = [*CONTROLS, *labels()]
    rows = {}
    for k in metadata()["matrices"]:
        entry = assess(bank, ref, moments, k, methods)
        old = earlier["matrices"][k]
        for ctrl in CONTROLS:
            for field in METRICS:
                if not math.isclose(
                    entry["relative"][ctrl][field],
                    old["relative"][ctrl][field],
                    rel_tol=1e-8,
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        ("Failed to replicate original errors", k, ctrl, field)
                    )
        rows[k] = entry
    overall = {}
    for z in (*ZONES, "all"):
        sample = [
            x["relative"] for x in rows.values() if z == "all" or x["region"] == z
        ]
        overall[z] = {
            m: {f: math.fsum(r[m][f] for r in sample) / len(sample) for f in METRICS}
            for m in methods
        }
    receipt(
        ROOT / "local.json",
        {"fit": digest(ROOT / "fit.json"), "matrices": rows, "relative": overall},
    )
    for k, r in overall["all"].items():
        print(k, r["W"], r["B"])


def draws(key):
    from paired_ap import aggregate_ap

    rec = read(ROOT / "holdout" / (key + ".json"))
    path = ROOT / "matches" / (key + ".npz")
    if rec["matches"] != digest(path):
        raise ValueError("Changed detections")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    ids = sorted(set(read(ROOT / "images.json")["image_ids"]))
    if (
        len(ids) != COUNT
        or not np.array_equal(ids, data["image_ids"])
        or len(data["ngt"]) != COUNT
        or len(data["offsets"]) != COUNT + 1
        or data["offsets"][-1] != len(data["scores"])
    ):
        raise ValueError("Image set mismatch")
    point = aggregate_ap(data)
    if abs(point - rec["metrics"]["AP"]) > 1e-8:
        raise ValueError("AP reconstruction failed")
    rng = np.random.default_rng(SEED)
    values = [aggregate_ap(data, rng.integers(COUNT, size=COUNT)) for _ in range(DRAWS)]
    print(key, point, DRAWS, flush=True)
    return {"ngt": data["ngt"], "point": point, "draws": values}


def paired():
    covariance_study.verify()
    controls = {**CONTROLS, **labels()}
    targets = [("covall", "t3"), ("t3", "n3"), ("covdia", "n3")]
    for r in DEPTHS:

        def arm(m, n=r):
            return f"cov{m}{n:02}"

        targets.extend((arm("e"), arm(m)) for m in "vcp")
        targets.extend((arm(m), arm("c")) for m in "hw")
    targets.extend((m, "covdia") for m in labels() if m != "covdia")
    targets.extend((m, "t3") for m in labels() if m != "covall")
    targets.extend((f"cov{m}32", f"cov{m}08") for m in "vcephw")
    if len(targets) != len(set(targets)):
        raise ValueError("Repeated contrast")
    with ProcessPoolExecutor(4) as pool:
        series = dict(zip(controls, pool.map(draws, controls.values()), strict=True))
    if not all(np.array_equal(r["ngt"], series["w8"]["ngt"]) for r in series.values()):
        raise ValueError("Changed ground truth")
    summaries = {}
    noise = []
    for k, ref in targets:
        stat = contrast(series, [k], [ref])
        summaries[k + "_minus_" + ref] = {"left": k, "right": ref, **stat}
        noise.append(
            np.asarray(series[k]["draws"]) - series[ref]["draws"] - stat["delta"]
        )
    # Equal-width simultaneous intervals in AP points for this contrast family.
    width = float(np.quantile(np.max(np.abs(noise), axis=0), 0.95))
    out = {
        "models": controls,
        "paired": summaries,
        "radius": width,
        "images": COUNT,
        "seed": SEED,
        "draws": DRAWS,
        "lock": digest(ROOT / "locked.json"),
    }
    receipt(ROOT / "paired.json", out)
    print("Contrasts", len(targets), width)


def analyse():
    from . import covariance_package as deploy
    from .package import verify_bundle
    from .resident_build import OUT

    covariance_study.verify()
    deployed = deploy.verified(OUT / deploy.NAME)
    archive = verify_bundle(deploy.NAME, OUT)
    sizes = read(deploy.BASE / "sizes.json")
    proof = read(ROOT / "reference.json")
    if proof["t3"] != Bank(TAG).info("t3")["sha256"] or len(proof["tested"]) != 5:
        raise ValueError("Unverified original T3")
    ref = metadata()
    plan = budget.plan()
    scores = read(ROOT / "local.json")
    pairs = read(ROOT / "paired.json")
    if (
        pairs["lock"] != digest(ROOT / "locked.json")
        or scores["fit"] != digest(ROOT / "fit.json")
        or pairs["models"] != {**CONTROLS, **labels()}
    ):
        raise ValueError("Mismatched studies")
    dev, held = records("dev"), records("holdout")
    files = {**ref["files"], **plan["files"]}
    rows = {}
    for m, k in pairs["models"].items():
        if sizes[m]["key"] != k or sizes[m]["original"] != dev[k]["model_bytes"]:
            raise ValueError("Archive differs from score")
        rows[m] = {
            "key": k,
            "qms_bytes": sizes[m]["bytes"],
            "calibration_bytes": files.get(m, {}).get("bytes"),
            "model_bytes": dev[k]["model_bytes"],
            "model_sha256": dev[k]["payload_sha256"],
            "dev_AP": dev[k]["metrics"]["AP"],
            "held_AP": held[k]["metrics"]["AP"],
            "scores": held[k]["scores"],
            "saturations": held[k]["saturations"],
            "errors": {z: data[m] for z, data in scores["relative"].items()},
        }
    for v in pairs["paired"].values():
        if (
            abs(rows[v["left"]]["held_AP"] - rows[v["right"]]["held_AP"] - v["delta"])
            > 1e-8
        ):
            raise ValueError("Incorrect signed contrast")
    return {
        "rows": rows,
        "control": pairs,
        "calibration": ref,
        "allocation": plan,
        "reference": proof,
        "archive": {"sha256": archive, "manifest": deployed, "files": sizes},
        "components": components(),
        "matrices": scores["matrices"],
        "evaluation": next(iter(held.values()))["data"],
    }


def publish(out):
    result = analyse()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        location = Path(tmp)
        write(location / "m04-covariance.json", result)
        with (location / "m04-covariance.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.writer(f)
            header = [
                "key",
                "calibration_bytes",
                "model_bytes",
                "qms_bytes",
                "dev_AP",
                "held_AP",
                "saturations",
            ]
            fields = [(z, m) for z in (*ZONES, "all") for m in METRICS]
            w.writerow(["model", *header, *(z + "_" + m for z, m in fields)])
            for k, v in result["rows"].items():
                w.writerow(
                    [
                        k,
                        *(v[h] for h in header),
                        *(v["errors"][z][m] for z, m in fields),
                    ]
                )
        with (location / "m04-covariance-pairs.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "left",
                    "right",
                    "AP_delta",
                    "paired_lower",
                    "paired_upper",
                    "sim_lower",
                    "sim_upper",
                ]
            )
            r = result["control"]["radius"]
            for d in result["control"]["paired"].values():
                w.writerow(
                    [
                        d["left"],
                        d["right"],
                        d["delta"],
                        *d["paired_percentile_95"],
                        d["delta"] - r,
                        d["delta"] + r,
                    ]
                )
        with (location / "m04-covariance-components.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.writer(f)
            terms = ["diagonal", "cross", "bias", "total"]
            w.writerow(["key", "region", "matrix", "method", *terms])
            for k, item in result["components"].items():
                for name, r in item["relative"].items():
                    w.writerow(
                        [k, item["region"], item["name"], name, *(r[t] for t in terms)]
                    )
        if any((out / f.name).exists() for f in location.iterdir()):
            raise FileExistsError("Existing report")
        for file in location.iterdir():
            (out / file.name).hardlink_to(file)
    print("Exported", len(result["rows"]), "policies")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("local", "paired", "publish"))
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    a = p.parse_args()
    if a.action == "local":
        local()
    elif a.action == "paired":
        paired()
    else:
        publish(a.out)
