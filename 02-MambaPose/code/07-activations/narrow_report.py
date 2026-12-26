"""Verify the boundary-size, batch-independent replay, transfer and latency records."""

import argparse
import csv
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read, write

from .data import digest
from .dev import BASE
from .narrow_package import NAME, OUT, profiles
from .narrow_paired import score, summary
from .narrow_probe import ROOT, verified
from .narrow_study import ORIGINAL, records, result, verify
from .package import verify_bundle


def profile(probe):
    d = read(ROOT / "profile.json")
    if (
        d["identity"] != probe["identity"]
        or d["plain"]["locations"] != d["aug"]["locations"]
    ):
        raise ValueError("Changed activation profile")
    for cond in ("plain", "aug"):
        for zone, stats in d[cond]["statistics"].items():
            full = stats["all"]
            others = [r for k, r in stats.items() if k != "all"]
            count = (
                sum(
                    min(s["blocks"], 32)
                    for s in probe["inventory"]
                    if s["zone"] == zone
                )
                * 384
            )
            if count != full["blocks"] or any(
                full[name] != sum(r[name] for r in others)
                for name in ("values", "blocks")
            ):
                raise ValueError("Unmatched tile samples")
            for item in stats.values():
                if (
                    item["switch"]["sse"] > item["g16"]["sse"]
                    or item["switch"]["worse_than_g16"]
                    or item["peak"]["sse"] > item["g32"]["sse"]
                    or item["switch"]["better_than_g16"] != item["switch"]["extracted"]
                ):
                    raise ValueError("Inconsistent switching error")
    return d


def device(plan, probe):
    archive = verify_bundle(NAME, OUT)
    info = read(ROOT / "verified.json")
    dataset = read(OUT / NAME / "profiles.json")["settings"]
    timing = read(ROOT / "benchmark.json")
    configs = profiles(plan)
    if (
        archive != timing["package"]
        or (timing["warmup"], timing["samples"]) != (6, 48)
        or any(
            set(x) != set(configs) for x in [dataset, timing["models"], info["cases"]]
        )
        or info["lock"] != digest(ROOT / "locked.json")
        or info["manifest"] != digest(OUT / NAME / "SHA256SUMS")
        or info["rgb"] != probe["rgb"]
        or info["batch"] != 15
        or any(x["floating_operand_types"] for x in info["triton_cubin"].values())
    ):
        raise ValueError("Unverified runtime")
    scores = records("dev", configs.values())
    for label, k in configs.items():
        h = info["cases"][label]
        t = timing["models"][label]
        if (
            (h["key"], t["key"], dataset[label]["key"]) != (k, k, k)
            or h["calls"].get("_narrow_store", 0)
            != (0 if k == ORIGINAL else len(probe["inventory"]))
            or t["resident_bytes"] <= 0
            or h["products"] != 78
            or h["elements"] != 7010824 * 15
            or dataset[label]["bytes"] != scores[k]["layout"]["boundary_bytes"]
            or any(q[0] for q in h["scans"])
            or sum(q[1] for q in h["scans"]) != 847872 * 15
        ):
            raise ValueError("Mismatched model")
        for batch in ("1", "8"):
            r = t[batch]
            if (
                len(r["samples_ms"]) != 48
                or min(r["samples_ms"]) <= 0
                or r["peak_allocated_above_idle"] <= 0
                or not np.allclose(
                    np.percentile(r["samples_ms"], [10, 50, 90]),
                    [r["p10_ms"], r["median_ms"], r["p90_ms"]],
                )
            ):
                raise ValueError("Incomplete timings")
    return {"archive": archive, "audit": info, "timing": timing}


def collect():
    plan = verify()
    probe = verified()
    d = records("dev", plan["development"])
    h = records("holdout", plan["finalists"])
    options = {v: k for k, v in profiles(plan).items()}
    paired = read(ROOT / "paired.json")
    if paired != summary({k: score(k) for k in [BASE, *h]}, plan):
        raise ValueError("Different COCO comparisons")
    hardware = device(plan, probe)
    rows = {}
    for k, r in d.items():
        info = r["layout"]
        rec = {
            "key": k,
            "profile": options.get(k),
            "boundary_bytes": info["boundary_bytes"],
            "mean_bits": info["mean_bits"],
            "saved_pct": info["reduction_pct"],
            "dev_AP": r["metrics"]["AP"],
            "dev_clips": r["saturations"],
            "resident_bytes": None,
            "holdout_AP": None,
            "holdout_clips": None,
            "AP": None,
            "AP50": None,
            "AP75": None,
            "AP_M": None,
            "AP_L": None,
            "formal_clips": None,
        }
        for b in ("1", "8"):
            rec["median_ms_" + b] = None
            rec["additional_peak_bytes_" + b] = None
        if k in h:
            rec.update(
                holdout_AP=h[k]["metrics"]["AP"],
                holdout_clips=h[k]["saturations"],
                resident_bytes=hardware["timing"]["models"][options[k]][
                    "resident_bytes"
                ],
            )
            info = result(k)["results"]
            for short, field in (
                ("AP", "AP"),
                ("AP50", "AP .5"),
                ("AP75", "AP .75"),
                ("AP_M", "AP (M)"),
                ("AP_L", "AP (L)"),
            ):
                rec[short] = info["scores"][field]
            rec["formal_clips"] = sum(v[0] for v in info["scan_saturations_updates"])
            for b in ("1", "8"):
                t = hardware["timing"]["models"][options[k]][b]
                rec["median_ms_" + b] = t["median_ms"]
                rec["additional_peak_bytes_" + b] = t["peak_allocated_above_idle"]
        rows[k] = rec
    return {
        "plan": plan,
        "probe": probe,
        "samples": profile(probe),
        "paired": paired,
        "device": hardware,
        "rows": rows,
        "dev": d[ORIGINAL]["data"],
        "holdout": h[ORIGINAL]["data"],
    }


def export(out):
    report = collect()
    out.mkdir(exist_ok=True, parents=True)
    write(out / "m04-narrow-results.json", report)
    pairs = [
        {
            "name": k,
            "control": v["control"],
            "candidate": v["candidate"],
            "delta": v["delta"],
            "low95": v["paired_percentile_95"][0],
            "high95": v["paired_percentile_95"][1],
        }
        for k, v in report["paired"]["differences"].items()
    ]
    for code, rows in (("scores", list(report["rows"].values())), ("contrasts", pairs)):
        with (out / ("m04-narrow-" + code + ".csv")).open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(
        "Verified",
        len(report["rows"]),
        "profiles including",
        len(report["plan"]["finalists"]),
        "deployments",
        len(pairs),
        "contrasts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
