"""Reconcile the activation experiments, replay coupled contrasts and export offline results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read, write

from .act_choose import verify
from .act_formal import check, factorial, registered
from .act_package import NAME, OUT, profiles, storage
from .act_paired import contrast, interactions, pairs, resample
from .act_range import TARGET, capacity, initial, scores
from .act_range import verify as verify_range
from .act_study import BASE, ROOT, all_regions, reference, rows, screen
from .data import digest
from .m04_paired import DRAWS, SEED, N
from .package import verify_bundle
from .packed_activations import REGIONS
from .secondary_report import collect


def index():
    """Combine the two screens, preserving exact aliases in the raw record only."""
    decisions = verify()
    extra = verify_range()
    options = profiles()
    labels = {v: k for k, v in options.items()}
    meta = reference()[0]
    if len(labels) != len(options) or meta != decisions["identity"]:
        raise ValueError("Wrong deployment choices")
    dev, hold = rows("dev"), rows("holdout")
    ranged, received = scores("dev"), scores("holdout")
    if any(r["data"] != dev[BASE]["data"] for r in ranged.values()) or any(
        r["data"] != hold[BASE]["data"] for r in received.values()
    ):
        raise ValueError("Changed crop IDs during the second experiment")
    aliases = {}
    for m in ("std4", "peak4", "far4"):
        key = all_regions(m + "g16s0")
        target = all_regions(m)
        aliases[key] = target
        for left, right in ((ranged, dev), (received, hold)):
            if key in left and any(
                left[key][f] != right[target][f]
                for f in ("bytes", "data", "metrics", "scans")
            ):
                raise ValueError(("Alias not numerically identical", key, target))
    participants = {
        **decisions["chosen"],
        **{"range" + c: k for c, k in extra["chosen"].items()},
    }
    selected = {k: t for t, k in participants.items()}
    records = {}
    tests = set(screen())
    basic = set(initial())
    confirm = {**hold, **received}
    for k, row in {**dev, **ranged}.items():
        if k in aliases:
            continue
        if k in dev:
            stage = "screen" if k in tests else "grid"
        else:
            stage = "range" if k in basic else "region"
        amount = storage(k)
        if amount != row["bytes"]:
            raise ValueError("Size not reproducible")
        records[k] = {
            "key": k,
            "stage": stage,
            "choice": selected.get(k),
            "profile": labels.get(k),
            "group_cap": capacity(k) if k in ranged else 16,
            **dict(zip(REGIONS, k.split("_"), strict=True)),
            "bytes": amount,
            "saved_pct": 100 * (1 - amount / storage(BASE)),
            "dev_AP": row["metrics"]["AP"],
            "holdout_AP": confirm[k]["metrics"]["AP"] if k in confirm else None,
            "decision_mean": decisions["means"].get(k),
            "dev_saturations": row["saturations"],
            "holdout_saturations": confirm[k]["saturations"] if k in confirm else None,
        }
    cases = registered()
    if not set(labels) <= set(cases) <= set(records):
        raise ValueError("Missing development or deployment keys")
    doc = read(ROOT / "registered.json")
    if (
        cases != doc["cases"]
        or doc["primary"] != digest(ROOT / "locked.json")
        or doc["ranged"] != digest(TARGET / "locked.json")
        or doc["identity"] != extra["identity"]
    ):
        raise ValueError("Formal list was modified")
    stats = read(ROOT / "profile.json")
    if (
        stats["identity"] != meta
        or stats["plain"]["location"] != stats["aug"]["location"]
    ):
        raise ValueError("Unpaired distribution data")
    return {
        "weight": meta,
        "choices": participants,
        "controls": decisions["peers"],
        "range_controls": extra["controls"],
        "aliases": aliases,
        "counts": {
            "primary": [len(dev), len(hold)],
            "ranged": [len(ranged), len(received)],
            "distinct": [
                len(records),
                sum(r["holdout_AP"] is not None for r in records.values()),
            ],
        },
        "sample": {"dev": dev[BASE]["data"], "holdout": hold[BASE]["data"]},
        "cases": cases,
        "development": records,
        "profile": stats,
        "verification": read(ROOT / "verified.json"),
        "range_verification": read(TARGET / "verified.json"),
        "factorial": [
            {"method": m, "unit": 1 << s, "refit": r, "key": k}
            for (m, s, r), k in factorial().items()
        ],
        "source": {
            "formal_list": digest(ROOT / "registered.json"),
            "cases": {k: digest(TARGET / "holdout" / (k + ".json")) for k in received},
        },
    }


def matched(out):
    records = out["development"]
    series = {k: resample(k) for k in out["cases"]}
    results = read(ROOT / "paired.json")
    if (
        (results["draws"], results["images"], results["seed"]) != (DRAWS, N, SEED)
        or results["points"] != {k: r["point"] for k, r in series.items()}
        or {r["membership"] for r in series.values()} != {results["membership"]}
        or results["interactions"] != interactions(series)
    ):
        raise ValueError("Stale image-paired results")
    comparisons = pairs(verify())
    if set(comparisons) != set(results["differences"]):
        raise ValueError("Contrast set changed")
    for name, (a, b) in comparisons.items():
        if results["differences"][name] != {
            "candidate": a,
            "control": b,
            **contrast(series, [a], [b]),
        }:
            raise ValueError(("Mispaired estimates", name))
    formal = {}
    sequence = set()
    for k in out["cases"]:
        doc = check(k)
        if k != BASE:
            sequence.add(doc["crop_ids"])
        metrics = doc["results"]["scores"]
        delta = results["deltas"][k]
        if (
            delta != contrast(series, [k], [BASE])
            or abs(metrics["AP"] - series[k]["point"]) > 1e-8
        ):
            raise ValueError("Changed COCO result")
        formal[k] = {
            **records[k],
            "AP": metrics["AP"],
            "AP50": metrics["AP .5"],
            "AP75": metrics["AP .75"],
            "AP_M": metrics["AP (M)"],
            "AP_L": metrics["AP (L)"],
            "AR": metrics["AR"],
            "delta_A8": delta["delta"],
            "low95": delta["paired_percentile_95"][0],
            "high95": delta["paired_percentile_95"][1],
            "saturations": sum(
                p[0] for p in doc["results"]["scan_saturations_updates"]
            ),
            "matches_sha256": series[k]["matches_sha256"],
        }
    if len(sequence) != 1:
        raise ValueError("Different COCO input order")
    for label, peer in out["controls"].items():
        if formal[out["choices"][label]]["bytes"] != formal[peer]["bytes"]:
            raise ValueError("Unmatched precision")
    out.update(formal=formal, paired=results)


def release(out):
    zip_hash = verify_bundle(NAME, OUT)
    folder = OUT / NAME
    source = Path(__file__).resolve().parent
    for file in folder.glob("*.py"):
        origin = (
            source
            if file.name
            in {"activation_infer.py", "packed_activations.py", "activation_ranges.py"}
            else PROJECT
        ) / file.name
        if digest(origin) != digest(file):
            raise ValueError(("Unexpected deployment source", file))
    definitions = read(folder / "profiles.json")
    settings = definitions["settings"]
    audit = read(ROOT / "precision.json")
    weight = out["weight"]["weights"]
    if (
        definitions["weights_sha256"] != weight
        or digest(folder / "weights/mixed/weights.bin") != weight
        or {k: r["key"] for k, r in settings.items()} != profiles()
        or settings.keys() != audit["cases"].keys()
        or any(v["floating_operand_types"] for v in audit["triton_cubin"].values())
    ):
        raise ValueError("Packaged model differs from the experiment")
    for name, row in settings.items():
        case = audit["cases"][name]
        if (
            case["payload_sha256"] != weight
            or not case["first_equals_fixture"]
            or not set(case["kernels"]) <= set(audit["triton_cubin"])
            or any(r[0] for r in case["scans"])
            or row["matrix_outputs_checked"] != 7010824
            or storage(row["key"]) != row["operand_bytes"]
        ):
            raise ValueError(("Invalid packaged profile", name))
    out.update(archive_sha256=zip_hash, profiles=settings, precision=audit)


def timing(out):
    log = read(ROOT / "benchmark.json")
    if log["package"] != out["archive_sha256"]:
        raise ValueError("Benchmark used another archive")
    for name, run in log["models"].items():
        if run["key"] != out["profiles"][name]["key"]:
            raise ValueError("Different profile tested")
        for batch in ("1", "8"):
            row = run[batch]
            data = row["samples_ms"]
            if (
                len(data) != log["samples"]
                or min(data) <= 0
                or row["peak_allocated_above_idle"] <= 0
                or not np.allclose(
                    np.percentile(data, [10, 50, 90]),
                    [row["p10_ms"], row["median_ms"], row["p90_ms"]],
                    rtol=0,
                    atol=1e-10,
                )
            ):
                raise ValueError(("Timing confirmation failed", name, batch))
    out["benchmark"] = log


def render(out, path):
    public = {
        k: out[k]
        for k in (
            "choices",
            "controls",
            "profiles",
            "counts",
            "development",
            "formal",
            "paired",
            "factorial",
            "benchmark",
            "transfer",
        )
    }
    public["stats"] = {m: out["profile"][m]["statistics"] for m in ("plain", "aug")}
    template = Path(__file__).with_name("activation.html").read_text()
    if template.count("__DATA__") != 1:
        raise ValueError("Missing template")
    blob = json.dumps(public, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with path.open("x") as f:
        f.write(template.replace("__DATA__", blob))


def export(directory):
    out = index()
    release(out)
    matched(out)
    timing(out)
    other = collect()["summary"]
    out["transfer"] = {k: other[k] for k in out["profiles"]}
    if any(
        t["input"] != out["profiles"][k]["key"] or t["weight"] != out["weight"]["key"]
        for k, t in out["transfer"].items()
    ):
        raise ValueError("Different transfer setup")
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / "m04-activation-results.json", out)
    for name in ("development", "formal", "contrasts"):
        if name == "contrasts":
            items = [
                {
                    "name": key,
                    "candidate": t.get("candidate") or " + ".join(t["plus"]),
                    "control": t.get("control") or " + ".join(t["minus"]),
                    "delta": t["delta"],
                    "low95": t["paired_percentile_95"][0],
                    "high95": t["paired_percentile_95"][1],
                }
                for group in ("differences", "interactions")
                for key, t in out["paired"][group].items()
            ]
        else:
            items = list(out[name].values())
        with (directory / f"m04-activation-{name}.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    render(out, directory / "m04-activation.html")
    print(
        "Checked",
        out["counts"],
        len(out["formal"]),
        "COCO evaluations",
        len(out["profiles"]),
        "profiles",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=PROJECT / "docs", type=Path)
    export(p.parse_args().out)
