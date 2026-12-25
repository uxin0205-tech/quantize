"""Validate the four-region experiment ledger and export JSON and separate development CSVs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from region_layout import BASE, CORRELATED, REGIONS, ROOT, home, read, write
from region_search import BASELINE, controls, load, rank
from report_results import score


def calibration(tag):
    root = home(tag)
    rows = read(root / "bank/calibration.json")
    corr = read(root / "correlated/calibration.json")
    if [x["name"] for x in rows] != [x["name"] for x in corr]:
        raise ValueError("Wrong layer order")
    summary = {
        "modules": len(rows),
        "energy_weighted": sum(x["weighted"] for x in rows),
        "equal_weight": [x["name"] for x in rows if not x["weighted"]],
        "bias_corrected": sum(x["bias_corrected"] for x in rows),
        "calibration_objective_reduction": {},
        "ternary": {},
    }
    for m in ("lsq4", "lsq5", "lssd4", *CORRELATED):
        if m in CORRELATED:
            stats = [x[m] for x in corr]
            a, b = "initial", "final"
        else:
            stats = [x["methods"][m] for x in rows]
            a, b = "initial_sse", "final_sse"
        if any(x[b] > x[a] + max(1e-6, x[a] * 1e-5) for x in stats):
            raise ValueError(m)
        summary["calibration_objective_reduction"][m] = {
            "fraction": 1 - sum(x[b] for x in stats) / sum(x[a] for x in stats),
            **(
                {"changed_codes": sum(x["changed"] for x in stats)}
                if m in CORRELATED
                else {}
            ),
        }
    for m in ("exact", "paper", "filter"):
        stats = [x["ternary"][m] for x in corr]
        record = {
            "nonzero_codes": sum(x["nonzero"] for x in stats),
            "replay_different_codes": sum(x["mismatch"] for x in stats),
            "replay_different_tensors": sum(x["mismatch"] > 0 for x in stats),
            "relative_l2_to_original": math.sqrt(
                sum(x["error"] for x in stats) / sum(x["energy"] for x in stats)
            ),
        }
        if m == "exact":
            record["worst_relative_optimum_gap"] = max(
                x["relative_optimum_gap"] for x in stats
            )
        summary["ternary"][m] = record
    return summary


def stage(key, selection):
    methods = key.split("_")
    if key not in selection["candidates"]:
        return "matched_control"
    if key == BASELINE:
        return "baseline"
    if len(set(methods)) == 1:
        return "uniform"
    return "isolated" if methods.count("w8") == 3 else "joint"


def dev_record(tag):
    root = home(tag)
    selection = read(root / "selection.json")
    dev = load(tag)
    pool = {k: dev[k] for k in selection["candidates"]}
    if len(pool) != selection["dev_count"] or set(dev) != set(pool) | set(
        selection["controls"].values()
    ):
        raise ValueError("Unexpected development run")
    if selection["controls"] != controls(tag, selection["chosen"]):
        raise ValueError("Control mismatch")
    for tier, pick in selection["chosen"].items():
        best = rank(tag, pool, tier)[0][-1]
        if best != pick["key"] or pick != {"key": best, **pool[best]}:
            raise ValueError("Changed selection")
        if pick["model_bytes"] != dev[selection["controls"][tier]]["model_bytes"]:
            raise ValueError("Unmatched control size")
    bank = read(root / "bank/bank.json")
    extra = read(root / "correlated/bank.json")
    checksums = bank["sha256"] | extra["sha256"]
    for m, h in checksums.items():
        file = root / ("correlated" if m in CORRELATED else "bank") / (m + ".npz")
        if hashlib.sha256(file.read_bytes()).hexdigest() != h:
            raise ValueError(file)
    public = {}
    for key, r in dev.items():
        if r["bank_hashes"] != {
            m: checksums[m] for m in set(r["policy"].values()) - {"w8"}
        }:
            raise ValueError("Development run used different codes")
        if not all(math.isfinite(v) and 0 <= v <= 100 for v in r["metrics"].values()):
            raise ValueError(key)
        if tag == "m04" and sum(x[1] for x in r["scans"]) != 1238740992:
            raise ValueError("Scan count")
        public[key] = {
            "stage": stage(key, selection),
            **r["policy"],
            **{k: r[k] for k in ("model_bytes", "matrix_mean_bits", "payload_sha256")},
            **r["metrics"],
        }
        if tag == "m04":
            public[key]["saturations"] = r["saturations"]
    return {
        "zones": list(REGIONS[tag]),
        "reference": bank,
        "correlated": extra,
        "calibration": calibration(tag),
        "selection": {k: selection[k] for k in ("limits", "dev_count", "controls")},
        "chosen": {k: v["key"] for k, v in selection["chosen"].items()},
        "development_data": dev[BASELINE]["data"],
        "development": public,
    }


def formal(tag, record):
    root = home(tag)
    old = read(ROOT / "RESULTS.json")[tag]
    datasets = ("bbat", "mlb", "coco") if tag == "s16" else ("coco",)
    baseline = record["development"][BASELINE]
    if baseline["payload_sha256"] != old["storage"][BASE[tag]]["payload_sha256"]:
        raise ValueError("Changed integer baseline")
    table = {}
    for name in ("fp", BASE[tag], old["selected"]["case"]):
        label = "w8" if name == BASE[tag] else name
        table[label] = {ds: old[ds][name] for ds in datasets}
        if name != "fp":
            table[label]["model_bytes"] = (
                baseline["model_bytes"]
                if label == "w8"
                else old["storage"][name]["model_bytes"]
            )
    for tier, k in record["chosen"].items():
        for label, key in (
            (tier, k),
            (tier + "_control", record["selection"]["controls"][tier]),
        ):
            row = record["development"][key]
            scores = {
                "key": key,
                "model_bytes": row["model_bytes"],
                "matrix_mean_bits": row["matrix_mean_bits"],
                "savings_vs_w8": 1 - row["model_bytes"] / baseline["model_bytes"],
                "audit": read(root / "packed" / key / "fixture.json"),
            }
            if scores["audit"]["payload_sha256"] != row["payload_sha256"]:
                raise ValueError("Artifact audit mismatch")
            for ds in datasets:
                person = tag == "s16" and ds == "coco"
                path = "regions/formal/" + key + "/" + ("person" if person else ds)
                report = read(ROOT / "runs" / tag / path / "scores.json")
                if report["payload_sha256"] != row["payload_sha256"]:
                    raise ValueError("Evaluation artifact mismatch")
                v = score(tag, path, "integer" if person else None)
                if v["images"] != table["w8"][ds]["images"]:
                    raise ValueError("Changed input set")
                if tag == "m04" and (
                    v["crops"] != 104125 or v["updates"] != 88284672000
                ):
                    raise ValueError("Partial M04 run")
                scores[ds] = v
            table[label] = scores
    if tag == "s16":
        for ds in ("bbat", "mlb"):
            replay = score(tag, "regions/formal/" + BASELINE + "/" + ds)
            if any(v != table["w8"][ds][k] for k, v in replay.items() if k != "file"):
                raise ValueError("W8 replay disagrees")
    return table


def explorer(results):
    template = (ROOT / "docs/region-view.template.html").read_text()
    if template.count("__EXPERIMENT_DATA__") != 1:
        raise ValueError("Missing comparison-page data slot")
    visible = {
        tag: {k: row[k] for k in ("development", "formal", "zones", "chosen")}
        for tag, row in results.items()
    }
    raw = json.dumps(visible, separators=(",", ":"), allow_nan=False)
    return template.replace("__EXPERIMENT_DATA__", raw.replace("<", "\\u003c"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    out = p.parse_args().out
    results = {}
    for tag in REGIONS:
        section = dev_record(tag)
        section["formal"] = formal(tag, section)
        section["signs"] = read(home(tag) / "signs.json")
        section["paired"] = read(home(tag) / "paired.json")
        if section["paired"]["draws"] != 1000 or len(section["signs"]["trials"]) != 8:
            raise ValueError("Incomplete diagnostics")
        for tier, key in section["chosen"].items():
            trials = [r for r in section["signs"]["trials"] if r["tier"] == tier]
            if [r["seed"] for r in trials] != [None, 1219, 1220, 1221]:
                raise ValueError("Unexpected diagnostic seed")
            if any(
                r["model_bytes"] != section["development"][key]["model_bytes"]
                for r in trials
            ):
                raise ValueError("Different diagnostic cost")
            if tag == "m04":
                values = section["paired"]["ap_points"]
                for name in (tier, tier + "_control"):
                    row = section["formal"][name]
                    path = "regions/formal/" + row["key"] + "/coco"
                    if abs(values[path] - row["coco"]["AP"]) > 1e-7:
                        raise ValueError("Wrong paired pose run")
            else:
                for ds in ("bbat", "mlb"):
                    for ref in ("w8", "control"):
                        other = "w8" if ref == "w8" else tier + "_control"
                        delta = (
                            section["formal"][tier][ds]["ball"]["AP"]
                            - section["formal"][other][ds]["ball"]["AP"]
                        )
                        if (
                            abs(
                                section["paired"][ds][tier + "_minus_" + ref][
                                    "ball_AP"
                                ]["difference"]
                                - delta
                            )
                            > 1e-7
                        ):
                            raise ValueError("Wrong paired ball run")
        archive = ROOT / "release_regions" / (tag + "-regions.zip")
        section["zip_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        results[tag] = section
    out.mkdir(exist_ok=True, parents=True)
    (out / "docs").mkdir(exist_ok=True)
    write(out / "REGION_RESULTS.json", results)
    with (out / "docs/region-explorer.html").open("x") as f:
        f.write(explorer(results))
    for tag, section in results.items():
        dev = section["development"]
        with (out / "docs" / (tag + "-region-dev.csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["key", *dev[BASELINE]])
            writer.writeheader()
            for key, row in dev.items():
                writer.writerow({"key": key, **row})
        print(tag, len(dev), "development runs", section["chosen"])


if __name__ == "__main__":
    main()
