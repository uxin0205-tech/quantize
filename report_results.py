"""Rebuild the measured comparison from local score files. Emits JSON to stdout."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"
RELEASE = BASE / "release"
SELECTED = {"s16": "mix18", "m04": "mix30"}
W8 = {"s16": "data8", "m04": "clean_data"}


def read(path):
    return json.loads(path.read_text())


def totals(rows):
    clips, updates = map(sum, zip(*rows, strict=True))
    return {"saturations": clips, "updates": updates}


def score(tag, run, key=None):
    file = RUNS / tag / run / "scores.json"
    report = read(file)
    if report["model"] != tag:
        raise ValueError(file)
    r = report["results"]
    if key:
        r = r[key]
    if key != "fp" and report["scope"] != "integer network including output decode":
        raise ValueError(f"Expected integer graph in {run}")
    result = {"file": str(file.relative_to(BASE)), "images": r["images"]}
    if tag == "m04":
        result.update(
            crops=r["crops"],
            AP=r["scores"]["AP"],
            AP50=r["scores"]["AP .5"],
            AP75=r["scores"]["AP .75"],
        )
        if "scan_saturations_updates" in r:
            result.update(totals(r["scan_saturations_updates"]))
    elif "person_ap" in r:
        result.update(person_AP=100 * r["person_ap"]["AP50_95"])
    else:
        for name in ("ball", "bat"):
            if name not in r:
                continue
            result[name] = {
                "AP": 100 * r[name + "_ap"]["AP50_95"],
                "F1": 100 * r[name]["f1"],
                **{k: r[name][k] for k in ("tp", "pred", "gt")},
            }
        if "points" in r:
            result["endpoints"] = r["points"]
    return result


def packing(tag, case):
    p = read(RUNS / tag / case / "packing.json")
    if p["model"] != tag or p["source"] != case:
        raise ValueError(case)
    return {
        k: p[k]
        for k in ("model_bytes", "mean_bits", "parameter_histogram", "payload_sha256")
    }


def group_counts(tag, case):
    root = RUNS / tag
    header = read(root / ("packed_" + case) / "index.json")
    groups = {}
    with np.load(root / case / "parameters.npz", allow_pickle=False) as values:
        for e in header["entries"]:
            if e["kind"] != "parameter":
                continue
            bits = values[e["key"] + "_bits"]
            n = math.prod(e["shape"])
            if not len(bits) or n % len(bits) or not np.isin(bits, [4, 6, 7, 8]).all():
                raise ValueError(e)
            groups[e["name"]] = Counter(
                {
                    int(b): int(c) * (n // len(bits))
                    for b, c in zip(*np.unique(bits, return_counts=True), strict=True)
                }
            )
    return groups


def component(tag, name):
    if tag == "s16":
        return "attention" if ".attn." in name else "other"
    if ".transformer." in name:
        return "transformer"
    if ".op." in name and ".op.deploy." not in name:
        return "ss2d"
    return "other"


def selection(tag):
    case = SELECTED[tag]
    p = packing(tag, case)
    root = RUNS / tag / case
    summary = read(root / "calibration-report.json")["summary"]
    archive = RELEASE / (tag + "-mixed.zip")
    folder = RELEASE / tag / "weights/mixed"
    header = read(folder / "index.json")
    if (
        header["payload_sha256"] != p["payload_sha256"]
        or sum(f.stat().st_size for f in folder.iterdir() if f.name != "fixture.json")
        != p["model_bytes"]
    ):
        raise ValueError("Release differs from the measured archive")
    groups = group_counts(tag, case)
    stats = defaultdict(Counter)
    for name, counts in groups.items():
        stats[component(tag, name)].update(counts)
    if sum(stats.values(), Counter()) != Counter(
        {int(k): v for k, v in p["parameter_histogram"].items()}
    ):
        raise ValueError("Bit histogram mismatch")
    parts = {
        k: {"counts": v, "mean_bits": sum(b * c for b, c in v.items()) / v.total()}
        for k, v in stats.items()
    }
    for i, seed in enumerate([1219, 1220, 1221]):
        alt = "shuffle" + case[-2:] + (f"_{seed}" if i else "")
        trial = read(RUNS / tag / alt / "calibration-report.json")["summary"]
        if (
            trial["shuffle_seed"] != seed
            or trial["calibration"] != summary["calibration"]
            or group_counts(tag, alt) != groups
            or packing(tag, alt)["model_bytes"] != p["model_bytes"]
        ):
            raise ValueError(f"Unmatched control {tag}/{alt}")
    return {
        "case": case,
        "source_or_addon_sha256": header["release_or_addon_sha256"],
        "source_parameters": summary["source_parameters"],
        "training_inputs": summary["calibration"],
        "allowance": summary["relative_group_budget"],
        "by_component": parts,
        "matched_parameter_tensors": len(groups),
        "savings_vs_w8_percent": 100
        * (1 - p["model_bytes"] / packing(tag, W8[tag])["model_bytes"]),
        "savings_vs_nominal_fp32_percent": 100
        * (1 - p["model_bytes"] / (summary["source_parameters"] * 4)),
        "zip": str(archive.relative_to(BASE)),
        "zip_bytes": archive.stat().st_size,
        "zip_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }


def development(tag):
    base = "dev_rgb" if tag == "s16" else "dev_integer"
    depth = SELECTED[tag][-2:]
    cases = {W8[tag]: base}
    for case in [
        "flat6",
        "weight" + depth,
        "moment" + depth,
        "mix18",
        "mix30",
        *["shuffle" + depth + s for s in ("", "_1220", "_1221")],
    ]:
        cases[case] = "dev_" + case
    controls = {"fp": score(tag, "dev_row" if tag == "s16" else "dev_clean", "fp")}
    for k, v in cases.items():
        controls[k] = score(tag, v)
    sizes = {k: packing(tag, k) for k in cases}
    return {"selected": selection(tag), "storage": sizes, "dev": controls}


def main():
    s = development("s16")
    s["bbat"] = {"fp": score("s16", "val_weights", "fp")}
    s["coco"] = {"fp": score("s16", "coco_int", "fp")}
    s["mlb"] = {"fp": score("s16", "test_fp", "fp")}
    s["paired"] = read(RUNS / "s16/paired_s16.json")
    for key, suffix in (("data8", "int"), ("mix18", "mix18"), ("mix30", "mix30")):
        s["bbat"][key] = score("s16", "formal_" + suffix)
        s["coco"][key] = score("s16", "coco_" + suffix, "integer")
        s["mlb"][key] = score("s16", "test_" + suffix)
    m = development("m04")
    m["coco"] = {
        "fp": score("m04", "val_weights", "fp"),
        "clean_data": score("m04", "val_integer"),
        "mix30": score("m04", "val_mix30"),
    }
    m["paired"] = read(RUNS / "m04/paired_ap.json")
    controls = read(RUNS / "m04/scan_controls/scores.json")
    m["scan_dev"] = {
        k: {"AP": v["ap"], **totals(v["scan_saturations_updates"])}
        for k, v in controls["results"].items()
    }
    m["scan_dev"]["adaptive"] = {
        k: m["dev"]["mix30"][k] for k in ("AP", "saturations", "updates")
    }
    for track, n in [
        (s["bbat"], 683),
        (s["mlb"], 408),
        (s["coco"], 5000),
        (s["dev"], 600),
        (m["coco"], 5000),
        (m["dev"], 567),
    ]:
        if any(r["images"] != n for r in track.values()):
            raise ValueError("Incomplete evaluation")
    for track, n in [(m["coco"], 104125), (m["dev"], 1461)]:
        if any(r["crops"] != n for r in track.values()):
            raise ValueError("Incomplete crop count")
    for split, track in [("formal-val", s["bbat"]), ("test", s["mlb"])]:
        paired = s["paired"][split]["mixed_minus_fp"]
        for target in ("ball", "bat") if split == "formal-val" else ("ball",):
            for metric in ("AP", "F1"):
                delta = track["mix18"][target][metric] - track["fp"][target][metric]
                if abs(paired[target + "_" + metric]["difference"] - delta) > 1e-7:
                    raise ValueError("S16 paired interval uses different predictions")
    for run, key in [
        ("fp", "fp"),
        ("val_integer", "clean_data"),
        ("val_mix30", "mix30"),
    ]:
        if abs(m["paired"]["ap_points"][run] - m["coco"][key]["AP"]) > 1e-7:
            raise ValueError("M04 paired interval uses different predictions")
    print(
        json.dumps(
            {
                "units": "AP and F1 in points out of 100, storage in bytes",
                "s16": s,
                "m04": m,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
