"""Render an offline comparative view with precomputed paired resampling intervals."""

import csv
import json
from pathlib import Path

from final06.protocol import read, sha

from .comparison import REFERENCES, ROOT
from .share import DATA


def table(f):
    with f.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def compact(row):
    numbers = {
        "AP",
        "AP50",
        "AP75",
        "F1",
        "wrists",
        "bytes",
        "boxes",
        "trials",
        "min_AP",
        "max_AP",
        "max_bytes",
        "min_bytes",
        "seed_sd",
        "seed",
    }
    tags = {"type", "yolo", "mamba", "s16_bits", "m04_bits", "family", "id"}
    out = {}
    for k, v in row.items():
        if not v:
            continue
        if k in numbers:
            out[k] = float(v)
        elif k in tags:
            out[k] = v
    if "members" in row:
        out["ids"] = row["members"].split(" | ")
        out["front"] = row["nondominated"] == "True"
        out["ci"] = {
            code: [round(float(row[code + suffix]), 8) for suffix in ("_low", "_high")]
            for code in REFERENCES
        }
    return out


def payload(folder=DATA, details=ROOT):
    audit = read(folder / "comparison.json")
    for name, digest in audit.get("sha256", {}).items():
        if (
            sha((folder if name in ("systems.csv", "families.csv") else details) / name)
            != digest
        ):
            raise ValueError("Changed browser input")
    runs = [compact(x) for x in table(folder / "systems.csv")]
    groups = [compact(x) for x in table(folder / "families.csv")]
    dist = []
    source = iter(table(details / "pairwise.csv"))
    for i, a in enumerate(runs):
        for b in runs[i + 1 :]:
            pair = next(source)
            if a["id"] != pair["left"] or b["id"] != pair["right"]:
                raise ValueError("Triangle order changed")
            if any(abs(a[k] - b[k] - float(pair[k])) > 1e-9 for k in ("AP", "F1")):
                raise ValueError("Reversed difference")
            dist.append(
                [
                    round(float(pair[k]), 8)
                    for k in ("AP_low", "AP_high", "F1_low", "F1_high")
                ]
            )
    if (
        next(source, None) is not None
        or len(dist) != audit["paired_contrasts"]
        or len(groups) != audit["families"]
        or sum(len(g["ids"]) for g in groups) != len(runs)
    ):
        raise ValueError("Incomplete pair browser")
    return {
        "runs": runs,
        "families": groups,
        "ranges": dist,
        "radius": audit["all_pair_halfwidth_95"],
        "refs": REFERENCES,
    }


def render(folder=DATA, details=ROOT):
    data = payload(folder, details)
    code = Path(__file__).with_name("explore.html").read_text()
    text = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    return code.replace("@@DATA@@", text)
