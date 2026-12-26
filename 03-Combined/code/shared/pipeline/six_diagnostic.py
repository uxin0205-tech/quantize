"""Cross the two differing regions and test sensitivity to unusually large layer errors."""

import argparse
import csv
import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from region_dev import Pose
from region_layout import ROOT as PROJECT
from region_layout import read, write

from . import act_holdout, paired_stage, six_study
from . import six_select as original
from .audit import Reference
from .data import digest
from .m04_data import TAG, prepare, receipt
from .m04_screen import BASE, Bank, inputs, regional
from .six_select import LIMIT, PARENT, RULES, candidates, minimize
from .storage import Costs

ROOT = PARENT / "six_diagnostic"
OBJECTIVES = ("mean", "contexts", "square", "fourth", "quarter", "worst", "geometric")
SECOND = 5600000


def identity():
    return {
        "source": digest(Path(__file__)),
        "plan": digest(PROJECT / "docs/m04-six-diagnostic-plan.md"),
        "original": digest(original.ROOT / "finalists.json"),
        "proposals": digest(original.ROOT / "proposals.json"),
    }


def errors(subset, m):
    e = [s["relative"][m] for s in subset]
    b = [x["B"] for x in e]
    return (
        math.fsum(b),
        math.fsum(max(x[r] for r in ("B", "F", "R")) for x in e),
        math.fsum(x * x for x in b),
        math.fsum(x**4 for x in b),
        math.fsum(sorted(b, reverse=True)[: math.ceil(len(b) / 4)]),
        max(b),
        math.fsum(math.sqrt(x["B"] * x["W"]) for x in e),
    )


def select():
    if (original.ROOT / "holdout").exists() and not (ROOT / "plan.json").exists():
        raise ValueError("This design must predate the original holdout")
    nominated = original.known()
    bank = Bank(TAG)
    rows, _ = inputs(bank)
    mat = read(PARENT / "screen.json")["matrices"]
    cost = Costs(bank, rows[BASE]["model_bytes"])
    choices, _, excluded = candidates(bank, rows, regional(mat), cost)
    if choices != nominated["choices"]:
        raise ValueError("Different allocation inputs")
    for z, methods in choices.items():
        subset = [v for v in mat.values() if v["region"] == z]
        for m, obs in methods.items():
            values = errors(subset, m)
            obs["loss"] = {
                r: round(1e16 * v) for r, v in zip(RULES, values, strict=True)
            }
    slots = {}
    for limit in (LIMIT, SECOND):
        n, overlap, opt = minimize(choices, excluded, cost.base, limit)
        if (n, overlap, opt) != minimize(choices, excluded, cost.base, limit, block=59):
            raise ValueError("Unstable search")
        slots[str(limit)] = {"eligible": n, "overlap": overlap, "results": {}}
        for name, (q, size, pattern) in zip(OBJECTIVES, opt.values(), strict=True):
            k = "_".join(pattern)
            if size != cost(k) or k in rows:
                raise ValueError("Unreliable candidate")
            slots[str(limit)]["results"][name] = {"key": k, "scaled": q, "bytes": size}
    if slots[str(LIMIT)]["results"]["mean"]["key"] != nominated["winners"]["B"]["key"]:
        raise ValueError("Inconsistent mean selection")
    whole = {}
    for m, r in product(sorted(choices["backbone"]), ("w7", "h7")):
        k = f"{m}_t64g4_t16g3_{r}"
        if choices["backbone"][m]["bits"] == 3 and cost(k) <= LIMIT:
            whole[m + "_" + r] = k
    prior = original.labels()
    if (
        len(whole) != 30
        or whole["e3_w7"] != prior["dg"]
        or whole["f3_h7"] != prior["b"]
    ):
        raise ValueError("Different factorial design")
    proposed = set(whole.values())
    for sub in slots.values():
        proposed.update(v["key"] for v in sub["results"].values())
    proposed -= set(prior.values())
    if set(rows).intersection(proposed):
        raise ValueError("Overlap with completed main models")
    add = {k: cost(k) for k in sorted(proposed)}
    report = {"identity": identity(), "factorial": whole, "search": slots, "extra": add}
    receipt(ROOT / "plan.json", report)
    print(len(whole), len(add), slots)


def plan():
    doc = read(ROOT / "plan.json")
    if doc["identity"] != identity():
        raise ValueError("Different study")
    return doc


def here(_):
    return ROOT


def scores(split):
    doc = plan()
    todo = {k: k for k in doc["extra"]}
    fresh = paired_stage.records(
        split, todo, source=here, root=ROOT, count=six_study.COUNT
    )
    current = six_study.records(split)
    if set(fresh) & set(current):
        raise ValueError("Repeated evaluation")
    data = {**fresh, **current}
    if len({r["data"]["crop_ids"] for r in data.values()}) != 1 or any(
        r["saturations"] for r in data.values()
    ):
        raise ValueError("Crops or range changed")
    if len({r["payload_sha256"] for r in data.values()}) != len(data):
        raise ValueError("Identical candidates")
    for k, v in doc["extra"].items():
        if fresh[k]["model_bytes"] != v or v > LIMIT:
            raise ValueError("Changed size")
    return data


def proof(split):
    data = scores(split)
    fresh = plan()["extra"]
    return {
        "plan": digest(ROOT / "plan.json"),
        "cases": {
            k: digest(
                (
                    ROOT
                    if k in fresh
                    else original.ROOT
                    if split == "holdout"
                    else original.source(k)
                )
                / split
                / (k + ".json")
            )
            for k in data
        },
    }


@torch.inference_mode()
def run(split):
    prepare()
    bank = Bank(TAG)
    if split == "dev":
        cohort = Pose()
    else:
        six_study.verify()
        if proof("dev") != read(ROOT / "dev.json"):
            raise ValueError("Development records changed")
        extended = (*act_holdout.COHORTS, (six_study.SPLIT, "six", six_study.COUNT))
        with patch.object(act_holdout, "COHORTS", extended):
            cohort = act_holdout.Holdout(six_study.SPLIT)
    todo = {k: k for k in plan()["extra"]}
    paired_stage.assess(
        bank,
        Reference(bank),
        cohort,
        todo,
        split,
        root=ROOT,
        source=here,
        count=six_study.COUNT,
    )
    receipt(ROOT / (split + ".json"), proof(split))


def analyse():
    doc = plan()
    dev = scores("dev")
    held = scores("holdout")
    for name in ("dev", "holdout"):
        if proof(name) != read(ROOT / (name + ".json")):
            raise ValueError("Scoring record changed")
    if any(dev[k]["payload_sha256"] != held[k]["payload_sha256"] for k in dev):
        raise ValueError("Weights differ between splits")
    rows = {
        k: {
            "bytes": d["model_bytes"],
            "dev": d["metrics"]["AP"],
            "holdout": held[k]["metrics"]["AP"],
        }
        for k, d in dev.items()
    }
    pairs = {}
    for arm, k in doc["factorial"].items():
        m, readout = arm.split("_")
        single = read(PARENT / "dev" / (m + "_w8_w8_w8.json"))
        rec = pairs.setdefault(m, {"single": single["metrics"]["AP"]})
        rec[readout] = rows[k]
    effects = {}
    for name in ("dev", "holdout"):

        def y(m, r, split=name):
            return pairs[m][r][split]

        fs = [y("f3", r) - y("e3", r) for r in ("w7", "h7")]
        hw = [y(m, "h7") - y(m, "w7") for m in ("e3", "f3")]
        gap = rows[original.labels()["b"]][name] - rows[original.labels()["dg"]][name]
        if (
            abs(gap - (sum(fs) + sum(hw)) / 2) > 1e-10
            or abs(fs[1] - fs[0] - hw[1] + hw[0]) > 1e-10
        ):
            raise ValueError("Contrasts do not decompose")
        effects[name] = {
            "difference": gap,
            "backbone": sum(fs) / 2,
            "readout": sum(hw) / 2,
            "interaction": fs[1] - fs[0],
            "w7": fs[0],
            "h7": fs[1],
            "e3": hw[0],
            "f3": hw[1],
        }
    return {"selection": doc, "rows": rows, "paired": pairs, "contrasts": effects}


def publish(out):
    data = analyse()
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        write(folder / "m04-six-diagnostic.json", data)
        with (folder / "m04-six-diagnostic.csv").open(
            "x", newline="", encoding="utf-8-sig"
        ) as f:
            dest = csv.writer(f)
            dest.writerow(
                [
                    "key",
                    "bytes",
                    "development_AP",
                    "holdout_AP",
                    "factorial",
                    "allocation",
                ]
            )
            for k, row in data["rows"].items():
                labels = [
                    limit + "_" + label
                    for limit, group in data["selection"]["search"].items()
                    for label, v in group["results"].items()
                    if v["key"] == k
                ]
                dest.writerow(
                    [
                        k,
                        row["bytes"],
                        row["dev"],
                        row["holdout"],
                        k in data["selection"]["factorial"].values(),
                        ",".join(labels),
                    ]
                )
        if any((out / f.name).exists() for f in folder.iterdir()):
            raise FileExistsError("Existing diagnostic results")
        for f in folder.iterdir():
            (out / f.name).hardlink_to(f)
    print(data["contrasts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "dev", "holdout", "report"))
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    args = p.parse_args()
    if args.action == "select":
        select()
    elif args.action == "report":
        publish(args.out)
    else:
        run(args.action)
