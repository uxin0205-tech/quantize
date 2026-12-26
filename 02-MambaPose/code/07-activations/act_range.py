"""Isolated range and within-group refinement probes on compact M04 A4 inputs."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from archive import setup_env
from region_dev import Pose
from region_formal import load
from region_layout import read

from .act_study import ROOT, all_regions, reference, rows
from .activation_ranges import apply, describe, policy
from .data import digest, study
from .m04_data import TAG, receipt

TARGET = ROOT / "range"
CAPS = (16, 8)


def field(method, cap, shift, refine):
    return f"{method}g{cap}s{shift}" + ("r" if refine else "")


def initial():
    return [
        all_regions(field(*p))
        for p in product(("std4", "peak4", "far4"), CAPS, (0, 2, 4), (False, True))
    ]


def capacity(k):
    caps = {describe(f)[1] for f in policy(k).values()}
    if len(caps) != 1:
        raise ValueError(("Group cap varies within case", k))
    return caps.pop()


@lru_cache(maxsize=1)
def meta():
    probe = read(TARGET / "verified.json")
    if probe["identity"] != reference()[0]:
        raise ValueError("Source differs from verified compact model")
    size = {}
    for k, case in probe["cases"].items():
        if (
            size.setdefault(capacity(k), case["total"]["bytes"])
            != case["total"]["bytes"]
        ):
            raise ValueError("Cost mismatch in controls")
    return {
        **reference()[0],
        "extended": digest(Path(__file__).with_name("activation_ranges.py")),
        "ranged_probe": digest(TARGET / "verified.json"),
    }, size


def cost(k):
    return meta()[1][capacity(k)]


def rank(data, k):
    return -data[k]["metrics"]["AP"], k


def replace(key, i, m):
    items = key.split("_")
    items[i] = m
    return "_".join(items)


def best(data, cap, keys):
    return sorted(
        (k for k in keys if capacity(k) == cap and data[k]["saturations"] == 0),
        key=lambda k: rank(data, k),
    )


def branches(data, cap):
    top = best(data, cap, initial())[:3]
    if len(top) < 3:
        raise ValueError("Insufficient valid A4 controls")
    _, _, s, r = describe(top[0].split("_")[0])
    options = [key.split("_")[0] for key in top] + [
        field(m, cap, s, r) for m in ("full4", "near4")
    ]
    return [[replace(top[0], i, m) for m in options] for i in range(4)]


def singles(data):
    return list(
        dict.fromkeys(k for cap in CAPS for group in branches(data, cap) for k in group)
    )


def joint(data):
    return [
        "_".join(
            best(data, cap, ks)[0].split("_")[i]
            for i, ks in enumerate(branches(data, cap))
        )
        for cap in CAPS
    ]


def contrasts(key):
    configs = [describe(f) for f in policy(key).values()]
    return {
        "std": all_regions(field("std4", capacity(key), 0, False)),
        "original_scale": "_".join(field(m, c, 0, r) for m, c, s, r in configs),
        "without_refinement": "_".join(field(m, c, s, False) for m, c, s, r in configs),
        "same_peaks": "_".join(field(m, c, 0, False) for m, c, s, r in configs),
    }


def experiment(data):
    pool = list(dict.fromkeys(initial() + singles(data) + joint(data)))
    selected = {str(c): best(data, c, pool)[0] for c in CAPS}
    ctrl = {label: contrasts(k) for label, k in selected.items()}
    check = list(
        dict.fromkeys(
            [*selected.values(), *(v for c in ctrl.values() for v in c.values())]
        )
    )
    return {
        "identity": meta()[0],
        "dev_candidates": pool,
        "chosen": selected,
        "controls": ctrl,
        "formal": check,
    }


def scores(split):
    data = rows("range/" + split)
    for k, v in data.items():
        if (
            meta()[0] != v["identity"]
            or k != v["key"]
            or v["bytes"] != cost(k)
            or sum(r[1] for r in v["scans"]) != 847872 * v["data"]["crops"]
            or sum(r[0] for r in v["scans"]) != v["saturations"]
        ):
            raise ValueError(("Altered A4 observation", k))
    return data


def run(samples, keys, split):
    unique = list(dict.fromkeys(keys))
    previous = scores(split)
    for i, k in enumerate(unique, 1):
        if k in previous:
            if previous[k]["data"] != samples.data:
                raise ValueError("Data mismatch")
            continue
        with TemporaryDirectory(dir=TARGET) as tmp:
            model = apply(load(TAG, meta()[0]["key"], study(TAG)), k)
            obs = samples.score(model, Path(tmp))
            receipt(
                TARGET / split / (k + ".json"),
                {
                    "key": k,
                    "identity": meta()[0],
                    "data": samples.data,
                    "bytes": cost(k),
                    **obs,
                },
            )
            print(
                i,
                len(unique),
                k,
                round(obs["metrics"]["AP"], 4),
                obs["saturations"],
                flush=True,
            )
            del model
    return scores(split)


def frozen():
    data = scores("dev")
    doc = experiment(data)
    if set(data) != set(doc["dev_candidates"] + doc["formal"]):
        raise ValueError("Ranged exploration incomplete")
    for mode in ("std4", "peak4", "far4"):
        k = all_regions(field(mode, 16, 0, False))
        before = read(ROOT / "dev" / (all_regions(mode) + ".json"))
        if any(data[k][n] != before[n] for n in ("metrics", "data", "bytes", "scans")):
            raise ValueError("Earlier scale unit could not be reproduced")
    doc["dev"] = {k: digest(TARGET / "dev" / (k + ".json")) for k in data}
    return doc


def verify(holdout=True):
    doc = read(TARGET / "locked.json")
    if frozen() != doc:
        raise ValueError("Decision drift")
    if holdout:
        rows = scores("holdout")
        if set(rows) != set(doc["formal"]) or any(
            v["data"]["images"] != 900 for v in rows.values()
        ):
            raise ValueError("Incomplete ranged holdout")
    return doc


@torch.inference_mode()
def develop():
    if (TARGET / "locked.json").exists() or (TARGET / "holdout").exists():
        raise ValueError("Ranged decisions already frozen")
    setup_env(TAG)
    torch.manual_seed(1220)
    samples = Pose()
    data = run(samples, initial(), "dev")
    data = run(samples, singles(data), "dev")
    data = run(samples, joint(data), "dev")
    run(samples, experiment(data)["formal"], "dev")
    doc = frozen()
    receipt(TARGET / "locked.json", doc)
    print("Frozen A4 range configurations", doc["chosen"], doc["formal"], flush=True)


@torch.inference_mode()
def confirm():
    from .act_holdout import Holdout

    doc = verify(holdout=False)
    if not (ROOT / "locked.json").is_file():
        raise ValueError("Finish primary activation choices first")
    run(Holdout(), doc["formal"], "holdout")
    verify()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "confirm", "verify"))
    arg = p.parse_args()
    if arg.stage == "verify":
        print(verify()["chosen"])
    else:
        {"dev": develop, "confirm": confirm}[arg.stage]()
