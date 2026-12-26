"""Four-region feature storage experiment with a frozen choice at each bit budget."""

import argparse
import math
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from region_dev import Pose
from region_layout import read

from . import act_formal
from .act_holdout import Holdout
from .act_study import all_regions
from .data import digest, study
from .dev import BASE
from .m04_data import TAG, prepare, receipt
from .narrow_codec import MODES
from .narrow_m04 import Narrow
from .narrow_probe import ROOT, compact, identity, layout, verified

ORIGINAL = "compact"
LIMITS = {"9.5": 9.5, "11": 11, "14": 14}


def grid():
    return ["_".join(fields) for fields in product(("switch", "wide"), repeat=4)]


def common():
    return [all_regions(k) for k in MODES]


def initial():
    return list(dict.fromkeys([*common(), *grid()]))


def cost(counts, key):
    if key == ORIGINAL:
        n = sum(v["values"] for v in counts.values())
        return {
            "values": n,
            "boundary_bytes": 4 * n,
            "mean_bits": 32,
            "reduction_pct": 0,
        }
    return layout(counts, key)


def records(folder, keys):
    ref = identity()
    counts = verified()["counts"]
    data = {}
    for key in keys:
        row = read(ROOT / folder / (key + ".json"))
        info = row["data"]
        if (
            row["key"] != key
            or row["identity"] != ref
            or row["layout"] != cost(counts, key)
            or sum(v[1] for v in row["scans"]) != 847872 * info["crops"]
            or sum(v[0] for v in row["scans"]) != row["saturations"]
            or not math.isfinite(row["metrics"]["AP"])
            or abs(row["scores"]["AP"] - row["metrics"]["AP"]) > 1e-8
        ):
            raise ValueError(("Incomplete evaluation", folder, key))
        data[key] = row
    split = next(iter(data.values()))["data"]
    if any(row["data"] != split for row in data.values()):
        raise ValueError("Mixed crops")
    if folder == "dev":
        baseline = read(study(TAG) / "dev" / (ref["key"] + ".json"))
        if split != baseline["data"] or (
            ORIGINAL in data and data[ORIGINAL]["scores"] != baseline["scores"]
        ):
            raise ValueError("Development data changed")
    else:
        images = read(ROOT / "images.json")
        if (
            split["images"],
            split["excluded_fit"],
            split["overlap"],
            split["split"],
        ) != (1600, 31581, 0, "narrow-v1") or split != {
            k: v for k, v in images.items() if k not in ("image_ids", "ids")
        }:
            raise ValueError("Holdout membership mismatch")
    return data


def choose():
    d = records("dev", initial())
    opted = {}
    for name, cap in LIMITS.items():
        pool = [
            k
            for k in grid()
            if d[k]["layout"]["mean_bits"] <= cap and not d[k]["saturations"]
        ]
        if not pool:
            raise ValueError(("No eligible feature layout", cap))
        opted[name] = min(
            pool,
            key=lambda k: (-d[k]["metrics"]["AP"], d[k]["layout"]["boundary_bytes"], k),
        )
    peers = {cap: k.replace("switch", "g16") for cap, k in opted.items()}
    finalists = list(
        dict.fromkeys([*common(), *opted.values(), *peers.values(), ORIGINAL])
    )
    return {
        "identity": identity(),
        "limits": LIMITS,
        "chosen": opted,
        "peers": peers,
        "finalists": finalists,
    }


def nominations():
    plan = choose()
    keys = list(dict.fromkeys([*initial(), *plan["finalists"]]))
    data = records("dev", keys)
    for cap, k in plan["chosen"].items():
        if (
            data[k]["layout"]["boundary_bytes"]
            != data[plan["peers"][cap]]["layout"]["boundary_bytes"]
        ):
            raise ValueError("Unmatched feature cost")
    return {
        **plan,
        "development": keys,
        "dev_hashes": {k: digest(ROOT / "dev" / (k + ".json")) for k in keys},
        "probe": digest(ROOT / "probe.json"),
    }


def freeze():
    plan = nominations()
    if plan != read(ROOT / "finalists.json"):
        raise ValueError("Nomination changed")
    rows = records("holdout", plan["finalists"])
    return {
        **plan,
        "holdout_hashes": {k: digest(ROOT / "holdout" / (k + ".json")) for k in rows},
        "formal_keys": [k for k in rows if k != ORIGINAL],
        "holdout": digest(ROOT / "images.json"),
    }


def verify():
    d = freeze()
    if d != read(ROOT / "locked.json"):
        raise ValueError("Feature experiment changed")
    return d


@torch.inference_mode()
def score(stage):
    probe = verified()
    ref = probe["identity"]
    prepare()
    if stage == "dev":
        split = Pose()

        def queue():
            yield from initial()
            yield from choose()["finalists"]
    else:
        plan = nominations()
        if plan != read(ROOT / "finalists.json"):
            raise ValueError("Development changed")
        split = Holdout("narrow-v1")

        def queue():
            return plan["finalists"]

    for k in queue():
        path = ROOT / stage / (k + ".json")
        if path.exists():
            continue
        net = compact()
        if k != ORIGINAL:
            net = Narrow(net, k)
        with TemporaryDirectory(dir=ROOT) as tmp:
            result = split.score(net, Path(tmp))
        info = cost(probe["counts"], k)
        receipt(
            path,
            {"identity": ref, "key": k, "layout": info, "data": split.data, **result},
        )
        print(
            stage,
            k,
            round(info["mean_bits"], 5),
            round(result["metrics"]["AP"], 5),
            result["saturations"],
            flush=True,
        )
        del net
    if stage == "dev":
        receipt(ROOT / "finalists.json", nominations())
    else:
        receipt(ROOT / "locked.json", freeze())


def directory(k):
    if k in (BASE, ORIGINAL):
        name = BASE if k == BASE else identity()["key"]
        return study(TAG) / "formal" / name / "coco"
    return ROOT / "formal" / k / "coco"


def record_for(k):
    return identity(), digest(ROOT / "locked.json")


def result(k):
    folder = directory(k)
    d = read(folder / "scores.json")
    r = d["results"]
    if (r["images"], r["crops"]) != (5000, 104125) or sum(
        v[1] for v in r["scan_saturations_updates"]
    ) != 847872 * 104125:
        raise ValueError(("Incomplete formal result", k))
    if k not in (BASE, ORIGINAL) and (
        (d["identity"], d["lock"]) != record_for(k)
        or d["activation"] != k
        or d["matches"] != digest(folder / "integer.matches.npz")
    ):
        raise ValueError(("Formal result changed", k))
    if k != BASE and d["payload_sha256"] != identity()["weights"]:
        raise ValueError("Wrong weight payload")
    return d


@torch.inference_mode()
def formal(batch):
    keys = verify()["formal_keys"]
    prepare()
    missing = [k for k in keys if not directory(k).exists()]
    # Reuse the exact COCO evaluator and only substitute model construction and receipts.
    with ExitStack() as stack:
        for name, fn in (
            ("apply_input", Narrow),
            ("record_for", record_for),
            ("check", result),
            ("directory", directory),
        ):
            stack.enter_context(patch.object(act_formal, name, fn))
        for j in range(0, len(missing), batch):
            with TemporaryDirectory(dir=ROOT) as tmp:
                act_formal.evaluate(missing[j : j + batch], Path(tmp))
    if len({result(k)["crop_ids"] for k in keys}) != 1:
        raise ValueError("Unequal COCO boxes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "holdout", "verify", "formal"))
    p.add_argument("--batch", type=int, choices=range(1, 6), default=3)
    a = p.parse_args()
    if a.stage == "verify":
        print(verify()["chosen"])
    elif a.stage == "formal":
        formal(a.batch)
    else:
        score(a.stage)
