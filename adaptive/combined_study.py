"""Evaluate complete packed profiles while preserving seven previously tested controls."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from region_dev import Pose
from region_layout import read

from .act_formal import evaluate_models
from .act_holdout import Holdout
from .combined_data import (
    MAIN,
    NAMES,
    NEW,
    REUSED,
    ROOT,
    deployed,
    directory,
    metadata,
    paths,
    sources,
)
from .combined_package import verified
from .data import digest
from .dev import BASE
from .m04_data import TAG, prepare, receipt


def records(split):
    if split == "dev":
        population = read(MAIN / "dev" / (BASE + ".json"))["data"]
    else:
        doc = read(ROOT / "images.json")
        population = {k: v for k, v in doc.items() if k not in ("ids", "image_ids")}
        if (
            population["split"],
            population["images"],
            population["excluded_fit"],
            population["overlap"],
        ) != ("combined-v1", 2000, 34881, 0):
            raise ValueError("Overlapping or changed holdout")
    rows = {}
    for k in NAMES:
        row = read(ROOT / split / (k + ".json"))
        if (
            row["profile"] != k
            or row["data"] != population
            or row["config"] != metadata(k)
            or row["manifest"] != digest(ROOT / "verified.json")
            or not math.isfinite(row["metrics"]["AP"])
            or abs(row["metrics"]["AP"] - row["scores"]["AP"]) > 1e-8
            or sum(q for _, q in row["scans"]) != 847872 * population["crops"]
            or row["saturations"] != sum(v for v, _ in row["scans"])
        ):
            raise ValueError(("Configuration or scans changed", k))
        if k in REUSED and split == "dev":
            p, key = paths(k)
            d = read(p / "dev" / (key + ".json"))
            if any(row[t] != d[t] for t in ("scores", "data", "scans")):
                raise ValueError(("Development replay differs", k))
        rows[k] = row
    return rows


def propose():
    rows = records("dev")
    return {
        "sources": sources(),
        "dev": {k: digest(ROOT / "dev" / (k + ".json")) for k in rows},
        "formal_keys": list(NEW),
        "replay": {
            k: [str(p.relative_to(MAIN)), key] for k, (p, key) in REUSED.items()
        },
    }


def nominees():
    plan = propose()
    if read(ROOT / "finalists.json") != plan:
        raise ValueError("Different development configuration")
    return plan


def freeze():
    plan = nominees()
    rows = records("holdout")
    return {
        **plan,
        "images": digest(ROOT / "images.json"),
        "holdout": {k: digest(ROOT / "holdout" / (k + ".json")) for k in rows},
    }


def verify():
    lock = freeze()
    if read(ROOT / "locked.json") != lock:
        raise ValueError("Different combined experiment")
    return lock


@torch.inference_mode()
def score(split):
    verified()
    prepare()
    if split == "holdout":
        nominees()
        cohort = Holdout("combined-v1")
    else:
        cohort = Pose()
    for k in NAMES:
        path = ROOT / split / (k + ".json")
        if path.exists():
            continue
        net, row = deployed(k)
        with TemporaryDirectory(dir=ROOT) as tmp:
            r = cohort.score(net, Path(tmp))
        receipt(
            path,
            {
                "profile": k,
                "config": metadata(k),
                "manifest": digest(ROOT / "verified.json"),
                "data": cohort.data,
                **r,
            },
        )
        print(
            k,
            row["model_bytes"],
            round(r["metrics"]["AP"], 5),
            r["saturations"],
            flush=True,
        )
        del net
    if split == "dev":
        receipt(ROOT / "finalists.json", propose())
    else:
        receipt(ROOT / "locked.json", freeze())


def identify(k):
    return metadata(k), digest(ROOT / "locked.json")


def result(k):
    f = directory(k)
    d = read(f / "scores.json")
    r = d["results"]
    sha = (
        metadata(k)["weights"]
        if k != BASE
        else read(MAIN / "dev" / (k + ".json"))["payload_sha256"]
    )
    if (
        d["payload_sha256"] != sha
        or d["model"] != TAG
        or d["split"] != "val"
        or (r["images"], r["crops"]) != (5000, 104125)
        or sum(v for _, v in r["scan_saturations_updates"]) != 104125 * 847872
        or not math.isfinite(r["scores"]["AP"])
    ):
        raise ValueError(("Missing scores or different weights", k))
    if k in NEW and (
        d["activation"] != k
        or (d["identity"], d["lock"]) != identify(k)
        or d["matches"] != digest(f / "integer.matches.npz")
    ):
        raise ValueError(("Invalid experiment", k))
    return d


@torch.inference_mode()
def formal(batch):
    verified()
    verify()
    prepare()
    missing = [k for k in NEW if not directory(k).is_dir()]
    for offset in range(0, len(missing), batch):
        nets = {k: deployed(k)[0] for k in missing[offset : offset + batch]}
        with TemporaryDirectory(dir=ROOT) as t:
            evaluate_models(nets, Path(t), identify, directory, result)
        del nets
    if len({result(k)["crop_ids"] for k in NEW}) != 1:
        raise ValueError("Different formal COCO detections")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "holdout", "formal", "verify"))
    p.add_argument("--batch", type=int, choices=range(1, 7), default=3)
    args = p.parse_args()
    if args.stage == "formal":
        formal(args.batch)
    elif args.stage == "verify":
        print(verified(), len(verify()["formal_keys"]))
    else:
        score(args.stage)
