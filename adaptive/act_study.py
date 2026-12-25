"""Predeclared M04 packed-input experiment on the frozen compact weight model."""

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

from .data import digest, study
from .m04_data import TAG, receipt
from .packed_activations import METHODS, REGIONS, install, policy, spec
from .selection import verify_ledgers

BASE = "a8_a8_a8_a8"
ROOT = study(TAG) / "activation"
TIERS = {"balanced": (18, 28), "compact": (28, 38), "small": (38, 101)}


def all_regions(label):
    return "_".join([label] * 4)


def single(i, label):
    fields = BASE.split("_")
    fields[i] = label
    return "_".join(fields)


def uniform(key):
    return "_".join("a8" if f == "a8" else "std" + f[-1] for f in policy(key).values())


def controls():
    return [
        BASE,
        *(
            all_regions(name + str(b))
            for b in (4, 6)
            for name in ("std", "full", "peak", "neg")
        ),
    ]


def screen():
    cases = [BASE]
    for b in (6, 4):
        for name in METHODS:
            fmt = name + str(b)
            cases.append(all_regions(fmt))
            cases.extend(single(i, fmt) for i in range(4))
    return cases


@lru_cache(maxsize=1)
def reference():
    lock = verify_ledgers(TAG)
    leader = lock["chosen"]["compact"]
    probe = read(ROOT / "verified.json")
    if probe["payload"] != leader["payload_sha256"] or probe["key"] != leader["key"]:
        raise ValueError("Activation tests do not cover the selected model")
    size = {}
    for width, fmt in [(4, "std4"), (6, "std6"), (8, "a8")]:
        summary = probe["cases"][all_regions(fmt)]
        if summary["matches"] != 63 or summary["total"]["calls"] != 78:
            raise ValueError("Unverified activation sites")
        size[width] = {
            k: v["packed_bytes"] + v["scale_count"] * 2
            for k, v in summary["zones"].items()
        }
    source = Path(__file__).with_name("packed_activations.py")
    meta = {
        "key": leader["key"],
        "weights": leader["payload_sha256"],
        "code": digest(source),
        "probe": digest(ROOT / "verified.json"),
    }
    return meta, size


def cost(key):
    size = reference()[1]
    return sum(size[spec(fmt)[0]][k] for k, fmt in policy(key).items())


def tier(key):
    saved = 100 * (1 - cost(key) / cost(BASE))
    return next((k for k, (lo, hi) in TIERS.items() if lo <= saved < hi), None)


def rows(split):
    return {p.stem: read(p) for p in sorted((ROOT / split).glob("*.json"))}


def identity(row, key):
    if (
        row["identity"] != reference()[0]
        or row["key"] != key
        or row["bytes"] != cost(key)
    ):
        raise ValueError(("Activation model changed", key))


def ranking(data, k):
    return (-data[k]["metrics"]["AP"], cost(k), k)


def grid(data):
    selected = {}
    for i, z in enumerate(REGIONS):
        options = {8: "a8"}
        for bit in (4, 6):
            pool = [method + str(bit) for method in METHODS if method != "neg"]
            pool = [m for m in pool if not data[single(i, m)]["saturations"]]
            options[bit] = min(pool, key=lambda f: ranking(data, single(i, f)))
        selected[z] = options
    cases = []
    for widths in product((4, 6, 8), repeat=4):
        key = "_".join(selected[z][b] for z, b in zip(REGIONS, widths, strict=True))
        if not tier(key):
            continue
        for method in ("std", "peak"):
            cases.append("_".join(method + str(b) if b != 8 else "a8" for b in widths))
        cases.append(key)
    return list(dict.fromkeys(cases))


def score(data, keys, split):
    meta, _ = reference()
    previous = rows(split)
    keys = list(dict.fromkeys(keys))
    remaining = sum(k not in previous for k in keys)
    step = 0
    for key in keys:
        if key in previous:
            identity(previous[key], key)
            if previous[key]["data"] != data.data:
                raise ValueError("Changed input sample")
            continue
        with TemporaryDirectory(dir=ROOT) as td:
            net = install(load(TAG, meta["key"], study(TAG)), key)
            result = data.score(net, Path(td))
            if sum(q[1] for q in result["scans"]) != data.data["crops"] * 847872:
                raise ValueError("Missing state updates")
            if key == BASE and split == "dev":
                r = read(study(TAG) / "locked.json")["chosen"]["compact"]
                if result["metrics"] != r["metrics"] or data.data != r["data"]:
                    raise ValueError("Unchanged A8 no longer reproduces development AP")
            row = {
                "key": key,
                "identity": meta,
                "data": data.data,
                "bytes": cost(key),
                **result,
            }
            receipt(ROOT / split / (key + ".json"), row)
            step += 1
            print(
                f"{step}/{remaining}",
                key,
                cost(key),
                round(row["metrics"]["AP"], 4),
                row["saturations"],
                flush=True,
            )
            del net


@torch.inference_mode()
def develop():
    if (ROOT / "finalists.json").exists() or (ROOT / "holdout").exists():
        raise ValueError("Activation study nomination already frozen")
    setup_env(TAG)
    torch.manual_seed(1220)
    samples = Pose()
    first = screen()
    receipt(ROOT / "screen.json", first)
    score(samples, first, "dev")
    cross = grid(rows("dev"))
    receipt(ROOT / "cross.json", cross)
    score(samples, cross, "dev")
    data = rows("dev")
    if set(data) != set(first + cross):
        raise ValueError("Incomplete development")
    print("Development complete", len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev",))
    parser.parse_args()
    develop()
