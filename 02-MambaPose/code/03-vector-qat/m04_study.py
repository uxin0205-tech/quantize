"""One-zone nominations, controlled combinations and multiplier QAT for release 06."""

import argparse
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType
from unittest.mock import patch

import torch

from adaptive import m04_qat
from adaptive.m04_data import Confirmation, fit_crops, prepare
from adaptive.m04_local import teacher
from adaptive.storage import Bank
from infer import network
from region_dev import Pose

from .competition import LAMBDA, PLANS, objective
from .pose_reader import read as joint4
from .protocol import BASE, RUN, check, original, read, screen, sha, write

STUDY = RUN / "m04/study"
CONTROL = "qa0vb_qa0vs_qa0vt_w8"
T3 = "t3_t3_t3_w8"
T4 = "t4_t4_t4_w8"


def combinations():
    plan = read(RUN / "m04/screen.json")
    candidates = plan["nominations"]
    if candidates != {"3": "a3_m3_f3_w8", "4": "b4_p4_v4_w8"}:
        raise ValueError("Check the original one-region nominations")
    grid = [("t3", v) for v in candidates["3"].split("_")[:3]]
    return ["_".join((*row, "w8")) for row in itertools.product(*grid)], [
        T4,
        candidates["4"],
    ]


def hydrated(folder=STUDY):
    bank = Bank("m04")
    low, high = combinations()
    for key in [BASE, CONTROL, *low, *high]:
        bank.components(key)
    bank.root = folder
    bank.store = folder / "bank"
    bank.store.mkdir(parents=True, exist_ok=True)
    return bank


def method(mode):
    return "_".join([PLANS[mode] + "v" + s for s in "bst"] + ["w8"])


def order(row):
    return -row["metrics"]["AP"], row["model_bytes"], row["key"]


@torch.inference_mode()
def score(bank, keys, split="dev"):
    torch.manual_seed(1220)
    rows = {}
    data = None
    for key in dict.fromkeys(keys):
        dest = bank.root / split / (key + ".json")
        if dest.exists():
            rows[key] = read(dest)
            if rows[key]["bank_hashes"] != {
                m: bank.info(m)["sha256"] for m in set(key.split("_"))
            }:
                raise ValueError("Cached result has different weights")
            continue
        if data is None:
            data = Pose() if split == "dev" else Confirmation()
            # Bound peak activation memory while preserving the order and membership.
            data.batches = [
                (chunk, annotations[j : j + len(chunk)])
                for pixels, annotations in data.batches
                for j in range(0, len(pixels), 16)
                for chunk in [pixels[j : j + 16]]
            ]
            if sum(len(xs) for xs, _ in data.batches) != data.data["crops"]:
                raise ValueError("Invalid micro-batch split")
        with TemporaryDirectory(dir=bank.root) as tmp:
            folder = Path(tmp)
            result = bank.export(key, folder / "raw")
            bank.verify_file(key, folder / "raw")
            _, net = network(folder / "raw")
            if net.unused:
                raise ValueError("Unused weight")
            net.read = MethodType(joint4, net)
            measured = data.score(net, folder)
            if (
                measured["saturations"]
                or sum(c[1] for c in measured["scans"]) != data.data["crops"] * 847872
            ):
                raise ValueError("SS2D scan mismatch")
            result.update(measured, data=data.data, joint_group=4)
            source = original("m04") / split / (key + ".json")
            if source.exists():
                prev = read(source)
                if (
                    prev["data"] != data.data
                    or prev["payload_sha256"] != result["payload_sha256"]
                    or abs(prev["metrics"]["AP"] - result["metrics"]["AP"]) > 1e-7
                ):
                    raise ValueError(("Original M04 did not reproduce", key))
            write(dest, result)
            print(split, key, result["metrics"], result["model_bytes"], flush=True)
            rows[key] = result
            del net
    if len({r["data"]["crop_ids"] for r in rows.values()}) != 1:
        raise ValueError("Non-paired scores")
    return rows


def nominate():
    write(RUN / "m04/screen.json", screen())
    bank = hydrated()
    low, high = combinations()
    results = score(bank, [T3, low[-1], *low, *high, BASE, CONTROL])
    rank = lambda group: [
        r["key"] for r in sorted((results[k] for k in group), key=order)
    ]
    a, b = rank(low), rank(high)
    selection = {
        "start": a[0],
        "3bit_order": a,
        "4bit_order": b,
        "AP": {k: r["metrics"]["AP"] for k, r in results.items()},
        "condition": "highest development AP in the eight W3338 configurations, then smallest raw bundle, then name",
        "training": list(PLANS),
        "loss": sha(Path(__file__).with_name("competition.py")),
        "lambda": LAMBDA,
        "seed": 1221,
        "n": 2048,
        "epochs": 8,
        "batch": 32,
    }
    print(selection, flush=True)
    write(STUDY / "start.json", selection)


def train(mode, smoke=False):
    start = read(STUDY / "start.json")
    if start["loss"] != sha(Path(__file__).with_name("competition.py")):
        raise ValueError("Training objective changed")
    bank = hydrated(STUDY / "smoke" if smoke else STUDY)
    size, epochs = (768, 1) if smoke else (start["n"], start["epochs"])
    crops, info = fit_crops(size, start["seed"], True)
    ref = teacher(bank, crops)
    pixels = torch.cat(crops).cuda()
    with patch.object(m04_qat, "loss", objective(mode)):
        child = m04_qat.optimize(
            bank,
            start["start"],
            PLANS[mode],
            "v",
            epochs,
            pixels,
            ref,
            info,
            start["batch"],
        )
    if child != method(mode):
        raise ValueError("Wrong student")
    report = read(bank.store / child.split("_")[0] / "diagnostics.json")
    if not smoke and (report["optimizer_steps"], report["fit"], report["check"]) != (
        392,
        1558,
        490,
    ):
        raise ValueError("Training budget or split changed")
    detail = {
        "key": child,
        "mode": mode,
        "loss": start["loss"],
        "input": info["input_sha256"],
        "start": start["start"],
        "hashes": {z: bank.info(z)["sha256"] for z in child.split("_")},
        "diagnostics": report,
    }
    write(bank.root / "training" / (mode + ".json"), detail)
    print(child, report["retained"], report["optimizer_steps"], flush=True)


def decide():
    bank = hydrated()
    start = read(STUDY / "start.json")
    candidates = [method(m) for m in PLANS]
    train = [read(STUDY / "training" / (m + ".json")) for m in PLANS]
    if len({(t["input"], t["start"], t["loss"]) for t in train}) != 1:
        raise ValueError("Training controls differ")
    keys = [start["start"], *candidates, CONTROL]
    dev = score(bank, keys)
    ranking = [r["key"] for r in sorted(dev.values(), key=order)]
    # Choose once, before opening the second split. Keep an explicit no-change option.
    lock = {
        "chosen": ranking[0],
        "order": ranking,
        "AP": {k: dev[k]["metrics"]["AP"] for k in ranking},
        "methods": dict(zip(PLANS, candidates, strict=True)),
    }
    write(STUDY / "locked.json", lock)
    held = score(bank, [*keys, BASE, start["4bit_order"][0]], "confirmation")
    confirm = {k: r["metrics"]["AP"] for k, r in held.items()}
    deltas = {
        m: confirm[method("spatial")] - confirm[method(m)]
        for m in PLANS
        if m != "spatial"
    }
    result = {
        **lock,
        "confirmation_AP": confirm,
        "spatial_minus": deltas,
        "split": held[BASE]["data"],
        "spatial_beats_all_controls": all(v > 0 for v in deltas.values()),
    }
    print(result, flush=True)
    write(STUDY / "decision.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("nominate", "decide", "smoke", *PLANS))
    a = p.parse_args()
    write(RUN / "source.json", check())
    prepare()
    if a.action == "nominate":
        nominate()
    elif a.action == "decide":
        decide()
    elif a.action == "smoke":
        train("spatial", True)
    else:
        train(a.action)
