"""Matched 3-bit QAT based on the frozen W8 coordinates. Only multipliers may change."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from adaptive import m04_data, m04_qat
from adaptive.m04_local import indices, teacher
from adaptive.m04_readout import load
from adaptive.storage import Bank
from m04_integer import U

from .m04_study import score
from .protocol import BASE, PUB, read, sha, write
from .site_plan import (
    ARMS,
    NEW,
    PARENT,
    PRIOR,
    SCORE,
    SEEDS,
    SITE,
    folder,
    key,
    label,
    prefix,
    training,
    validate,
)
from .site_readout import coordinates, distances, inspect, objective_for
from .system_eval import HERE
from .thesis_cells import digest


def bank_at(root):
    bank = Bank("m04")
    bank.components(PARENT)
    bank.components(BASE)
    bank.root = root
    bank.store = root / "bank"
    bank.store.mkdir(parents=True, exist_ok=True)
    return bank


@torch.no_grad()
def frozen(bank, crops):
    ref = teacher(bank, crops)
    q, v, prob, score = ref
    model = load(bank, BASE)
    penalties = []
    for i in range(0, len(q), 32):
        sub = slice(i, i + 32)
        query = (q[sub] * U).int()
        cells = (v[sub] * U).int()
        grid = coordinates(model, query, cells)
        site = prob[sub].argmax(-1)
        if i == 0:
            out, first = inspect(model, crops[0].cuda())
            if (
                not torch.equal(first, grid)
                or not torch.equal(site, out["selected"])
                or not torch.equal(out["score"].float() / 32768, score[sub])
            ):
                raise ValueError("Teacher coordinates or probabilities changed")
        penalties.append(distances(grid, site))
    cost = torch.cat(penalties)
    if (
        not torch.isfinite(cost).all()
        or cost.gather(-1, prob.argmax(-1, keepdim=True)).count_nonzero()
    ):
        raise ValueError("Bad teacher penalty")
    return ref, cost


def train(seed, arm, root, smoke=False):
    m04_data.prepare()
    torch.manual_seed(seed)
    bank = bank_at(root)
    size, epochs = (128, 1) if smoke else (2048, 8)
    with patch.object(m04_data, "study", lambda tag: root / "inputs"):
        crops, info = m04_data.fit_crops(size, seed, True)
    if (
        not smoke
        and seed == 1221
        and info["input_sha256"] != read(training(1221, "vector"))["input"]
    ):
        raise ValueError("Input order changed vs. three original controls")
    fit, valid = indices(info)
    ids = info["image_ids"]
    train_ids = {ids[i] for i in fit.tolist()}
    held = {ids[i] for i in valid.tolist()}
    if train_ids & held:
        raise ValueError("Training and holdback overlap")
    ref, cost = frozen(bank, crops)
    record = {
        "input": info["input_sha256"],
        "fit": len(fit),
        "check": len(valid),
        "fit_images": len(train_ids),
        "check_images": len(held),
        "cost_digest": digest(cost.cpu().numpy()),
        "teacher": [digest(x.cpu().numpy()) for x in ref],
        "steps": epochs * ((len(fit) + 31) // 32),
    }
    write(root / "inputs" / f"teacher-{seed}.json", record)
    with patch.object(m04_qat, "loss", objective_for(arm, cost)):
        child = m04_qat.optimize(
            bank,
            PARENT,
            prefix(seed, arm),
            "v",
            epochs,
            torch.cat(crops).cuda(),
            ref,
            info,
            32,
        )
    if child != key(seed, arm):
        raise ValueError(child)
    diagnostic = read(bank.store / child.split("_")[0] / "diagnostics.json")
    if (diagnostic["optimizer_steps"], diagnostic["fit"], diagnostic["check"]) != (
        record["steps"],
        len(fit),
        len(valid),
    ):
        raise ValueError("Training budget or split changed")
    hashes = {m: bank.info(m)["sha256"] for m in child.split("_")}
    if smoke:
        print(
            "Pilot training",
            child,
            record["steps"],
            "steps",
            len(fit),
            len(valid),
            flush=True,
        )
        return
    write(
        training(seed, arm),
        {
            "key": child,
            "mode": arm,
            "seed": seed,
            "input": info["input_sha256"],
            "start": PARENT,
            "hashes": hashes,
            "diagnostics": diagnostic,
            "plan": sha(SITE / "plan.json"),
            "teacher": record,
        },
    )


def package(seed, arm):
    from .method_package import export_model

    m04_data.prepare()
    bank = bank_at(SITE)
    k = key(seed, arm)
    name = label(seed, arm)
    receipt = read(training(seed, arm))
    if receipt["hashes"] != {
        m: bank.info(m)["sha256"] for m in k.split("_")
    } or receipt["plan"] != sha(SITE / "plan.json"):
        raise ValueError("Training archive mismatch")
    dev = score(bank, [k])[k]
    hold = score(bank, [k], "confirmation")[k]
    for split, run in [("dev", dev), ("confirmation", hold)]:
        if run["data"] != read(PRIOR / split / (PARENT + ".json"))["data"]:
            raise ValueError("Different M04 split")
    export_model(name, "m04", k, bank, folder(seed, arm))
    verified(seed, arm)


def verified(seed, arm):
    meta = read(folder(seed, arm) / "model.json")
    k = key(seed, arm)
    runtime = folder(seed, arm) / "runtime"
    if (
        meta["key"] != k
        or meta["profile"] != label(seed, arm)
        or meta["anchored"]
        or meta["manifest"] != sha(runtime / "SHA256SUMS")
        or meta["qms"] != sha(runtime / "models" / (label(seed, arm) + ".qms"))
        or any(
            read(SITE / split / (k + ".json"))["payload_sha256"]
            != meta["raw"]["payload_sha256"]
            for split in ["dev", "confirmation"]
        )
    ):
        raise ValueError("Export differs from scored integers")
    return meta


def system(seed, arm):
    from .system_pose import run

    name = label(seed, arm)
    if (seed, arm) in NEW:
        verified(seed, arm)
        bundle = folder(seed, arm)
    else:
        if (
            sha(PUB / "06-m04-qat/models/plain.qms")
            != read(PRIOR / "encoding.json")["plain"]["file_sha256"]
        ):
            raise ValueError("Unexpected archived weights")
        bundle = None
    run("compact", name, bundle=bundle)
    if (
        read(HERE / "scores" / ("compact-" + name) / "proof.json")["scores"]["boxes"]
        != 10750
    ):
        raise ValueError("Different crops")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("fit", "pack", "score", "pilot"))
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=list(ARMS))
    a = p.parse_args()
    if a.action == "pilot":
        with TemporaryDirectory() as tmp:
            train(a.seed, a.arm, Path(tmp), True)
        return
    validate()
    if (a.seed, a.arm) not in (SCORE if a.action == "score" else NEW):
        raise ValueError((a.seed, a.arm))
    if a.action == "fit":
        train(a.seed, a.arm, SITE)
    elif a.action == "pack":
        package(a.seed, a.arm)
    else:
        system(a.seed, a.arm)


if __name__ == "__main__":
    main()
