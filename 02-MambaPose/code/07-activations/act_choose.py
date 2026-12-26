"""Nominate input formats, freeze matched controls and replay the activation decision."""

import argparse
import math

import torch

from region_layout import read

from .act_study import (
    BASE,
    ROOT,
    TIERS,
    controls,
    cost,
    grid,
    identity,
    ranking,
    reference,
    rows,
    score,
    screen,
    tier,
    uniform,
)
from .data import digest
from .m04_data import receipt


def validate(split):
    data = rows(split)
    for key, row in data.items():
        identity(row, key)
        if (
            row["data"] != data[BASE]["data"]
            or not math.isfinite(row["metrics"]["AP"])
            or sum(v[1] for v in row["scans"]) != row["data"]["crops"] * 847872
            or sum(v[0] for v in row["scans"]) != row["saturations"]
        ):
            raise ValueError(("Incomplete activation assessment", split, key))
    return data


def hashes(split, data):
    return {k: digest(ROOT / split / (k + ".json")) for k in data}


def nomination():
    data = validate("dev")
    if (
        screen() != read(ROOT / "screen.json")
        or grid(data) != read(ROOT / "cross.json")
        or set(data) != set(screen() + grid(data))
    ):
        raise ValueError("Incomplete activation screening")
    nominees = {}
    for t in TIERS:
        pool = sorted(
            (
                k
                for k, v in data.items()
                if tier(k) == t and not v["saturations"] and "neg" not in k
            ),
            key=lambda k: ranking(data, k),
        )
        if len(pool) < 4:
            raise ValueError(("Too few credible candidates", t))
        least = min(pool[:8], key=lambda k: (cost(k), k))
        nominees[t] = list(dict.fromkeys([*pool[:4], least]))
    chosen = [k for group in nominees.values() for k in group]
    cases = list(dict.fromkeys([*controls(), *chosen, *map(uniform, chosen)]))
    if set(cases) - set(data):
        raise ValueError("Missing development pair")
    return {
        "candidates": nominees,
        "cases": cases,
        "identity": reference()[0],
        "dev": hashes("dev", data),
    }


@torch.inference_mode()
def confirm():
    from .act_holdout import Holdout

    if (ROOT / "locked.json").exists():
        raise ValueError("Already frozen")
    if (ROOT / "holdout").exists() and not (ROOT / "finalists.json").exists():
        raise ValueError("Premature access to holdout")
    plan = nomination()
    receipt(ROOT / "finalists.json", plan)
    print("Nomination", plan["candidates"], flush=True)
    score(Holdout(), plan["cases"], "holdout")


def decide():
    plan = read(ROOT / "finalists.json")
    if plan != nomination():
        raise ValueError("Changed activation nomination")
    dev = validate("dev")
    hold = validate("holdout")
    if set(plan["cases"]) != set(hold) or hold[BASE]["data"]["images"] != 900:
        raise ValueError("Incomplete activation confirmation")
    chosen = {}
    means = {}
    for t, group in plan["candidates"].items():
        for k in group:
            if not hold[k]["saturations"]:
                means[k] = (dev[k]["metrics"]["AP"] + hold[k]["metrics"]["AP"]) / 2
        chosen[t] = min(
            (k for k in group if k in means), key=lambda k: (-means[k], cost(k), k)
        )
    peers = {t: uniform(k) for t, k in chosen.items()}
    formal = list(dict.fromkeys([BASE, *chosen.values(), *peers.values(), *controls()]))
    return {
        "chosen": chosen,
        "peers": peers,
        "means": means,
        "formal": formal,
        "nomination": digest(ROOT / "finalists.json"),
        "holdout": hashes("holdout", hold),
        "images": digest(ROOT / "images.json"),
        "identity": reference()[0],
    }


def verify():
    record = read(ROOT / "locked.json")
    if record != decide():
        raise ValueError("Cannot reproduce activation choices")
    return record


def lock():
    spec = decide()
    receipt(ROOT / "locked.json", spec)
    print("Locked", spec["chosen"], spec["formal"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("confirm", "lock", "verify"))
    stage = p.parse_args().stage
    if stage == "verify":
        print(verify()["formal"])
    else:
        {"confirm": confirm, "lock": lock}[stage]()
