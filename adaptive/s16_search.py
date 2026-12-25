"""Search independent S16 branches, then verify every nominated joint model."""

import argparse
from collections import defaultdict
from itertools import product

from region_layout import read, write

from .data import study
from .dev import BASE, Session, ledger, utility
from .storage import Costs


def crosses():
    cases = []
    for b in [5, 6]:
        methods = "phlt" if b == 5 else "ptnl"
        for i, j in product(methods, repeat=2):
            if i != j:
                heads = "l6_p6" if b == 5 else "l5_t6"
                cases.append(f"{i}{b}_{j}{b}_{heads}")
    for x in (
        "t6_l5",
        "p6_h5",
        "n6_p5",
        "p6_p5",
        "t6_t5",
        "p5_p6",
        "h5_p6",
        "l5_t6",
        "t5_t6",
        "p6_t4",
        "t6_l4",
        "n6_n4",
        "l4_t6",
        "n4_n6",
        "p5_t5",
        "h5_h5",
        "p5_p5",
        "l5_l5",
        "t5_t5",
    ):
        heads = "t6_t6" if "4" in x or x[1] + x[4] == "55" else "p6_w7"
        cases.append(f"{x}_{heads}")
    return cases


def budgets(base):
    return {"balanced": base * 3 // 4, "compact": base * 2 // 3}


def shortlist(data, quota, limit=5, only=None):
    choices = sorted(
        data.values(), key=lambda x: (x["loss"], x["model_bytes"], x["key"])
    )
    found = {}
    for item in choices:
        a, b, _, _ = item["key"].split("_")
        if item["model_bytes"] <= quota and (only is None or item["key"] in only):
            found.setdefault((a, b), item["key"])
        if len(found) == limit:
            break
    return list(found.values())


def heads(data, cost):
    tasks = {}
    for tier, limit in budgets(cost.base).items():
        sources = shortlist(data, limit)
        keys = []
        for source in sources:
            a, b, _, _ = source.split("_")
            # The two tasks have separate features after layer 22.
            pairs = [
                ("p5", "p6"),
                ("t5", "t6"),
                ("l5", "l6"),
                ("h5", "h6"),
                ("n5", "n6"),
                ("g5", "j6"),
            ]
            if cost(f"{a}_{b}_t6_t6") <= limit:
                pairs += [
                    ("p6", "p5"),
                    ("l6", "n5"),
                    ("t6", "l5"),
                    ("h6", "t5"),
                    ("n6", "h5"),
                    ("w7", "p6"),
                ]
            else:
                pairs += [("t6", "t5"), ("p6", "p5"), ("l6", "l5")]
            if cost(f"{a}_{b}_p5_w7") <= limit:
                pairs += [("p5", "w7")]
            for d, p in pairs:
                key = f"{a}_{b}_{d}_{p}"
                if cost(key) <= limit:
                    keys.append(key)
        tasks[tier] = {"parents": sources, "evaluate": list(dict.fromkeys(keys))}
    return tasks


def branch_scores(data, cost):
    lookup = defaultdict(lambda: {"pose": {}, "detect": {}})
    for key, obj in data.items():
        a, b, d, p = key.split("_")
        if cost(key) != obj["model_bytes"]:
            raise ValueError(("Cost disagreement", key, cost(key), obj["model_bytes"]))
        for task, m in [("pose", p), ("detect", d)]:
            vals = {
                k: v
                for k, v in obj["metrics"].items()
                if (k == "person_AP") == (task == "detect")
            }
            state = lookup[a, b][task]
            if state.setdefault(m, vals) != vals:
                raise ValueError(("Inconsistent paired branch", key))
    return lookup


def nominees(data, cost, parents):
    ref = data[BASE]["metrics"]
    lookup = branch_scores(data, cost)
    result = {}
    for tier, limit in budgets(cost.base).items():
        choices = {}
        for source in parents[tier]["parents"]:
            a, b, _, _ = source.split("_")
            parts = lookup[a, b]
            for d, p in product(parts["detect"], parts["pose"]):
                key = f"{a}_{b}_{d}_{p}"
                if cost(key) > limit:
                    continue
                metrics = parts["detect"][d] | parts["pose"][p]
                choices[key] = {
                    "key": key,
                    "metrics": metrics,
                    "loss": utility(ref, metrics),
                    "model_bytes": cost(key),
                }
        keys = shortlist(choices, limit)
        result[tier] = {
            "evaluate": keys,
            "pairs": len(choices),
            "estimate": {k: choices[k] for k in keys},
        }
    return result


def schedule(session, stage):
    root = study("s16")
    path = root / f"{stage}.json"
    prior = ledger("s16")
    cost = Costs(session.bank, prior[BASE]["model_bytes"])
    if path.is_file():
        record = read(path)
    elif stage == "heads":
        if set(crosses()) - set(prior):
            raise ValueError("Missing cross experiments")
        record = heads(prior, cost)
    elif stage == "joint":
        parents = read(root / "heads.json")
        if any(set(g["evaluate"]) - set(prior) for g in parents.values()):
            raise ValueError("Missing head experiments")
        record = nominees(prior, cost, parents)
    else:
        raise ValueError(stage)
    if not path.is_file():
        write(path, record)
    cases = sorted({k for g in record.values() for k in g["evaluate"]})
    print(stage, len(cases), len(set(cases) - set(prior)), flush=True)
    session.run(cases, cache=(stage == "heads"))
    if stage == "joint":
        measured = ledger("s16")
        for g in record.values():
            for k, v in g["estimate"].items():
                if (
                    v["metrics"] != measured[k]["metrics"]
                    or v["model_bytes"] != measured[k]["model_bytes"]
                ):
                    raise ValueError(("Branch mismatch", k))
        print("Verified", len(cases), "joint models", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", nargs="+", choices=("cross", "heads", "joint"))
    session = Session("s16")
    for stage in p.parse_args().stages:
        if stage == "cross":
            session.run(crosses())
        else:
            schedule(session, stage)
