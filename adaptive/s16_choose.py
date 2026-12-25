"""Predeclared S16 selection using original and mirrored views, with separate byte ceilings."""

import argparse
from itertools import product

from region_layout import read, write

from .data import study
from .dev import BASE, Session, utility
from .s16_search import branch_scores, budgets
from .selection import controls, freeze, validated, widths
from .storage import Costs

ANCHORS = ("t6_n6_l5_j6", "p7_t4_t7_t7", "p6_t4_t6_t6", "p6_t4_t6_p6")
PRIOR = "c6_c6_c5_c6"


def band(size, limits):
    if size <= limits["compact"]:
        return "compact"
    if size <= limits["balanced"]:
        return "balanced"
    return None


def rank(row):
    return row["loss"], row["model_bytes"], row["key"]


def finalists(bank, data):
    limits = budgets(data[BASE]["model_bytes"])
    result = {}
    for tier in limits:
        allowed = sorted(
            (v for v in data.values() if band(v["model_bytes"], limits) == tier),
            key=rank,
        )
        seen = set()
        shapes = set()
        pool = []
        for v in allowed:
            k = v["key"]
            if v["payload_sha256"] in seen:
                continue
            initial = len(seen) < 12
            seen.add(v["payload_sha256"])
            bits = widths(bank, k)
            if initial or (len(shapes) < 5 and bits not in shapes):
                pool.append(k)
            shapes.add(bits)
        for k in ANCHORS:
            if band(data[k]["model_bytes"], limits) == tier:
                pool.append(k)
        for k in list(pool):
            for m in k.split("_"):
                before = bank.info(m).get("recipe", {}).get("student")
                if before and band(data[before]["model_bytes"], limits) == tier:
                    pool.append(before)
        result[tier] = list(dict.fromkeys(pool))
    return result


def explore(data, cost):
    parts = branch_scores(data, cost)
    limits = budgets(cost.base)
    ref = data[BASE]["metrics"]
    results = {}
    for tier in limits:
        choices = {}
        for (a, b), branches in parts.items():
            for d, p in product(branches["detect"], branches["pose"]):
                key = f"{a}_{b}_{d}_{p}"
                size = cost(key)
                if band(size, limits) != tier:
                    continue
                summary = branches["pose"][p] | branches["detect"][d]
                candidate = {
                    "key": key,
                    "model_bytes": size,
                    "metrics": summary,
                    "loss": utility(ref, summary),
                }
                if (a, b) not in choices or rank(candidate) < rank(choices[a, b]):
                    choices[a, b] = candidate
        for v in sorted(choices.values(), key=rank)[:8]:
            if v["key"] not in data:
                results[v["key"]] = v
    return results


def expand(session):
    path = study("s16") / "branch_nominees.json"
    bank = session.bank
    data = validated(bank)
    if path.is_file():
        estimates = read(path)
    else:
        estimates = explore(data, Costs(bank, data[BASE]["model_bytes"]))
        write(path, estimates)
    session.run(list(estimates))
    data = validated(bank)
    for key, row in estimates.items():
        if any(data[key][x] != row[x] for x in ("model_bytes", "metrics")):
            raise ArithmeticError(("Branch discrepancy", key))
    print("Validated additional branches", len(estimates), flush=True)


def mirror(session):
    path = study("s16") / "finalists.json"
    bank = session.bank
    data = validated(bank)
    if not path.exists():
        write(path, finalists(bank, data))
    record = read(path)
    keys = sorted({k for pool in record.values() for k in pool} | {PRIOR})
    print("Mirror candidates", len(keys), flush=True)
    session.run(keys, "mirror", cache=True)


def choose(session):
    root = study("s16")
    bank = session.bank
    data = validated(bank)
    reverse = validated(bank, "mirror")
    trials = read(root / "finalists.json")
    if finalists(bank, data) != trials:
        raise ValueError("The candidate pool changed")
    limits = budgets(data[BASE]["model_bytes"])
    winners = {}
    scores = {}
    for tier, keys in trials.items():
        scores[tier] = {}
        for k in keys:
            row = data[k]
            alt = reverse[k]
            if any(
                row[f] != alt[f]
                for f in ("data", "payload_sha256", "model_bytes", "bank_hashes")
            ):
                raise ValueError("Changed mirror input or payload")
            scores[tier][k] = 0.65 * row["loss"] + 0.35 * alt["loss"]
        winners[tier] = min(
            keys, key=lambda k: (scores[tier][k], data[k]["model_bytes"], k)
        )
    return winners, {
        "budgets": limits,
        "losses": scores,
        "original": 0.65,
        "mirror": 0.35,
    }


def lock(session):
    winners, selection = choose(session)
    ctrls, others = controls(session.bank, winners, dict.fromkeys(winners, PRIOR))
    for tier, key in winners.items():
        if widths(session.bank, key)[1] == 4:
            # A teacher-restored head was fitted to a particular trunk.
            # Use the parent for the separate neck study, and keep the
            # literal LSQ replacement in the final configuration as well.
            source = others[tier].get("parent0", key)
            a, _, d, p = source.split("_")
            if source != key:
                others[tier]["lsq4_final"] = key.replace("_t4_", "_lsq4_")
            for name, v in (
                ("lsq4_neck", "lsq4"),
                ("uniform_neck", "w4"),
                ("joint_neck", "h4"),
                ("no_feedback_neck", "n4"),
                ("global_neck", "l4"),
            ):
                alt = f"{a}_{v}_{d}_{p}"
                if alt != source:
                    others[tier][name] = alt
    others["balanced"].update(
        original_best="p7_t4_t7_p7", same_as_previous_bits="t6_n6_l5_j6"
    )
    freeze(session, winners, ctrls, others, selection)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    stages = {"expand": expand, "mirror": mirror, "lock": lock}
    p.add_argument("stages", nargs="+", choices=tuple(stages))
    s = Session("s16")
    for stage in p.parse_args().stages:
        stages[stage](s)
