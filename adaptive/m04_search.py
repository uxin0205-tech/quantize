"""Controlled single-zone and cross-zone trials for the M04 integer graph."""

import argparse
from collections import defaultdict

from region_layout import REGIONS, read, write

from .dev import BASE, Session
from .m04_data import TAG
from .selection import validated, widths
from .storage import Costs

TIER = {"balanced": (0.60, 0.72), "compact": (0.52, 0.60), "small": (0, 0.52)}
PREVIOUS = {"balanced": "c5_c6_w8_w8", "compact": "c5_c4_w5_w8", "small": "c5_c4_w5_w8"}
PATTERNS = (
    "5678",
    "6558",
    "5848",
    "5588",
    "4878",
    "6468",
    "5758",
    "4788",
    "5668",
    "5478",
    "5558",
    "4658",
    "4568",
    "5448",
    "4478",
    "5358",
    "4648",
    "4388",
    "4558",
    "4468",
    "4458",
    "4548",
    "4448",
    "5348",
    "4358",
    "4438",
    "3478",
    "3648",
    "3558",
    "3388",
    "4348",
    "3458",
    "4338",
    "3448",
    "3338",
)


def replacement(key, i, value):
    fields = key.split("_")
    fields[i] = value
    return "_".join(fields)


def screen(bank):
    todo = []
    for b in "35467":
        for prefix in {
            "3": "jnhtfrqapgkvi",
            "5": "jnhtfrqapgkvi",
            "4": "i",
            "6": "nhtfpqgwc",
            "7": "nhtfpqwc",
        }[b]:
            method = prefix + b
            for i, z in enumerate(REGIONS[TAG]):
                if z in bank.info(method)["regions"]:
                    todo.append(replacement(BASE, i, method))
            if prefix in "jnhtfp" and b in "35":
                todo.append("_".join([method] * 3 + ["w8"]))
    for bits in "345":
        for prefix in "wcnhtf":
            todo.append("_".join([prefix + bits] * 4))
    return todo


def allowed(bank, cost, key, tier):
    lo, hi = TIER[tier]
    size = cost(key)
    return lo * cost.base < size <= hi * cost.base


def rank(data, key):
    return (-data[key]["metrics"]["AP"], data[key]["model_bytes"], key)


def single_orders(bank, data):
    single = defaultdict(dict)
    for k, row in data.items():
        ms = k.split("_")
        if ms.count("w8") != 3 or row["saturations"]:
            continue
        i = next(j for j, m in enumerate(ms) if m != "w8")
        method = ms[i]
        single[i, bank.info(method)["bits"]][method] = rank(data, k)
    return {
        **{(i, 8): ["w8"] for i in range(4)},
        **{key: sorted(rows, key=rows.get) for key, rows in single.items()},
    }


def designed(bank, data, cost):
    orders = single_orders(bank, data)
    todo = []
    for dims in PATTERNS:
        depth = list(map(int, dims))
        for prefix in ("t", "n", "f", "best"):
            if prefix == "best":
                key = "_".join(orders[i, b][0] for i, b in enumerate(depth))
            else:
                key = "_".join("w8" if b == 8 else prefix + str(b) for b in depth)
            if cost(key) <= TIER["balanced"][1] * cost.base:
                todo.append(key)
    return todo


def leaders(bank, data, cost, tier, n, distinct):
    pool = sorted(
        (
            k
            for k, d in data.items()
            if not d["saturations"] and allowed(bank, cost, k, tier)
        ),
        key=lambda k: rank(data, k),
    )
    by_width = {}
    for key in pool:
        by_width.setdefault(widths(bank, key), key)
    return list(dict.fromkeys([*pool[:n], *list(by_width.values())[:distinct]]))


def expand(bank, data, cost):
    orders = single_orders(bank, data)
    todo = []
    for tier in TIER:
        winners = leaders(bank, data, cost, tier, 3, 3)
        for j, key in enumerate(winners):
            bits = widths(bank, key)
            for i, b in enumerate(bits[:3]):
                opts = orders[i, b][: 3 if j < 2 else 2]
                if b == 8:
                    opts = ["t7", "n7"]
                elif j == 0:
                    opts = [
                        *opts,
                        *[
                            prefix + str(b)
                            for prefix in (
                                ("h", "n", "p") if i != 2 else ("q", "h", "n", "p")
                            )
                        ],
                    ]
                    if i == 2 and b < 6:
                        opts.append("i" + str(b))
                todo.extend(replacement(key, i, m) for m in opts)
            if j < 2:
                for b in (7, 6, 5, 4):
                    for m in orders[3, b][:2]:
                        todo.append(replacement(key, 3, m))
            if j == 0:
                for i in range(3):
                    for j2 in range(i + 1, 3):
                        new = replacement(key, i, orders[i, bits[i]][0])
                        todo.append(replacement(new, j2, orders[j2, bits[j2]][0]))
    return todo


def run(session, stage):
    bank = session.bank
    plan = bank.root / f"trials_{stage}.json"
    data = validated(bank)
    cost = Costs(bank, data[BASE]["model_bytes"])
    for k, row in data.items():
        if cost(k) != row["model_bytes"]:
            raise ValueError(("Incorrect predictions of file size", k))
    if plan.exists():
        cases = read(plan)["cases"]
    else:
        if stage == "screen":
            keys = screen(bank)
        else:
            keys = {"allocation": designed, "expand": expand}[stage](bank, data, cost)
        cases = list(dict.fromkeys(k for k in keys if k not in data))
        write(plan, {"stage": stage, "previous_count": len(data), "cases": cases})
    print("M04", stage, len(cases), flush=True)
    session.run(cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=["screen", "allocation", "expand"])
    session = Session(TAG)
    for stage in p.parse_args().stages:
        run(session, stage)
