"""Prospective trials beyond the allocated M04 bit patterns."""

import argparse
from collections import defaultdict
from itertools import product

from region_layout import REGIONS, read, write

from .dev import BASE, Session
from .m04_data import TAG
from .m04_search import TIER, leaders, rank, replacement
from .selection import validated, widths
from .storage import Costs


def modified(bank, plans):
    cases = []
    for name in plans:
        for k, row in read(bank.root / (name + ".json")).items():
            cases.extend([k, *row["cases"].values()])
    return cases


def mechanism(bank):
    cases = []
    for b in (3, 4, 5, 6):
        key = "_".join([f"t{b}"] * 3 + ["w8"])
        for prefix in "tudsmo":
            for prior in (BASE, key):
                cases.append(replacement(prior, 1, prefix + str(b)))
        for prefix in "frqikap" if b < 6 else "fqp":
            cases.append(replacement(key, 2, prefix + str(b)))
        for prefix in "ahpfr" if b < 6 else "hpf":
            cases.append(replacement(key, 1, prefix + str(b)))
    cases.extend(modified(bank, ["reader_y", "bridge_z"]))
    return cases


def groups(bank):
    cases = []
    for token in ("16g3", "8g3", "16g4", "8g4", "32g4", "16g5", "32g3"):
        for prefix in "wcht":
            m = prefix + token
            if bank.info(m)["bits"] != int(token[-1]):
                raise ValueError(token)
            cases.append(f"{m}_{m}_{m}_w8")
            if prefix in "ht":
                cases.extend(replacement(BASE, i, m) for i in range(3))
    return cases


def composed(bank):
    """Local corrections learned from the same teacher and base, applied jointly."""
    cases = []
    for i, b in enumerate((3, 4)):
        expected = f"t{b}_t{b}_t{b}_w8"
        for s, t, r in product(("c", "j"), ("v", "m"), ("w8", f"lt{i}v", f"y{i}h")):
            key = f"t{b}_ss{i}{s}_tb{i}{t}_{r}"
            if any(
                bank.info(m).get("recipe", {}).get("student", expected) != expected
                for m in key.split("_")
            ):
                raise ValueError("Cannot combine unrelated local updates")
            cases.append(key)
    return cases


def longer_groups(bank, cost):
    cases = []
    origin = "t4_t4_t4_w8"
    for c in (64, 96, 128, 192, 256):
        name = f"t{c}g4"
        for prefix in "wcht":
            m = f"{prefix}{c}g4"
            cases.append(f"{m}_{m}_{m}_w8")
        for i in range(3):
            if c == 64 and i != 1:
                continue
            cases.extend((replacement(BASE, i, name), replacement(origin, i, name)))
        if c in (64, 96, 128):
            for first in ("t4", "f4", "b4"):
                for last in ("t4", "f4", "v4"):
                    key = f"{first}_{name}_{last}_w8"
                    if cost(key) > cost.base * 0.52:
                        key = replacement(key, 3, "c7" if c == 96 else "p5")
                    if cost(key) <= cost.base * 0.52:
                        cases.append(key)
    for first in ("t96g4", "t128g4", "t192g4"):
        for second in ("t64g4", "t96g4", "t128g4", "t4", "s4"):
            for last in ("t4", "f4", "t128g4"):
                key = f"{first}_{second}_{last}_w8"
                if cost(key) <= 0.52 * cost.base:
                    cases.append(key)
    return cases


def candidate_table(bank, data, cost):
    """Use a separate, observed effect for every slot. Only nominate real trials."""
    slots = [{} for _ in REGIONS[TAG]]
    for key, row in data.items():
        ms = key.split("_")
        if ms.count("w8") != 3 or row["saturations"]:
            continue
        i = next(j for j, m in enumerate(ms) if m != "w8")
        method = ms[i]
        if (
            i == 3
            or bank.info(method)["bits"] < 3
            or bank.info(method).get("recipe", {}).get("student")
        ):
            continue
        slots[i][method] = (row["metrics"]["AP"], row["model_bytes"] - cost.base)
    for v in slots[:3]:
        v["w8"] = (data[BASE]["metrics"]["AP"], 0)
    options = []
    for i, slot in enumerate(slots[:3]):
        # Retain two empirically strongest alternatives for each scale/bit choice.
        buckets = defaultdict(list)
        for m, obs in slot.items():
            info = bank.info(m)
            cap = info.get("recipe", {}).get("group_cap")
            buckets[(info["bits"], cap)].append((obs[0], m, obs[1]))
        options.append(
            [v for s in buckets.values() for v in sorted(s, reverse=True)[:2]]
        )
    proposals = defaultdict(list)
    for configs in product(*options):
        size = cost.base + sum(v[2] for v in configs)
        est = sum(v[0] for v in configs)
        key = "_".join([v[1] for v in configs] + ["w8"])
        if key in data or "g" not in key:
            continue
        caps = tuple(
            bank.info(m[1]).get("recipe", {}).get("group_cap") for m in configs
        )
        if not any(caps):
            continue
        for tier, (low, high) in TIER.items():
            if low * cost.base < size <= high * cost.base:
                if size != cost(key):
                    raise ValueError("Wrong budget")
                proposals[tier].append((-est, size, key, caps))
    cases = []
    for tier in TIER:
        ranking = sorted(proposals[tier])
        unique = {}
        for _, _, key, caps in ranking:
            unique.setdefault((widths(bank, key), caps), key)
        cases.extend(v[2] for v in ranking[:10])
        cases.extend(list(unique.values())[:14])
        # Probe the same idea one more time with less storage than the group leader.
        ceiling = min(v[1] for v in ranking[:4]) - 0.025 * cost.base
        cases.extend([v[2] for v in ranking if v[1] <= ceiling][:3])
    return cases


def validation_cases(bank, data, cost):
    cases = []
    for tier in TIER:
        top = leaders(bank, data, cost, tier, 3, 3)
        for key in top:
            ms = key.split("_")
            if any(bank.info(m).get("recipe", {}).get("student") for m in ms):
                continue
            bits = widths(bank, key)
            if bits[1] in (3, 4, 5, 6):
                cases.extend(replacement(key, 1, p + str(bits[1])) for p in "tuds")
            if bits[2] < 7:
                cases.extend(
                    replacement(key, 2, p + str(bits[2]))
                    for p in ("tfq" if bits[2] == 6 else "tfrqi")
                )
    return cases


def run(session, stage):
    bank = session.bank
    data = validated(bank)
    cost = Costs(bank, data[BASE]["model_bytes"])
    path = bank.root / f"trials_{stage}.json"
    if path.exists():
        keys = read(path)["cases"]
    else:
        if stage == "mechanism":
            todo = mechanism(bank)
        elif stage == "groups":
            todo = groups(bank)
        elif stage == "composed":
            todo = composed(bank)
        elif stage == "long":
            todo = longer_groups(bank, cost)
        elif stage == "combine":
            todo = candidate_table(bank, data, cost)
        elif stage == "confirm_mechanism":
            todo = validation_cases(bank, data, cost)
        else:
            todo = modified(bank, [stage])
        keys = list(dict.fromkeys(k for k in todo if k not in data))
        for key in keys:
            cost(key)
        write(path, {"stage": stage, "previous_count": len(data), "cases": keys})
    print(stage, len(keys), flush=True)
    session.run(keys)
    data = validated(bank)
    for key in keys:
        if cost(key) != data[key]["model_bytes"]:
            raise ValueError(("Budget drift", key))
    for tier in TIER:
        k = leaders(bank, data, cost, tier, 1, 1)[0]
        print(tier, k, -rank(data, k)[0], cost(k), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+")
    session = Session(TAG)
    for stage in p.parse_args().stages:
        if not stage.replace("_", "").isalnum():
            raise ValueError("Invalid trial stage")
        run(session, stage)
