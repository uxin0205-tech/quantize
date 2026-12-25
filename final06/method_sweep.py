"""Isolate W4 alternatives in a frozen four-region deployment before joint evaluation."""

import argparse

from .protocol import BASE, RUN, ZONES, check, write

LAB = RUN / "followup"
Y = LAB / "s16"
M = LAB / "m04"
Y0 = "p6_t4_t6_p6"
YCOMPACT = "p6_t4_t6_z1fp"
M0 = "t4_t4_t4_w8"
MTRAIN = "t4_m4_f4_w8"
METHODS = ("w4", "lsq4", "sd4", "lssd4", "t4", "f4")


def change(key, i, m):
    parts = key.split("_")
    parts[i] = m
    return "_".join(parts)


def cases(tag):
    parent = Y0 if tag == "s16" else M0
    return {
        z: {m: change(parent, i, m) for m in METHODS + (("m4",) if z == "ss2d" else ())}
        for i, z in enumerate(ZONES[tag])
        if z != "readout"
    }


def bank_for(tag, keys):
    from adaptive.storage import Bank

    bank = Bank(tag)
    for m in dict.fromkeys(m for k in keys for m in k.split("_")):
        if not m.startswith(("az", "bz")):
            bank.data(m)
    bank.root = LAB / tag
    bank.store = bank.root / "bank"
    bank.store.mkdir(exist_ok=True, parents=True)
    return bank


def rank(tag, zone, row):
    if tag == "s16":
        return (
            -row["metrics"]["person_AP"] if zone == "detect" else row["loss"],
            row["one_class"]["model_bytes"],
            row["key"],
        )
    return (-row["metrics"]["AP"], row["model_bytes"], row["key"])


def run(tag):
    groups = cases(tag)
    keys = list(
        dict.fromkeys(key for group in groups.values() for key in group.values())
    )
    if tag == "s16":
        import torch

        from archive import setup_env

        from .s16_study import score as evaluate

        setup_env(tag)
        torch.manual_seed(1221)
        keys.extend([YCOMPACT, "t4_t4_t4_t4"])
    else:
        from adaptive.m04_data import prepare

        from .m04_study import score

        prepare()
        keys.extend(["_".join([m] * 3 + ["w8"]) for m in METHODS])
        keys.extend([MTRAIN, BASE])
        bank = bank_for(tag, keys)

        def evaluate(ks):
            return score(bank, ks)

    print("screening", tag, groups, flush=True)
    rows = evaluate(keys)
    order = {
        zone: sorted(group, key=lambda m: rank(tag, zone, rows[group[m]]))
        for zone, group in groups.items()
    }
    picks = [order[z][0] for z in groups]
    if tag == "m04":
        picks.append("w8")
    mixed = "_".join(picks)
    if mixed not in rows:
        rows.update(evaluate([mixed]))
    if len(picks) != 4 or any(v["data"] != rows[BASE]["data"] for v in rows.values()):
        raise ValueError("Mismatched participants")
    summary = {
        k: {
            field: row[field]
            for field in (
                "metrics",
                "model_bytes",
                "payload_sha256",
                "loss",
                "one_class",
            )
            if field in row
        }
        for k, row in rows.items()
    }
    write(
        LAB / tag / "sweep.json",
        {
            "groups": groups,
            "order": order,
            "mixed": mixed,
            "data": rows[BASE]["data"],
            "results": summary,
        },
    )
    print(tag, order, mixed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=("s16", "m04"))
    write(RUN / "source.json", check())
    run(p.parse_args().tag)
