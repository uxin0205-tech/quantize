"""Propose and compare four-zone combinations. Search only reads development scores."""

import argparse
import json
from itertools import product

import numpy as np

from region_layout import BITS, CORRELATED, METHODS, REGIONS, home, key_of, read, write

BASELINE = "w8_w8_w8_w8"
OPTIONS = ("w8", *METHODS, *CORRELATED)
LIMITS = {
    "s16": {"balanced": (1.25, 0.55), "compact": (2.0, 1.0)},
    "m04": {"balanced": (0.25, 0.25), "compact": (0.60, 0.60)},
}


def load(tag):
    tree = home(tag) / "dev"
    data = {p.stem: read(p) for p in sorted(tree.glob("*.json"))}
    root = data[BASELINE]
    for name, v in data.items():
        if (
            v["data"] != root["data"]
            or key_of(tag, v["policy"]) != name
            or v["model"] != tag
            or v["base_sha256"] != root["base_sha256"]
            or v["metrics"].keys() != root["metrics"].keys()
        ):
            raise ValueError(name)
    return data


def values(row, keys):
    return np.asarray([row["metrics"][k] for k in keys])


def loss_ratio(delta, limits):
    peak, avg = limits
    return np.maximum(delta.max(axis=-1) / peak, delta.mean(axis=-1) / avg)


def rank(tag, data, tier):
    base = data[BASELINE]
    keys = list(base["metrics"])
    ref = values(base, keys)
    scores = []
    for name, row in data.items():
        delta = ref - values(row, keys)
        risk = float(loss_ratio(delta, LIMITS[tag][tier]))
        if risk <= 1 and row.get("saturations", 0) == 0:
            scores.append((row["model_bytes"], risk, float(delta.mean()), name))
    return sorted(scores)


def extras(tag):
    for method in CORRELATED:
        for zone in REGIONS[tag]:
            yield {**dict.fromkeys(REGIONS[tag], "w8"), zone: method}
        yield dict.fromkeys(REGIONS[tag], method)


def controls(tag, chosen):
    """Before formal evaluation, freeze size-matched uniform baselines for each tier."""
    return {
        tier: key_of(
            tag,
            {
                z: "w" + str(BITS[m]) if BITS[m] >= 4 else m
                for z, m in row["policy"].items()
            },
        )
        for tier, row in chosen.items()
    }


def propose(tag, data):
    """Additive model for screening only. Discount favorable fluctuations by 75%."""
    keys = list(data[BASELINE]["metrics"])
    base = values(data[BASELINE], keys)
    size = data[BASELINE]["model_bytes"]
    zones = REGIONS[tag]
    single = {}
    for z in zones:
        single[z] = {}
        for m in OPTIONS:
            key = key_of(tag, {**dict.fromkeys(zones, "w8"), z: m})
            item = data[key]
            if item.get("saturations", 0) > 0:
                continue
            diff = base - values(item, keys)
            if diff.max() > 2.5 * LIMITS[tag]["compact"][0]:
                continue
            single[z][m] = (item["model_bytes"] - size, np.maximum(diff, diff * 0.25))
    proposals = []
    for methods in product(*(single[z].keys() for z in zones)):
        if len(set(methods)) < 2 or methods.count("w8") >= 3:
            continue
        terms = [single[z][m] for z, m in zip(zones, methods, strict=True)]
        cost = size + sum(x[0] for x in terms)
        estimate = sum(x[1] for x in terms)
        ratios = [float(loss_ratio(estimate, lim)) for lim in LIMITS[tag].values()]
        proposals.append(("_".join(methods), cost, *ratios))
    result = []

    def add(seq):
        for name in seq:
            if name not in result:
                result.append(name)

    for j in (2, 3):
        for budget in (0.35, 0.60, 0.8, 1, 1.2, 1.5):
            feasible = [r for r in proposals if r[j] <= budget]
            if not feasible:
                continue
            ordered = sorted(feasible, key=lambda r: (r[1], r[j], r[0]))
            add([ordered[0][0]])
            # Also include a lower-risk alternative in a narrow storage band.
            near = [r for r in ordered if r[1] <= ordered[0][1] + int(size * 0.02)]
            add([min(near, key=lambda r: (r[j], r[1], r[0]))[0]])
    return result


def neighbors(tag, data, limit=12):
    """Check changes to a single zone of a measured joint winner."""
    candidates = []
    keys = list(data[BASELINE]["metrics"])
    base = values(data[BASELINE], keys)
    zones = REGIONS[tag]
    for tier in LIMITS[tag]:
        good = rank(tag, data, tier)
        win_size = good[0][0]
        for _, _, _, name in good[:3]:
            current = data[name]

            def isolated(z, m):
                return data[key_of(tag, {**dict.fromkeys(zones, "w8"), z: m})]

            for z in zones:
                old = isolated(z, current["policy"][z])
                for m in OPTIONS:
                    key = key_of(tag, {**current["policy"], z: m})
                    if key in data:
                        continue
                    new = isolated(z, m)
                    size = (
                        current["model_bytes"] + new["model_bytes"] - old["model_bytes"]
                    )
                    if size >= win_size or new.get("saturations", 0):
                        continue
                    pred = (
                        base
                        - values(current, keys)
                        + values(old, keys)
                        - values(new, keys)
                    )
                    ratio = float(loss_ratio(pred, LIMITS[tag][tier]))
                    if ratio > 2.0:
                        continue
                    candidates.append(
                        (size / win_size + 0.08 * max(0, ratio - 0.7), ratio, key)
                    )
    return list(dict.fromkeys(k for _, _, k in sorted(candidates)))[:limit]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    p.add_argument("stage", choices=("extra", "joint", "neighbors", "lock", "ranking"))
    p.add_argument("--limit", type=int, default=12)
    args = p.parse_args()
    tag = args.tag
    data = load(tag)
    if args.stage in ("ranking", "lock"):
        report = {
            "model": tag,
            "limits": LIMITS[tag],
            "dev_count": len(data),
            "regions": list(REGIONS[tag]),
            "chosen": {},
        }
        for tier in LIMITS[tag]:
            ranked = rank(tag, data, tier)
            print(tier, len(ranked), ranked[:4])
            key = ranked[0][-1]
            report["chosen"][tier] = {"key": key, **data[key]}
        if args.stage == "lock":
            path = home(tag) / "selection.json"
            for stage in ("extra", "joint", "neighbors"):
                if set(read(home(tag) / f"plan_{stage}.json")) - set(data):
                    raise ValueError(f"Incomplete phase {stage}")
            report["candidates"] = sorted(data)
            report["controls"] = controls(tag, report["chosen"])
            print("Post-selection controls", report["controls"])
            write(path, report)
            print("Locked", path)
        return
    if args.stage == "extra":
        cases = [key_of(tag, p) for p in extras(tag)]
    elif args.stage == "joint":
        cases = propose(tag, data)
    else:
        cases = neighbors(tag, data, args.limit)
    fresh = [key for key in cases if key not in data]
    print(json.dumps(fresh))


if __name__ == "__main__":
    main()
