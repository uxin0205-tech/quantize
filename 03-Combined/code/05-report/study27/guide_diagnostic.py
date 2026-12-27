"""Retrospective check: can a local reconstruction error rank same-bit choices?

Never pool the original task metrics. Every pair, rank and margin refers to one
model, one changed region, a common fixed context and one evaluation protocol.
"""

import csv
from collections import defaultdict
from itertools import combinations
from math import isclose
from pathlib import Path

Y, M, C = "01-YOLO", "02-MambaPose", "03-Combined"
METHODS = ("w4", "lsq4", "sd4", "lssd4", "f4", "t4")


def table(folder, site, name):
    path = Path(folder) / site / "data" / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sign(x):
    return 0 if abs(x) < 1e-10 else (1 if x > 0 else -1)


def summary(area, design, region, fixed, group, entries, stats, proxy):
    metrics = {r["metric"] for r in entries}
    directions = {r["prefer"] for r in entries}
    (metric,) = metrics
    (direction,) = directions
    score = {r["method"]: float(r["score"]) for r in entries}
    if len(score) != len(entries) or direction not in ("min", "max"):
        raise ValueError(("Inconsistent trial set", area, design, region))
    target = {k: v * (1 if direction == "min" else -1) for k, v in score.items()}
    expected = min(target, key=target.get)
    if sum(sign(v - target[expected]) == 0 for v in target.values()) != 1:
        raise ValueError("Observed tied winners need a set comparison")
    local = {k: float(stats["median_" + k + "_" + proxy + "_pct"]) for k in score}
    order = sorted(local, key=lambda k: (local[k], k))
    if sign(local[order[1]] - local[order[0]]) == 0:
        raise ValueError(("Local winner tied", region, proxy, order[:2]))
    chosen = order[0]
    rank = 1 + sum(sign(v - local[expected]) < 0 for v in local.values())
    last = sum(sign(v - local[expected]) <= 0 for v in local.values())
    total = right = tied = 0
    for a, b in combinations(order, 2):
        edge = sign(local[b] - local[a]) * sign(target[b] - target[a])
        total += 1
        right += int(edge > 0)
        tied += int(edge == 0)
    base = "t3" if design.endswith("_3") else "t4"
    return {
        "area": area,
        "design": design,
        "zone": region,
        "fixed": fixed,
        "menu": group,
        "options": len(order),
        "methods": " ".join(sorted(order)),
        "metric": metric,
        "prefer": direction,
        "proxy": proxy,
        "picked": chosen,
        "picked_score": score[chosen],
        "winner": expected,
        "winning_score": score[expected],
        "winner_proxy_rank": rank,
        "winner_proxy_rank_end": last,
        "top3": " ".join(order[:3]),
        "gap": target[chosen] - target[expected],
        "default": base,
        "default_score": score[base],
        "pairs": total,
        "correct": right,
        "ties": tied,
        "wrong": total - right - tied,
        "pair_agreement_pct": 100 * (right + 0.5 * tied) / total,
    }


def evaluate(folder):
    out = []
    for site in (Y, M):
        stats = {r["zone"]: r for r in table(folder, site, "weight-regions")}
        by_case = defaultdict(list)
        for r in table(folder, site, "region-tests"):
            if r["zone"]:
                by_case[r["design"], r["zone"], r["fixed"]].append(r)
        for (design, region, fixed), actions in by_case.items():
            sets = {"all": actions}
            if design in ("four_bit", "w8_except_one_4"):
                subset = [r for r in actions if r["method"] in METHODS]
                if len(subset) != 6:
                    raise ValueError("Expected the six common methods")
                sets["common"] = subset
            for group, entries in sets.items():
                for proxy in (
                    ("weight", "input") if site == Y else ("weight", "input", "full")
                ):
                    out.append(
                        summary(
                            site,
                            design,
                            region,
                            fixed,
                            group,
                            entries,
                            stats[region],
                            proxy,
                        )
                    )
    for group, expected, total in (("common", 11, 66), ("all", 16, 199)):
        subset = [r for r in out if r["menu"] == group and r["proxy"] == "weight"]
        if len(subset) != expected or sum(x["options"] for x in subset) != total:
            raise ValueError(("Comparison scope changed", group))
    return out


def verify(folder):
    saved = table(folder, C, "screening")
    for row, r in zip(saved, evaluate(folder), strict=True):
        if set(row) != set(r) or any(
            not isclose(float(row[k]), v, rel_tol=0, abs_tol=1e-8)
            if isinstance(v, float)
            else row[k] != str(v)
            for k, v in r.items()
        ):
            raise ValueError(("Changed local ranking", row))


if __name__ == "__main__":
    from .share import SHARE, save_table

    data = evaluate(SHARE)
    save_table(SHARE / C / "data/screening.csv", data)
    for r in data:
        if r["menu"] == "all":
            print(
                r["area"][:2],
                r["zone"],
                r["options"],
                r["proxy"],
                r["picked"],
                r["winner"],
                r["winner_proxy_rank"],
                r["correct"],
                r["ties"],
                r["wrong"],
            )
