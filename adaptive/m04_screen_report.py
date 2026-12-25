"""Retrospective candidate screening, with and without measured single-region AP."""

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from region_layout import ROOT as PROJECT
from region_layout import read, write

from .data import digest
from .m04_screen import (
    BASE,
    METRICS,
    REGION,
    ROOT,
    TAG,
    Bank,
    identity,
    inputs,
    members,
    regional,
)
from .m04_search import TIER
from .selection import widths

RULES = ("Bits", *METRICS)


def alternatives(data, confirmed, bank, scores):
    rows = []
    baseline = data[BASE]
    single = {}
    for k, v in data.items():
        depth = k.split("_")
        if depth.count("w8") != 3:
            continue
        j = next(j for j, m in enumerate(depth) if m != "w8")
        single[j, depth[j]] = baseline["metrics"]["AP"] - v["metrics"]["AP"]
    for k, d in sorted(data.items()):
        if d["saturations"] or (k in confirmed and confirmed[k]["saturations"]):
            raise ValueError("Review saturation")
        methods = k.split("_")
        n = 4 - methods.count("w8")
        if n == 0:
            continue
        size = d["model_bytes"]
        tier = next(
            (
                t
                for t, (lo, hi) in TIER.items()
                if lo * baseline["model_bytes"] < size <= hi * baseline["model_bytes"]
            ),
            None,
        )
        query = [scores[z][m] for z, m in zip(REGION, methods, strict=True)]
        total = {metric: math.fsum(x[metric] for x in query) for metric in METRICS}
        s = [single.get((j, m)) for j, m in enumerate(methods) if m != "w8"]
        rows.append(
            {
                "id": k,
                "payload": d["payload_sha256"],
                "changed": n,
                **dict(zip(REGION, methods, strict=True)),
                "bits": widths(bank, k),
                "bytes": size,
                "tier": tier,
                "development": d["metrics"]["AP"],
                "confirmation": confirmed[k]["metrics"]["AP"]
                if k in confirmed
                else None,
                "Bits": -d["matrix_mean_bits"],
                **total,
                "S": math.fsum(s) if None not in s else None,
            }
        )
    return rows


def unique(rows):
    by_content = {}
    for r in sorted(rows, key=lambda x: (x["bytes"], x["id"])):
        by_content.setdefault(r["payload"], r)
    return list(by_content.values())


def pairwise(rows, metric, scope):
    """Keep the other three methods and all four bit widths fixed."""
    report = []
    for i, z in enumerate(REGION):
        groups = defaultdict(list)
        for row in rows:
            group = (tuple(row["bits"]), *(row[q] for q in REGION if q != z))
            groups[group].append(row)
        pairs = [
            (a, b)
            for group in groups.values()
            for a, b in itertools.combinations(group, 2)
            if a["payload"] != b["payload"] and a[metric] != b[metric]
        ]
        rules = (*RULES, "S") if scope == "common" else RULES
        for cut in (0, 0.1):
            used = [(a, b) for a, b in pairs if abs(a[metric] - b[metric]) >= cut]
            for rule in rules:
                if rule == "Bits":
                    continue
                wins = ties = total = 0
                for a, b in used:
                    if a[rule] is None or b[rule] is None:
                        continue
                    total += 1
                    if math.isclose(a[rule], b[rule], rel_tol=1e-12, abs_tol=1e-15):
                        ties += 1
                    elif (a[rule] < b[rule]) == (a[metric] > b[metric]):
                        wins += 1
                if total:
                    report.append(
                        {
                            "cohort": metric,
                            "scope": scope,
                            "region": z,
                            "min_gap": cut,
                            "method": rule,
                            "pairs": total,
                            "correct": wins,
                            "ties": ties,
                            "agreement": 100 * (wins + 0.5 * ties) / total,
                        }
                    )
    return report


def expected(scores, k):
    """Expected best score of k uniformly chosen distinct candidates."""
    n = len(scores)
    if not 1 <= k <= n:
        raise ValueError("Invalid subset size")
    best = sorted(scores, reverse=True)
    weights = [math.comb(n - i - 1, k - 1) for i in range(n - k + 1)]
    total = math.comb(n, k)
    if sum(weights) != total:
        raise ArithmeticError("Sampling probabilities")
    return math.fsum(p * y for p, y in zip(weights, best)) / total


def budgets(rows, metric, supported):
    results = []
    for tier in TIER:
        eligible = unique(
            [
                r
                for r in rows
                if r["tier"] == tier and (not supported or r["S"] is not None)
            ]
        )
        if not eligible:
            continue
        oracle = max(r[metric] for r in eligible)
        for count in (1, 5, 10):
            k = min(count, len(eligible))
            typical = expected([r[metric] for r in eligible], k)
            for rule in (*RULES, "S") if supported else RULES:
                selected = sorted(
                    eligible, key=lambda r: (r[rule], r["bytes"], r["id"])
                )[:k]
                winner = max(selected, key=lambda r: r[metric])
                results.append(
                    {
                        "cohort": metric,
                        "scope": "common" if supported else "all",
                        "tier": tier,
                        "method": rule,
                        "candidates": len(eligible),
                        "nominal": count,
                        "tested": k,
                        "best_AP": oracle,
                        "random_AP": typical,
                        "candidate_AP": winner[metric],
                        "regret": oracle - winner[metric],
                        "random_regret": oracle - typical,
                        "winner": winner["id"],
                        "choices": " ".join(v["id"] for v in selected),
                    }
                )
    return results


def report():
    file = ROOT / "screen.json"
    raw = read(file)
    bank = Bank(TAG)
    dev, confirmed = inputs(bank)
    if (
        raw["identity"] != identity()
        or raw["methods"] != members(dev)
        or set(raw["matrices"]) != set(bank.matrices)
        or raw["hashes"]
        != {m: bank.info(m)["sha256"] for ms in members(dev).values() for m in ms}
    ):
        raise ValueError("Different screening population")
    scores = regional(raw["matrices"])
    rows = alternatives(dev, confirmed, bank, scores)
    counts = {}
    screening = []
    pairs = []
    for metric in ("development", "confirmation"):
        data = [r for r in rows if r[metric] is not None]
        one = unique([r for r in data if r["changed"] == 1])
        many = [r for r in data if r["changed"] >= 2]
        counts[metric] = {
            "single": len(one),
            "mixed": len(unique(many)),
            "single_supported": len(unique([r for r in many if r["S"] is not None])),
            "baseline": (dev if metric == "development" else confirmed)[BASE][
                "metrics"
            ]["AP"],
        }
        pairs.extend(pairwise(one, metric, "one"))
        pairs.extend(pairwise(unique(many), metric, "mixed"))
        matched = unique([r for r in many if r["S"] is not None])
        pairs.extend(pairwise(matched, metric, "common"))
        for common in (False, True):
            screening.extend(budgets(many, metric, common))
    if not all(math.isfinite(row[k]) for row in rows for k in RULES):
        raise ValueError("Nonfinite proxy")
    return {
        "weights": digest(file),
        "identity": raw["identity"],
        "check": raw["check"],
        "counts": counts,
        "per_region": scores,
        "scores": rows,
        "pairs": pairs,
        "screen": screening,
    }


def export(out):
    data = report()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        write(stage / "m04-screen-results.json", data)
        for key in ("scores", "pairs", "screen"):
            values = data[key]
            suffix = key if key != "screen" else "budgets"
            with (stage / f"m04-screen-{suffix}.csv").open(
                "x", encoding="utf-8-sig", newline=""
            ) as outcsv:
                to = csv.DictWriter(outcsv, fieldnames=list(values[0]))
                to.writeheader()
                to.writerows(values)
        if any((out / p.name).exists() for p in stage.iterdir()):
            raise FileExistsError("Existing selection results")
        for f in stage.iterdir():
            (out / f.name).hardlink_to(f)
    print(data["counts"], len(data["pairs"]), len(data["screen"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    export(p.parse_args().out)
