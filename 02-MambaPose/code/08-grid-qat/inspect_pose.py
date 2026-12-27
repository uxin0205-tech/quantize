"""Re-decode M04 W4 codes, static scale encodings and annotated-crop checks on CPU."""

import argparse
import math
from collections import Counter

import numpy as np

from bitstorage import decode_groups
from final06.protocol import read, sha, write
from integer_ops import fixed

from .pose_fit import bank_at, checked
from .pose_plan import (
    ARMS,
    BATCH,
    EPOCHS,
    POSE,
    SEEDS,
    START,
    ZONES,
    components,
    key,
    name,
    policy,
)

N_MATRIX = {"backbone": 17, "ss2d": 21, "transformer": 15}
N_VALUES = {"backbone": 7490160, "ss2d": 3210240, "transformer": 2293760}


def decode(fields, shape):
    if any(v.dtype.kind not in "iu" for v in fields.values()):
        raise ValueError("Floating weight fields")
    v = decode_groups(fields, math.prod(shape))
    w, frac = fixed(v, shape)
    return v["grid"], v["mult"], w, frac


def codebook(fields):
    alpha = fields.get("alphabet", np.arange(-8, 8)).astype(np.int32)
    if alpha.shape != (16,) or np.any(np.diff(alpha) <= 0):
        raise ValueError("Incorrect W4 table")
    return alpha


def widths(alpha):
    d = np.diff(alpha)
    return 0.5 * (np.r_[d[0], d] + np.r_[d, d[-1]])


def rank(alpha, q):
    index = np.searchsorted(alpha, q)
    if index.max() >= 16 or not np.array_equal(alpha[index], q):
        raise ValueError("Out of codebook")
    return index


def expected_units(recipe, zone, q, alpha):
    if zone not in recipe["local"]:
        if len(set(np.diff(alpha))) == 1:
            return 1.0, 0.0
        u = widths(alpha)[rank(alpha, q)]
        return float(u.mean()), 0.0
    w = widths(alpha)[rank(alpha, q)]
    if recipe["misalign"]:
        w = np.roll(w.reshape(-1), w.size // 2)
    return float(w.mean()), float(w.std())


def parent_report(bank):
    summaries = []
    for family, model in START.items():
        a = bank.components(model)
        for zone in ZONES:
            mats = [k for k, v in bank.matrices.items() if v == zone]
            if len(mats) != N_MATRIX[zone]:
                raise ValueError("Unexpected matrix set")
            levels = codebook(a[mats[0]])
            unit = widths(levels)
            pop = np.zeros(16, dtype=np.int64)
            wrong = np.zeros(16, dtype=np.int64)
            groups = 0
            scatter = 0.0
            for k in mats:
                e = bank.entries[k]
                q, m, _, _ = decode(a[k], e["shape"])
                if not np.array_equal(codebook(a[k]), levels) or (family == "u") != (
                    "alphabet" not in a[k]
                ):
                    raise ValueError("A W4 table changed inside one region")
                v = rank(levels, q).reshape(-1)
                bins = np.bincount(v, minlength=16)
                pop += bins
                groups += m.size
                width = unit[v]
                scatter += float(np.square(width - width.mean()).sum())
                wrong += np.bincount(
                    v[width != np.roll(width, q.size // 2)], minlength=16
                )
            n = int(pop.sum())
            if n != N_VALUES[zone]:
                raise ValueError("Incomplete parent")
            summaries.append(
                {
                    "family": family,
                    "parent": model,
                    "zone": zone,
                    "matrices": len(mats),
                    "count": n,
                    "groups": groups,
                    "alphabet": levels.tolist(),
                    "unit": unit.tolist(),
                    "histogram": pop.tolist(),
                    "mean_unit": float(pop @ unit / n),
                    "within_matrix_rms": math.sqrt(scatter / n),
                    "different_after_roll": int(wrong.sum()),
                    "width_changes_if_treated": bool(
                        family == "d" and zone != "backbone"
                    ),
                }
            )
    for family in START:
        if sum(r["groups"] for r in summaries if r["family"] == family) != 254672:
            raise ValueError("Missing initial multipliers")
    write(POSE / "grids.json", summaries)
    return summaries


def confirmation(model):
    f = POSE / "confirmation" / (model + ".json")
    score = read(f)
    target = read(POSE / "protocol.json")["confirmation"]
    if (
        any(score["data"][k] != v for k, v in target.items())
        or score["key"] != model
        or score["joint_group"] != 4
        or score["saturations"]
        or sum(x[1] for x in score["scans"]) != 1654 * 847872
    ):
        raise ValueError(("Changed annotated check", model))
    return {"confirmation_AP": score["metrics"]["AP"], "confirmation_sha": sha(f)}


def inspect(bank, arm, seed):
    tag, folder = checked(arm, seed, True)
    fit_path = POSE / "fits" / (tag + ".json")
    doc = read(fit_path)
    profile = read(folder / "model.json")
    setup = policy(arm)
    train = doc["training"]
    reference = read(POSE / "protocol.json")["inputs"][str(seed)]
    rates = train["rates"]
    history = train["epochs"]
    if (
        doc["key"] != key(arm, seed)
        or doc["recipe"]["policy"] != setup
        or rates != doc["recipe"]["rates"]
        or train["steps"] != EPOCHS * math.ceil(train["fit"] / BATCH)
        or len(history) != EPOCHS + 1
        or train["fit"] != reference["fit"]
        or train["check"] != reference["check"]
        or any(
            not 0 <= x["vector_nmse"] < 1e5 or not 0 <= x["changed_cell_fraction"] <= 1
            for x in history
        )
    ):
        raise ValueError("Changed training population, updates or training objectives")
    parent = bank.components(setup["source"])
    child = bank.components(doc["key"])
    if set(parent) != set(child):
        raise ValueError("Inconsistent archive membership")
    results = {z: [] for z in ZONES}
    for k, v in parent.items():
        w = child[k]
        zone = bank.matrices.get(k)
        active = zone in ZONES
        allowed = {"stream", "mult"} if active else set()
        if set(v) != set(w) or any(
            not np.array_equal(w[f], arr) for f, arr in v.items() if f not in allowed
        ):
            raise ValueError(("Changed fixed field", tag, k))
        if not active:
            continue
        e = bank.entries[k]
        alpha = codebook(v)
        q0, m0, start, frac = decode(v, e["shape"])
        q, m, final, frac1 = decode(w, e["shape"])
        if frac != frac1 or q.shape != q0.shape or m.shape != m0.shape:
            raise ValueError("Changed grouping, resolution or exponent")
        a0 = rank(alpha, q0)
        a1 = rank(alpha, q)
        change = a1 - a0
        count = int(np.count_nonzero(change))
        unit = expected_units(setup, zone, q0, alpha)
        results[zone].append(
            {
                "matrix": e["name"],
                "count": q.size,
                "groups": m.size,
                "changed_codes": count,
                "changed_multipliers": int(np.count_nonzero(m != m0)),
                "changed_values": int(np.count_nonzero(final != start)),
                "moved_more_than_one": int(np.count_nonzero(np.abs(change) > 1)),
                "at_edge": int(np.count_nonzero((a1 == 0) | (a1 == 15))),
                "mean_unit": unit[0],
                "std_unit": unit[1],
            }
        )
    totals = {}
    for z, method in zip(ZONES, components(arm, seed), strict=True):
        info = bank.info(method)
        stats = read(bank.store / method / "diagnostics.json")
        audited = doc["regions"][z]
        if (
            audited["sha256"] != info["sha256"]
            or audited["matrices"] != N_MATRIX[z]
            or info["bits"] != 4
            or len(results[z]) != N_MATRIX[z]
            or len(stats["layers"]) != N_MATRIX[z]
        ):
            raise ValueError(("Group digest or layer count mismatch", z))
        counts = Counter()
        for layer in results[z]:
            original = stats["layers"][layer["matrix"]]
            for k in (
                "count",
                "groups",
                "changed_codes",
                "changed_multipliers",
                "changed_values",
            ):
                if layer[k] != original[k]:
                    raise ValueError(
                        ("Independent code or scale check failed", tag, z, k)
                    )
                counts[k] += layer[k]
            np.testing.assert_allclose(
                [layer["mean_unit"], layer["std_unit"]],
                [original["mean_unit"], original["std_unit"]],
                atol=3e-5,
                rtol=1e-5,
            )
            for k in ("moved_more_than_one", "at_edge"):
                counts[k] += layer[k]
            counts["saturated_offset"] += original["saturated_offset"]
        if (
            counts["count"] != N_VALUES[z]
            or any(
                counts[k] != v or audited[k] != v for k, v in stats["totals"].items()
            )
            or bool(counts["changed_codes"]) == setup["fixed_code"]
            or bool(counts["changed_multipliers"]) != setup["vary_step"]
        ):
            raise ValueError(("The requested update mode was not realized", tag, z))
        totals[z] = dict(counts)
    return {
        "tag": tag,
        "arm": arm,
        "seed": seed,
        "steps": train["steps"],
        "fit": train["fit"],
        "check": train["check"],
        "lr_weight": rates[0] if setup["vary_weight"] else None,
        "lr_step": rates[1] if setup["vary_step"] else None,
        "regions": totals,
        "epochs": history,
        "layers": results,
        "qms": profile["qms"],
        "bytes": profile["bytes"],
        "fit_sha": sha(fit_path),
        **confirmation(doc["key"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    bank = bank_at()
    if args.initial:
        for row in parent_report(bank):
            print(
                row["family"],
                row["zone"],
                row["mean_unit"],
                row["within_matrix_rms"],
                row["different_after_roll"],
            )
        return
    fits = []
    for s in SEEDS:
        for a in ARMS:
            if (
                args.partial
                and not (POSE / "models" / name(a, s) / "model.json").exists()
            ):
                continue
            path = POSE / "audit" / (name(a, s) + ".json")
            if path.exists():
                row = read(path)
                _, folder = checked(a, s, True)
                if (
                    sha(POSE / "fits" / (row["tag"] + ".json")) != row["fit_sha"]
                    or read(folder / "model.json")["qms"] != row["qms"]
                    or confirmation(key(a, s))["confirmation_sha"]
                    != row["confirmation_sha"]
                ):
                    raise ValueError("Changed audited model")
                for method, z in zip(components(a, s), ZONES, strict=True):
                    bank.data(method)
                    if (
                        bank.hashes[method]
                        != read(POSE / "fits" / (row["tag"] + ".json"))["regions"][z][
                            "sha256"
                        ]
                    ):
                        raise ValueError("Changed integer parameters")
            else:
                row = inspect(bank, a, s)
                write(path, row)
            fits.append(row)
            for method in components(a, s):
                bank.cache.pop(method, None)
            print(
                row["tag"],
                row["confirmation_AP"],
                row["epochs"][-1]["vector_nmse"],
                flush=True,
            )
    if args.partial:
        return
    for s in SEEDS:
        for f in START:
            values = [
                v["epochs"][0] for v in fits if v["seed"] == s and v["arm"][0] == f
            ]
            if any(v != values[0] for v in values):
                raise ValueError(("Initial forward metrics differ", s, f))
    write(
        POSE / "audit.json",
        {"parents": {k: confirmation(v) for k, v in START.items()}, "fits": fits},
    )


if __name__ == "__main__":
    main()
