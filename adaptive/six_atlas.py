"""Build an offline weight-distribution and budget explorer for the M04 search."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from bitstorage import decode_groups
from region_layout import ROOT as PROJECT
from region_layout import read

from .m04_screen import BASE, REGION, TAG, Bank, inputs, regional, value
from .six_select import PARENT, ROOT, RULES, candidates, known, labels, minimize
from .storage import Costs


def distribution(bank, matrix, methods):
    root = bank.data("w8")
    orig = value(bank, root, matrix).reshape(root[matrix]["grid"].shape)
    rms = np.sqrt(np.square(orig).mean(axis=1, keepdims=True))
    if not rms.min() > 0:
        raise ValueError("Undefined group normalization")
    data = {}
    for method in methods:
        block = bank.data(method)
        x = value(bank, block, matrix).reshape(orig.shape)
        rel = x / rms
        # Round half bins away from zero. The first and last bins collect both tails.
        slot = np.sign(rel) * np.floor(4 * np.abs(rel) + 0.5)
        hist = np.bincount(
            np.clip(slot, -17, 17).astype(int).ravel() + 17, minlength=35
        )
        raw = block[matrix]
        grid = decode_groups(raw, orig.size)["grid"]
        codes = np.bincount(grid.ravel().astype(int) + 127, minlength=255)
        zero = int(codes[127])
        if (
            hist.sum() != orig.size
            or int((rel == 0).sum()) != zero
            or len(codes) != 255
        ):
            raise ValueError("Inconsistent grid")
        data[method] = {
            "hist": hist.tolist(),
            "zero": zero,
            "near": int((np.abs(rel) < 0.25).sum()),
            "tail": int((np.abs(rel) > 3).sum()),
            "groups": len(grid),
            "grid": {i - 127: int(n) for i, n in enumerate(codes) if n},
        }
    return data


def history(bank, rows, choices, skip, preview):
    by_hash = {}
    for keys in sorted(skip):
        key = "_".join(keys)
        parts = [choices[z][m]["identity"] for z, m in zip(REGION, keys, strict=True)]
        by_hash[tuple(parts)] = key
    prior = {
        z: {m: row["identity"] for m, row in opts.items()}
        for z, opts in choices.items()
    }
    # Different labels can share a payload. Recover labels by integer data, never by AP.
    from .six_select import fingerprint

    missing = {(z, d["policy"][z]) for d in rows.values() for z in REGION} - {
        (z, m) for z in REGION for m in choices[z]
    }
    for z, m in sorted(missing):
        prior[z][m] = fingerprint(bank, z, m)
    out = {}
    for name, d in rows.items():
        key = by_hash.get(tuple(prior[z].get(d["policy"][z]) for z in REGION))
        if not key:
            continue
        if key in out and out[key]["dev"] != d["metrics"]["AP"]:
            raise ValueError(("Different scores for a shared payload", name))
        v = out.setdefault(key, {"dev": d["metrics"]["AP"]})
        score = PARENT / "formal" / name / "coco/scores.json"
        if score.exists():
            result = read(score)
            if result["payload_sha256"] != d["payload_sha256"]:
                raise ValueError(("Weights changed", key))
            v["formal"] = result["results"]["scores"]["AP"]
    if set(out) != {"_".join(k) for k in skip}:
        raise ValueError("Missing old model")
    if not preview:
        from .six_study import verify

        verify()
        if any(
            not (PARENT / "formal" / name / "coco/scores.json").is_file()
            for name in read(PARENT / "locked.json")["formal_keys"]
        ):
            raise ValueError("Missing original formal scores")
    for name in labels().values():
        dev = ROOT / "dev" / (name + ".json")
        score = ROOT / "formal" / name / "coco/scores.json"
        hold = ROOT / "holdout" / (name + ".json")
        if not preview or dev.exists():
            item = read(dev)
            row = {"dev": item["metrics"]["AP"]}
            if not preview or hold.exists():
                row["holdout"] = read(hold)["metrics"]["AP"]
            if not preview or score.exists():
                final = read(score)
                if final["payload_sha256"] != item["payload_sha256"]:
                    raise ValueError("Different six MB payload")
                row["formal"] = final["results"]["scores"]["AP"]
            out[name] = row
    if not preview:
        from .six_diagnostic import analyse

        diagnostic = analyse()
        for key in diagnostic["selection"]["extra"]:
            item = diagnostic["rows"][key]
            if key in out:
                raise ValueError("Duplicate sensitivity result")
            out[key] = {k: item[k] for k in ("dev", "holdout")}
    return out


def verify_cases(choices, skip, base):
    # Independent blocked exhaustive search, including ties, budget boundaries and pins.
    cases = []
    for limit, excluded, pins in (
        (5999948, True, ["3", "4", "3", "7"]),
        (5999949, True, ["3", "4", "3", "7"]),
        (7248000, False, ["lsq4", "", "", "w8"]),
        (7300000, True, ["", "t4", "4", "w8"]),
        (base, False, ["8", "", "8", "8"]),
    ):
        opts = {
            z: {m: v for m, v in choices[z].items() if pin in ("", m, str(v["bits"]))}
            for z, pin in zip(REGION, pins, strict=True)
        }
        avoid = {
            k
            for k in skip
            if excluded and all(m in opts[z] for z, m in zip(REGION, k, strict=True))
        }
        n, _, best = minimize(opts, avoid, base, limit)
        cases.append(
            [
                limit,
                excluded,
                pins,
                n,
                {r: [q, c, "_".join(k)] for r, (q, c, k) in best.items()},
            ]
        )
    return cases


def assemble(preview):
    proposal = known()
    bank = Bank(TAG)
    rows, _ = inputs(bank)
    matrices = read(PARENT / "screen.json")["matrices"]
    cost = Costs(bank, rows[BASE]["model_bytes"])
    choices, _, skip = candidates(bank, rows, regional(matrices), cost)
    if choices != proposal["choices"]:
        raise ValueError("Different candidate inventory")
    history_rows = history(bank, rows, choices, skip, preview)
    fixed = cost.base - sum(cost.part(z, "w8") for z in REGION)
    for r in RULES:
        if (
            sum(
                max(abs(d["loss"][r]) for d in opts.values())
                for opts in choices.values()
            )
            > 2**52
        ):
            raise OverflowError("Browser arithmetic would lose precision")
    for z, opts in choices.items():
        for m, v in opts.items():
            del v["identity"]
            v["part"] = cost.part(z, m)
    checks = verify_cases(choices, skip, cost.base)
    if fixed <= 0:
        raise ValueError("Non-positive shared size")
    data = {}
    for k, spec in matrices.items():
        z = spec["region"]
        hist = distribution(bank, k, choices[z])
        for m in hist:
            hist[m]["err"] = [round(spec["relative"][m][r], 11) for r in RULES[:-1]]
        data[k] = {
            "name": spec["name"],
            "zone": z,
            "shape": bank.entries[k]["shape"],
            "data": hist,
        }
    for zone in REGION:
        if (
            sum(math.prod(row["shape"]) for row in data.values() if row["zone"] == zone)
            != bank.counts[zone]
        ):
            raise ValueError("Missing coefficients")
    return {
        "rules": RULES,
        "zones": REGION,
        "choices": choices,
        "fixed": fixed,
        "base": cost.base,
        "winners": proposal["winners"],
        "eligible": proposal["eligible"],
        "skip": sorted("_".join(k) for k in skip),
        "scores": history_rows,
        "matrices": data,
        "checks": checks,
    }


def export(out, preview=False):
    inventory = assemble(preview)
    template = Path(__file__).with_name("atlas.html").read_text()
    if template.count("__INVENTORY__") != 1:
        raise ValueError("Invalid viewer")
    raw = json.dumps(inventory, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    out.mkdir(parents=True, exist_ok=True)
    target = out / "m04-atlas.html"
    with target.open("x") as f:
        f.write(template.replace("__INVENTORY__", raw))
    print(target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    args = p.parse_args()
    if args.preview and args.out.resolve() == (PROJECT / "docs").resolve():
        p.error("Use a separate preview directory")
    export(args.out, args.preview)
