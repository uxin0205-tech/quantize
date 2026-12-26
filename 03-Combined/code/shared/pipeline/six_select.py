"""Exact 6 MB search over four M04 regions. Never score a joint policy before nomination."""

import hashlib
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read

from .data import digest
from .m04_data import receipt
from .m04_screen import BASE, METRICS, REGION, TAG, Bank, identity, inputs, regional
from .m04_screen import ROOT as PARENT
from .storage import Costs

ROOT = PARENT / "six"
LIMIT = 6_000_000
RULES = (*METRICS, "S")
CONTROLS = {"w8": BASE, "t3": "t3_t3_t3_w8", "qa": "qa0vb_qa0vs_qa0vt_w8"}


def provenance():
    return {
        "algorithm": digest(Path(__file__)),
        "design": digest(PROJECT / "docs/m04-six-plan.md"),
        "screen": digest(PARENT / "screen.json"),
        "calibration": identity(),
    }


def known():
    doc = read(ROOT / "proposals.json")
    if doc["identity"] != provenance():
        raise ValueError("Changed allocation inputs")
    return doc


def labels():
    return {v["name"]: v["key"] for v in known()["winners"].values()}


def source(k):
    return PARENT if k in CONTROLS.values() else ROOT


def fingerprint(bank, z, m):
    h = hashlib.sha256()
    fields = bank.data(m)
    for k, region in sorted(bank.owners.items()):
        if region != z:
            continue
        row = fields.get(k, bank.data("w8")[k])
        for name, x in sorted(row.items()):
            h.update(repr((k, name, x.shape, x.dtype.str, x.nbytes)).encode())
            h.update(x.tobytes())
    return h.hexdigest()


def candidates(bank, data, metric, cost):
    first = data[BASE]["metrics"]["AP"]
    seen = {}
    hashes = {}
    choices = {z: {} for z in REGION}
    counts = {}
    for i, z in enumerate(REGION):
        for m in sorted(metric[z]):
            hashes[z, m] = fingerprint(bank, z, m)
        opts = {}
        for m in sorted(metric[z], key=lambda s: (len(s), s)):
            bits = bank.info(m)["bits"]
            single = ["w8"] * 4
            single[i] = m
            case = "_".join(single)
            if (
                case not in data
                or m in ("sd4", "lssd4")
                or not (3 <= bits <= 7 or m == "w8")
            ):
                continue
            if data[case]["saturations"]:
                raise ValueError("Nonzero single-region saturations")
            value = {**metric[z][m], "S": first - data[case]["metrics"]["AP"]}
            opts[m] = {
                "bits": bits,
                "bytes": cost.part(z, m) - cost.part(z, "w8"),
                "loss": {k: round(v * 1e12) for k, v in value.items()},
                "identity": hashes[z, m],
            }
        counts[z] = len(opts)
        for m, v in opts.items():
            if (z, v["identity"]) not in seen:
                choices[z][m] = v
                seen[z, v["identity"]] = m
    forbidden = set()
    for x in data.values():
        key = tuple(seen.get((z, hashes[z, x["policy"][z]])) for z in REGION)
        if None not in key:
            forbidden.add(key)
    return choices, counts, forbidden


def halves(choices, zones):
    keys = list(product(*(sorted(choices[z]) for z in zones)))
    info = []
    for fields in keys:
        a, b = [choices[z][m] for z, m in zip(zones, fields, strict=True)]
        info.append(
            [a["bytes"] + b["bytes"], *(a["loss"][k] + b["loss"][k] for k in RULES)]
        )
    arrays = np.asarray(info, dtype=np.int64)
    if np.abs(arrays).max() >= 2**61:
        raise OverflowError("Unexpected score range")
    return keys, arrays.T.copy()


def minimize(choices, forbidden, base, limit=LIMIT, block=96):
    """Block the two halves to bound memory without eliminating feasible solutions."""
    left, a = halves(choices, REGION[:2])
    right, b = halves(choices, REGION[2:])
    position = [{v: i for i, v in enumerate(g)} for g in (left, right)]
    skip = defaultdict(list)
    for k in forbidden:
        skip[position[0][k[:2]]].append(position[1][k[2:]])
    best = {r: None for r in RULES}
    n = overlap = 0
    for start in range(0, len(left), block):
        stop = min(len(left), start + block)
        cost = base + a[0, start:stop, None] + b[0]
        ok = cost <= limit
        for j in range(start, stop):
            if j in skip:
                overlap += int(ok[j - start, skip[j]].sum())
                ok[j - start, skip[j]] = False
        if not ok.any():
            continue
        n += int(ok.sum())
        for col, r in enumerate(RULES, 1):
            v = a[col, start:stop, None] + b[col]
            v[~ok] = 2**62
            low = v.min()
            if best[r] is not None and low > best[r][0]:
                continue
            i, j = np.nonzero(v == low)
            winner = np.argmin(cost[i, j])
            x, y = int(i[winner]), int(j[winner])
            now = (int(low), int(cost[x, y]), left[start + x] + right[y])
            if best[r] is None or now < best[r]:
                best[r] = now
    if n == 0:
        raise ValueError("No new policies within budget")
    return n, overlap, best


def propose():
    bank = Bank(TAG)
    data, _ = inputs(bank)
    raw = read(PARENT / "screen.json")
    if raw["identity"] != identity():
        raise ValueError("Different calibration run")
    scores = regional(raw["matrices"])
    cost = Costs(bank, data[BASE]["model_bytes"])
    for key, d in data.items():
        if cost(key) != d["model_bytes"]:
            raise ValueError("Unreliable weight size estimate")
    choices, before, skip = candidates(bank, data, scores, cost)
    count, repeated, top = minimize(choices, skip, cost.base)
    winners = {}
    shared = {}
    for r in RULES:
        q, c, fields = top[r]
        k = "_".join(fields)
        if c != cost(k) or k in data or fields in skip:
            raise ValueError("Unexpected choice")
        shared.setdefault(k, r.lower())
        winners[r] = {
            "name": shared[k],
            "key": k,
            "bytes": c,
            "scaled_loss": q,
            "bits": [
                choices[z][m]["bits"] for z, m in zip(REGION, fields, strict=True)
            ],
        }
    doc = {
        "identity": provenance(),
        "before": before,
        "choices": choices,
        "product": math.prod(map(len, choices.values())),
        "eligible": count,
        "repeated": repeated,
        "limit": LIMIT,
        "winners": winners,
    }
    receipt(ROOT / "proposals.json", doc)
    print(doc["product"], count, repeated)
    for r, row in winners.items():
        print(r, row)


if __name__ == "__main__":
    propose()
