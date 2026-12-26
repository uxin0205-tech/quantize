"""Inventory bytes, alphabet occupancy and the provenance of each int-only policy."""

from collections import Counter
from math import prod

import numpy as np

from bitstorage import decode_groups, load_fields
from region_layout import REGIONS, read

from .data import digest, study
from .dev import BASE
from .storage import blocks


def inventory(bank, row):
    tag = bank.tag
    folder = study(tag) / "packed" / row["key"]
    index = read(folder / "index.json")
    if index["payload_sha256"] != row["payload_sha256"] or index["allow_tail"]:
        raise ValueError("Changed artifact")
    arrays = load_fields(folder, index)
    parts = blocks(arrays)
    result = {}
    bytype = Counter()
    cost = Counter()
    for key, v in arrays.items():
        bytype[str(v.dtype)] += v.nbytes
        name, suffix = key.split("_", 1)
        if name in bank.matrices:
            category = {
                "stream": "codes",
                "grid": "codes",
                "alphabet": "alphabet",
                "mult": "multipliers",
                "shift": "exponents",
                "codec": "format",
            }[suffix]
        else:
            category = "non_matrix"
        cost[category] += v.nbytes
    cost["index"] = (folder / "index.json").stat().st_size
    cost["tables"] = sum(
        (folder / f).stat().st_size for f in index.get("table_checksums", {})
    )
    if (
        sum(cost.values()) != row["model_bytes"]
        or sum(bytype.values()) != (folder / "weights.bin").stat().st_size
    ):
        raise ValueError("Missing bytes")
    for zone in REGIONS[tag]:
        method = row["policy"][zone]
        klist = [k for k, z in bank.matrices.items() if z == zone]
        n = sum(prod(bank.entries[k]["shape"]) for k in klist)
        hist = np.zeros(256, dtype=np.int64)
        groups = 0
        for k in klist:
            num = prod(bank.entries[k]["shape"])
            v = decode_groups(parts[k], num)
            if v["tail"].size:
                raise ValueError("INT16 escape")
            codes = v["grid"].ravel()
            hist += np.bincount(codes.view(np.uint8), minlength=256)
            groups += len(v["mult"])
        if int(hist.sum()) != bank.counts[zone] or hist.sum() != n:
            raise ValueError("Zone count")
        prob = hist[hist > 0] / n
        bit = bank.info(method)["bits"]
        if len(prob) > 2**bit:
            raise ValueError("Observed more codes than allowed")
        result[zone] = {
            "name": method,
            "bits": bit,
            "matrices": len(klist),
            "values": n,
            "groups": groups,
            "unique": len(prob),
            "zero": int(hist[0]),
            "entropy": float(-np.sum(prob * np.log2(prob))),
            "occupancy": {
                str(i if i < 128 else i - 256): int(cnt)
                for i, cnt in enumerate(hist)
                if cnt
            },
        }
    return {
        "storage_bytes": dict(cost),
        "dtype_bytes": dict(bytype),
        "zones": result,
        "index_sha256": digest(folder / "index.json"),
        "fixture": read(folder / "fixture.json"),
    }


def weight_traits(bank):
    doc = read(bank.root / "moments_1220/summary.json")
    traits = {}
    for zone, total in bank.counts.items():
        rows = [v for v in doc["weights"].values() if v["zone"] == zone]
        if sum(q["count"] for q in rows) != total:
            raise ValueError(zone)
        traits[zone] = {
            "values": total,
            "matrices": len(rows),
            "under_quarter_rms": sum(q["abs_lt_025rms"] for q in rows),
            "over_three_rms": sum(q["abs_gt_3rms"] for q in rows),
            "exact_zero": sum(q["zeros"] for q in rows),
        }
    return {
        "data": doc["data"],
        "seed": doc["seed"],
        "samples_per_view": doc["n"],
        "zones": traits,
    }


def profile(bank, lock):
    records = lock["records"]
    keys = [BASE, *(v["key"] for v in lock["chosen"].values())]
    out = {"audits": {k: inventory(bank, records[k]) for k in keys}}
    out["inputs"] = weight_traits(bank)
    out["overlap"] = read(bank.root / "overlap.json")
    return out


if __name__ == "__main__":
    import sys

    from region_layout import write

    from .selection import verify_ledgers
    from .storage import Bank

    bank = Bank(sys.argv[1])
    lock = verify_ledgers(bank.tag)
    doc = profile(bank, lock)
    write(bank.root / "catalog.json", doc)
    for k, row in doc["audits"].items():
        print(k, row["storage_bytes"], row["dtype_bytes"])
