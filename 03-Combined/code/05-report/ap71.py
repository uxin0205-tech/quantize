"""Recompute reference AP from original COCO matches. Pin membership and input order."""

import hashlib

import numpy as np

from paired_ap import aggregate_ap

from .layer_plan import HERE, HISTORY
from .protocol import check, original, read, sha, write

REFERENCE = HERE / "reference71.json"


def verify(path):
    f = path / "integer.matches.npz"
    row = read(path / "scores.json")
    r = row["results"]
    if (row["model"], row["split"], r["images"], r["crops"]) != (
        "m04",
        "val",
        5000,
        104125,
    ):
        raise ValueError(("Not the fixed-detection COCO protocol", path))
    scans = r["scan_saturations_updates"]
    if any(a for a, _ in scans) or sum(b for _, b in scans) != 104125 * 847872:
        raise ValueError(("Bad SS2D counts", path))
    with np.load(f, allow_pickle=False) as data:
        pack = dict(data)
    ids = pack["image_ids"]
    if (
        len(ids) != 5000
        or np.any(np.diff(ids) <= 0)
        or len(pack["ngt"]) != 5000
        or len(pack["offsets"]) != 5001
        or pack["offsets"][-1] != len(pack["scores"])
    ):
        raise ValueError("Partial COCO matches")
    point = float(aggregate_ap(pack))
    if abs(point - r["scores"]["AP"]) > 1e-8:
        raise ValueError(("Recomputed AP does not match", path))
    return {
        "membership": hashlib.sha256(ids.tobytes() + pack["ngt"].tobytes()).hexdigest(),
        "payload": row["payload_sha256"],
        "AP": point,
        "scores": r["scores"],
        "matches": sha(f),
        "crop_ids": row.get("crop_ids"),
    }


def main():
    info = check()
    root = original("m04")
    rows = {}
    for name, key in HISTORY.items():
        row = verify(root / "formal" / key / "coco")
        draws = read(root / "paired_draws" / (key + ".json"))
        dev = read(root / "dev" / (key + ".json"))
        if (
            draws["membership"] != row["membership"]
            or draws["matches_sha256"] != row["matches"]
            or not draws["payload_sha256"]
            == dev["payload_sha256"]
            == row["payload"]
            == sha(root / "packed" / key / "weights.bin")
            or abs(draws["point"] - row["AP"]) > 1e-8
        ):
            raise ValueError(("Historical checkpoint changed", key))
        rows[name] = {**row, "key": key, "bytes": dev["model_bytes"]}
        print(name, key, round(row["AP"], 6), flush=True)
    if len({r["membership"] for r in rows.values()}) != 1 or [
        round(rows[k]["AP"], 3) for k in ("w8", "w6467")
    ] != [71.927, 71.880]:
        raise ValueError("Reference changed")
    ids = set()
    for k, label in (("w6467", "w6467"), ("previous", "w3338")):
        proof = read(root / "stream/coco" / label / "proof.json")
        if (
            proof["weights"] != rows[k]["payload"]
            or proof["results"]["scores"] != rows[k]["scores"]
        ):
            raise ValueError("Strict replay disagrees with the originals")
        ids.add(proof["crop_ids"])
    if len(ids) != 1:
        raise ValueError("Reference crop order changed")
    write(
        REFERENCE,
        {
            "commit": info["commit"],
            "images": 5000,
            "crops": 104125,
            "crop_ids": ids.pop(),
            "membership": rows["w8"]["membership"],
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
