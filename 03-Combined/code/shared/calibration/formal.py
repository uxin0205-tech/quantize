"""Evaluate frozen integer archives on full validation partitions in resumable batches."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from archive import setup_env
from region_formal import baseball, poses
from region_layout import REGIONS, read

from .data import digest, study


def validate(tag, keys, done=False):
    root = study(tag)
    locked = read(root / "locked.json")
    if not keys or set(keys) - set(locked["formal_keys"]):
        raise ValueError("Formal keys must be frozen before validation")
    expected = {
        "s16": {
            "bbat": 683,
            "person": 5000,
            "mlb": 408,
            "mlb_val": 206,
            "mlb_A": 512,
            "mlb_B": 512,
        },
        "m04": {"coco": 5000},
    }[tag]
    for key in keys:
        row = locked["records"][key]
        packed = root / "packed" / key
        fixture = read(packed / "fixture.json")
        if (
            row["payload_sha256"] != digest(packed / "weights.bin")
            or fixture["payload_sha256"] != row["payload_sha256"]
        ):
            raise ValueError("Changed weights")
        for sub, n in expected.items():
            folder = root / "formal" / key / sub
            if not done and not folder.exists():
                continue
            doc = read(folder / "scores.json")
            if (
                doc["model"] != tag
                or doc["payload_sha256"] != row["payload_sha256"]
                or doc["case"] != "adaptive/packed/" + key
            ):
                raise ValueError("Stale assessment")
            result = doc["results"]
            if sub == "person":
                result = result["integer"]
            if result["images"] != n:
                raise ValueError(("Incomplete partition", sub, result["images"], n))
            if sub == "coco" and (
                result["crops"] != 104125
                or sum(q[1] for q in result["scan_saturations_updates"])
                != 104125 * 847872
            ):
                raise ValueError("Incomplete poses")
            if sub not in ("person", "coco") and not (folder / "pose.npz").is_file():
                raise ValueError("Missing pose outputs")
            if sub == "bbat" and result["points"]["visible"] != 1064:
                raise ValueError("Incomplete ordered endpoints")


@torch.inference_mode()
def main(tag, keys, batch):
    root = study(tag)
    setup_env(tag)
    keys = keys or read(root / "locked.json")["formal_keys"]
    validate(tag, keys)
    dest = root / "formal"
    dest.mkdir(exist_ok=True)
    for start in range(0, len(keys), batch):
        todo = keys[start : start + batch]
        print("Validating", todo, flush=True)
        with TemporaryDirectory(dir=dest) as tmp:
            (baseball if tag == "s16" else poses)(todo, dest, Path(tmp), root)
        validate(tag, todo, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    p.add_argument("keys", nargs="*")
    p.add_argument("--batch", type=int, default=3, choices=range(1, 13))
    a = p.parse_args()
    main(a.tag, a.keys, a.batch)
