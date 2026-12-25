"""Fixed 2-bit M04 arm set. Validate storage and data independently at each stage."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import region_audit
from infer import network
from region_dev import Pose
from region_formal import poses
from region_layout import read

from .act_holdout import Holdout
from .audit import Reference
from .data import digest
from .m04_data import TAG, prepare, receipt
from .two_check import independent
from .two_codec import TERNARY, TWO
from .two_data import (
    METHODS,
    ROOT,
    TwoBank,
    decoding,
    identity,
    initial,
    labels,
    singles,
    trained,
    tuning,
)


def calibration():
    doc = read(ROOT / "fit.json")
    if doc["identity"] != identity() or any(
        digest(ROOT / "bank" / m / "ints.npz") != doc["hashes"][m] for m in METHODS
    ):
        raise ValueError("Different two-bit fit")
    return doc


class TwoReference(Reference):
    def expected_codec(self, method, zone, fields):
        meta = self.bank.info(method)
        if meta["bits"] != 2:
            return super().expected_codec(method, zone, fields)
        parent = meta["recipe"].get("parent", method)
        if fields["alphabet"].tolist() != self.bank.info(parent)["codebook"][zone]:
            raise ValueError("Codebook changed after calibration")
        return TERNARY if parent == "tri2" else TWO


def audited(bank, reference, k, *, root=ROOT, reference_grid=independent):
    dest = root / "packed" / k
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "build"
        report = bank.export(k, path)
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            path.rename(dest)
        elif any(digest(dest / f.name) != digest(f) for f in path.iterdir()):
            raise ValueError("Different archived model")
    bank.verify_file(k, dest)
    if not (dest / "fixture.json").exists():
        with patch.object(region_audit, "reference_grid", reference_grid):
            region_audit.verify(
                reference, {**report, "matrix_count": sum(bank.counts.values())}, dest
            )
    if read(dest / "fixture.json")["payload_sha256"] != report["payload_sha256"]:
        raise ValueError("Fixture mismatch")
    return report


def read_data(split, keys, *, root=ROOT, holdout_images=1500, source=None):
    rows = {}
    for k in keys:
        folder = (source(k) if source else root) / "packed" / k
        r = read(root / split / (k + ".json"))
        if (
            r["key"] != k
            or r["payload_sha256"] != digest(folder / "weights.bin")
            or r["model_bytes"]
            != sum(
                f.stat().st_size for f in folder.iterdir() if f.name != "fixture.json"
            )
            or not np.isfinite(r["metrics"]["AP"])
            or r["data"]["images"] != {"dev": 567, "holdout": holdout_images}[split]
            or sum(x[0] for x in r["scans"]) != r["saturations"]
            or sum(x[1] for x in r["scans"]) != r["data"]["crops"] * 847872
        ):
            raise ValueError(("Incomplete two-bit scores", split, k))
        rows[k] = r
    if len({r["data"]["crop_ids"] for r in rows.values()}) != 1:
        raise ValueError("Unequal crops")
    return rows


def nominations():
    calibration()
    all_keys = list({**labels(), **singles()}.values())
    data = read_data("dev", all_keys)
    if read(ROOT / "tuned.json") != {name: trained(p) for p, name in tuning().items()}:
        raise ValueError("Changed training decisions")
    if any(data[k]["saturations"] for k in labels().values()):
        raise ValueError("Review saturated versions before further scoring")
    return {
        "fit": digest(ROOT / "fit.json"),
        "models": labels(),
        "samples": next(iter(data.values()))["data"],
        "verification": {
            k: digest(ROOT / "packed" / k / "fixture.json") for k in all_keys
        },
        "development": {k: digest(ROOT / "dev" / (k + ".json")) for k in all_keys},
        "parameters": {
            m: digest(ROOT / "bank" / m / "ints.npz")
            for m in sorted({m for k in all_keys for m in k.split("_")} - {"t3", "w8"})
        },
    }


def freeze():
    if read(ROOT / "finalists.json") != nominations():
        raise ValueError("Nomination changed")
    keys = list(labels().values())
    dev = read_data("dev", keys)
    hold = read_data("holdout", keys)
    images = read(ROOT / "images.json")
    if (images["images"], images["excluded_fit"], images["overlap"]) != (
        1500,
        28281,
        0,
    ) or any(
        r["payload_sha256"] != dev[k]["payload_sha256"]
        or r["data"]["crop_ids"] != images["crop_ids"]
        for k, r in hold.items()
    ):
        raise ValueError("Wrong population")
    return {
        "formal_keys": keys,
        "models": labels(),
        "records": dev,
        "finalists": digest(ROOT / "finalists.json"),
        "images": digest(ROOT / "images.json"),
        "holdout": {k: digest(ROOT / "holdout" / (k + ".json")) for k in keys},
    }


def verify():
    lock = read(ROOT / "locked.json")
    if freeze() != lock:
        raise ValueError("Changed two-bit membership")
    return lock


def result(k, *, root=ROOT):
    path = root / "formal" / k / "coco"
    doc = read(path / "scores.json")
    r = doc["results"]
    if (
        doc["model"] != TAG
        or doc["split"] != "val"
        or doc["case"] != root.name + "/packed/" + k
        or doc["payload_sha256"] != digest(root / "packed" / k / "weights.bin")
        or not (path / "integer.matches.npz").is_file()
        or (r["images"], r["crops"]) != (5000, 104125)
        or sum(t[1] for t in r["scan_saturations_updates"]) != r["crops"] * 847872
    ):
        raise ValueError("COCO result mismatch")
    return r


@torch.inference_mode()
def formal(batch):
    keys = verify()["formal_keys"]
    prepare()
    out = ROOT / "formal"
    out.mkdir(exist_ok=True)
    missing = [k for k in keys if not (out / k / "coco").exists()]
    for j in range(0, len(missing), batch):
        with TemporaryDirectory(dir=out) as tmp:
            poses(missing[j : j + batch], out, Path(tmp), ROOT)
    for k in keys:
        print(k, result(k)["scores"]["AP"])


@torch.inference_mode()
def score(stage):
    if (ROOT / "locked.json").exists():
        raise ValueError("Study is closed")
    calibration()
    prepare()
    torch.manual_seed(1220)
    bank = TwoBank()
    reference = TwoReference(bank)
    split = "dev"
    if stage == "holdout":
        if read(ROOT / "finalists.json") != nominations():
            raise ValueError("Changed nominees")
        samples = Holdout("two-bit-v1")
        split = "holdout"
        queue = labels()
    else:
        if (ROOT / "finalists.json").exists():
            raise ValueError("Development is closed")
        samples = Pose()
        queue = {**(initial() if stage == "ptq" else labels()), **singles()}
    for label, k in queue.items():
        if (ROOT / split / (k + ".json")).exists():
            continue
        report = audited(bank, reference, k)
        name, net = network(ROOT / "packed" / k)
        if name != TAG or net.unused:
            raise ValueError("Graph mismatch")
        with TemporaryDirectory(dir=ROOT) as work:
            obs = samples.score(net, Path(work))
        receipt(ROOT / split / (k + ".json"), {**report, "data": samples.data, **obs})
        print(
            split,
            label,
            k,
            report["model_bytes"],
            round(obs["metrics"]["AP"], 4),
            obs["saturations"],
            flush=True,
        )
        del net
    read_data(split, queue.values())
    if stage == "dev":
        receipt(ROOT / "finalists.json", nominations())
    elif stage == "holdout":
        receipt(ROOT / "locked.json", freeze())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("ptq", "dev", "holdout", "verify", "formal"))
    p.add_argument("--batch", choices=range(1, 6), type=int, default=4)
    args = p.parse_args()
    with decoding():
        if args.stage == "formal":
            formal(args.batch)
        elif args.stage == "verify":
            print(verify()["models"])
        else:
            score(args.stage)
