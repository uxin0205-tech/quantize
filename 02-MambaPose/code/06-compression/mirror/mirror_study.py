"""Separate development, new-image check, and COCO evaluation for mirrored weights."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import region_audit
from bitstorage import TABLE_TAG
from infer import network
from region_audit import reference_grid
from region_dev import Pose
from region_formal import poses
from region_layout import read

from .act_holdout import Holdout
from .audit import Reference
from .data import digest, study
from .m04_data import TAG, prepare, receipt
from .mirror_codec import EXPLICIT, IMPLICIT, decode_groups
from .mirror_data import (
    ROOT,
    MirrorBank,
    decoding,
    identity,
    key,
    primary,
    singles,
    tuned,
)

REUSED = (key("t", 3), key("t", 4), tuned("t"))


class ReferenceWeights(Reference):
    def expected_codec(self, method, zone, fields):
        expected = super().expected_codec(method, zone, fields)
        parent = self.bank.info(method).get("recipe", {}).get("parent")
        if method in ("x3", "x4", "y3", "y4"):
            parent = method
        if parent in ("x3", "x4", "y3", "y4"):
            return (EXPLICIT if parent[0] == "x" else IMPLICIT) + expected - TABLE_TAG
        return expected


def reference_mirror(fields, count):
    tag = int(fields["codec"].item())
    if tag < EXPLICIT:
        return reference_grid(fields, count)
    # Independent bit-pair unpacker yields table indices, not numerical values.
    original = dict(fields)
    b = tag % 16
    table = fields["alphabet"]
    fields["alphabet"] = np.arange(1 << b, dtype=np.int8)
    fields["codec"] = np.array([TABLE_TAG + b], dtype=np.int8)
    ids = reference_grid(fields, count)
    if tag == EXPLICIT + b:
        data = fields.pop("directions").view(np.uint8)
        j = np.arange(len(ids))
        flags = (data[j // 8] >> (j % 8)) & 1
    elif tag == IMPLICIT + b:
        flags = ids.astype(np.int64).sum(1) % 2
    else:
        raise ValueError("Unknown mirrored table")
    out = (table[ids] * np.where(flags[:, None], -1, 1)).astype(np.int8)
    if not np.array_equal(out, decode_groups(original, count)["grid"]):
        raise ValueError("Full grid replay failed")
    return out


def audited(bank, reference, k):
    dest = ROOT / "packed" / k
    with TemporaryDirectory(dir=ROOT) as work:
        temp = Path(work) / "member"
        report = bank.export(k, temp)
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            temp.rename(dest)
        elif any(digest(dest / f.name) != digest(f) for f in temp.iterdir()):
            raise ValueError("Deployed model changed")
    bank.verify_file(k, dest)
    if not (dest / "fixture.json").exists():
        with patch.object(region_audit, "reference_grid", reference_mirror):
            region_audit.verify(
                reference, {**report, "matrix_count": sum(bank.counts.values())}, dest
            )
    if read(dest / "fixture.json")["payload_sha256"] != report["payload_sha256"]:
        raise ValueError("Inconsistent archived test")
    return report


def read_data(split, keys):
    values = {}
    for k in keys:
        folder = ROOT / "packed" / k
        info = read(ROOT / split / (k + ".json"))
        if (
            info["key"] != k
            or info["payload_sha256"] != digest(folder / "weights.bin")
            or info["data"]["images"] != (567 if split == "dev" else 1200)
            or sum(r[1] for r in info["scans"]) != 847872 * info["data"]["crops"]
            or sum(r[0] for r in info["scans"]) != info["saturations"]
            or info["model_bytes"]
            != sum(
                f.stat().st_size for f in folder.iterdir() if f.name != "fixture.json"
            )
            or not np.isfinite(info["metrics"]["AP"])
        ):
            raise ValueError(("Invalid mirror score", k))
        values[k] = info
    if len({v["data"]["crop_ids"] for v in values.values()}) != 1:
        raise ValueError("Image order changed within split")
    return values


def decision():
    all_dev = primary() + list(singles())
    measured = read_data("dev", all_dev)
    for k in REUSED:
        old = read(study(TAG) / "dev" / (k + ".json"))
        if any(
            old[n] != measured[k][n]
            for n in ("data", "model_bytes", "metrics", "payload_sha256", "scans")
        ):
            raise ValueError(("Original result differs", k))
    return {
        "identity": identity(),
        "cases": primary(),
        "development": {k: digest(ROOT / "dev" / (k + ".json")) for k in all_dev},
        "verification": {
            k: digest(ROOT / "packed" / k / "fixture.json") for k in all_dev
        },
    }


def frozen():
    doc = read(ROOT / "finalists.json")
    if doc != decision():
        raise ValueError("Changed membership")
    hold = read_data("holdout", primary())
    images = read(ROOT / "images.json")
    if (images["images"], images["excluded_fit"], images["overlap"]) != (
        1200,
        27081,
        0,
    ):
        raise ValueError("Invalid mirror image set")
    records = read_data("dev", primary())
    if any(
        hold[k]["payload_sha256"] != records[k]["payload_sha256"]
        or hold[k]["data"]["crop_ids"] != images["crop_ids"]
        for k in primary()
    ):
        raise ValueError("Wrong confirmation population")
    return {
        "formal_keys": primary(),
        "records": records,
        "finalists": digest(ROOT / "finalists.json"),
        "holdout": {k: digest(ROOT / "holdout" / (k + ".json")) for k in primary()},
        "images": digest(ROOT / "images.json"),
    }


def verify():
    doc = read(ROOT / "locked.json")
    if frozen() != doc:
        raise ValueError("Stale mirror lock")
    return doc


@torch.inference_mode()
def score(stage):
    if (ROOT / "locked.json").exists():
        raise ValueError("Study locked")
    prepare()
    torch.manual_seed(1220)
    bank = MirrorBank()
    reference = ReferenceWeights(bank)
    if stage == "holdout":
        if read(ROOT / "finalists.json") != decision():
            raise ValueError("Changed mirror controls")
        samples = Holdout("mirror-v1")
        queue = primary()
    else:
        if (ROOT / "finalists.json").exists():
            raise ValueError("Development is sealed")
        samples = Pose()
        queue = primary()[:8] + list(singles())
        if stage == "dev":
            queue.extend(primary()[8:])
    split = "holdout" if stage == "holdout" else "dev"
    for k in queue:
        if (ROOT / split / (k + ".json")).exists():
            continue
        doc = audited(bank, reference, k)
        tag, net = network(ROOT / "packed" / k)
        if tag != TAG or net.unused:
            raise ValueError("Unexpected network")
        with TemporaryDirectory(dir=ROOT) as directory:
            obs = samples.score(net, Path(directory))
        receipt(ROOT / split / (k + ".json"), {**doc, "data": samples.data, **obs})
        print(
            split,
            k,
            doc["model_bytes"],
            round(obs["metrics"]["AP"], 4),
            obs["saturations"],
            flush=True,
        )
        del net
    read_data(split, queue)
    if stage == "dev":
        receipt(ROOT / "finalists.json", decision())
    elif stage == "holdout":
        receipt(ROOT / "locked.json", frozen())


def origin(k):
    return study(TAG) if k in REUSED else ROOT


def result(k):
    folder = origin(k) / "formal" / k / "coco"
    doc = read(folder / "scores.json")
    r = doc["results"]
    if (
        doc["model"] != TAG
        or doc["split"] != "val"
        or doc["payload_sha256"] != digest(ROOT / "packed" / k / "weights.bin")
        or doc["case"] != origin(k).name + "/packed/" + k
        or not (folder / "integer.matches.npz").is_file()
        or (r["images"], r["crops"]) != (5000, 104125)
        or sum(v[1] for v in r["scan_saturations_updates"]) != 104125 * 847872
    ):
        raise ValueError(("Missing COCO data", k))
    return r


@torch.inference_mode()
def formal(batch):
    cases = verify()["formal_keys"]
    prepare()
    out = ROOT / "formal"
    out.mkdir(exist_ok=True)
    todo = [k for k in cases if k not in REUSED and not (out / k / "coco").exists()]
    for i in range(0, len(todo), batch):
        with TemporaryDirectory(dir=out) as temp:
            poses(todo[i : i + batch], out, Path(temp), ROOT)
    for k in cases:
        if k not in REUSED or (origin(k) / "formal" / k / "coco/scores.json").is_file():
            print("COCO", k, result(k)["scores"]["AP"], flush=True)
        else:
            print("Awaiting original COCO run", k)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("ptq", "dev", "holdout", "formal", "verify"))
    p.add_argument("--batch", type=int, choices=range(1, 6), default=3)
    args = p.parse_args()
    with decoding():
        if args.stage == "formal":
            formal(args.batch)
        elif args.stage == "verify":
            print(verify()["formal_keys"])
        else:
            score(args.stage)
