"""Paired augmented/ordinary fit crops and a disjoint confirmation partition for M04."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from archive import setup_env
from region_dev import Pose, checksum
from region_layout import ROOT, home, read, write

from .data import study

TAG = "m04"


def prepare():
    setup_env(TAG)
    import pose  # noqa: F401  -- install the upstream operator import paths
    from f2_deploy.runtime import _source_api

    _source_api()
    from whole_result.vendor import _setup_vendor

    _setup_vendor(cpu=False)
    from research.float_common import setup

    setup()


def receipt(path, info):
    if path.is_file():
        if info != read(path):
            raise ValueError(("Data changed", path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        p = Path(tmp) / "entry.json"
        write(p, info)
        path.hardlink_to(p)


def raw_rgb(batch):
    x = torch.stack(batch["inputs"])
    if x.dtype != torch.uint8 or tuple(x.shape[1:]) != (3, 256, 192):
        raise ValueError((x.shape, x.dtype))
    return x.flip(1).contiguous()


def fit_crops(n, seed, plain=False):
    """Sample by original row ID and transform seed, always from fit images."""
    from research.data import partition_id, train_loader

    if n % 32:
        raise ValueError("Fit counts must be complete batches")
    loader = train_loader("fit", seed=seed, workers=2, batch_size=32)
    if plain:
        pipeline = loader.dataset.pipeline
        remove = {"RandomFlip", "RandomHalfBody", "RandomBBoxTransform"}
        if {
            type(t).__name__
            for t in pipeline.transforms
            if type(t).__name__.startswith("Random")
        } != remove:
            raise ValueError("Unrecognized pipeline")
        pipeline.transforms = [
            t for t in pipeline.transforms if type(t).__name__ not in remove
        ]
    ids, images, batches = [], [], []
    h = hashlib.sha256()
    for batch in loader:
        x = raw_rgb(batch)
        h.update(x.numpy().tobytes())
        samples = batch["data_samples"]
        ids.extend(int(s.id) for s in samples)
        images.extend(int(s.img_id) for s in samples)
        batches.append(x)
        if len(ids) >= n:
            break
    if (
        len(ids) != n
        or len(set(ids)) != n
        or any(partition_id(i) >= 980 for i in images)
    ):
        raise ValueError("Outside fit partition or repeated annotation")
    label = "plain" if plain else "aug"
    path = study(TAG) / f"fit_{seed}_{n}_{label}.json"
    image_set = set(images)
    old = read(ROOT.parent / "system/mamba_part/results/development-ids.json")
    if image_set.intersection(old["image_ids"]):
        raise ValueError("Development overlap")
    hash_ids = hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()
    if (seed, n) == (1219, 128) and hash_ids != read(home(TAG) / "bank/bank.json")[
        "calibration"
    ]["ids_digest"]:
        raise ValueError("Previous calibration rows changed")
    record = {
        "seed": seed,
        "mode": label,
        "crops": n,
        "images": len(image_set),
        "ids": ids,
        "image_ids": images,
        "ids_sha256": hash_ids,
        "input_sha256": h.hexdigest(),
    }
    receipt(path, record)
    return batches, record


class Confirmation(Pose):
    """Never used to fit any parameters. Same COCO metric and unaugmented GT boxes."""

    def __init__(self):
        prepare()
        from pose import DATA
        from research.data import partition_id, train_loader
        from xtcocotools.coco import COCO

        loader = train_loader("calibration", seed=1220, workers=2, batch_size=64)
        self.metainfo = loader.dataset.metainfo
        self.batches = []
        ids, images = [], []
        hasher = hashlib.sha256()
        for batch in loader:
            samples = [s.cpu().to_dict() for s in batch["data_samples"]]
            ids.extend(int(s["id"]) for s in samples)
            images.extend(int(s["img_id"]) for s in samples)
            pixels = raw_rgb(batch)
            hasher.update(pixels.numpy().tobytes())
            self.batches.append((pixels.cuda(), samples))
        subset = set(images)
        if (
            len(set(ids)) != len(ids)
            or not subset
            or any(not 990 <= partition_id(i) < 1000 for i in subset)
        ):
            raise ValueError("Invalid confirmation partition")
        with (DATA / "annotations/person_keypoints_train2017.json").open() as file:
            raw = json.load(file)
        self.gt = COCO()
        self.gt.dataset = {
            "images": [r for r in raw["images"] if r["id"] in subset],
            "annotations": [r for r in raw["annotations"] if r["image_id"] in subset],
            "categories": raw["categories"],
        }
        self.gt.createIndex()
        if len(self.gt.imgs) != len(subset) or set(ids) - set(self.gt.anns):
            raise ValueError("Changed image membership")
        self.data = {
            "images": len(subset),
            "crops": len(ids),
            "crop_ids": checksum(ids),
            "input_sha256": hasher.hexdigest(),
            "split": "whole-v1:990-999",
        }
        receipt(
            study(TAG) / "confirmation.json",
            {**self.data, "ids": ids, "image_ids": images},
        )


def check_splits():
    from pose import DATA
    from research.data import partition_id

    groups = {}
    audits = {}
    for file in sorted(study(TAG).glob("fit_*.json")):
        record = read(file)
        pool = set(record["image_ids"])
        if not all(partition_id(i) < 980 for i in pool):
            raise ValueError("Fit membership")
        groups.setdefault("fit", set()).update(pool)
        audits[file.stem] = [len(pool), len(record["ids"]), record["input_sha256"]]
    path = ROOT.parent / "system/mamba_part/results/development-ids.json"
    groups["development"] = set(read(path)["image_ids"])
    path = study(TAG) / "confirmation.json"
    if path.exists():
        groups["confirmation"] = set(read(path)["image_ids"])
    path = DATA / "annotations/person_keypoints_val2017.json"
    groups["formal"] = {r["id"] for r in read(path)["images"]}
    for i, (k, s) in enumerate(groups.items()):
        for j, t in list(groups.items())[:i]:
            if s.intersection(t):
                raise ValueError((k, j))
    return {
        "image_counts": {k: len(v) for k, v in groups.items()},
        "fit_sources": audits,
        "overlap": 0,
    }


def main(mode):
    prepare()
    if mode == "fit":
        for n, seed, plain in (
            (128, 1219, False),
            (384, 1220, False),
            (384, 1220, True),
        ):
            _, r = fit_crops(n, seed, plain)
            print(n, seed, plain, r["images"], r["input_sha256"], flush=True)
        root = study(TAG)
        a, b = [read(root / f"fit_1220_384_{m}.json") for m in ("aug", "plain")]
        if a["ids"] != b["ids"] or a["input_sha256"] == b["input_sha256"]:
            raise ValueError("Input pairs")
    else:
        report = check_splits()
        receipt(study(TAG) / "overlap.json", report)
        print(report["image_counts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["fit", "check"])
    main(p.parse_args().mode)
