"""Paired S16 source bootstrap and COCO person bootstrap with matching image draws."""

import argparse
import contextlib
import gzip
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from archive import setup_env
from paired_s16 import Matches
from region_layout import ROOT, read, write
from region_pairs import evaluate

from .data import study
from .selection import s16_pairs, verify_ledgers

DRAWS = 1000
SEED = 1220


class People(Matches):
    def __init__(self, gt, doc):
        ids = sorted(doc["images"])
        if len(ids) != 5000 or ids != sorted(gt.imgs):
            raise ValueError("COCO membership")
        self.capture(gt, doc["detections"], ids, 1)
        if not np.array_equal(self.ev.params.imgIds, ids):
            raise ValueError("COCO ordering")


def bootstrap_person(key):
    from faster_coco_eval import COCO

    root = study("s16")
    directory = root / "formal" / key / "person"
    truth = read(directory / "scores.json")
    model = truth["payload_sha256"]
    result = root / "person_draws" / (model + ".json")
    if result.is_file():
        doc = read(result)
        if doc["seed"] != SEED or len(doc["draws"]) != DRAWS:
            raise ValueError("Stale resamples")
        return doc
    ann = ROOT.parent / "yolo/coco2017/annotations/instances_val2017.json"
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(ann))
    with gzip.open(directory / "predictions.json.gz", "rt") as file:
        pairs = People(gt, json.load(file))
    v = pairs(range(5000))
    expected = truth["results"]["integer"]["person_ap"]["AP50_95"] * 100
    if abs(v - expected) > 1e-7:
        raise ValueError(("AP mismatch", key, v, expected))
    rng = np.random.default_rng(SEED)
    draws = []
    for i in range(DRAWS):
        draws.append(pairs(rng.integers(0, 5000, size=5000).tolist()))
        if (i + 1) % 250 == 0 or i == 4:
            print(key, i + 1, "person bootstrap", flush=True)
    doc = {"point": v, "draws": draws, "seed": SEED}
    with TemporaryDirectory(dir=result.parent) as tmp:
        file = Path(tmp) / "result.json"
        write(file, doc)
        file.rename(result)
    return doc


def people(lock, workers):
    cases = lock["formal_keys"]
    root = study("s16")
    (root / "person_draws").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = dict(zip(cases, pool.map(bootstrap_person, cases), strict=True))
    out = {"units": 5000, "unit": "image", "seed": SEED, "draws": DRAWS}
    for tier, (chosen, compare) in s16_pairs(lock).items():
        new = rows[chosen]
        for method, key in compare.items():
            ref = rows[key]
            delta = np.asarray(new["draws"]) - ref["draws"]
            out[tier + "_minus_" + method] = {
                "person_AP": {
                    "difference": new["point"] - ref["point"],
                    "paired_percentile_95": np.percentile(delta, [2.5, 97.5]).tolist(),
                }
            }
    return out


def main(mode, workers):
    root = study("s16")
    lock = verify_ledgers("s16")
    if mode == "person":
        write(root / "paired_person.json", people(lock, workers))
    else:
        setup_env("s16")
        rng = np.random.default_rng(SEED)
        doc = {"draws": DRAWS, "seed": SEED}
        for dataset, split in (("bbat", "formal-val"), ("mlb", "test")):
            doc[dataset] = evaluate(split, rng, DRAWS, root, s16_pairs(lock))
            print("resampled", dataset, flush=True)
        write(root / "paired.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pose", "person"))
    p.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    a = p.parse_args()
    main(a.mode, a.workers)
