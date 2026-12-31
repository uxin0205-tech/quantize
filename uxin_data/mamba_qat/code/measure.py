"""Validate COCO receipts, replay all thresholds, and pair by original image."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from multiprocessing import get_context
from time import sleep
from unittest.mock import patch

import design as d
import numpy as np
from design import WORK, read, sha, write
from final06 import system_eval as se
from report import score, val_ids
from study27 import resampling


@cache
def source():
    return d.bank()


def measure(profile, name):
    root = WORK / profile
    _, geo, signature = d.inputs(profile)
    assert signature == read(root / "inputs.json")
    rec = score(name, geo, signature, source(), work=root, model_key=d.key)
    assert rec["model"] == d.model_record(name)
    if (profile, name) == ("c6ptq", "ptq"):
        prior = d.proof()["results"]["n7"]
        assert all(rec[k] == prior[k] for k in d.study.METRICS)
    where = root / "scores" / name
    metric = se.scoring()[1].weighted_ap
    pack, row, stamp = resampling.verified(
        where, rec["outputs_sha256"], se.LABELS, metric
    )
    np.testing.assert_array_equal(pack["image_ids"], val_ids())
    with patch.object(resampling, "ROOT", root):
        samples = resampling.sampled(name, pack, stamp, metric)
    assert len(samples) == 10001
    draws = root / "auxiliary" / f"{name}-{stamp}-1213-10000.npy"
    record = {
        "profile": profile,
        "name": name,
        "images": row["images"],
        "boxes": row["boxes"],
        "inputs_sha256": sha(root / "inputs.json"),
        "result": row,
        "audit": rec,
        "samples": draws.name,
        "samples_sha256": sha(draws),
    }
    write(root / "results" / (name + ".json"), record)
    return (profile, name, round(row["AP"], 5))


def main(group, follow):
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    tasks = [
        (prof, n)
        for prof in d.DETECTORS
        for n in d.cases(group)
        if not (WORK / prof / "results" / (n + ".json")).exists()
    ]
    jobs = set()
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for prof, n in tasks:
            path = WORK / prof / "raw" / (n + ".json")
            while not path.exists():
                if not follow:
                    raise FileNotFoundError(path)
                status = WORK / f"eval-{group}" / "status.json"
                if status.is_file() and read(status)["state"] == "failed":
                    raise RuntimeError("Prediction job stopped")
                for f in list(jobs):
                    if f.done():
                        print("Scored", f.result(), flush=True)
                        jobs.remove(f)
                sleep(3)
            jobs.add(pool.submit(measure, prof, n))
        for f in as_completed(jobs):
            print("Scored", f.result(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--follow" in sys.argv[2:])
