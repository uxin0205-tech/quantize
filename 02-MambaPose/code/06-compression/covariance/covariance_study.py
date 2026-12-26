"""Score the frozen four-region covariance compression variants on identical images."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from region_dev import Pose
from region_layout import read

from . import act_holdout, covariance_fit, paired_stage, six_study
from .audit import Reference
from .covariance import CONTROLS, MAIN, ROOT, TAG
from .data import digest
from .m04_data import prepare, receipt
from .storage import Bank

SPLIT = "covariance-v1"
COUNT = 2200


def labels():
    return {k: "_".join([k] * 3 + ["w8"]) for k in read(ROOT / "fit.json")}


def source(k):
    return MAIN if k in (CONTROLS["w8"], CONTROLS["t3"]) else ROOT


def records(split):
    return paired_stage.records(
        split, {**labels(), **CONTROLS}, root=ROOT, source=source, count=COUNT
    )


def nominate():
    covariance_fit.verify()
    dev = records("dev")
    n3 = CONTROLS["n3"]
    original = read(MAIN / "dev" / (n3 + ".json"))
    if any(
        original[f] != dev[n3][f]
        for f in ("payload_sha256", "scores", "data", "model_bytes", "scans")
    ):
        raise ValueError("Control reconstruction failed")
    if (
        any(r["saturations"] for r in dev.values())
        or len({r["payload_sha256"] for r in dev.values()}) != len(dev)
        or any(
            abs(dev[k]["matrix_mean_bits"] - dev[CONTROLS["t3"]]["matrix_mean_bits"])
            > 1e-12
            for k in labels().values()
        )
    ):
        raise ValueError("Models changed or duplicate")
    return {
        "projection": digest(ROOT / "fit.json"),
        "experiment": digest(Path(__file__)),
        "models": labels(),
        "controls": CONTROLS,
        "development": {k: digest(source(k) / "dev" / (k + ".json")) for k in dev},
        "fixtures": {k: digest(source(k) / "packed" / k / "fixture.json") for k in dev},
    }


def freeze():
    if nominate() != read(ROOT / "finalists.json"):
        raise ValueError("Changed nominations")
    imgs = read(ROOT / "images.json")
    if (imgs["images"], imgs["excluded_fit"], imgs["split"], imgs["overlap"]) != (
        COUNT,
        44681,
        SPLIT,
        0,
    ):
        raise ValueError("Unexpected evaluation cohort")
    held, dev = records("holdout"), records("dev")
    for k, row in held.items():
        if (
            row["payload_sha256"] != dev[k]["payload_sha256"]
            or row["saturations"]
            or row["data"]["crop_ids"] != imgs["crop_ids"]
            or row["data"]["input_sha256"] != imgs["input_sha256"]
            or row["matches"] != digest(ROOT / "matches" / (k + ".npz"))
        ):
            raise ValueError(("Invalid held-out comparison", k))
    return {
        "models": labels(),
        "nomination": digest(ROOT / "finalists.json"),
        "images": digest(ROOT / "images.json"),
        "holdout": {k: digest(ROOT / "holdout" / (k + ".json")) for k in held},
    }


def verify():
    lock = read(ROOT / "locked.json")
    if freeze() != lock:
        raise ValueError("Changed study")
    return lock


class Retained:
    def __init__(self, cohort, key):
        self.original = cohort
        self.data = cohort.data
        self.path = ROOT / "matches" / (key + ".npz")

    def score(self, net, tmp):
        obs = self.original.score(net, tmp)
        file = tmp / "pose.matches.npz"
        self.path.parent.mkdir(exist_ok=True)
        if self.path.exists():
            with (
                np.load(file, allow_pickle=False) as a,
                np.load(self.path, allow_pickle=False) as b,
            ):
                if set(a.files) != set(b.files) or any(
                    not np.array_equal(a[k], b[k]) for k in a.files
                ):
                    raise ValueError("Different matching on resume")
        else:
            self.path.hardlink_to(file)
        return {**obs, "matches": digest(self.path)}


@torch.inference_mode()
def evaluate(stage):
    if (ROOT / "locked.json").exists():
        raise FileExistsError("Completed study")
    prepare()
    covariance_fit.verify()
    bank = covariance_fit.projected_bank()
    args = {"root": ROOT, "source": source, "count": COUNT}
    if stage == "dev":
        cohort = Pose()
        # The original N3 dev score is kept, but its temporary archive was pruned.
        main = Bank(TAG)
        paired_stage.assess(
            main, Reference(main), cohort, {"n3": CONTROLS["n3"]}, stage, **args
        )
        paired_stage.assess(bank, Reference(bank), cohort, labels(), stage, **args)
        receipt(ROOT / "finalists.json", nominate())
        return
    six_study.verify()
    if nominate() != read(ROOT / "finalists.json"):
        raise ValueError("Changed inputs")
    extended = (
        *act_holdout.COHORTS,
        (six_study.SPLIT, "six", six_study.COUNT),
        (SPLIT, "covariance", COUNT),
    )
    with patch.object(act_holdout, "COHORTS", extended):
        cohort = act_holdout.Holdout(SPLIT)
    for name, k in {**labels(), **CONTROLS}.items():
        paired_stage.assess(
            bank, Reference(bank), Retained(cohort, k), {name: k}, stage, **args
        )
    receipt(ROOT / "locked.json", freeze())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "holdout", "verify"))
    a = p.parse_args()
    if a.stage == "verify":
        print(verify()["models"])
    else:
        evaluate(a.stage)
