"""Prospective test of the frozen 6 MB four-region nominations."""

import argparse
from unittest.mock import patch

import torch

from region_dev import Pose
from region_layout import read

from . import act_holdout, paired_stage
from .audit import Reference
from .data import digest
from .m04_data import TAG, prepare, receipt
from .six_select import CONTROLS, LIMIT, PARENT, ROOT, known, labels, source
from .storage import Bank

SPLIT = "six-v1"
COUNT = 2100


def records(split):
    return paired_stage.records(
        split, {**labels(), **CONTROLS}, root=ROOT, source=source, count=COUNT
    )


def nominate():
    dev = records("dev")
    prior = {read(f)["payload_sha256"] for f in (PARENT / "dev").glob("*.json")}
    nominations = known()["winners"]
    new = set()
    for item in nominations.values():
        row = dev[item["key"]]
        if (
            row["model_bytes"] != item["bytes"]
            or row["model_bytes"] > LIMIT
            or row["payload_sha256"] in prior
            or row["saturations"]
        ):
            raise ValueError("Six MB proposal differs from the intended new policy")
        new.add(row["payload_sha256"])
    if len(new) != len(labels()):
        raise ValueError("Duplicate weight policy")
    return {
        "proposals": digest(ROOT / "proposals.json"),
        "models": labels(),
        "controls": CONTROLS,
        "development": {k: digest(source(k) / "dev" / (k + ".json")) for k in dev},
        "fixtures": {k: digest(source(k) / "packed" / k / "fixture.json") for k in dev},
    }


def freeze():
    if nominate() != read(ROOT / "finalists.json"):
        raise ValueError("Changed development inputs")
    imgs = read(ROOT / "images.json")
    held = records("holdout")
    dev = records("dev")
    if (imgs["images"], imgs["excluded_fit"], imgs["split"], imgs["overlap"]) != (
        COUNT,
        42581,
        SPLIT,
        0,
    ):
        raise ValueError("Unexpected image pool")
    if any(
        r["payload_sha256"] != dev[k]["payload_sha256"]
        or r["saturations"]
        or r["data"]["crop_ids"] != imgs["crop_ids"]
        for k, r in held.items()
    ):
        raise ValueError("Invalid held-out comparison")
    return {
        "models": labels(),
        "records": dev,
        "formal_keys": list(labels().values()),
        "nomination": digest(ROOT / "finalists.json"),
        "images": digest(ROOT / "images.json"),
        "holdout": {k: digest(ROOT / "holdout" / (k + ".json")) for k in held},
    }


def verify():
    lock = read(ROOT / "locked.json")
    if freeze() != lock:
        raise ValueError("Changed study")
    return lock


@torch.inference_mode()
def score(stage):
    if (ROOT / "locked.json").exists():
        raise FileExistsError("Completed allocation study")
    prepare()
    bank = Bank(TAG)
    proposed = labels()
    if stage == "holdout":
        if nominate() != read(ROOT / "finalists.json"):
            raise ValueError("Changed allocation")
        proposed.update(CONTROLS)
        extended = (*act_holdout.COHORTS, (SPLIT, "six", COUNT))
        with patch.object(act_holdout, "COHORTS", extended):
            cohort = act_holdout.Holdout(SPLIT)
    else:
        cohort = Pose()
    paired_stage.assess(
        bank,
        Reference(bank),
        cohort,
        proposed,
        stage,
        root=ROOT,
        source=source,
        count=COUNT,
    )
    if stage == "dev":
        receipt(ROOT / "finalists.json", nominate())
    else:
        receipt(ROOT / "locked.json", freeze())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "holdout", "verify", "formal"))
    p.add_argument("--batch", type=int, choices=range(1, 7), default=5)
    a = p.parse_args()
    if a.stage == "formal":
        paired_stage.formal(verify()["formal_keys"], a.batch, ROOT)
    elif a.stage == "verify":
        print(verify()["models"])
    else:
        score(a.stage)
