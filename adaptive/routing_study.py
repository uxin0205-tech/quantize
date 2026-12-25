"""Evaluate projected integer pair identifiers and matched-scale training controls."""

import argparse

import torch

from region_dev import Pose
from region_layout import read

from . import paired_stage
from .act_holdout import Holdout
from .data import digest
from .m04_data import prepare, receipt
from .routing_baseline import check
from .routing_data import BATCHES, CONTROLS, ROOT, RoutingBank, labels, source
from .routing_snap import validate as check_compression
from .routing_tune import validate as check_projection
from .twin_data import decoding
from .twin_study import TwinReference

FILES = ("parents", "baseline", "snap", "small", "large", "probe")


def records(split):
    return paired_stage.records(
        split, {**labels(), **CONTROLS}, root=ROOT, source=source, count=1800
    )


def certify(bank):
    check(bank)
    check_compression(bank)
    for size in BATCHES:
        check_projection(bank, size)


def nominees():
    bank = RoutingBank()
    certify(bank)
    rows = records("dev")
    if any(r["saturations"] for r in rows.values()):
        raise ValueError("Development saturation")
    if any(
        (rows[k]["model_bytes"] > 4000000) != (label == "half_large")
        for label, k in labels().items()
    ):
        raise ValueError("Different byte budget")
    return {
        "models": labels(),
        "controls": CONTROLS,
        "files": {f: digest(ROOT / (f + ".json")) for f in FILES},
        "development": {k: digest(source(k) / "dev" / (k + ".json")) for k in rows},
        "fixtures": {
            k: digest(source(k) / "packed" / k / "fixture.json") for k in rows
        },
        "diagnostics": {
            p.parent.name: digest(p)
            for p in sorted((ROOT / "bank").glob("*/diagnostics.json"))
        },
    }


def freeze():
    if nominees() != read(ROOT / "finalists.json"):
        raise ValueError("Changed routing study")
    observed = read(ROOT / "images.json")
    dev = records("dev")
    hold = records("holdout")
    if (
        observed["images"],
        observed["excluded_fit"],
        observed["overlap"],
        observed["split"],
    ) != (1800, 36881, 0, "routing-v1") or any(
        r["payload_sha256"] != dev[k]["payload_sha256"]
        or r["data"]["crop_ids"] != observed["crop_ids"]
        for k, r in hold.items()
    ):
        raise ValueError("Different held-out data or model")
    return {
        "models": labels(),
        "records": dev,
        "formal_keys": list(labels().values()),
        "nomination": digest(ROOT / "finalists.json"),
        "images": digest(ROOT / "images.json"),
        "holdout": {k: digest(ROOT / "holdout" / (k + ".json")) for k in hold},
    }


def verify():
    current = read(ROOT / "locked.json")
    if current != freeze():
        raise ValueError("Changed frozen study")
    return current


@torch.inference_mode()
def score(stage):
    if (ROOT / "locked.json").exists():
        raise ValueError("Routing study locked")
    prepare()
    bank = RoutingBank()
    ref = TwinReference(bank)
    if stage == "holdout":
        if nominees() != read(ROOT / "finalists.json"):
            raise ValueError("Changed development")
        cohort = Holdout("routing-v1")
        todo = {**labels(), **CONTROLS}
        folder = stage
    else:
        if (ROOT / "finalists.json").exists():
            raise ValueError("No changes after nomination")
        folder = "dev"
        cohort = Pose()
        if stage == "dev":
            certify(bank)
            todo = labels()
        elif stage == "controls":
            check(bank)
            check_compression(bank)
            todo = dict(list(labels().items())[:4])
        else:
            check_projection(bank, stage)
            todo = {
                k: v
                for k, v in labels().items()
                if k.endswith("_" + stage) and k[0] in "egb"
            }
            if len(todo) != 3:
                raise ValueError("Missing pair rule")
    paired_stage.assess(
        bank, ref, cohort, todo, folder, root=ROOT, source=source, count=1800
    )
    if stage == "dev":
        receipt(ROOT / "finalists.json", nominees())
    elif stage == "holdout":
        receipt(ROOT / "locked.json", freeze())


@torch.inference_mode()
def formal(batch):
    paired_stage.formal(verify()["formal_keys"], batch, ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("controls", "small", "large", "dev", "holdout", "verify", "formal"),
    )
    p.add_argument("--batch", type=int, choices=range(1, 6), default=5)
    a = p.parse_args()
    with decoding():
        if a.stage == "formal":
            formal(a.batch)
        elif a.stage == "verify":
            print(verify()["models"])
        else:
            score(a.stage)
