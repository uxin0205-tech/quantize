"""Paired evaluations of mixed-bit M04 with the seven reviewed C6 detectors."""

import csv
import os
import sys
from functools import cache
from pathlib import Path

CODE = Path(__file__).resolve().parent
DEST = CODE.parent
DATA = DEST.parent
ROOT = DATA.parent
WORK = ROOT / ".work/mamba_qat"
BASE = DATA / "mamba_readout"
YOLO = DATA / "yolo_qat"
sys.path.insert(0, str(BASE / "code"))
import readout_study as study

plan = study.ss2d.backbone_plan()
from final06.protocol import read, sha, write  # noqa: F401

SEEDS = (1221, 1222, 1223)
ZONES = ("backbone", "ss2d", "transformer", "readout")
CODES = "bstr"
BITS = dict(zip(ZONES, (5, 6, 5, 7), strict=True))
SCOPES = {
    "t": "Transformer",
    "s": "SS2D",
    "b": "Backbone",
    "r": "Readout",
    "bst": "First three",
    "bstr": "All four",
}
ARMS = {"f": "Fixed Code", "w": "Weight Only", "j": "Joint"}
BASELINE = "ptq"
CHOICE = read(BASE / "selected.json")
KEY = "n5_n6_h5_n7"
POLICY = dict(zip(ZONES, KEY.split("_"), strict=True))
assert CHOICE["policy"] == POLICY
MODEL = BASE / CHOICE["model_dir"]
DETECTORS = ("c6ptq", *(f"c6q{s}" for s in SEEDS), *(f"c6d20s{s}" for s in SEEDS))
TRAIN = {
    f"{scope}{arm}{seed}": (scope, arm, seed)
    for scope in SCOPES
    for arm in ARMS
    for seed in SEEDS
}
RUNS = (BASELINE, *TRAIN)
CACHE = plan.ENGINE / "runs/final06/thesis/coordinates/inputs"
CAL = plan.ORIGIN / "fit_1220_384_plain.json"
BATCH = 32
EPOCHS = 8
PILOT = 48
# Search one rate pair per mode on the first seed. The rate for the frozen
# variable is zero. A trial is never selected using COCO validation AP.
RATES = ((0.0002, 0.00005), (0.001, 0.00025), (0.003, 0.00075))


def cases(group):
    if group == BASELINE:
        return (BASELINE,)
    if group == "all":
        return tuple(TRAIN)
    if group in SCOPES:
        return tuple(name for name, (scope, _, _) in TRAIN.items() if scope == group)
    if group in TRAIN:
        return (group,)
    raise ValueError(group)


def key(name):
    if name == BASELINE:
        return KEY
    scope, _, _ = TRAIN[name]
    return "_".join(
        f"q{name}{c}" if c in scope else POLICY[zone]
        for c, zone in zip(CODES, ZONES, strict=True)
    )


def model_path(name):
    return MODEL if name == BASELINE else WORK / "models" / name


def model_record(name):
    if name == BASELINE:
        return proof()["results"]["n7"]["model"]
    return read(WORK / "fits" / f"{name}.json")["model"]


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(file, records):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


@cache
def proof():
    p = read(BASE / "provenance.json")
    m = p["results"]["n7"]["model"]
    assert p["no_flip"] and p["images"] == 5000 and p["threshold"] == 0.25
    assert p["detector"]["profile"] == CHOICE["detector"] == "c6ptq"
    assert sha(BASE / CHOICE["detector_weights"]) == p["detector"]["sha256"]
    assert m["key"] == KEY and m["policy"] == POLICY
    assert sha(MODEL / "weights.bin") == m["payload_sha256"]
    assert p["rom"] == sha(plan.ROM / "m04-int16.bin")
    assert all(sha(plan.ENGINE / k) == v for k, v in p["engine"].items())
    return p


def bank():
    from adaptive.storage import Bank

    class MixedBank(Bank):
        def info(self, tag):
            self.store = (WORK if tag.startswith("q") else plan.ORIGIN) / "bank"
            return super().info(tag)

    b = MixedBank("m04")
    b.verify_file(KEY, MODEL)
    assert len(b.matrices) == 63
    assert {t: b.info(t)["sha256"] for t in POLICY.values()} == model_record(BASELINE)[
        "bank_hashes"
    ]
    for z, t in POLICY.items():
        assert b.info(t)["bits"] == BITS[z]
    return b


@cache
def inputs(profile):
    import numpy as np
    from pipeline import REGISTRY, se, target, validate

    assert profile in DETECTORS
    (row,) = (x for x in rows(YOLO / "models/index.csv") if x["profile"] == profile)
    rec = read(REGISTRY)["cases"][profile]
    assert tuple(row[k] for k in ("backbone", "neck", "person", "ball_bat")) == (
        "C6",
        "H5",
        "C7",
        "H6",
    )
    assert rec["condition"] == row["phase"]
    person = validate(profile, "crop", rec)
    det = read(target(profile, "detect"))
    assert det["qms"] == row["sha256"] == sha(YOLO / "models" / row["weights"])
    assert se.lock() == read(plan.SYS / "sources.json")
    path = target(profile, "crop")
    folder = path.parent
    crops = read(path)
    assert crops["rgb"] == sha(folder / "rgb.npy")
    assert crops["geometry"] == sha(folder / "geometry.npz")
    boxes = read(target(profile, "detect").with_name("boxes.json"))
    assert len(boxes) == crops["n"] == person["boxes"]
    assert all(r["score"] >= 0.25 and r["category_id"] == 1 for r in boxes)
    pixels = np.load(folder / "rgb.npy", mmap_mode="r")
    assert pixels.shape == (len(boxes), 3, 256, 192) and pixels.dtype == np.uint8
    with np.load(folder / "geometry.npz") as file:
        geo = dict(file)
    np.testing.assert_array_equal(geo["ids"], [r["image_id"] for r in boxes])
    np.testing.assert_array_equal(
        geo["score"], np.array([r["score"] for r in boxes], np.float32)
    )
    xy = np.array([r["bbox"] for r in boxes], np.float32)
    xy[:, 2:] += xy[:, :2]
    np.testing.assert_array_equal(geo["bbox"], xy)
    signature = {
        "detector": row,
        "images": person["images"],
        "person_AP": person["AP"],
        "threshold": person["box_threshold"],
        "crops": crops,
        "input_sha256": sha(path),
        "annotations": sha(se.LABELS),
        "rom": sha(plan.ROM / "m04-int16.bin"),
    }
    assert signature["annotations"] == proof()["annotations"]
    if profile == "c6ptq":
        assert signature == read(study.WORK / "inputs.json")
    return pixels, geo, signature


def queue(entry, folder, outputs, callback):
    from run import run, worker

    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    os.environ.pop("DISABLE_PTXAS_OPT", None)
    WORK.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["worker"]:
        worker(callback)
    elif not sys.argv[1:]:
        run(folder, outputs, entry)
    else:
        raise SystemExit("Unexpected arguments")
