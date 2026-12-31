"""M04 Backbone only. Use the C6 PTQ detections from the original-view YOLO run."""

import csv
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
DEST = CODE.parent
DATA = DEST.parent
ROOT = DATA.parent
WORK = ROOT / ".work/mamba_backbone"
ENGINE = ROOT / ".work/quantize"
YOLO = ROOT / ".work/yolo_qat"
SYS = YOLO / "system"
PROFILE = "c6ptq"
ROM = ENGINE / "deploy/06-int16/rom"
ORIGIN = ENGINE / "runs/m04/adaptive"
METHODS = ("N", "P", "LSQ", "H", "W", "B")
BITS = (7, 6, 5, 4)
METRICS = ("AP", "AP50", "AP75")
CASES = {f"{m.lower()}{b}": (m, b) for b in BITS for m in METHODS}
NEW = ("lsq7", "lsq6", "b7", "b6")
DEPLOY = ROM.parent / "06-m04"
CROPS = SYS / "crops" / PROFILE
CHECK = "w6467"
RUNS = (CHECK, "w8", *CASES)
sys.path[:0] = [
    str(ENGINE),
    str(DATA / "int16/code"),
    str(DATA / "yolo_bbathead/code"),
    str(DATA / "yolo_backbone/code"),
    str(DATA / "yolo_qat/code"),
]


def key(method):
    return f"{method}_w8_w8_w8"


def detector():
    from final06.protocol import read, sha
    from pipeline import REGISTRY, check_bundle

    folder = DATA / "yolo_qat/models"
    with (folder / "index.csv").open(encoding="utf-8-sig") as f:
        (row,) = (r for r in csv.DictReader(f) if r["profile"] == PROFILE)
    assert [
        row[k] for k in ("backbone", "neck", "person", "ball_bat", "phase", "seed")
    ] == ["C6", "H5", "C7", "H6", "PTQ", ""]
    rec = read(REGISTRY)["cases"][PROFILE]
    assert rec["key"] == "vp6_nh5_vp7_vh6" and rec["condition"] == "PTQ"
    assert rec["seed"] is None and rec["fit_sha"] is None
    bundle = check_bundle(PROFILE, rec)
    assert sha(folder / row["weights"]) == row["sha256"] == bundle["qms"]
    assert sha(ROM / "m04-int16.bin") == read(YOLO / "design.json")["rom"]["m04"]
    return row, rec


def inputs():
    import numpy as np
    from final06.protocol import read, sha
    from pipeline import se, target, validate

    row, rec = detector()
    person = validate(PROFILE, "crop", rec)
    assert se.lock() == read(SYS / "sources.json")
    proof = read(CROPS / "proof.json")
    assert proof["rgb"] == sha(CROPS / "rgb.npy")
    assert proof["geometry"] == sha(CROPS / "geometry.npz")
    boxes = read(target(PROFILE, "detect").with_name("boxes.json"))
    assert len(boxes) == person["boxes"] == proof["n"]
    assert all(r["score"] >= 0.25 and r["category_id"] == 1 for r in boxes)
    pixels = np.load(CROPS / "rgb.npy", mmap_mode="r")
    assert pixels.dtype == np.uint8 and pixels.shape == (len(boxes), 3, 256, 192)
    with np.load(CROPS / "geometry.npz") as f:
        geo = dict(f)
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
        "crops": proof,
        "input_sha256": sha(CROPS / "proof.json"),
        "annotations": sha(se.LABELS),
        "rom": sha(ROM / "m04-int16.bin"),
    }
    return pixels, geo, signature


def bank():
    from adaptive.storage import Bank

    class BackboneBank(Bank):
        def info(self, method):
            self.store = (WORK if method in NEW else ORIGIN) / "bank"
            return super().info(method)

        def save_backbone(self, method, values, recipe, details):
            self.store = WORK / "bank"
            self.store.mkdir(parents=True, exist_ok=True)
            return self.save(
                method, CASES[method][1], values, recipe, details, ["backbone"]
            )

    obj = BackboneBank("m04")
    assert obj.counts["backbone"] == 7490160
    assert list(obj.matrices.values()).count("backbone") == 17
    return obj


def gpu_queue(task, targets):
    from run import run, worker

    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if sys.argv[1:] == ["worker"]:
        worker(task)
    elif not sys.argv[1:]:
        run(WORK, targets, sys.modules["__main__"].__file__)
    else:
        raise SystemExit("Run without arguments")
