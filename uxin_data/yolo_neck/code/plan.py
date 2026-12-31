"""Two one-factor screens of the S16 detector. No validation or pose data."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parent
ROOT = DEST.parents[1]
BACK_CODE = DEST.parent / "yolo_backbone/code"
ENGINE = ROOT / ".work/quantize"
ORIGIN = ENGINE / "runs/final06/stepwise"
BACK = ROOT / ".work/backbone_ap"
WORK = ROOT / ".work/neck_ap"
FAMILIES = {
    "backbone": ("N", "C", "LSQ", "W"),
    "neck": ("N", "C", "LSQ", "H", "W"),
}
BITS = (7, 6, 5, 4)
AP = ("person_AP", "ball_AP", "bat_AP")
VIEWS = ("dev", "mirror")
TERNARY = ("exact", "paper", "filter", "group", "aware", "trif")
NAMES = dict(
    zip(TERNARY, ("Exact", "Paper", "Filter", "Group", "Aware", "Tri+"), strict=True)
)
BASE = {"backbone": "w8_w8_w8_w8", "neck": "p6_w8_w8_w8"}
ZONES = ("backbone", "neck", "detect", "pose")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def settings(zone):
    return [(m, b) for b in BITS for m in FAMILIES[zone]]


def code(zone, method, bits):
    assert zone in BASE
    # C is the public label for the historical p-series. The raw c-series is unrelated.
    name = ("p" if method == "C" else method.lower()) + str(bits)
    if method in TERNARY:
        assert bits == 3
    else:
        assert method in FAMILIES[zone] and bits in BITS
        if name not in ("lsq6", "lsq7", "h5"):
            return "v" + name
    return zone[0] + name


def key(zone, name):
    return name + "_w8_w8_w8" if zone == "backbone" else "vp6_" + name + "_w8_w8"


def bank_path(name):
    return {"b": BACK, "v": ORIGIN, "n": WORK}[name[0]] / "bank" / name


def result_path(zone, name, view):
    if name == "w8":
        return ORIGIN / view / (BASE[zone] + ".json")
    if zone == "backbone":
        if name.startswith("v"):
            return ORIGIN / view / (name[1:] + "_w8_w8_w8.json")
        ref = BACK / f"{name}-{view}.json"
        if ref.exists() or view == "dev" or name.endswith("3"):
            return ref
    return WORK / f"{zone}-{name}-{view}.json"


def jobs():
    # Only new measurements. The existing Backbone workers own their original views.
    for view in VIEWS:
        for method, bits in settings("neck") + [(v, 3) for v in TERNARY]:
            yield "neck", code("neck", method, bits), view
    for method, bits in settings("backbone"):
        name = code("backbone", method, bits)
        if (
            name.startswith("b")
            and result_path("backbone", name, "mirror").parent == WORK
        ):
            yield "backbone", name, "mirror"
