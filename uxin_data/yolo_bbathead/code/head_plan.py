"""S16 Ball & Bat Head sweep. The public C code is the archived p-series."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parent
ROOT = DEST.parents[1]
WORK = ROOT / ".work/bbathead_ap"
PERSON = ROOT / ".work/personhead_ap"
PERSON_EVIDENCE = DEST.parent / "yolo_personhead/audit/evidence.json"
NECK = ROOT / ".work/neck_ap"
NECK_CODE = DEST.parent / "yolo_neck/code"
ENGINE = ROOT / ".work/quantize"
ORIGIN = ENGINE / "runs/final06/stepwise"
VIEWS = ("dev", "mirror")
BITS = (7, 6, 5, 4)
METHODS = ("N", "C", "LSQ", "H", "W")
TRITS = {
    "exact": "Exact",
    "paper": "Paper",
    "filter": "Filter",
    "group": "Group",
    "aware": "Aware",
    "trif": "Tri+",
}
AP = ("person_AP", "ball_AP", "bat_AP")
CONTROL = "w8"
TRUNK = ("vp6", "nh5")
FROZEN = (*TRUNK, "vp7")
ZONE = "pose"
WIDTH = 2241920
LAYERS = 33


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def method_id(method, bits):
    if bits == 8 and method == "W":
        return CONTROL
    if bits == 3:
        assert method in TRITS
        return "b" + method + "3"
    assert method in METHODS and bits in BITS
    name = ("p" if method == "C" else method.lower()) + str(bits)
    return ("b" if name in ("lsq6", "lsq7", "h5") else "v") + name


CASES = {
    method_id(m, b): (m, b)
    for m, b in [("W", 8)]
    + [(m, b) for b in BITS for m in METHODS]
    + [(m, 3) for m in TRITS]
}
assert len(CASES) == 27


def jobs():
    for view in VIEWS:
        for name in CASES:
            yield name, view


def bank_path(name):
    if name.startswith("b"):
        return WORK / "bank" / name
    if name == "nh5":
        return NECK / "bank" / name
    assert name.startswith("v")
    return ORIGIN / "bank" / name


def key(name):
    return "_".join((*FROZEN, name))


def result_path(name, view):
    return WORK / "measurements" / f"{name}-{view}.json"


def reference(view):
    return PERSON / "measurements" / f"{FROZEN[2]}-{view}.json"


def check_anchors():
    evidence = read(PERSON_EVIDENCE)
    c7 = next(r for r in evidence["records"] if r["key"] == key(CONTROL))
    assert c7["method"] == "C" and c7["bits"] == 7
    assert sha(ORIGIN / "design.json") == evidence["design_sha256"]
    for name in FROZEN:
        assert sha(bank_path(name) / "ints.npz") == c7["bank_hashes"][name]
    for view in VIEWS:
        assert sha(reference(view)) == c7[view]["sha256"]
    return c7
