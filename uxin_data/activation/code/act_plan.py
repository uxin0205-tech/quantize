"""Two fixed QMS weights. Only activation code widths and coverage vary."""

import csv
import os
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

CODE = Path(__file__).resolve().parent
OUT = CODE.parent
DATA = OUT.parent
ROOT = DATA.parent
BASE = ROOT / ".work"
WORK = BASE / "activation"
ENGINE = BASE / "quantize"
COCO = BASE / "yolo_coco"
SYS = BASE / "yolo_qat/system"
PRIOR = BASE / "mamba_qat/c6ptq"
IMAGES = COCO / "inputs.json"
YOLO = DATA / "yolo_qat/models"
MAMBA = DATA / "mamba_qat/models"
SOURCES = {"s16": YOLO, "m04": MAMBA}
MODEL = {"s16": "c6ptq", "m04": "ptq"}
BITS = (8, 7, 6, 5, 4)
SCOPES = ("input", "uniform")
KEY = {"s16": "vp6_nh5_vp7_vh6", "m04": "n5_n6_h5_n7"}
QMS = {
    "s16": "97a4c5e2ff041001dc6842c9170bcdfc6c7ec3a13a2fde3adc0f838a9d230fef",
    "m04": "c16d2de930d4ce8f9abc9608c81c3cfee06563f26a986222cfc5d093d5ecba49",
}
PAYLOAD = {
    "s16": "d732b81d47d20410c179a26d1f6aa3cb25e3cbca2c2fe013876dbc69c7ecce55",
    "m04": "62b72141bdc3d05907774316aae48313b36f13a7805c6e8931d30ab5d4694b6b",
}
ROM = {
    "s16": "29a0717c2b22ae9017e8083f1a0076aabf360e4ba2ab742fe0452d50bda4d2c6",
    "m04": "dd8676cce88dabd26821141e70f1e6921ebba142161f5e26eaf631d422f50465",
}
WORK.mkdir(exist_ok=True)
sys.path[:0] = [
    str(ENGINE),
    str(DATA / "int16/code"),
    str(DATA / "yolo_bbathead/code"),
    str(BASE / "system"),
]
os.environ.setdefault("MPLCONFIGDIR", str(WORK / "mpl"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK / "ultralytics"))
from final06.protocol import read, sha, write
from study27.control import current  # noqa: F401


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(path, items):
    items = list(items)
    assert items and all(set(r) == set(items[0]) for r in items)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def label(scope, b):
    assert scope in SCOPES and b in BITS
    return scope + str(b)


def conditions(scope):
    return [label(scope, b) for b in BITS]


def levels(tag):
    if tag == "s16":
        return ("backbone", "neck", "person", "ball_bat")
    assert tag == "m04"
    return ("backbone", "ss2d", "transformer", "readout")


def bits(tag, name):
    s, b = name[:-1], int(name[-1])
    assert s in SCOPES and b in BITS
    return dict.fromkeys(levels(tag), b)


def qms(tag):
    return SOURCES[tag] / "runtime/models" / (MODEL[tag] + ".qms")


@cache
def sources():
    baseline = read(DATA / "mamba_qat/recommendation.json")["recommended"]
    assert (baseline["detector"], baseline["pose"]) == ("c6ptq", "ptq")
    record = {}
    for tag, col in (("s16", "detector"), ("m04", "pose")):
        src = SOURCES[tag]
        (info,) = [r for r in rows(src / "index.csv") if r["profile"] == MODEL[tag]]
        assert sha(qms(tag)) == QMS[tag] == info["sha256"] == baseline[col + "_sha256"]
        assert sha(src / "rom" / (tag + "-int16.bin")) == ROM[tag]
        record[tag] = {
            "profile": MODEL[tag],
            "weights": str(qms(tag).relative_to(DATA)),
            "bytes": qms(tag).stat().st_size,
            "key": KEY[tag],
            "qms": QMS[tag],
            "weights_bin": PAYLOAD[tag],
            "rom": ROM[tag],
        }
    assert sum(m["bytes"] for m in record.values()) == baseline["qms_bytes"]
    assert (
        sha(IMAGES)
        == "4b55c2777b80b5976b8e77fde347fce9df0520b5aca6071533b12a89d1f1cf19"
    )
    from final06.system_eval import LABELS

    assert sha(LABELS) == read(PRIOR / "inputs.json")["annotations"]
    assert (
        sha(LABELS.with_name("instances_val2017.json")) == read(IMAGES)["annotations"]
    )
    return {
        "models": record,
        "images": 5000,
        "views": 1,
        "no_flip": True,
        "bits": list(BITS),
        "scopes": list(SCOPES),
        "person_threshold": 0.25,
        "ball_bat_floor": 0.001,
        "inputs": sha(IMAGES),
        "poses": sha(LABELS),
        "instances": read(IMAGES)["annotations"],
    }


def load(tag):
    from types import MethodType

    import torch
    from adaptive.stream_decode import recover
    from direct16 import bind
    from infer import network

    assert sources()["models"][tag]["qms"] == sha(qms(tag))
    with TemporaryDirectory(dir=WORK) as tmp:
        p = Path(tmp)
        for name, blob in recover(qms(tag).read_bytes()).items():
            assert Path(name).name == name
            (p / name).write_bytes(blob)
        idx = read(p / "index.json")
        assert idx["payload_sha256"] == PAYLOAD[tag] == sha(p / "weights.bin")
        assert not idx["allow_tail"]
        check, net = network(p)
        assert check == tag and not net.unused
        bind(net, SOURCES[tag] / "rom", tag)
    if tag == "m04":
        from final06.pose_reader import read as read4

        net.read = MethodType(read4, net)
        assert torch.count_nonzero(net.counts).item() == 0
    return net


def queue(entry, folder, targets, task):
    from run import run, worker

    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    if sys.argv[1:] == ["worker"]:
        os.environ.pop("DISABLE_PTXAS_OPT", None)
        worker(task)
    else:
        run(WORK / "jobs" / folder, targets, entry)


def jobs():
    (WORK / "jobs").mkdir(exist_ok=True)
    write(WORK / "sources.json", sources())
