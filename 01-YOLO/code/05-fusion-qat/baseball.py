"""Check for regressions on the two frozen non-human branches of the single-class S16."""

import fcntl
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from final06 import extension_ball
from final06.protocol import ROOT, RUN, SYSTEM, read, sha, write
from final06.system_eval import HERE

from .batch import process
from .control import OUT
from .plan import ARMS, SEEDS, YOLO, name

REFERENCE = "ynlsq4"
NEW = tuple(name(a, s) for s in SEEDS for a in ARMS)
ALL = (REFERENCE, *NEW)
DIR = YOLO / "baseball"


def locations():
    from archive import setup_env

    setup_env("s16")
    import samples

    paths = {}
    for k in ("DEFAULT", "PROBE", "EXTRA"):
        source = getattr(samples, k)
        if not source.is_dir():
            paths[k] = ROOT.parents[2] / "system" / source.relative_to(SYSTEM)
    return patch.multiple(samples, **paths) if paths else nullcontext()


def identity():
    from metrics import images_for

    sources = {}
    for label, n in (("formal-val", 683), ("test", 408)):
        items = images_for(label)
        if len(items) != n or len({p for p, t, g in items}) != n:
            raise ValueError((label, len(items)))
        records = [(p.name, sha(p), sha(t) if t else gt) for p, t, gt in items]
        packed = json.dumps(
            records, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        sources[label] = {
            "images": n,
            "sha256": hashlib.sha256(packed.encode()).hexdigest(),
        }
    reg = SYSTEM / "yolo_part/p5_joint"
    sources["code"] = {
        p.name: sha(p)
        for p in (
            reg / "metrics.py",
            reg / "samples.py",
            reg.parent / "p5_pose/screen.py",
            ROOT / "score_integer.py",
            ROOT / "final06/extension_ball.py",
        )
    }
    return sources


def target(tag):
    if tag not in ALL:
        raise ValueError(tag)
    lab = extension_ball.LAB if tag == REFERENCE else YOLO
    return patch.multiple(extension_ball, NAMES=ALL, LAB=lab, OUT=YOLO)


def checked(tag):
    d = read(DIR / (tag + ".json"))
    if (
        d["qms"] != read(HERE / "detections" / tag / "proof.json")["qms"]
        or d["bbat"]["images"] != 683
        or d["mlb"]["images"] != 408
    ):
        raise ValueError("Wrong detector or non-human data")
    if tag == REFERENCE:
        baseline = read(RUN / "followup/s16/formal" / (tag + ".json"))
        if any(d[k] != v for k, v in baseline.items()):
            raise ValueError("Historical LSQ4 baseball control not reproduced")
    return d


def measure(tag):
    with locations(), target(tag):
        if identity() != read(DIR / "sources.json"):
            raise ValueError("Source or data drift")
        extension_ball.evaluate(tag)
    d = checked(tag)
    print(
        tag,
        d["bbat"]["ball_ap"]["AP50_95"],
        d["bbat"]["bat_ap"]["AP50_95"],
        d["mlb"]["ball"]["f1"],
    )


def audit():
    with locations():
        doc = identity()
    with TemporaryDirectory(dir=YOLO) as tmp, target(REFERENCE):
        restored = extension_ball.restore(REFERENCE, Path(tmp))
    print(doc["formal-val"], doc["test"], restored)
    write(DIR / "sources.json", doc)


def schedule():
    if read(OUT / "score-queue.json").get("end") is None:
        raise ValueError("Finish all COCO scores before the secondary tasks")
    jobs = []
    for tag in ALL:
        with TemporaryDirectory(dir=YOLO) as tmp, target(tag):
            extension_ball.restore(tag, Path(tmp))
        jobs.append(("yolo", "external", ["baseball", tag], DIR / (tag + ".json")))
    return jobs


if __name__ == "__main__":
    with (OUT / "gpu.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process(
            "baseball", schedule(), ["baseball", "external", "plan", "control", "batch"]
        )
