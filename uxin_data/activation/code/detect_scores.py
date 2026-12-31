"""COCO bounding-box AP using the exact existing S16 camera and evaluator."""

import sys
from pathlib import Path

import act_plan as p
import numpy as np
from sweep_det import evidence, target

sys.path.insert(0, str(p.DATA / "yolo_coco/code"))
import score as coco

assert Path(coco.__file__).resolve() == p.DATA / "yolo_coco/code/score.py"


def score_net(name, gt, samples):
    path = target(name)
    assert path.is_file(), name
    proof = p.read(path)
    raw = path.with_name("raw.npz")
    src = proof["design"]
    assert proof["images"] == 5000 and proof["raw"] == p.sha(raw)
    assert src["qms"] == p.QMS["s16"] and src["inputs"] == p.sha(p.IMAGES)
    assert (
        src["name"] == name and src["probe"] == evidence(name[:-1], __file__)["probe"]
    )
    out = path.with_name("scores.json")
    if out.exists():
        assert p.read(out)["inference"] == p.sha(path)
        return
    with np.load(raw, allow_pickle=False) as pred:
        assert sorted(pred["ids"]) == sorted(samples) and len(samples) == 5000
        assert pred["detect"].size > 0 and pred["pose"].size > 0
        rows = coco.predictions(name, pred, samples)
    metrics = coco.metrics(gt, rows, sorted(samples))
    assert metrics["person_boxes"] == len(rows[1]) > 0
    assert all(r["score"] >= 0.25 for r in rows[1])
    if name == "input8":
        control = p.read(p.COCO / "scores" / (p.KEY["s16"] + ".json"))
        assert metrics == control["metrics"]
        assert rows[1] == p.read(p.SYS / "detections/c6ptq/boxes.json")
        print(
            "A8 equals previous COCO metrics and all original C6 PTQ person boxes",
            flush=True,
        )
    hashes = {}
    for cid, k in ((1, "boxes"), (37, "ball"), (39, "bat")):
        dest = path.with_name(k + ".json")
        p.write(dest, rows[cid])
        hashes[k] = p.sha(dest)
    p.write(
        out,
        {
            "name": name,
            "metrics": metrics,
            "categories": [1, 37, 39],
            "images": 5000,
            "scorer": coco.__version__,
            "implementation": p.sha(Path(coco.__file__)),
            "inference": p.sha(path),
            "predictions": hashes,
        },
    )
    print(
        p.current(),
        name,
        len(rows[1]),
        "boxes",
        *(round(metrics[k + "_AP"], 5) for k in ("person", "ball", "bat")),
        flush=True,
    )


if __name__ == "__main__":
    assert p.sources()["inputs"] == p.sha(p.IMAGES)
    gt, samples = coco.prepare()
    for key in sys.argv[1:]:
        score_net(key, gt, samples)
