"""Check FP32 against the prior runtime and an independent COCO matcher."""

import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from study import (
    ANNOTATIONS,
    AP,
    BASE,
    IDS,
    IMAGES,
    PLAN,
    SYSTEM,
    WORK,
    read,
    sha,
    write,
)


def reference():
    import cv2
    import torch
    from score import predictions

    old = read(SYSTEM / "comparision/results/s16-detector.json")
    pred = WORK / "predictions/fp32.npz"
    history = SYSTEM / "comparision/work/s16.json"
    assert sha(history) == old["boxes_sha256"] and old["sha256"] == read(PLAN)["fp32"]
    samples = {
        s["image_id"]: s for g in read(IMAGES)["groups"].values() for s in g["samples"]
    }
    scores = read(WORK / "scores/fp32.json")
    with np.load(pred, allow_pickle=False) as data:
        rows = predictions("fp32", data, samples)
    write(WORK / "fp32_boxes.json", sum(rows.values(), []))
    prior = defaultdict(list)
    now = defaultdict(list)
    for r in read(history):
        prior[r["image_id"]].append(r)
    for r in rows[1]:
        now[r["image_id"]].append(r)
    deltas = []
    for i in sorted(samples):
        a = [r for r in prior[i] if r["score"] >= 0.25]
        b = now[i]
        if len(a) != len(b):

            def nearest(p):
                return min(p, key=lambda r: abs(r["score"] - 0.25)) if p else None

            deltas.append(
                dict(
                    image_id=i,
                    old_count=len(a),
                    count=len(b),
                    old_nearest=nearest(prior[i]),
                    nearest=nearest(b),
                )
            )
    legacy = scores["person_check"]
    info = dict(
        predictions=sha(pred),
        images=5000,
        old_person_AP=legacy["person_AP"],
        person_AP=scores["metrics"]["person_AP"],
        AP_change=scores["metrics"]["person_AP"] - legacy["person_AP"],
        old_boxes=legacy["person_boxes"],
        boxes=len(rows[1]),
        changed_counts=deltas,
        prior=old["env"],
        current=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            cudnn=torch.backends.cudnn.version(),
            opencv=cv2.__version__,
            numpy=np.__version__,
            tf32=False,
        ),
    )
    script = Path(__file__).resolve()
    subprocess.run(
        [str(BASE / "mambapose/.venv/bin/python"), "-B", str(script), "independent"],
        check=True,
    )
    match = read(WORK / "xtcheck.json")
    info["independent_AP"] = match
    for f in AP:
        assert abs(scores["metrics"][f + "_AP"] - match[f + "_AP"]) < 1e-6
    write(WORK / "fp32_check.json", info)
    print(info["AP_change"], info["changed_counts"], match)


def independent():
    from xtcocotools.coco import COCO
    from xtcocotools.cocoeval import COCOeval

    ground = COCO(str(ANNOTATIONS))
    ev = COCOeval(ground, ground.loadRes(str(WORK / "fp32_boxes.json")), "bbox")
    ev.params.catIds = list(IDS)
    ev.params.imgIds = sorted(ground.getImgIds())
    assert len(ev.params.imgIds) == 5000
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, -1]
    assert p.shape == (10, 101, 3) and np.min(p) >= 0
    write(
        WORK / "xtcheck.json",
        {f + "_AP": float(100 * p[:, :, i].mean()) for i, f in enumerate(AP)},
    )


if __name__ == "__main__":
    if sys.argv[1:]:
        independent()
    else:
        reference()
