"""Check S16 BBAT AP, AP50 and AP75 with a second COCO implementation."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from assemble import DEST, putcsv
from bbat import LOCAL, RAW, RECEIPTS, data, decode
from study import BASE, CONTROL, FULL, read, sha, write

KEYS = [
    "fp32",
    FULL,
    CONTROL,
    "vp6_vh7_w8_w8",
    "vp6_ntrif3_w8_w8",
    "vp6_nh5_vp7_w8",
    "vp6_nh5_vp7_btrif3",
]
CHECK = LOCAL / "check"


def export(keys):
    _, meta = data()
    classes = ["ball", "bat"]
    for key in keys:
        proof = read(RECEIPTS / (key + ".json"))
        raw = RAW / (proof["source"] + ".npy")
        assert sha(raw) == proof["output_sha256"] and proof["flip"] is False
        rows = decode(np.load(raw, allow_pickle=False), meta)
        frames = []
        truth = []
        pred = []
        for i, row in enumerate(rows, 1):
            h, w = row["shape"]
            frames.append(dict(id=i, height=h, width=w))
            for c, name in enumerate(classes, 1):

                def rect(box):
                    x, y, x2, y2 = map(float, box)
                    return dict(image_id=i, category_id=c, bbox=[x, y, x2 - x, y2 - y])

                gt = row["balls"] if c == 1 else [t[0] for t in row["bats"]]
                for obj in gt:
                    r = rect(obj)
                    truth.append(
                        dict(
                            **r,
                            id=len(truth) + 1,
                            area=r["bbox"][2] * r["bbox"][3],
                            iscrowd=0,
                        )
                    )
                pred.extend(
                    dict(**rect(obj["bbox"]), score=float(obj["confidence"]))
                    for obj in row[name]
                )
        assert len(frames) == 600 and len(truth) == 362 + 489
        write(
            CHECK / "ground.json",
            dict(
                images=frames,
                annotations=truth,
                categories=[dict(id=c, name=name) for c, name in enumerate(classes, 1)],
            ),
        )
        write(CHECK / (key + ".json"), pred)


def independent(keys):
    from xtcocotools.coco import COCO
    from xtcocotools.cocoeval import COCOeval

    gt = COCO(str(CHECK / "ground.json"))
    ids = sorted(gt.getImgIds())
    assert len(ids) == 600
    out = []
    for key in keys:
        record = read(RECEIPTS / (key + ".json"))["metrics"]
        preds = read(CHECK / (key + ".json"))
        ev = COCOeval(gt, gt.loadRes(preds), "bbox")
        ev.params.imgIds = ids
        ev.params.catIds = [1, 2]
        ev.params.areaRng = ev.params.areaRng[:1]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
        for j, name in enumerate(["ball", "bat"]):
            v = ev.eval["precision"][:, :, j, 0, -1]
            assert v.shape == (10, 101) and v.min() >= 0
            scores = dict(
                AP=float(100 * v.mean()),
                AP50=float(100 * v[0].mean()),
                AP75=float(100 * v[5].mean()),
            )
            for m, value in scores.items():
                assert abs(record[name + "_" + m] - value) < 1e-6, (
                    key,
                    name,
                    m,
                    value,
                    record,
                )
            pred_count = sum(1 for r in preds if r["category_id"] == j + 1)
            assert pred_count == record[name + "_boxes"]
            out.append(
                dict(
                    key=key,
                    dataset="BBAT search-val",
                    metric=name,
                    images=600,
                    flip=False,
                    **scores,
                    predictions=pred_count,
                    positives=len(gt.getAnnIds(catIds=[j + 1])),
                )
            )
    putcsv(DEST / "sports_check.csv", out)
    print("BBAT cross-check passed", len(out), "rows")


if __name__ == "__main__":
    if sys.argv[1:]:
        independent(sys.argv[1:])
    else:
        export(KEYS)
        subprocess.run(
            [
                str(BASE / "mambapose/.venv/bin/python"),
                "-B",
                str(Path(__file__).resolve()),
                *KEYS,
            ],
            check=True,
        )
