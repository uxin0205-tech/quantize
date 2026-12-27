"""Evaluate fixed integer bundles on OCHuman. The original COCO output tree is read-only.

Run one subcommand per process. Only I/O paths, the external image loader and
the dataset-specific evaluator are rebound during the upstream calls.
"""

import argparse
from functools import lru_cache
from unittest.mock import patch

import numpy as np

from final06 import system_eval
from final06.protocol import PUB, read, sha, write
from final06.system_eval import BASE, HERE, scoring

from .holdout import DATA, DETECTORS, EXP, GT, TRIALS, frame, model, records, split


def audit():
    info = read(EXP / "audit.json")
    if (
        info["system"] != sha(HERE / "sources.json")
        or info["system"] != sha(EXP / "sources.json")
        or info["test"] != sha(DATA)
        or info["images"] != 2231
        or info["people"] != 3819
    ):
        raise ValueError("External trial identity changed")
    return info


def gt_rows():
    return [
        {"image_id": r["image_id"], "category_id": 1, "bbox": r["bbox"], "score": 1.0}
        for r in split()["annotations"]
    ]


def boxes(det):
    path = EXP / "detections" / det
    rows = read(path / "boxes.json")
    if det == GT:
        if gt_rows() != rows:
            raise ValueError("GT order mismatch")
        return rows
    p = read(path / "proof.json")
    a = audit()
    if (
        p["images"] != a["images"]
        or p["boxes"] != len(rows)
        or p["threshold"] != 0.25
        or p["batch"] != 1
        or p["profile"] != det
        or p["source"] != a["system"]
        or any(p[k] != v for k, v in a["models"]["s16"][det].items())
        or p["with_fp_opcode"]
        or p["boxes_sha256"] != sha(path / "boxes.json")
        or set(p["shapes"]) != set(a["shapes"])
        or any(not 1 <= r["image_id"] <= 2231 or r["score"] < 0.25 for r in rows)
    ):
        raise ValueError("External S16 evidence changed")
    ids = {}
    for i in split()["images"]:
        ids.setdefault("{}x{}".format(*frame(i)), []).append(i["id"])
    for shape, digest in p["shapes"].items():
        record = path / "shapes" / (shape + ".json")
        if sha(record) != digest or read(record)["ids"] != sorted(ids[shape]):
            raise ValueError("Wrong frame in " + shape)
    return rows


def detect(det):
    from final06 import system_detect as s16

    images = records()
    dims = {i["id"]: frame(i) for i in images}
    # Absolute test image names are resolved independently of COCO filenames.
    with (
        patch.object(s16, "HERE", EXP),
        patch.object(s16, "coco", return_value=(images, dims)),
    ):
        s16.run(det)
    print("checked", len(boxes(det)), det)


def evaluator(pred, kind, path, source):
    score = scoring()[1]
    from metrics import COCO, SIGMAS, COCOeval

    gt = COCO(str(DATA))
    ev = COCOeval(gt, gt.loadRes(pred), kind, SIGMAS)
    ev.params.catIds = [1]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    p = score.pack_eval(ev)
    if abs(score.weighted_ap(p) - ev.stats[0] * 100) > 1e-7 or p["gt"].sum() != 3819:
        raise ValueError(
            ("Unreplayable metrics", p["gt"].sum(), ev.stats[0], score.weighted_ap(p))
        )
    np.testing.assert_array_equal(p["image_ids"], np.arange(1, 2232))
    path.mkdir(exist_ok=True, parents=True)
    f = path / (BASE + "-matches.npz")
    np.savez_compressed(f, **p)
    names = (
        ["AP", "AP50", "AP75", "AP_M", "AP_L", "AR", "AR50", "AR75", "AR_M", "AR_L"]
        if kind == "keypoints"
        else [
            "AP",
            "AP50",
            "AP75",
            "AP_S",
            "AP_M",
            "AP_L",
            "AR1",
            "AR10",
            "AR",
            "AR_S",
            "AR_M",
            "AR_L",
        ]
    )
    summary = {k: float(v * 100) for k, v in zip(names, ev.stats, strict=True)}
    summary.update(
        images=len(p["gt"]),
        people=int(p["gt"].sum()),
        after_nms=len(pred),
        omit1194=score.weighted_ap(p, (p["image_ids"] != 1194).astype(float)),
    )
    write(
        path / (BASE + "-scores.json"),
        {
            "source_sha": source,
            "annotations_sha": sha(DATA),
            "matches_sha": sha(f),
            "result": summary,
        },
    )
    return summary


def crop(det):
    if det == GT:
        write(EXP / "detections" / det / "boxes.json", gt_rows())
    rows = boxes(det)
    f = EXP / "detections" / det / "boxes.json"
    if det != GT:
        evaluator(rows, "bbox", EXP / "person" / det, sha(f))
        # Some COCO loaders add fields in-place. Always reload the input rows.
        rows = boxes(det)
    _, _, poses = scoring()
    index = {i["id"]: i for i in records()}

    @lru_cache(maxsize=2)
    def image(i):
        entry = index[int(i)]
        x = poses.cv2.imread(entry["file_name"])
        if x is None or x.shape[:2] != (entry["height"], entry["width"]):
            raise ValueError(i)
        return x

    with (
        patch.object(poses, "image", image),
        patch.object(system_eval, "HERE", EXP),
        patch.object(system_eval, "boxes_for", return_value=rows),
    ):
        system_eval.prepare(det)
    if read(EXP / "crops" / det / "proof.json")["boxes"] != sha(f):
        raise ValueError("Crops differ from intended detections")


def prediction_rows(meta):
    bbox = meta["bbox"].copy()
    bbox[:, 2:] -= bbox[:, :2]
    raw = {
        "id": np.arange(len(bbox)),
        "bbox": bbox,
        "bbox_scores": meta["score"],
        "image_id": meta["ids"],
        "xy": meta["kp"][..., :2],
        "scores": meta["kp"][..., 2],
        "area": meta["area"],
    }
    return scoring()[1].rows_for(raw, 0.25)


def evaluate(path, meta, source):
    if (
        meta["kp"].shape != (len(meta["ids"]), 17, 3)
        or not np.isfinite(meta["kp"]).all()
    ):
        raise ValueError("External keypoint mismatch")
    summary = evaluator(prediction_rows(meta), "keypoints", path, source)
    return {**summary, "boxes": len(meta["ids"]), "box_threshold": 0.25}


def pose(det, label):
    from final06 import system_pose as pose06

    if (det, label) not in TRIALS:
        raise ValueError((det, label))
    root, key = model(label)
    a = audit()
    rows = boxes(det)
    if key != a["models"]["m04"][label] or read(EXP / "crops" / det / "proof.json")[
        "boxes"
    ] != sha(EXP / "detections" / det / "boxes.json"):
        raise ValueError("Changed M04 or crop identity")
    path = EXP / "scores" / f"{det}-{label}"
    bundle = None if root.parent == PUB else root.parent
    with (
        patch.object(pose06, "HERE", EXP),
        patch.object(pose06, "boxes_for", return_value=rows),
        patch.object(pose06, "official", evaluate),
    ):
        pose06.run(det, label, bundle=bundle)
    p = read(path / "proof.json")
    if (
        p["inputs"] != sha(EXP / "crops" / det / "proof.json")
        or p["with_fp_opcode"]
        or p["joint_group"] != 4
        or p["batch"] != 1
        or p["scores"]["images"] != 2231
        or p["scores"]["boxes"] != len(rows)
        or any(p[k] != v for k, v in key.items())
    ):
        raise ValueError("External pose receipt differs")
    print(det, label, p["scores"]["AP"], p["scores"]["omit1194"])


def main():
    import sys

    if sys.argv[1:2] == ["calibration"]:
        from .calibrate import execute

        if len(sys.argv) != 4:
            raise ValueError("One calibration action and one input required")
        return execute(sys.argv[2], sys.argv[3])
    from . import baseball

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["detect", "crop", "pose", "baseball"])
    parser.add_argument("det", choices=[*DETECTORS, GT, *baseball.ALL])
    parser.add_argument("label", nargs="?")
    args = parser.parse_args()
    if args.task == "baseball":
        if args.det not in baseball.ALL:
            parser.error("Expected a frozen LSQ4 detector")
        return baseball.measure(args.det)
    if args.det not in (*DETECTORS, GT):
        parser.error("Unknown external detector")
    audit()
    if args.task == "detect" and args.det != GT:
        detect(args.det)
    elif args.task == "crop":
        crop(args.det)
    elif args.task == "pose":
        pose(args.det, args.label)
    else:
        parser.error("Choose a locked detector or gt for pose-only diagnostics.")


if __name__ == "__main__":
    main()
