"""Score the 06 pipeline using system/comparision/batch1, isolated from its data."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .protocol import ROOT, RUN, SYSTEM, check, read, sha, write

HERE = RUN / "system"
CMP = SYSTEM / "comparision"
CACHE = SYSTEM / ".cache/optimized-frame/joint4"
RAW = CACHE / "s16-m04.npz"
BOXES = CMP / "work/s16.json"
LABELS = (
    ROOT.parent / "mambapose/dataset/coco/annotations/person_keypoints_val2017.json"
)
FRAME = SYSTEM / "optimized/frame/results"
BASE = "s16-m04"
SOURCES = [
    CMP / "batch1/evaluate.py",
    CMP / "batch1/collect.py",
    CMP / "score.py",
    CMP / "poses.py",
    CMP / "shared.py",
    SYSTEM / "experiments/actshape-bat/common.py",
    SYSTEM / "optimized/frame/check_detector.py",
    SYSTEM / "optimized/frame/check_pose.py",
    FRAME / "m04_4.json",
    FRAME / "person_coco.json",
    CMP / "results/s16-frames.csv",
    *[
        ROOT.parent / "mambapose/workspace/inference/analysis" / f
        for f in ("metrics.py", "pose_analysis.py", "common.py")
    ],
]


def lock():
    upstream = json.loads(json.dumps(check()))
    if upstream != read(RUN / "source.json"):
        raise ValueError("Source models, B1 code, or video changed")
    pose, person = read(FRAME / "m04_4.json"), read(FRAME / "person_coco.json")
    detector = read(CMP / "results/s16-detector.json")
    ann, boxes = sha(LABELS), sha(BOXES)
    meta = read(CACHE / "s16-m04.json")
    if not (
        ann == meta["annotations"] == detector["annotations"]
        and boxes == meta["boxes"] == pose["boxes"] == detector["boxes_sha256"]
        and pose["source"] == upstream["inputs"]["m04"]["source_sha256"]
        and detector["sha256"]
        == person["environment"]["weights"]
        == upstream["inputs"]["s16"]["source_sha256"]
        and sha(RAW) == pose["candidate"] == meta["raw"]
        and person["frames"] == detector["images"] == 5000
        and person["people"] == meta["n"] == detector["n025"] == 10880
        and person["person_classes"] == meta["batch"] == 1
        and person["changed"] == pose["coco"]["changed"] == 0
        and pose["group"] == 4
        and not meta["env"]["tf32"]
        and meta["box_threshold"] == person["person_threshold"] == 0.25
    ):
        raise ValueError("The supplied system files do not match official group 06")
    return {
        "base": upstream,
        "annotations": ann,
        "boxes": boxes,
        "raw": meta["raw"],
        "dependencies": {str(p.relative_to(ROOT.parent)): sha(p) for p in SOURCES},
    }


def scoring():
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / "mpl"))
    sys.path[:0] = [str(CMP / "batch1"), str(CMP)]
    import evaluate
    import poses
    import score

    if (
        any(
            Path(m.__file__).resolve() != f
            for m, f in (
                (evaluate, CMP / "batch1/evaluate.py"),
                (score, CMP / "score.py"),
                (poses, CMP / "poses.py"),
            )
        )
        or evaluate.CONF != 0.25
    ):
        raise RuntimeError("Wrong COCO evaluator or person threshold")
    return evaluate, score, poses


def official(output, d, source):
    evaluate, score, _ = scoring()
    if d["kp"].shape != (len(d["ids"]), 17, 3) or not np.isfinite(d["kp"]).all():
        raise ValueError("Incomplete joint predictions")
    output.mkdir(parents=True, exist_ok=True)
    # These are the two output roots used by the upstream evaluator.
    evaluate.RESULT = score.OUT = output
    row = evaluate.evaluate(BASE, d, d["kp"][..., 2], source)
    if (
        row["images"] != 5000
        or row["boxes"] != len(d["ids"])
        or row["box_threshold"] != 0.25
    ):
        raise ValueError("Different COCO protocol")
    return row


def reference():
    write(HERE / "sources.json", lock())
    with np.load(RAW, allow_pickle=False) as z:
        data = dict(z)
    target = read(FRAME / "m04_4.json")["scores"]
    actual = official(HERE / "scores/reference", data, sha(RAW))
    if actual != target:
        raise ValueError(("Upstream result differs", actual, target))
    write(
        HERE / "reference.json",
        {"scores": actual, "source": sha(HERE / "sources.json"), "raw": sha(RAW)},
    )
    print("Reproduced system Joint4 metrics from official predictions", actual)


def boxes_for(det):
    if det == "reference":
        return [v for v in read(BOXES) if v["score"] >= 0.25]
    folder = HERE / "detections" / det
    check_det = read(folder / "proof.json")
    if (
        check_det["images"] != 5000
        or check_det["boxes_sha256"] != sha(folder / "boxes.json")
        or check_det["source"] != sha(HERE / "sources.json")
        or check_det["profile"] != det
        or check_det["with_fp_opcode"] != 0
    ):
        raise ValueError("Unverified S16 detections")
    return read(folder / "boxes.json")


def prepare(det):
    if lock() != read(HERE / "sources.json"):
        raise ValueError("Official inputs changed")
    _, _, poses = scoring()
    poses.cv2.setNumThreads(1)
    rows = boxes_for(det)
    if not rows or min(v["score"] for v in rows) < 0.25:
        raise ValueError("Unexpected confidence")
    crops = poses.Crops(rows, False)
    path = HERE / "crops" / det
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as t:
        temp = Path(t)
        chips = np.lib.format.open_memmap(
            temp / "rgb.npy", mode="w+", dtype=np.uint8, shape=(len(rows), 3, 256, 192)
        )
        centers, scales = [], []
        for i, (chip, center, scale) in enumerate(crops):
            chips[i] = chip[::-1]
            centers.append(center)
            scales.append(scale)
            if (i + 1) % 2000 == 0:
                print(det, "crops", i + 1, len(rows), flush=True)
        chips.flush()
        del chips
        meta = {
            "ids": crops.ids,
            "score": crops.conf,
            "bbox": crops.bboxes,
            "area": np.stack(scales).prod(1),
            "center": np.stack(centers),
            "scale": np.stack(scales),
        }
        if det == "reference":
            with np.load(RAW) as ref:
                for k in ("ids", "score", "bbox", "area"):
                    np.testing.assert_array_equal(meta[k], ref[k])
        np.savez(temp / "geometry.npz", **meta)
        receipt = {
            "profile": det,
            "n": len(rows),
            "source": sha(HERE / "sources.json"),
            "rgb": sha(temp / "rgb.npy"),
            "geometry": sha(temp / "geometry.npz"),
            "boxes": sha(
                BOXES
                if det == "reference"
                else HERE / "detections" / det / "boxes.json"
            ),
        }
        write(temp / "proof.json", receipt)
        if path.exists():
            if read(path / "proof.json") != receipt:
                raise ValueError("Different crop cache")
        else:
            temp.rename(path)
        print(det, receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("reference", "prepare"))
    p.add_argument(
        "det",
        nargs="?",
        default="reference",
        choices=("reference", "w8", "balanced", "compact", "research"),
    )
    args = p.parse_args()
    if args.task == "reference":
        reference()
    else:
        prepare(args.det)
