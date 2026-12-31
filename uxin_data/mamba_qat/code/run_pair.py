"""Run one YOLO QMS and one MambaPose QMS on an original image, in sequence."""

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import design as d
from checkpoint import CHECK, DET, EXTRA, OUTPUT


def interfaces():
    """The upstream detector and evaluator have unrelated modules named common."""
    from final06 import system_detect, system_eval

    poses = system_eval.scoring()[2]
    old = sys.modules.pop("common", None)
    path = sys.path[:]
    try:
        camera, candidates = system_detect.camera()
    finally:
        sys.path[:] = path
        sys.modules.pop("common", None)
        if old is not None:
            sys.modules["common"] = old
    return poses, camera, candidates


def forward(root, name, rgb):
    import torch
    from adaptive.resident_measure import standalone
    from final06.runtime import verify_tree

    folder = root / "models/runtime"
    verify_tree(folder)
    (index,) = [r for r in d.rows(root / "models/index.csv") if r["profile"] == name]
    digest = d.sha(root / "models" / index["weights"])
    assert digest == index["sha256"]
    with standalone(folder) as api:
        mod = importlib.import_module("stream_infer")
        assert Path(mod.__file__).parent == folder
        with api.IntegersOnly() as guard:
            net = mod.load_model(name, folder)
            values = mod.evaluate(net, torch.from_numpy(rgb).cuda(), 1)
        assert guard.ops
        if root != d.YOLO:
            assert net.counts[:, 0].sum().item() == 0
        return {k: v.cpu() for k, v in values.items()}, digest


def check_image(image_id, det, pose, rows, rgb, keypoints):
    """A checked COCO example compares all persons, including empty detections."""
    import numpy as np
    from final06.system_eval import LABELS

    assert d.sha(LABELS) == d.proof()["annotations"]
    check = d.read(d.WORK / det / "inputs.json")["crops"]
    path = d.plan.SYS / "detections" / det / "boxes.json"
    assert d.sha(path) == check["boxes"]
    expected = d.read(path)
    idx = [i for i, r in enumerate(expected) if r["image_id"] == image_id]
    assert rows == [expected[i] for i in idx]
    if not idx:
        return
    path = d.plan.SYS / "crops" / det / "rgb.npy"
    assert d.sha(path) == check["rgb"]
    np.testing.assert_array_equal(np.load(path, mmap_mode="r")[idx], rgb)
    folder = (CHECK if pose in EXTRA else d.WORK) / det
    path = folder / "scores" / pose / "outputs.npz"
    assert (
        d.sha(path)
        == d.read(folder / "results" / (pose + ".json"))["audit"]["outputs_sha256"]
    )
    with np.load(path) as ref:
        np.testing.assert_array_equal(np.where(ref["ids"] == image_id)[0], idx)
        np.testing.assert_array_equal(ref["kp"][idx], keypoints)


def infer(args):
    import cv2
    import numpy as np
    import torch
    from final06.system_detect import decode
    from score_integer import rows_to_units

    cv2.setNumThreads(1)
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    poses, camera, candidates = interfaces()
    frame = cv2.imread(args["input"])
    if frame is None:
        raise ValueError("Could not decode the input image")
    detector, pose = args["detector"], args["pose"]
    image_id = args["coco_id"]
    pixels, geometry = camera(frame)
    detected, det_hash = forward(d.YOLO, detector, pixels[None])
    rows = decode(detected["detect"], geometry, frame, image_id or 0, candidates)
    sports = rows_to_units(detected["pose"])[0].numpy()
    balls = candidates(sports, 0, geometry, frame.shape[:2], False, floor=9012 / 32768)
    bats = candidates(sports, 1, geometry, frame.shape[:2], True, floor=4916 / 32768)
    rgb, kp = None, None
    people = []
    pose_hash = None
    if rows:
        with patch.object(poses, "image", lambda _: frame):
            crops = list(poses.Crops(rows, False))
        rgb = np.stack([chip[::-1] for chip, _, _ in crops])
        result, pose_hash = forward(OUTPUT if pose in EXTRA else d.DEST, pose, rgb)
        raw = {
            "xy": result["xy"].float() / 128,
            "score": result["score"].float() / 32768,
        }
        kp = poses.decode(
            None,
            "m04",
            raw,
            np.stack([c for _, c, _ in crops]),
            np.stack([s for _, _, s in crops]),
        )
        assert kp.shape == (len(rows), 17, 3) and np.isfinite(kp).all()
        for row, points in zip(rows, kp.tolist(), strict=True):
            x, y, w, h = row["bbox"]
            people.append(
                {
                    "bbox": [x, y, x + w, y + h],
                    "confidence": row["score"],
                    "keypoints": points,
                }
            )
    if image_id is not None:
        check_image(image_id, detector, pose, rows, rgb, kp)
    assert not torch.is_grad_enabled()
    out = {
        "detector": detector,
        "pose": pose,
        "detector_sha256": det_hash,
        "pose_sha256": pose_hash,
        "image_sha256": d.sha(Path(args["input"])),
        "height": frame.shape[0],
        "width": frame.shape[1],
        "coco_checked": image_id,
        "coordinates": "xyxy boxes, xy-score keypoints in original image",
        "people": people,
        "ball": balls,
        "bat": bats,
    }
    path = Path(args["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(
        detector,
        pose,
        len(people),
        "people,",
        len(balls),
        "balls,",
        len(bats),
        "bats",
        path,
        flush=True,
    )


def dispatch():
    import torch

    with torch.inference_mode():
        infer(json.loads(os.environ["MAMBA_SINGLE"]))


def main():
    if sys.argv[1:] != ["worker"]:
        from final06.system_eval import LABELS

        p = argparse.ArgumentParser(description=__doc__)
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--input", type=Path)
        g.add_argument(
            "--coco-id",
            type=int,
            help="Also verify a COCO val2017 frame against the 5k run.",
        )
        p.add_argument("--detector", choices=d.DETECTORS, default="c6ptq")
        p.add_argument("--pose", choices=(*d.RUNS, *EXTRA), default="ptq")
        p.add_argument("--output", type=Path, required=True)
        args = p.parse_args()
        if args.coco_id is not None:
            if args.pose in EXTRA and args.detector != DET:
                p.error(
                    "The checkpoint study has saved COCO predictions for c6ptq only"
                )
            files = {item["id"]: item["file_name"] for item in d.read(LABELS)["images"]}
            if args.coco_id not in files:
                p.error("Image not in COCO val2017")
            args.input = LABELS.parents[1] / "val2017" / files[args.coco_id]
        args.input = str(args.input.resolve(strict=True))
        args.output = str(args.output.absolute())
        if Path(args.output).exists():
            p.error("Output already exists")
        os.environ["MAMBA_SINGLE"] = json.dumps(vars(args))
        del sys.argv[1:]
    key = os.environ["MAMBA_SINGLE"]
    folder = d.WORK / ("single-" + hashlib.sha256(key.encode()).hexdigest()[:12])
    d.queue(__file__, folder, [Path(json.loads(key)["output"])], dispatch)


if __name__ == "__main__":
    main()
