"""Run a chosen activation policy on one original RGB image, optionally checking the 5k cache."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import act_plan as p
import channel_groups
import compact_steps
import numpy as np
import variants as v
from sweep_extra import MODES, plan
from sweep_pose import crop_dir, dest

SIMPLE_POSE = ("w4n", "slite")


def interfaces():
    # These two original APIs import unrelated modules named "common".
    from final06 import system_detect, system_eval

    poses = system_eval.scoring()[2]
    old = sys.modules.pop("common", None)
    search = sys.path[:]
    try:
        camera, candidates = system_detect.camera()
    finally:
        sys.path[:] = search
        sys.modules.pop("common", None)
        if old is not None:
            sys.modules["common"] = old
    return poses, camera, candidates


def model(tag, name):
    from act_ops import install

    net = p.load(tag)
    if name[:-1] in p.SCOPES:
        return install(net, tag, name)
    assert tag == "m04"
    if name[:-1] in SIMPLE_POSE:
        import width_sweep

        # slite reuses w4n without changing any step widths.
        return width_sweep.install("w4n", net, int(name[-1]))
    if name[:-1] == "compact":
        return compact_steps.install(net, int(name[-1]))
    if name[:-1] in channel_groups.TAGS:
        return channel_groups.capped(net, int(name[-1]), name[:-1])
    if name[:-1] == "grouped":
        import local_groups
        from sweep_groups import plan as grouping

        return local_groups.install(net, int(name[-1]), grouping()["grouping"])
    config = plan(name[:-1])
    return v.install(net, int(name[-1]), config["widen"], config["promote"])


def forward(tag, name, rgb):
    import torch
    from infer import IntegersOnly
    from probe import execute

    net, stats = model(tag, name)
    x = torch.from_numpy(np.ascontiguousarray(rgb)).cuda()
    with IntegersOnly() as guard:
        data = execute(net, x, tag)
    assert guard.ops > 0
    records = stats.report()
    if name[:-1] in SIMPLE_POSE:
        import width_sweep

        width_sweep.check("w4n", records, int(name[-1]))
    if name[:-1] == "compact":
        compact_steps.check(records, int(name[-1]))
    if name[:-1] in channel_groups.TAGS:
        limit = channel_groups.TAGS[name[:-1]]
        assert {r["bits"] for r in records} == {int(name[-1])}
        assert len(records) == 215 and max(r["group"] for r in records) == limit
    if name[:-1] == "grouped":
        import local_groups
        from sweep_groups import plan as grouping

        local_groups.validate(records, int(name[-1]), grouping()["grouping"])
    if tag == "m04" and name[:-1] in MODES:
        config = plan(name[:-1])
        v.check(records, int(name[-1]), config["widen"], config["promote"])
    return {k: a.cpu() for k, a in data.items()}


def verify(key, y, m, rows, rgb, out, kp, det):
    from act_records import folder
    from sweep_det import sparse

    if m[:-1] in SIMPLE_POSE:
        from width_data import points
    else:
        from act_records import points

    points((y, m))
    root = p.WORK / "detectors" / y
    with np.load(root / "raw.npz") as data:
        for task in ("detect", "pose"):
            z = data[task]
            np.testing.assert_array_equal(
                z[z[:, 0] == key], sparse(det[task], np.array([key]), task)
            )
    all_rows = p.read(root / "boxes.json")
    use = [i for i, r in enumerate(all_rows) if r["image_id"] == key]
    assert rows == [all_rows[i] for i in use]
    if use:
        np.testing.assert_array_equal(
            np.load(crop_dir(y) / "rgb.npy", mmap_mode="r")[use], rgb
        )
        with np.load(dest(y, m).with_suffix(".npz")) as raw:
            for k, z in out.items():
                np.testing.assert_array_equal(z.numpy(), raw[k][use])
        with np.load(folder(y, m) / "outputs.npz") as f:
            np.testing.assert_array_equal(f["kp"][use], kp)


def infer(args):
    import cv2
    import torch
    from final06.system_detect import decode
    from score_integer import rows_to_units

    cv2.setNumThreads(1)
    assert not torch.is_grad_enabled()
    poses, camera, candidates = interfaces()
    frame = cv2.imread(args["input"])
    if frame is None:
        raise ValueError("Could not decode image")
    key = args["coco_id"]
    y, m = args["detector"], args["pose"]
    pixels, geo = camera(frame)
    det = forward("s16", y, pixels[None])
    rows = decode(det["detect"], geo, frame, key or 0, candidates)
    sports = rows_to_units(det["pose"])[0].numpy()
    balls = candidates(sports, 0, geo, frame.shape[:2], False, floor=9012 / 32768)
    bats = candidates(sports, 1, geo, frame.shape[:2], True, floor=4916 / 32768)
    rgb = raw = kp = None
    people = []
    if rows:
        with patch.object(poses, "image", lambda _: frame):
            crops = list(poses.Crops(rows, False))
        rgb = np.stack([chip[::-1] for chip, _, _ in crops])
        raw = forward("m04", m, rgb)
        xy = {"xy": raw["xy"].float() / 128, "score": raw["score"].float() / 32768}
        kp = poses.decode(
            None,
            "m04",
            xy,
            np.stack([c for _, c, _ in crops]),
            np.stack([s for _, _, s in crops]),
        )
        assert kp.shape == (len(rows), 17, 3) and np.isfinite(kp).all()
        for row, points in zip(rows, kp.tolist(), strict=True):
            x, z, w, h = row["bbox"]
            people.append(
                {
                    "bbox": [x, z, x + w, z + h],
                    "confidence": row["score"],
                    "keypoints": points,
                }
            )
    if key is not None:
        verify(key, y, m, rows, rgb, raw, kp, det)
    out = {
        "detector": y,
        "pose": m,
        "weights": p.QMS,
        "image_sha256": p.sha(Path(args["input"])),
        "height": frame.shape[0],
        "width": frame.shape[1],
        "coco_checked": key,
        "coordinates": "xyxy boxes before pose NMS, 17 COCO xy-score joints in original image",
        "people": people,
        "ball": balls,
        "bat": bats,
    }
    p.write(Path(args["output"]), out)
    print(
        y,
        m,
        len(rows),
        "people,",
        len(balls),
        "balls,",
        len(bats),
        "bats",
        args["output"],
        flush=True,
    )


def worker():
    import torch

    with torch.inference_mode():
        infer(json.loads(os.environ["ACT_SINGLE"]))


def main():
    if sys.argv[1:] != ["worker"]:
        from final06.system_eval import LABELS

        cli = argparse.ArgumentParser(description=__doc__)
        inputs = cli.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--input", type=Path)
        inputs.add_argument(
            "--coco-id",
            type=int,
            help="Check one val2017 image against the saved sweep.",
        )
        cli.add_argument(
            "--scope",
            choices=p.SCOPES + MODES + ("grouped", "compact", "simple"),
            required=True,
        )
        cli.add_argument("--bits", type=int, choices=p.BITS, required=True)
        cli.add_argument(
            "--pose-bits", type=int, choices=p.BITS, help="Override pose only."
        )
        cli.add_argument(
            "--max-group",
            type=int,
            choices=(16, *channel_groups.CAPS),
            default=16,
            help="Limit MambaPose channels per scale in the grouped setting.",
        )
        cli.add_argument("--output", type=Path, required=True)
        args = cli.parse_args()
        ys = "input" if args.scope == "input" else "uniform"
        ms = args.scope
        b = args.pose_bits or args.bits
        if args.max_group != 16:
            if ms != "grouped" or (args.coco_id is not None and b != args.bits):
                cli.error(
                    "Smaller groups need --scope grouped. COCO checks also need equal bit widths."
                )
            ms = f"g{args.max_group}a"
        if ms == "protected" and b == 8:
            ms = "scaled" if plan(ms)["widen"] else "uniform"
        args.detector = ys + str(args.bits)
        args.pose = ms + str(b)
        if ms == "simple":
            from width_data import key as width_key

            args.detector, args.pose = width_key(args.bits, b, "slite")
        if args.coco_id is not None:
            names = {r["id"]: r["file_name"] for r in p.read(LABELS)["images"]}
            if args.coco_id not in names:
                cli.error("Unknown val2017 image ID")
            args.input = LABELS.parents[1] / "val2017" / names[args.coco_id]
        args.input = str(args.input.resolve(strict=True))
        if args.output.exists():
            cli.error("Output already exists")
        args.output = str(args.output.absolute())
        os.environ["ACT_SINGLE"] = json.dumps(vars(args))
    value = os.environ["ACT_SINGLE"]
    key = "example-" + hashlib.sha256(value.encode()).hexdigest()[:12]
    p.queue(__file__, key, [Path(json.loads(value)["output"])], worker)


if __name__ == "__main__":
    main()
