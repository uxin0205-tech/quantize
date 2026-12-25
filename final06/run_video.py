"""Run the latest 06 stream using integer S16 and M04 in their native environments."""

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import ENV, PUB, ROOT, RUN, SYSTEM, VIDEO, check, read


def detector(options):
    import roi_stream
    import torch
    from run_single_view import pose_chip, rect640_rgb, video_frames

    from adaptive.resident_measure import standalone

    from .person_video import geometry
    from .runtime import verify_tree

    decode = geometry()
    folder = PUB / "06-s16"
    verify_tree(folder)
    with torch.inference_mode(), standalone(folder) as api:
        cli = importlib.import_module("stream_infer")
        with api.IntegersOnly():
            model = cli.load_model(options.s16, folder)

        def detect(i, frame):
            rgb, geom = rect640_rgb(frame)
            with api.IntegersOnly():
                result = model(torch.from_numpy(rgb).cuda()[None])
            return decode(i, frame, result, geom)

        frames = video_frames(options.video, options.limit)
        for _ in roi_stream.send_frames(frames, detect, pose_chip, options.send, {}):
            pass


def pose(options):
    import cv2
    import numpy as np
    import roi_stream
    import torch
    from run_single_view import pose_warp

    from adaptive.resident_measure import standalone

    from .runtime import verify_tree
    from .system_pose import runtime

    folder = runtime(options.m04)
    verify_tree(folder)
    with torch.inference_mode(), standalone(folder) as api:
        cli = importlib.import_module("stream_infer")
        with api.IntegersOnly():
            model = cli.load_model(options.m04, folder)
            replay = importlib.import_module("graph_replay").Replay(
                model, api.example("m04"), audit=api.IntegersOnly
            )
            model.counts.zero_()

        def predict(images, sizes):
            if len(images) != 1:
                raise ValueError("Joint4 requires batch 1")
            x = np.ascontiguousarray(images[0].transpose(2, 0, 1))
            with api.IntegersOnly():
                outputs = replay(torch.from_numpy(x)[None].cuda())
            xy = outputs["xy"][0].cpu().numpy().astype(np.float64) / 128
            confidence = outputs["score"][0].cpu().numpy().astype(np.float64) / 32768
            inverse = cv2.invertAffineTransform(pose_warp(*sizes[0]))
            return [np.column_stack((cv2.transform(xy[None], inverse)[0], confidence))]

        stats = {}
        rows = roi_stream.receive_frames(options.receive, stats)
        count = 0
        with options.out.open("x") as f:
            f.write("[")
            for i, row in enumerate(
                roi_stream.fill_batches(rows, predict, 1, stats, max_people=1)
            ):
                count += len(row["persons"])
                if i:
                    f.write(",")
                f.write(
                    "\n  "
                    + json.dumps(
                        row, ensure_ascii=False, allow_nan=False, indent=2
                    ).replace("\n", "\n  ")
                )
            f.write("\n]\n")
        totals = model.counts.tolist()
        if any(a for a, _ in totals) or sum(b for _, b in totals) != count * 847872:
            raise ValueError("Missing or saturated SS2D updates")
        print("Joint4", count, "people", flush=True)


def launch(a):
    if json.loads(json.dumps(check())) != read(RUN / "source.json"):
        raise ValueError("The original system changed since verification")
    video = a.video.resolve(strict=True)
    target = a.out.absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    def command(tag):
        return [
            str(ROOT.parent / ENV[tag] / ".venv/bin/python"),
            "-B",
            "-m",
            "final06.run_video",
            str(video),
            "--s16",
            a.s16,
            "--m04",
            a.m04,
        ] + (["--limit", str(a.limit)] if a.limit else [])

    ctx = {
        "cwd": ROOT,
        "env": {
            **os.environ,
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "DISABLE_PTXAS_OPT": "1",
            "MPLCONFIGDIR": str(RUN / "mpl"),
            "YOLO_CONFIG_DIR": str(RUN / "ultralytics"),
        },
    }
    with TemporaryDirectory(dir=target.parent) as d:
        tmp = Path(d) / "result.json"
        rx, tx = os.pipe()
        with subprocess.Popen(
            [*command("s16"), "--send", str(tx)], pass_fds=(tx,), **ctx
        ) as child:
            os.close(tx)
            try:
                subprocess.run(
                    [*command("m04"), "--receive", str(rx), "--out", str(tmp)],
                    pass_fds=(rx,),
                    check=True,
                    **ctx,
                )
            finally:
                os.close(rx)
            if child.wait() != 0:
                raise RuntimeError("S16 process failed")
        target.hardlink_to(tmp)
    print(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path, nargs="?", default=VIDEO)
    p.add_argument(
        "--s16",
        choices=("w8", "balanced", "compact", "research", "parent", "occupancy"),
        default="compact",
    )
    p.add_argument(
        "--m04",
        choices=("w8", "w6467", "w5447", "w4447", "previous", "qa_x"),
        default="w6467",
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path)
    fd = p.add_mutually_exclusive_group()
    fd.add_argument("--send", type=int, help=argparse.SUPPRESS)
    fd.add_argument("--receive", type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("Use --limit with a positive number")
    if a.send is None and not a.out:
        p.error("Choose a new JSON file with --out")
    if a.send is not None or a.receive is not None:
        sys.path.insert(0, str(SYSTEM))
        if a.send is not None:
            detector(a)
        else:
            pose(a)
    else:
        launch(a)


if __name__ == "__main__":
    main()
