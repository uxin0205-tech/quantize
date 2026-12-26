"""Measure release 06 from a decoded frame to its final keypoints without changing inference."""

import argparse
import os
import subprocess
import sys
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep
from types import SimpleNamespace
from unittest.mock import patch

from .protocol import ENV, ROOT, RUN, SYSTEM, TRUTH, VIDEO, read, sha, write

OUT = RUN / "thesis/extension/stream"
CASES = ("w8-w8", "balanced-w6467", "compact-w6467")
ORDER = [(name, i + 1) for i in range(len(CASES)) for name in CASES[i:] + CASES[:i]]
WARM = 30
FRAMES = 294


def workers(case, side, fd, tmp):
    """Observe the actual producer and consumer in their original environments."""
    sys.path.insert(0, str(SYSTEM))
    import roi_stream
    import torch

    from . import run_video

    y, m = case.split("-")
    options = SimpleNamespace(
        s16=y,
        m04=m,
        video=VIDEO,
        limit=None,
        send=fd,
        receive=fd,
        out=tmp / "video.json",
    )
    times = []
    send, fill = roi_stream.send_frames, roi_stream.fill_batches

    def timed_send(frames, detect, *args, **kwargs):
        def timed_detect(i, image):
            times.append((i, perf_counter_ns()))
            return detect(i, image)

        yield from send(frames, timed_detect, *args, **kwargs)

    def timed_fill(*args, **kwargs):
        for row in fill(*args, **kwargs):
            times.append((row["frame_index"], perf_counter_ns()))
            yield row

    if side == "s16":
        with patch.object(roi_stream, "send_frames", timed_send):
            run_video.detector(options)
    else:
        with patch.object(roi_stream, "fill_batches", timed_fill):
            run_video.pose(options)
    write(
        tmp / (side + ".json"),
        {"timestamps": times, "peak_allocated": torch.cuda.max_memory_allocated()},
    )


def gpu_processes():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return dict(
        tuple(map(int, line.split(","))) for line in output.splitlines() if line.strip()
    )


def measure(case, trial):
    if (case, trial) not in ORDER:
        raise ValueError("Unregistered benchmark")
    OUT.mkdir(exist_ok=True, parents=True)
    env = dict(
        os.environ, DISABLE_PTXAS_OPT="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"
    )
    with TemporaryDirectory(dir=OUT) as path:
        tmp = Path(path)
        with ExitStack() as stack:
            rx, tx = os.pipe()
            children = []
            try:
                for tag, fd in (("s16", tx), ("m04", rx)):
                    cmd = [
                        str(ROOT.parent / ENV[tag] / ".venv/bin/python"),
                        "-B",
                        "-m",
                        "final06.extension_stream",
                        tag,
                        case,
                        str(fd),
                        path,
                    ]
                    children.append(
                        subprocess.Popen(cmd, pass_fds=(fd,), cwd=ROOT, env=env)
                    )
            finally:
                os.close(rx)
                os.close(tx)
                for child in children:
                    stack.callback(child.wait)
                    stack.callback(child.terminate)
            pids = {p.pid for p in children}
            start = monotonic()
            samples = []
            while any(p.poll() is None for p in children):
                if monotonic() - start > 1800 or any(
                    p.poll() not in (None, 0) for p in children
                ):
                    raise RuntimeError("Stream timeout or subprocess failure")
                usage = gpu_processes()
                if usage.keys() - pids:
                    raise RuntimeError(
                        "Other GPU workload detected, discard this timing run"
                    )
                if usage:
                    samples.append([perf_counter_ns(), sum(usage.values())])
                sleep(0.5)
            for child in children:
                if child.wait():
                    raise RuntimeError("Video inference failed")
        ends = read(tmp / "m04.json")
        starts = read(tmp / "s16.json")
        video = tmp / "video.json"
        baseline = RUN / "thesis/ablation" / (case + "-video.json")
        if case != "w8-w8" and sha(video) != sha(baseline):
            raise ValueError("Video differs from the archived deployment")
        doc = describe(
            starts["timestamps"], ends["timestamps"], read(video), read(TRUTH)
        )
        if not samples:
            raise ValueError("No memory samples")
        doc.update(
            case=case,
            trial=trial,
            video=sha(VIDEO),
            predictions=sha(video),
            s16_peak_allocated=starts["peak_allocated"],
            m04_peak_allocated=ends["peak_allocated"],
            peak_sampled_MiB=max(v for _, v in samples),
            samples=samples,
        )
        write(OUT / f"{case}-{trial}.json", doc)


def describe(starts, ends, frames, original):
    import numpy as np

    expected = list(range(FRAMES))
    for series in starts, ends:
        if [i for i, t in series] != expected or any(
            b[1] <= a[1] for a, b in pairwise(series)
        ):
            raise ValueError("Non-sequential timing")
    for series in frames, original:
        if [r["frame_index"] for r in series] != expected:
            raise ValueError("Incomplete frames")
    details = []
    for i in expected:
        elapsed = (ends[i][1] - starts[i][1]) / 1e6
        if elapsed <= 0:
            raise ValueError("Invalid cross-process duration")
        details.append(
            [i, len(original[i]["persons"]), len(frames[i]["persons"]), elapsed]
        )
    data = details[WARM:]
    groups = {}
    for key, values in [
        ("all", data),
        ("3–4", [r for r in data if r[1] < 5]),
        ("5+", [r for r in data if r[1] >= 5]),
    ]:
        p50, p95 = np.quantile([r[-1] for r in values], [0.5, 0.95])
        groups[key] = {"n": len(values), "p50_ms": float(p50), "p95_ms": float(p95)}
    fps = len(data) * 1e9 / (ends[-1][1] - ends[WARM - 1][1])
    return {"groups": groups, "fps": fps, "frames": details, "warmup": WARM}


def summarize():
    from .system_catalog import write_csv

    hashes, rows = {}, []
    for name, trial in ORDER:
        doc = read(OUT / f"{name}-{trial}.json")
        if (doc["case"], doc["trial"]) != (name, trial) or doc[
            "predictions"
        ] != hashes.setdefault(name, doc["predictions"]):
            raise ValueError("Run output drift")
        for group, values in doc["groups"].items():
            rows.append(
                [
                    name,
                    trial,
                    group,
                    values["n"],
                    values["p50_ms"],
                    values["p95_ms"],
                    doc["fps"] if group == "all" else None,
                    doc["peak_sampled_MiB"] if group == "all" else None,
                ]
            )
    write_csv(
        OUT / "timing.csv",
        [
            "系統",
            "輪次",
            "原版人數",
            "幀數",
            "P50 ms",
            "P95 ms",
            "FPS",
            "雙程序顯存取樣峰值 MiB",
        ],
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("run", "summary", "s16", "m04"))
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("number", nargs="?", type=int)
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    if args.task == "run":
        measure(args.case, args.number)
    elif args.task == "summary":
        summarize()
    else:
        workers(args.case, args.task, args.number, args.folder)
