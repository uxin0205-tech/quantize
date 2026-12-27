"""Run the finite M04 scoring, joint scoring and local report once, serially."""

import argparse
import fcntl
import os
import subprocess
import sys
from pathlib import Path

from final06.protocol import ROOT, read, sha, write

from .control import OUT, current

# Each tuple calls the existing entry point with its original arguments and interpreter.
# GPU calls retain the lock, idle-only admission, B1 and active yield checks of control.py.
EVALUATE = (
    ("gpu", "pose_queue score"),
    ("gpu", "combination"),
)
REPORT = (
    ("std", "catalog --final"),
    ("std", "share --final"),
    ("mambapose", "estimate mamba"),
    ("mambapose", "coverage mamba"),
    ("mambapose", "thresholds mamba"),
    ("mambapose", "bands mamba"),
    ("mambapose", "starts"),
    ("mambapose", "paired_results"),
    ("mambapose", "integer_files"),
    ("yolo", "kernel_set"),
    ("mambapose", "replay"),
    ("mambapose", "materials"),
    ("mambapose", "comparison"),
    ("mambapose", "bands full"),
    ("std", "statistics_report"),
    ("std", "charts"),
    ("std", "workbook"),
    ("std", "archive"),
    ("std", "book"),
    ("std", "web"),
    ("std", "summary"),
    ("std", "bundle"),
)
RECEIPT = OUT / "closing.json"
RELEASE = "Yielding GPU because another compute task appeared or memory reserve fell"


def invocation(kind, entry):
    name, *args = entry.split()
    exe = (
        ROOT.parent / kind / ".venv/bin/python"
        if kind in ("mambapose", "yolo")
        else Path(sys.executable)
    )
    if not exe.is_file() or not (ROOT / "study27" / (name + ".py")).is_file():
        raise FileNotFoundError((exe, name))
    return [str(exe), "-B", "-u", "-m", "study27." + name, *args]


def stage(kind, entry):
    env = os.environ.copy()
    if kind != "gpu":
        env.update(
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
    command = invocation(kind, entry)
    # Re-enter the same queue only on a positive resource-yield signal. The queue
    # reacquires its lock and verifies every completed record before accepting work.
    while True:
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as child:
            yielded = False
            for line in child.stdout:
                print(line, end="", flush=True)
                if line.strip() == "RuntimeError: " + RELEASE:
                    yielded = True
            status = child.wait()
        if not status:
            return
        if kind != "gpu" or not yielded:
            raise subprocess.CalledProcessError(status, command)
        print(
            current(),
            "GPU released. Returning this job to idle-only admission.",
            flush=True,
        )


def validate_training():
    train = read(OUT / "pose-train-queue.json")
    if len(train["jobs"]) != 55 or any(
        r["status"] != "done" or sha(ROOT / r["result"]) != r["sha256"]
        for r in train["jobs"]
    ):
        raise ValueError("Complete all 55 pose training and packing steps first")
    for key in (
        "rtl/binding-mamba.json",
        "estimates/external.json",
        "share/02-MambaPose/data/transitions.csv",
        "share/02-MambaPose/data/paired-sides.csv",
    ):
        if not (OUT / key).is_file():
            raise FileNotFoundError(key)


def run(jobs):
    state = {"start": current(), "steps": len(jobs), "completed": []}
    try:
        validate_training()
        for kind, entry in jobs:
            state.update(active=entry, updated=current(), status="running")
            write(RECEIPT, state, mutable=True)
            print(current(), kind, entry, flush=True)
            stage(kind, entry)
            state["completed"].append(entry)
        outputs = {}
        for file in (
            "03-Combined/study.xlsx",
            "03-Combined/summary.pdf",
            "03-Combined/data/study.zip",
            "index.html",
        ):
            outputs[file] = sha(OUT / "share" / file)
        state.update(outputs=outputs, active=None, status="verified")
    except BaseException as error:
        state.update(status="stopped", reason=type(error).__name__)
        raise
    finally:
        state["updated"] = current()
        write(RECEIPT, state, mutable=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "score", "report"))
    args = p.parse_args()
    if args.action == "plan":
        for kind, entry in EVALUATE + REPORT:
            print(kind, *invocation(kind, entry)[3:])
        return
    with (OUT / "closing.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run((EVALUATE if args.action == "score" else ()) + REPORT)


if __name__ == "__main__":
    main()
