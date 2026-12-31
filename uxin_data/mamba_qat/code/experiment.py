"""One foreground, resumable study. The common GPU lock is released between stages."""

import os
import subprocess
import sys

import design as d
from study27.control import current


def call(entry, group):
    args = [sys.executable, "-B", "-u", str(d.CODE / (entry + ".py"))]
    env = dict(
        os.environ,
        QAT_GROUP=group,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    if entry in ("train", "confirm"):
        args.append(group)
    if entry == "measure":
        args.extend([group, "--follow"])
    if entry == "pack_pose":
        args.extend(["encode", group])
    if entry in ("measure", "pack_pose"):
        env["CUDA_VISIBLE_DEVICES"] = ""
    name = f"{entry}-{group}"
    log = d.WORK / "logs" / (name + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    print(current(), "starting", name, flush=True)
    with log.open("a") as stream:
        print(current(), "starting", name, file=stream, flush=True)
        return subprocess.Popen(
            args, cwd=d.ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT
        )


def join(process):
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, process.args)


def run(group):
    if group != "ptq":
        join(call("train", group))
    # Keep each scope self-contained, with no second long-lived GPU lock waiter.
    join(call("confirm", group))
    if any(
        not (d.WORK / "qms" / (name + ".json")).is_file() for name in d.cases(group)
    ):
        join(call("pack_pose", group))
    gpu = call("evaluate", group)
    cpu = call("measure", group)
    try:
        join(gpu)
        join(cpu)
    finally:
        if cpu.poll() is None:
            cpu.terminate()
            cpu.wait()
    print(current(), group, "done", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for group in sys.argv[1:] or ["ptq", *d.SCOPES]:
        assert group in ("ptq", *d.SCOPES)
        run(group)
