"""Foreground GPU job runner. Never modifies the scheduling or state of other jobs."""

import argparse
import fcntl
import json
import os
import runpy
import subprocess
import sys
import time
from datetime import datetime, timezone

from final06.protocol import ROOT, RUN, read, write

OUT = RUN / "study27"
MIB = 1 << 20
MAX_MB = 8192


def current():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def query(arg):
    return subprocess.check_output(
        ["nvidia-smi", arg, "--format=csv,noheader,nounits"], text=True, timeout=18
    ).strip()


def snapshot():
    util, used, free, total = map(
        int,
        query("--query-gpu=utilization.gpu,memory.used,memory.free,memory.total").split(
            ","
        ),
    )
    others = [
        int(line)
        for line in query("--query-compute-apps=pid").splitlines()
        if line.strip()
    ]
    return {"other": others, "util": util, "used": used, "free": free, "total": total}


def available(s):
    return (
        not s["other"]
        and s["used"] < 2600
        and s["util"] < 15
        and s["free"] >= MAX_MB + 16384 + 1536
    )


def require_idle():
    count = 0
    while count < 2:
        sample = snapshot()
        if available(sample):
            count += 1
        else:
            count = 0
            print(current(), "waiting for an idle GPU", sample, flush=True)
        if count < 2:
            time.sleep(10 if count else 50)


def child(mod, args):
    import torch

    free, total = torch.cuda.mem_get_info(0)
    if (
        free < (MAX_MB + 16384) * MIB
        or torch.cuda.memory.get_allocator_backend() != "native"
    ):
        raise RuntimeError("Insufficient reserve or unexpected allocator")
    torch.cuda.set_per_process_memory_fraction(MAX_MB * MIB / total, 0)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    sys.argv = [mod, *args]
    try:
        runpy.run_module("study27." + mod, run_name="__main__")
        torch.cuda.synchronize()
    finally:
        print(
            json.dumps(
                {
                    "max_allocated_MiB": round(
                        torch.cuda.max_memory_allocated() / MIB, 1
                    ),
                    "max_reserved_MiB": round(
                        torch.cuda.max_memory_reserved() / MIB, 1
                    ),
                }
            ),
            flush=True,
        )


def launch(env, mod, args):
    job = "-".join([mod, *args])
    if not job.replace("-", "").replace("_", "").isalnum():
        raise ValueError(job)
    run = OUT / "tasks"
    run.mkdir(exist_ok=True, parents=True)
    f = run / (job + ".json")
    events = read(f)["attempts"] if f.is_file() else []
    path = run / (job + f".{len(events) + 1}.log")
    require_idle()
    record = {
        "start": current(),
        "job": job,
        "env": env,
        "limit": MAX_MB,
        "log": path.name,
        "state": "running",
    }
    events.append(record)
    write(f, {"attempts": events}, mutable=True)
    print(current(), "start", job, flush=True)
    start = time.monotonic()
    proc = None
    try:
        with path.open("x") as out:
            proc = subprocess.Popen(
                [
                    str(ROOT.parent / env / ".venv/bin/python"),
                    "-B",
                    "-u",
                    "-m",
                    "study27.control",
                    "child",
                    mod,
                    *args,
                ],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ,
                    DISABLE_PTXAS_OPT="1",
                    MPLCONFIGDIR=str(OUT / "mpl"),
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="2",
                    MKL_NUM_THREADS="2",
                    PYTHONUNBUFFERED="1",
                ),
            )
            record["pid"] = proc.pid
            while True:
                try:
                    rc = proc.wait(timeout=20)
                    break
                except subprocess.TimeoutExpired:
                    s = snapshot()
                    if set(s["other"]) - {proc.pid} or s["free"] < 16384:
                        raise RuntimeError(
                            "Yielding GPU because another compute task appeared or memory reserve fell"
                        )
                    record.update(
                        last=current(),
                        elapsed=round(time.monotonic() - start, 1),
                        gpu_used=s["used"],
                    )
                    write(f, {"attempts": events}, mutable=True)
            if rc:
                print(path.read_text()[-1400:], flush=True)
                raise RuntimeError((job, rc))
            record["state"] = "complete"
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        record.update(end=current(), elapsed=round(time.monotonic() - start, 1))
        if record["state"] != "complete":
            record["state"] = "interrupted"
        write(f, {"attempts": events}, mutable=True)
    print(
        current(),
        job,
        record["elapsed"],
        "seconds",
        path.read_text().splitlines()[-1],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["yolo", "mambapose", "child"])
    p.add_argument("module", choices=["neck", "stage", "external", "pose_fit"])
    p.add_argument("args", nargs="*")
    a = p.parse_args()
    if a.env == "child":
        return child(a.module, a.args)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "gpu.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(a.env, a.module, a.args)


if __name__ == "__main__":
    main()
