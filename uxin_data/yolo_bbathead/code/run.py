"""Run one finite, resumable queue. Share the repository GPU lock and yield to others."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

from head_plan import ENGINE, WORK, jobs, result_path

sys.path.insert(0, str(ENGINE))
from final06.protocol import write
from study27.control import MAX_MB, MIB, OUT, current, require_idle, snapshot


def run(work=WORK, targets=None, entry=__file__):
    work.mkdir(exist_ok=True)
    paths = (
        tuple(targets)
        if targets is not None
        else tuple(result_path(*job) for job in jobs())
    )
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Expected a finite queue with unique outputs")
    env = dict(
        os.environ,
        DISABLE_PTXAS_OPT="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        MPLCONFIGDIR=str(work / "mpl"),
        YOLO_CONFIG_DIR=str(work / "ultralytics"),
    )

    def report(state, **more):
        done = sum(path.is_file() for path in paths)
        row = dict(last=current(), state=state, done=done, total=len(paths), **more)
        write(work / "status.json", row, mutable=True)

    with (OUT / "gpu.lock").open("a+") as lock:
        print(current(), "waiting for project GPU lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        while any(not path.is_file() for path in paths):
            report("waiting")
            require_idle()
            cmd = [sys.executable, "-B", "-u", str(Path(entry).resolve()), "worker"]
            with subprocess.Popen(cmd, cwd=ENGINE, env=env) as proc:
                print(current(), "GPU worker", proc.pid, flush=True)
                try:
                    while True:
                        try:
                            status = proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            s = snapshot()
                            report("running", pid=proc.pid, gpu=s)
                            if s["free"] < 16384 or set(s["other"]) - {proc.pid}:
                                print(current(), "yielding to another job", flush=True)
                                break
                            continue
                        if status:
                            report("failed", exit_code=status)
                            raise SystemExit(status)
                        if any(not path.is_file() for path in paths):
                            raise RuntimeError("Incomplete queue after worker exit")
                        break
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
        report("complete")
        print(current(), "queue complete", flush=True)


def worker(task=None):
    import torch

    free, total = torch.cuda.mem_get_info(0)
    assert (
        free > (MAX_MB + 16384) * MIB
        and torch.cuda.memory.get_allocator_backend() == "native"
    )
    torch.cuda.set_per_process_memory_fraction(MAX_MB * MIB / total, 0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if task is None:
        from measure_head import measure

        task = measure

    try:
        task()
    finally:
        print(
            current(),
            "Peak reserved MiB",
            torch.cuda.max_memory_reserved() // MIB,
            flush=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required for experiment checks")
    if sys.argv[1:] == ["worker"]:
        worker()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("Run with no arguments")
