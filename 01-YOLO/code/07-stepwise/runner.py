"""Run one finite job on a free GPU. Stop only our own child if the host becomes busy."""

import fcntl
import os
import runpy
import subprocess
import sys
import time

from final06.protocol import ROOT, RUN, read, write
from study27.control import (
    MAX_MB,
    MIB,
    current,
    require_idle,
    snapshot,
)
from study27.control import (
    OUT as PREVIOUS,
)

OUT = RUN / "stepwise"
ENVS = {"yolo", "mambapose", "cpu", "packing"}
MODULES = {
    "calibration",
    "screen",
    "matched",
    "validate",
    "boundary",
    "sensitivity",
    "budget",
}


def child(module, args):
    import torch

    free, total = torch.cuda.mem_get_info(0)
    if (
        free < (MAX_MB + 16384) * MIB
        or torch.cuda.memory.get_allocator_backend() != "native"
    ):
        raise RuntimeError("GPU memory reserve unavailable")
    torch.cuda.set_per_process_memory_fraction(MAX_MB * MIB / total, 0)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    sys.argv = [module, *args]
    runpy.run_module("stepwise." + module, run_name="__main__")
    torch.cuda.synchronize()
    print(
        "peak allocated and reserved MiB",
        round(torch.cuda.max_memory_allocated() / MIB),
        round(torch.cuda.max_memory_reserved() / MIB),
        flush=True,
    )


def run(env, module, *args):
    if (
        env not in ENVS
        or module not in MODULES
        or not all(x.replace("_", "").isalnum() for x in args)
    ):
        raise ValueError((env, module, args))
    gpu = env not in ("cpu", "packing")
    if gpu:
        require_idle()
    runtime = {"packing": "yolo", "cpu": "mambapose"}.get(env, env)
    exe = ROOT.parent / runtime / ".venv/bin/python"
    cmd = [str(exe), "-B", "-u", "-m"]
    cmd += (
        ["stepwise.runner", "child", module] if gpu else ["stepwise." + module]
    ) + list(args)
    folder = OUT / "jobs"
    folder.mkdir(parents=True, exist_ok=True)
    name = "-".join([module, *args])
    path = folder / (name + ".json")
    history = read(path) if path.is_file() else []
    if history and history[-1]["state"] == "running":
        # The lock has been reacquired and the GPU has been checked. A parent
        # terminated externally cannot update its final receipt.
        history[-1].update(state="interrupted", detected=current())
    log = folder / f"{name}.{len(history) + 1}.log"
    record = {
        "start": current(),
        "name": name,
        "environment": env,
        "log": log.name,
        "state": "running",
    }
    history.append(record)

    def save():
        write(path, history, mutable=True)

    print(record, flush=True)
    start = time.monotonic()
    options = dict(
        os.environ,
        DISABLE_PTXAS_OPT="1",
        MPLCONFIGDIR=str(OUT / "mpl"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        YOLO_CONFIG_DIR=str(OUT / "ultralytics"),
    )
    if not gpu:
        options["CUDA_VISIBLE_DEVICES"] = ""
    with log.open("x") as target:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=target, stderr=subprocess.STDOUT, env=options
        )
        record["pid"] = proc.pid
        try:
            save()
            while True:
                try:
                    code = proc.wait(timeout=8)
                    break
                except subprocess.TimeoutExpired:
                    if gpu:
                        s = snapshot()
                        if set(s["other"]) - {proc.pid} or s["free"] < 16384:
                            record["state"] = "yielded"
                            raise RuntimeError(
                                "Other workload or memory reserve, stopped our own job"
                            )
                        record.update(gpu_used=s["used"], gpu_util=s["util"])
                    record["last"] = current()
                    save()
            record["state"] = "complete" if code == 0 else "failed"
            if code:
                print(log.read_text()[-2850:], flush=True)
                raise RuntimeError((name, code))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if record["state"] == "running":
                record["state"] = "interrupted"
            record.update(end=current(), elapsed=round(time.monotonic() - start, 1))
            save()
    print(
        record["end"],
        name,
        record["elapsed"],
        log.read_text().splitlines()[-1:],
        flush=True,
    )


def main():
    mode, mod, *args = sys.argv[1:]
    if mod not in MODULES:
        raise ValueError(mod)
    if mode == "child":
        return child(mod, args)
    PREVIOUS.mkdir(parents=True, exist_ok=True)
    with (PREVIOUS / "gpu.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(mode, mod, *args)


if __name__ == "__main__":
    main()
