"""Resume the frozen jobs from an isolated checkout, giving earlier GPU users priority."""

import fcntl
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace

from final06 import coordinate_results, extension_queue
from final06.coordinate_queue import compute_pids
from final06.protocol import ROOT, read, sha, write
from final06.queue import command, execute, existing, reason, resources, stamp

from . import queue
from .plan import MAIN, OUT, groups

PUBLIC = OUT.resolve().parents[3]
HANDOFF = MAIN / "handoff.json"
DELAY = 10


def jobs():
    return [job for group in groups() for job in group]


def validate():
    if ROOT != PUBLIC / ".cache/isolated-06/quantize" and not (
        ROOT == PUBLIC and ROOT.name == "quantize" and ROOT.parent.name == ".work"
    ):
        raise ValueError("Run in the isolated or materialized 6080a77 workspace")
    frozen = read(OUT / "plan.json")
    if not all(sha(ROOT / k) == v for k, v in frozen["hashes"].items()):
        raise ValueError("Source change in isolated copy")
    stages = groups()
    # Re-run the original checks, including both upstream scripts and frozen inputs.
    queue.freeze(stages)
    if read(OUT / "plan.json") != frozen:
        raise ValueError("Unexpected plan change")
    return sha(OUT / "plan.json")


def wait_for_device(job):
    start = None
    while True:
        occupied = compute_pids()
        msg = (
            "已有其他 GPU 計算，等候釋放"
            if occupied
            else reason(replace(job, quiet=True), resources(), existing())
        )
        now = time.monotonic()
        if msg:
            start = None
        elif start is None:
            start = now
        elif now - start >= DELAY and not compute_pids():
            return
        print(stamp(), job.name, msg or "確認空卡", flush=True)
        time.sleep(DELAY)


def launch(name):
    (job,) = [j for j in jobs() if j.name == name and j.mem]
    wait_for_device(job)
    if not job.ready():
        argv = command(job)
        print(stamp(), "GPU idle. Starting", job.name, flush=True)
        os.execv(argv[0], argv)


def refresh():
    queue.overview()
    try:
        subprocess.run(
            [sys.executable, "-B", "-m", "research06.report"],
            cwd=PUBLIC,
            check=True,
            timeout=45,
        )
    except (OSError, subprocess.SubprocessError) as e:
        print(stamp(), "Report refresh failed", e, flush=True)


def heartbeat():
    queue.light.monitor(MAIN)
    refresh()


def publish():
    coordinate_results.report()
    extension_queue.report()
    refresh()


def main():
    fingerprint = validate()
    with (MAIN / "resume.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(
            stamp(), "Source checks passed. Waiting for the existing queue.", flush=True
        )
        write(
            HANDOFF,
            {"state": "waiting", "plan": fingerprint, "time": stamp()},
            mutable=True,
        )
        with (MAIN / "service.lock").open("a") as service:
            fcntl.flock(service, fcntl.LOCK_EX)
            if validate() != fingerprint:
                raise ValueError("Different plan at handoff")
            archive = OUT / "history" / ("before-retry-" + stamp().replace(":", ""))
            archive.mkdir(parents=True)
            for name in ("queue.json", "STATUS.md", "worker.log"):
                shutil.copy2(MAIN / name, archive / name)
            steps = jobs()
            scheduled = [
                replace(j, cmd="research06.resume " + j.name)
                if j.mem and not j.ready()
                else j
                for j in steps
            ]
            write(
                HANDOFF,
                {
                    "state": "running",
                    "plan": fingerprint,
                    "time": stamp(),
                    "reused": sum(j.ready() for j in steps),
                },
                mutable=True,
            )
            code = execute(
                scheduled, directory=MAIN, publish=publish, heartbeat=heartbeat
            )
            write(
                HANDOFF,
                {
                    "state": "finished" if code == 0 else "check",
                    "plan": fingerprint,
                    "time": stamp(),
                },
                mutable=True,
            )
            return code


if __name__ == "__main__":
    if len(sys.argv) == 2:
        launch(sys.argv[1])
    else:
        raise SystemExit(main())
