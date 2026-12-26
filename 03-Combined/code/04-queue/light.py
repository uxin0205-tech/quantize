"""Shared low-memory evaluations follow the baseball pass. Training and throughput are separate."""

import fcntl
import time
from dataclasses import replace

from final06 import coordinate_queue, extension_queue
from final06.protocol import read, write
from final06.queue import GOOD, execute, progress, resources, stamp, update
from final06.worklist import Job

from .baseball import BATCH
from .shared import CAP, OUT, RESERVE

STAGE = OUT / "02-lut"


def limited(job):
    return replace(
        job,
        cmd=f"research06.shared {job.name} {job.cmd}",
        mem=CAP + RESERVE + 1536,
        quiet=False,
    )


def jobs():
    for tag in ("s16", "m04"):
        yield limited(
            Job(
                tag,
                "lut-" + tag,
                "research06.tables " + tag + " audit",
                (STAGE / (tag + ".json"),),
            )
        )
    for j in extension_queue.plan():
        if j.name in ("pose-score-1222-vector", "pose-score-1223-vector"):
            yield limited(j)
    yield limited(coordinate_queue.plan()[0])


def monitor(path):
    q = read(path / "queue.json")
    active = q["active"]
    record = {
        "time": stamp(),
        "active": active,
        "counts": q["counts"],
        "gpu": q["gpu"],
        "note": q["note"],
    }
    if active:
        log = path / "logs" / (active + ".log")
        if log.is_file():
            record.update(log_bytes=log.stat().st_size, last_output=log.stat().st_mtime)
    import json

    with (path / "monitor.jsonl").open("a") as f:
        print(json.dumps(record, ensure_ascii=False), file=f)


def wait(path, previous, steps):
    from final06.protocol import ROOT

    state = {"directory": str(path.relative_to(ROOT)), "started": stamp()}
    rows = progress(steps)
    due = 0
    while True:
        q = (
            read(previous / "queue.json")
            if (previous / "queue.json").is_file()
            else None
        )
        if q and not q["running"]:
            # Stages here are independent. Unresolved dependencies are checked by the final queue.
            return
        count = sum(j["status"] in GOOD for j in q["jobs"]) if q else 0
        note = f"等待 {previous.name} 結束，前序已完成 {count} 項。"
        update(state, rows, resources(), note=note)
        if time.monotonic() >= due:
            monitor(path)
            due = time.monotonic() + 600
        time.sleep(30)


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    with (STAGE / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        steps = list(jobs())
        write(
            STAGE / "plan.json",
            {
                "after": BATCH.name,
                "jobs": [j.cmd for j in steps],
                "monitor_seconds": 600,
            },
        )
        wait(STAGE, BATCH, steps)
        return execute(steps, directory=STAGE, heartbeat=lambda: monitor(STAGE))


if __name__ == "__main__":
    raise SystemExit(main())
